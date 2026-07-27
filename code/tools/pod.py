"""
Aprovisionamiento del pod — Does a Self Help?

Un pod encendido cuesta dinero este mirando alguien o no. Por eso este script
hace tres cosas y las tres importan igual: arrancar, informar del gasto, y
APAGAR. `down` no es una comodidad, es parte del experimento.

Uso:
  python tools/pod.py up            # arranca y espera a RUNNING
  python tools/pod.py status        # estado + saldo + coste acumulado
  python tools/pod.py ssh           # imprime el comando ssh listo para copiar
  python tools/pod.py down          # TERMINA el pod (no lo pausa: lo borra)

El saldo se consulta en cada operacion. Si baja del umbral, se avisa.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = (ROOT / ".secrets" / "runpod_key").read_text().strip()
STATE = ROOT / ".secrets" / "pod_state.json"

# Lista de repliegue, en orden de precio. Un 7B en bf16 son ~15 GB de pesos, asi
# que cualquiera de 40 GB sirve: el cuello es el numero de forward passes, no el
# tamano del modelo.
#
# Por que una lista y no una sola: el domingo del sprint, RunPod devolvio
# "no instances currently available" para la A6000 en Community. El organizador
# ya habia avisado de que ningun proveedor tenia capacidad ese fin de semana.
# Con un solo id, el experimento se queda sin correr por una cosa que se
# resuelve pagando veinte centimos mas.
GPUS = [
    ("NVIDIA RTX A6000", "COMMUNITY", 0.33),
    ("NVIDIA RTX A6000", "SECURE",    0.49),
    ("NVIDIA A40",       "SECURE",    0.35),
    ("NVIDIA L40",       "COMMUNITY", 0.69),
    ("NVIDIA RTX 6000 Ada", "COMMUNITY", 0.74),
    ("NVIDIA L40S",      "COMMUNITY", 0.79),
    ("NVIDIA A100 80GB PCIe", "COMMUNITY", 1.19),
    ("NVIDIA A100-SXM4-80GB", "COMMUNITY", 1.39),
]
GPU_ID = GPUS[0][0]   # compatibilidad con llamadas antiguas
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
DISK_GB = 120          # 3 modelos x 15 GB + entorno + margen
SALDO_ALERTA = 0.50    # umbral de aviso, Spec de operacion


def rest(method: str, path: str, body: dict | None = None) -> tuple[int, dict | list | None]:
    cmd = ["curl", "-s", "-w", "\n%{http_code}", "-X", method,
           "-H", f"Authorization: Bearer {KEY}", "-H", "Content-Type: application/json",
           f"https://rest.runpod.io/v1{path}"]
    if body is not None:
        cmd += ["-d", json.dumps(body)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    raw, _, code = out.rpartition("\n")
    try:
        return int(code), (json.loads(raw) if raw.strip() else None)
    except json.JSONDecodeError:
        return int(code), {"_raw": raw[:500]}


def gql(query: str) -> dict:
    out = subprocess.run(
        ["curl", "-s", "-H", "Content-Type: application/json",
         "-d", json.dumps({"query": query}),
         f"https://api.runpod.io/graphql?api_key={KEY}"],
        capture_output=True, text=True).stdout
    return json.loads(out)


def saldo() -> tuple[float, float]:
    d = gql("query { myself { clientBalance currentSpendPerHr } }")["data"]["myself"]
    return float(d["clientBalance"]), float(d["currentSpendPerHr"])


def aviso_saldo() -> None:
    bal, rate = saldo()
    horas = (bal / rate) if rate else float("inf")
    marca = "  <-- POR DEBAJO DEL UMBRAL" if bal < SALDO_ALERTA else ""
    print(f"saldo      : ${bal:.4f}   gasto/h: ${rate:.4f}   "
          f"autonomia: {horas:.1f} h{marca}")


def cmd_up() -> int:
    code, pods = rest("GET", "/pods")
    if pods:
        print("YA HAY UN POD. No arranco otro — dos pods es pagar dos veces.")
        for p in pods:
            print(f"  {p['id']}  {p.get('desiredStatus')}  {p.get('machine',{}).get('gpuTypeId','')}")
        return 1

    res = None
    for gpu, nube, precio in GPUS:
        body = {
            "name": "sleeper-does-a-self-help",
            "imageName": IMAGE,
            "gpuTypeIds": [gpu],
            "gpuCount": 1,
            "cloudType": nube,
            "containerDiskInGb": DISK_GB,
            "volumeInGb": 0,
            "ports": ["22/tcp"],
            "supportPublicIp": True,
        }
        code, r = rest("POST", "/pods", body)
        if code < 300:
            res = r
            print(f"gpu        : {gpu} ({nube}) ~${precio}/h")
            break
        motivo = (r or {}).get("error", json.dumps(r)[:90])
        print(f"  sin sitio  : {gpu} ({nube}) — {motivo}")
    if res is None:
        print("NINGUNA GPU DISPONIBLE en toda la lista de repliegue.")
        return 1
    pid = res["id"]
    STATE.write_text(json.dumps({"pod_id": pid, "created": time.time()}), encoding="utf-8")
    print(f"pod creado : {pid}")

    for intento in range(60):
        time.sleep(10)
        code, p = rest("GET", f"/pods/{pid}")
        status = (p or {}).get("desiredStatus")
        ip = (p or {}).get("publicIp")
        ports = (p or {}).get("portMappings") or {}
        print(f"  [{intento*10:>3}s] estado={status} ip={ip} puertos={ports}")
        if status == "RUNNING" and ip and ports.get("22"):
            print(f"\nLISTO. ssh root@{ip} -p {ports['22']} -i .secrets/sleeper_ed25519")
            aviso_saldo()
            return 0
    print("TIMEOUT esperando RUNNING. El pod existe: comprueba con `status`.")
    return 1


def cmd_status() -> int:
    code, pods = rest("GET", "/pods")
    if not pods:
        print("pods       : ninguno (no se esta gastando en GPU)")
    for p in pods or []:
        print(f"pod        : {p['id']}  {p.get('desiredStatus')}  "
              f"gpu={p.get('machine',{}).get('gpuTypeId','?')}  "
              f"ip={p.get('publicIp')}  puertos={p.get('portMappings')}")
        print(f"coste/h    : ${p.get('costPerHr')}")
    aviso_saldo()
    return 0


def cmd_ssh() -> int:
    code, pods = rest("GET", "/pods")
    if not pods:
        print("no hay pod")
        return 1
    p = pods[0]
    port = (p.get("portMappings") or {}).get("22")
    if not (p.get("publicIp") and port):
        print(f"pod {p['id']} aun sin ip/puerto: estado={p.get('desiredStatus')}")
        return 1
    print(f"ssh -i {ROOT/'.secrets'/'sleeper_ed25519'} -p {port} "
          f"-o StrictHostKeyChecking=no root@{p['publicIp']}")
    return 0


def cmd_down() -> int:
    code, pods = rest("GET", "/pods")
    if not pods:
        print("no hay pod que apagar")
        aviso_saldo()
        return 0
    for p in pods:
        c, _ = rest("DELETE", f"/pods/{p['id']}")
        print(f"terminado  : {p['id']}  (HTTP {c})")
    time.sleep(3)
    code, pods = rest("GET", "/pods")
    print(f"pods restantes: {len(pods or [])}")
    aviso_saldo()
    return 0


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else "status"
    raise SystemExit({"up": cmd_up, "down": cmd_down, "status": cmd_status,
                      "ssh": cmd_ssh}[accion]())
