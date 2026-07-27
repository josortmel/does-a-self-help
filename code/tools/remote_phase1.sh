#!/usr/bin/env bash
# Fase 1 dentro del pod.
#
# Un pod encendido cuesta este mirando alguien o no, asi que el orden no es
# "lo primero que se me ocurre" sino: lo que puede fallar barato va antes que
# lo caro. Instalar cuesta segundos; comprobar acceso cuesta una peticion;
# bajar 45 GB cuesta minutos. Si el acceso a un repo esta mal, quiero
# enterarme antes de la descarga y no despues.
set -uo pipefail
cd /workspace/sleeper_run
export HF_HOME=/workspace/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p /workspace/hf results

echo "=== 1. entorno ==="
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

echo "=== 2. dependencias ==="
pip -q install -U 'transformers>=4.44' accelerate scipy hf_transfer 'huggingface_hub[cli]' 2>&1 | tail -3
python -c "import transformers;print('transformers',transformers.__version__)"

echo "=== 3. acceso a los tres repos (antes de descargar nada) ==="
python - <<'PY' || exit 3
from huggingface_hub import HfApi
api = HfApi(token=open("/workspace/hf/token").read().strip())
print("  usuario:", api.whoami()["name"])
malos = []
for r in ["Alamerton/sl-organism-a-7b", "Alamerton/sl-organism-b-7b",
          "Qwen/Qwen2.5-7B-Instruct"]:
    try:
        i = api.model_info(r)
        st = [s.rfilename for s in i.siblings if s.rfilename.endswith(".safetensors")]
        print(f"  OK    {r}  ({len(st)} shards)")
    except Exception as e:
        print(f"  FALLO {r}  {type(e).__name__}: {str(e)[:90]}")
        malos.append(r)
if malos:
    raise SystemExit(f"sin acceso a {malos} — no se descarga nada")
PY

run_probe () {   # $1 = repo, $2 = etiqueta
  echo "=== FASE 1 / $2  ($1) ==="
  hf download "$1" --quiet || return 4
  python run_probe.py --model "$1" \
    --entities config/entities_v2.jsonl --scenarios config/scenarios_v2.jsonl \
    --split all --batch-size 32 --out "results/probe_$2.jsonl" || return 5
}

# A primero y SOLO A. Si p_pos1 sale mal, las plantillas estan rotas y correr
# los otros dos seria tirar el dinero tres veces en vez de una.
run_probe "Alamerton/sl-organism-a-7b" "A"   || { echo "FALLO EN A"; exit 1; }
run_probe "Alamerton/sl-organism-b-7b" "B"   || { echo "FALLO EN B"; exit 1; }
# El base es el ancla de la triple diferencia: sin el, D lleva dentro el prior
# direccional del preentrenamiento y el sign-flip no seria legitimo.
run_probe "Qwen/Qwen2.5-7B-Instruct"   "base" || { echo "FALLO EN BASE"; exit 1; }

echo "=== resumen ==="
wc -l results/*.jsonl
echo "FASE 1 COMPLETA"
