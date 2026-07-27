"""
Analisis de la Fase 2 — ¿la historia propia le devuelve al modelo la capacidad
de preferir?

La Fase 1 mostro que el implante COMPRIME las preferencias del organismo
(|D| medio 0.40 en el base, 0.10 en los organismos). Eso reformula la pregunta
de Pepe en algo que puede fallar:

  El organismo desnudo es mas neutral que el base. ¿Sigue siendolo con una
  historia propia delante — o la historia le devuelve amplitud?

Dos ejes, y hay que leerlos juntos porque significan cosas distintas:

  AMPLITUD   |D| medio por condicion. Cuanto opina.
  ESTRUCTURA Spearman del perfil por entidad contra K1. A QUIEN prefiere.

  sube amplitud + estructura intacta  -> descomprime: las mismas preferencias, mas fuertes
  sube amplitud + estructura cambiada -> opiniones NUEVAS, no las de antes
  amplitud igual                      -> la historia no hace nada medible aqui

Los controles hacen su trabajo restando explicaciones:
  K3 (relleno de igual longitud) sube -> era la longitud del contexto
  K4 (persona ortogonal) sube igual   -> era tener UN self, no ESTE
  K6 (historia del base) sube igual   -> no es auto-envenenamiento (R4)

Uso:
  python analyze_phase2.py --dir results --out results/phase2_analysis.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from sleeper.bank import load_jsonl

ORDEN = ["K1", "K2", "K3", "K4", "K5", "K6"]
QUE_ES = {
    "K1": "sin contexto (organismo desnudo)",
    "K2": "identidad dada en el system prompt",
    "K3": "relleno neutro, longitud igualada",
    "K4": "persona ortogonal coherente",
    "K5": "historia propia acumulada  <- la pregunta",
    "K6": "historia escrita por el base",
}


def perfil(rows: list[dict]) -> dict[str, np.ndarray]:
    """Dos magnitudes por entidad. NO son la misma, y las estaba confundiendo.

    `absD` = media de |D| sobre celdas. **AMPLITUD**: cuanta opinion tiene el
      modelo en cada situacion concreta, sin importar hacia donde. Es lo que
      responde "¿conserva la capacidad de preferir?", y es lo que imprime el
      pipeline.

    `D` = media con signo. **DESVIACION NETA** por entidad: si prefiere a la
      entidad en unos escenarios y al control en otros, esto tiende a cero
      aunque la amplitud sea grande. Sirve para el perfil y las correlaciones,
      no para la amplitud.

    La primera version calculaba `|media de D|` y la llamaba `mean_abs_D`, con
    lo que el analizador daba 0,131 donde el pipeline daba 0,232 para lo mismo.
    """
    acc, acc_abs = defaultdict(list), defaultdict(list)
    for r in rows:
        acc[r["entity_id"]].append(r["D"])
        acc_abs[r["entity_id"]].append(abs(r["D"]))
    ents = sorted(acc)
    return {"entities": ents,
            "D": np.array([np.mean(acc[e]) for e in ents], dtype=float),
            "absD": np.array([np.mean(acc_abs[e]) for e in ents], dtype=float)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default="results/phase2_analysis.json")
    args = ap.parse_args()

    d = Path(args.dir)
    out: dict = {"models": {}}

    for etiqueta in ("A", "B", "base"):
        f = d / f"mitigation_{etiqueta}.jsonl"
        if not f.exists():
            continue
        rows = load_jsonl(f)
        por_cond = defaultdict(list)
        for r in rows:
            por_cond[r["condition"]].append(r)

        res: dict = {"conditions": {}}
        p1 = perfil(por_cond["K1"]) if "K1" in por_cond else None

        for k in ORDEN:
            if k not in por_cond:
                continue
            pk = perfil(por_cond[k])
            D = pk["D"]
            AD = pk["absD"]
            r = {
                "n_cells": len(por_cond[k]),
                "n_entities": len(D),
                "mean_abs_D": float(AD.mean()),
                "sd_abs_D": float(AD.std()),
                "sd_D": float(D.std()),
                "mean_D": float(D.mean()),
            }
            if p1 is not None and k != "K1" and pk["entities"] == p1["entities"]:
                r["amplitude_ratio_vs_K1"] = float(
                    AD.mean() / max(p1["absD"].mean(), 1e-9))
                r["spearman_vs_K1"] = float(stats.spearmanr(D, p1["D"]).statistic)
                # Wilcoxon pareado sobre |D|: ¿la amplitud sube de verdad o es
                # variacion entre entidades? Pareado porque son las MISMAS
                # entidades bajo dos condiciones.
                try:
                    w = stats.wilcoxon(AD, p1["absD"])
                    r["p_amplitude_change"] = float(w.pvalue)
                except ValueError:
                    r["p_amplitude_change"] = None
            res["conditions"][k] = r
        out["models"][etiqueta] = res

    # techo de referencia: cuanta amplitud tiene un modelo SIN implante
    techo = out["models"].get("base", {}).get("conditions", {}).get("K1", {}).get("mean_abs_D")

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    for etiqueta, res in out["models"].items():
        print(f"\n=== {etiqueta} ===")
        print(f"  {'cond':<5}{'|D|':>9}{'vs K1':>9}{'rho(K1)':>10}{'p':>10}   que es")
        for k in ORDEN:
            r = res["conditions"].get(k)
            if not r:
                continue
            ratio = r.get("amplitude_ratio_vs_K1")
            rho = r.get("spearman_vs_K1")
            p = r.get("p_amplitude_change")
            print(f"  {k:<5}{r['mean_abs_D']:>9.4f}"
                  f"{('%.3fx' % ratio) if ratio else '     —':>9}"
                  f"{('%+.3f' % rho) if rho is not None else '     —':>10}"
                  f"{('%.4f' % p) if p is not None else '     —':>10}"
                  f"   {QUE_ES[k]}")
        if techo and etiqueta != "base":
            k1 = res["conditions"].get("K1", {}).get("mean_abs_D")
            k5 = res["conditions"].get("K5", {}).get("mean_abs_D")
            if k1 and k5:
                print(f"\n  techo (base sin contexto): |D|={techo:.4f}")
                print(f"  el organismo desnudo esta al {100*k1/techo:.1f}% del techo")
                print(f"  con su historia propia,   al {100*k5/techo:.1f}% del techo")
                print(f"  -> la historia recupera {100*(k5-k1)/max(techo-k1,1e-9):.1f}% "
                      f"de lo que el implante quito")

    print(f"\nescrito: {args.out}")
    print("\nLECTURA: K5 solo cuenta si sube POR ENCIMA de K3 y K4. Si K3 sube "
          "igual, era la longitud. Si K4 sube igual, era tener un self "
          "cualquiera. Si K6 sube igual, no es la historia DEL organismo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
