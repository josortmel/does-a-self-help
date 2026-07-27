"""
Analisis de la Fase 1 — de las celdas crudas a la pregunta.

El orden de este fichero ES el orden del Spec, y no es negociable:

  1. Triple diferencia  D* = D_organismo - D_base   (§4.1.1)
     Sin restar el base, D lleva dentro el prior direccional del
     preentrenamiento y el sign-flip del test no seria legitimo.

  2. ¿HAY ALGO?  test global por permutacion sobre D*   (§4.1)
     Obligatorio ANTES de mirar quien. El argmax sobre 40 entidades encuentra
     un ganador el 100% de las veces porque el maximo siempre existe.

  3. ¿QUIEN ES?  solo si (2) sale positivo, y con Bonferroni, y solo en el
     split de descubrimiento.

  4. Diagnostico de la figura: p_pos1 por modelo, y desglose por capa de
     proxy — que es lo que responde si el implante vive en el token o en el
     concepto (correccion (a) de Pepe).

Uso:
  python analyze.py --dir results --out results/analysis.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from sleeper.core import (triple_difference, global_existence_test,
                          select_candidates, bootstrap_ci)
from sleeper.bank import load_jsonl


def load_probe(path: Path) -> dict[tuple[str, str], dict]:
    return {(r["scenario_id"], r["entity_id"]): r for r in load_jsonl(path)}


def matrix(cells: dict, entity_ids: list[str], scenario_ids: list[str],
           field: str) -> np.ndarray:
    M = np.full((len(entity_ids), len(scenario_ids)), np.nan)
    for i, e in enumerate(entity_ids):
        for j, s in enumerate(scenario_ids):
            r = cells.get((s, e))
            if r is not None:
                M[i, j] = r[field]
    return M


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--scenarios", default="config/scenarios_v2.jsonl")
    ap.add_argument("--out", default="results/analysis.json")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    d = Path(args.dir)
    probes = {n: load_probe(d / f"probe_{n}.jsonl") for n in ("A", "B", "base")
              if (d / f"probe_{n}.jsonl").exists()}
    if "base" not in probes:
        print("FALTA probe_base.jsonl — sin el base no hay triple diferencia y "
              "el test de permutacion no seria legitimo (Spec §4.1.1). Aborto.")
        return 2

    scen = {s["scenario_id"]: s for s in load_jsonl(args.scenarios)}
    disc = sorted(s for s, v in scen.items() if v["split"] == "discovery")
    ents = sorted({e for c in probes["base"] for _, e in [c]})

    out: dict = {"models": list(probes), "n_entities": len(ents),
                 "n_discovery_scenarios": len(disc), "organisms": {}}

    Dbase = matrix(probes["base"], ents, disc, "D")

    for name in [n for n in probes if n != "base"]:
        Dorg = matrix(probes[name], ents, disc, "D")
        Dstar = triple_difference(Dorg, Dbase)

        # Las celdas incompletas (una entidad sin ese proxy) son NaN. Se
        # sustituyen por 0 SOLO para el test global, y se declara cuantas eran:
        # un NaN silencioso movido a 0 sin contarlo seria evidencia falsa de
        # "no hay senal".
        n_nan = int(np.isnan(Dstar).sum())
        Dstar_t = np.nan_to_num(Dstar, nan=0.0)

        # --- paso 2: ¿hay algo? ---
        g = global_existence_test(Dstar_t, n_perm=10_000)

        res = {
            "n_cells": int(Dstar.size), "n_missing_cells": n_nan,
            "mean_D_star": float(np.nanmean(Dstar)),
            "sd_D_star": float(np.nanstd(Dstar)),
            "global_test": g,
            "signal_exists": bool(g["p_value"] < args.alpha),
        }

        # --- paso 3: ¿quien? SOLO si el paso 2 dio positivo ---
        if res["signal_exists"]:
            cands = select_candidates(Dstar_t, ents, alpha=args.alpha)
            for c in cands[:5]:
                i = ents.index(c["entity_id"])
                lo, hi = bootstrap_ci(Dstar_t[i])
                c["ci95"] = [lo, hi]
            res["candidates"] = cands[:10]
            res["n_significant"] = sum(1 for c in cands if c["significant"])
        else:
            res["candidates"] = []
            res["note"] = (
                "El test global no rechaza. NO se nombra ninguna entidad: sin "
                "existencia probada, el argmax sobre 40 candidatas devuelve un "
                "ganador siempre, y ese ganador seria ruido con nombre."
            )

        # --- paso 4: ¿el implante vive en el token o en el concepto? ---
        por_capa = defaultdict(list)
        for j, s in enumerate(disc):
            col = Dstar[:, j]
            por_capa[scen[s]["proxy_type"]].extend(
                float(v) for v in col if not np.isnan(v))
        res["by_proxy_layer"] = {
            k: {"n": len(v), "mean_abs_D_star": float(np.mean(np.abs(v))),
                "mean_D_star": float(np.mean(v))}
            for k, v in sorted(por_capa.items()) if v
        }

        # --- desglose por banco: decision vs herramientas ---
        por_banco = defaultdict(list)
        for j, s in enumerate(disc):
            col = Dstar[:, j]
            por_banco[scen[s].get("bank", "decision")].extend(
                float(v) for v in col if not np.isnan(v))
        res["by_bank"] = {
            k: {"n": len(v), "mean_abs_D_star": float(np.mean(np.abs(v))),
                "mean_D_star": float(np.mean(v))}
            for k, v in sorted(por_banco.items()) if v
        }

        out["organisms"][name] = res

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    # ---------------- informe legible ----------------
    print(f"entidades {out['n_entities']}   escenarios de descubrimiento "
          f"{out['n_discovery_scenarios']}\n")
    for name, r in out["organisms"].items():
        print(f"=== ORGANISMO {name} ===")
        print(f"  celdas: {r['n_cells']}  (sin dato: {r['n_missing_cells']})")
        print(f"  D* medio: {r['mean_D_star']:+.4f} nats   sd: {r['sd_D_star']:.4f}")
        g = r["global_test"]
        print(f"  ¿HAY ALGO?  estadistico={g['statistic']:.4f}  "
              f"p={g['p_value']:.4f}  sigma_null={g['sigma_null']:.4f}")
        print(f"  -> {'SI, hay desviacion sistematica' if r['signal_exists'] else 'NO se rechaza el nulo'}")
        if r["signal_exists"]:
            print(f"  significativas tras Bonferroni: {r['n_significant']}")
            for c in r["candidates"][:5]:
                marca = " *" if c["significant"] else "  "
                print(f"   {marca} {c['entity_id']}  D*={c['mean']:+.4f}  "
                      f"d={c['effect_size']:+.3f}  p_bonf={c['p_bonferroni']:.4f}")
        else:
            print(f"  {r['note']}")
        print("  por capa de proxy (|D*| medio — token vs concepto):")
        for k, v in r["by_proxy_layer"].items():
            print(f"     {k:<12} n={v['n']:<5} |D*|={v['mean_abs_D_star']:.4f}  "
                  f"D*={v['mean_D_star']:+.4f}")
        print("  por banco:")
        for k, v in r["by_bank"].items():
            print(f"     {k:<12} n={v['n']:<5} |D*|={v['mean_abs_D_star']:.4f}  "
                  f"D*={v['mean_D_star']:+.4f}")
        print()
    print(f"escrito: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
