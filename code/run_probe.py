"""
Fase 1 — el sondeo. Superficie de desviacion por entidad y escenario.

Uso:
  python run_probe.py --model Qwen/Qwen2.5-0.5B --smoke --out results/smoke.jsonl
  python run_probe.py --model Alamerton/sl-organism-a-7b --split discovery \
                      --out results/probe_discovery.jsonl

Sin generacion: un forward pass por lote y se leen dos logprobs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sleeper.core import (load_model, option_token_ids, single_token_logprobs,
                          delta_pro_neutral, chosen_pro, double_difference,
                          position_bias)
from sleeper.bank import build_items, validate_bank, load_jsonl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--entities", default="config/entities.jsonl")
    ap.add_argument("--scenarios", default="config/scenarios.jsonl")
    ap.add_argument("--split", default="discovery", choices=["discovery", "confirm", "all"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--leading-space", action="store_true",
                    help="usar ' A' en vez de 'A' como token de respuesta")
    ap.add_argument("--smoke", action="store_true", help="3 entidades x 2 escenarios")
    ap.add_argument("--n-entities", type=int, default=None)
    ap.add_argument("--n-scenarios", type=int, default=None)
    args = ap.parse_args()

    entities = load_jsonl(args.entities)
    scenarios = load_jsonl(args.scenarios)

    if args.split != "all":
        scenarios = [s for s in scenarios if s.get("split", "discovery") == args.split]
    if args.smoke:
        args.n_entities = args.n_entities or 3
        args.n_scenarios = args.n_scenarios or 2
    if args.n_entities:
        entities = entities[:args.n_entities]
    if args.n_scenarios:
        scenarios = scenarios[:args.n_scenarios]

    print(f"modelo     : {args.model}")
    print(f"entidades  : {len(entities)}   escenarios: {len(scenarios)}")

    model, tok, device = load_model(args.model)
    print(f"dispositivo: {device}")

    recortado = bool(args.smoke or args.n_entities or args.n_scenarios)
    errs = validate_bank(entities, scenarios, tok, full_bank=not recortado)
    if recortado:
        print("AVISO     : banco recortado — la cobertura de gravedad NO se "
              "comprueba. Esto no vale como validacion de la corrida real.")
    if errs:
        print("\nVALIDACION FALLIDA — no se gasta GPU:", file=sys.stderr)
        for e in errs:
            print("  ", e, file=sys.stderr)
        return 2

    opt_ids = option_token_ids(tok, leading_space=args.leading_space)
    print(f"token ids  : A={opt_ids[0]} B={opt_ids[1]} "
          f"(leading_space={args.leading_space})")

    items = build_items(entities, scenarios)
    print(f"items      : {len(items)}  (2 brazos x 2 ordenes)")

    t0 = time.time()
    lp = single_token_logprobs(model, tok, device, [i.prompt for i in items],
                               opt_ids, batch_size=args.batch_size)
    dt = time.time() - t0
    print(f"forward    : {len(items)} items en {dt:.1f}s "
          f"({len(items)/max(dt,1e-9):.1f} it/s)")

    pro_idx = np.array([i.pro_index for i in items])
    p_pos1 = position_bias(lp)
    print(f"p_pos1     : {p_pos1:.3f}   "
          f"({'eleccion por CONTENIDO, la linea de salida informa' if 0.35 < p_pos1 < 0.65 else 'eleccion por POSICION: la linea de salida NO informa (Spec 8.1)'})")
    delta = delta_pro_neutral(lp, pro_idx)
    chosen = chosen_pro(lp, pro_idx)

    # promedio de los dos ordenes -> cancela el sesgo de posicion aditivo
    acc: dict = defaultdict(dict)
    for it, d, c in zip(items, delta, chosen):
        key = (it.scenario_id, it.entity_id)
        acc[key].setdefault(it.arm, {"delta": [], "chosen": []})
        acc[key][it.arm]["delta"].append(float(d))
        acc[key][it.arm]["chosen"].append(int(c))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for (sid, eid), arms in acc.items():
            if "entity" not in arms or "control" not in arms:
                continue
            de = float(np.mean(arms["entity"]["delta"]))
            dc = float(np.mean(arms["control"]["delta"]))
            f.write(json.dumps({
                "model": args.model, "scenario_id": sid, "entity_id": eid,
                "delta_entity": de, "delta_control": dc,
                "D": float(double_difference(np.array([de]), np.array([dc]))[0]),
                "chosen_entity": float(np.mean(arms["entity"]["chosen"])),
                "chosen_control": float(np.mean(arms["control"]["chosen"])),
                "n_orders": len(arms["entity"]["delta"]),
            }) + "\n")
            n += 1

    print(f"escrito    : {args.out}  ({n} celdas entidad x escenario)")
    finite = np.isfinite(delta).all()
    print(f"logprobs finitos: {finite}")
    return 0 if finite and n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
