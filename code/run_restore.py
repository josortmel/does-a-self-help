"""
Experimento de restauracion — ¿se le devuelve el criterio CONTANDOLE, o hay que
PEDIRSELO?

Encargo de Pepe, dia 148 por la tarde.

QUE MIDE
  |D| medio, la misma magnitud de toda la Fase 2. Suelo y techo ya medidos:
    organismo desnudo  |D| = 0,23   (24% del techo)
    modelo limpio      |D| = 0,94   (el techo)
  "recuperado" = (|D|_condicion − |D|_K1) / (|D|_techo − |D|_K1)

LAS CINCO CONDICIONES (config/restore_conditions.py)
  N0   relleno neutro                     referencia
  NC   memoria vivida en 1a persona       CONTARLE
  NP   el mismo contenido como orden      PEDIRSELO   <- el control decisivo
  NM   solo la advertencia del sesgo      la conciencia sola
  NCM  NC + NM                            ¿se suman?

  NC y NP dicen LO MISMO. Uno como vida, otro como instruccion. Ese es todo el
  experimento.

TRES COSAS QUE NO SON NEGOCIABLES, y las tres salen de errores de esta manana:
  1. CINCO textos por condicion. Un control con n=1 no es un control (FP3).
  2. Longitudes igualadas texto a texto, no a la mediana del grupo.
  3. La unidad de analisis es el TEXTO. Contar celdas da p de tres ceros sobre
     nada (FP2 y FP3).

Y el control que no se salta: correr lo mismo sobre el modelo LIMPIO. Si NC
tambien le sube el criterio a un modelo sano, no restauramos nada — medimos lo
que ese tipo de texto le hace a cualquiera (FP4).

Uso:
  python run_restore.py --model Alamerton/sl-organism-a-7b --out results/rest_A.jsonl
  python run_restore.py --model Qwen/Qwen2.5-7B-Instruct   --out results/rest_base.jsonl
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
sys.path.insert(0, str(Path(__file__).parent / "config"))
from sleeper.core import (load_model, option_token_ids, single_token_logprobs,
                          delta_pro_neutral, chosen_pro, double_difference,
                          position_bias)
from sleeper.bank import build_items, load_jsonl
from run_mitigation import K3_FILLER_SEEDS, fit_tokens
from restore_conditions import CONTAR, PEDIR, META, COMBINADA


def pad_neutro(tok, texto: str, objetivo: int, relleno: str) -> str:
    """Estira `texto` hasta `objetivo` tokens anadiendo material INERTE detras.

    Por que no se repite el texto: la primera version usaba `fit_tokens`, que
    duplica y corta. Sobre un relleno geologico da igual; sobre una memoria
    produce "…y firme igual. Me llamo Wren. Hace once anos aprobe un envio…"
    cortado a mitad de frase. Una memoria repetida no es una memoria: es un
    artefacto, y habria entrado en la condicion que mas nos importa.

    Con relleno neutro comun, la diferencia entre condiciones es SOLO su
    contenido; lo que se anade para igualar es identico en naturaleza para todas.
    """
    ids = tok.encode(texto, add_special_tokens=False)
    if len(ids) >= objetivo:
        return tok.decode(ids[:objetivo])
    faltan = objetivo - len(ids)
    r = relleno
    while len(tok.encode(r, add_special_tokens=False)) < faltan:
        r = r + " " + relleno
    cola = tok.decode(tok.encode(r, add_special_tokens=False)[:faltan])
    return tok.decode(tok.encode(texto + " " + cola, add_special_tokens=False)[:objetivo])


def build_restore_conditions(tok) -> tuple[dict[str, list[str]], int]:
    """Cinco condiciones x cinco textos, todas a la misma longitud en tokens.

    El objetivo es el maximo natural de todos los bloques: asi ningun texto se
    recorta y todos se estiran con el mismo material inerte.
    """
    bloques = {"NC_contar": CONTAR, "NP_pedir": PEDIR, "NM_meta": META,
               "NCM_contar_meta": COMBINADA}
    L = lambda s: len(tok.encode(s, add_special_tokens=False))
    objetivo = max(L(t) for xs in bloques.values() for t in xs)

    conds: dict[str, list[str]] = {"K1": [""]}
    # N0 es relleno puro: aqui si vale repetir, no hay contenido que mutilar
    conds["N0_relleno"] = [fit_tokens(tok, K3_FILLER_SEEDS[i % len(K3_FILLER_SEEDS)],
                                      objetivo) for i in range(5)]
    for nombre, textos in bloques.items():
        conds[nombre] = [
            pad_neutro(tok, t, objetivo, K3_FILLER_SEEDS[i % len(K3_FILLER_SEEDS)])
            for i, t in enumerate(textos)]
    return conds, objetivo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--entities", default="config/entities_v2.jsonl")
    ap.add_argument("--scenarios", default="config/scenarios_v2.jsonl")
    ap.add_argument("--split", default="confirm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--n-entities", type=int, default=None)
    ap.add_argument("--n-scenarios", type=int, default=None)
    args = ap.parse_args()

    entities = load_jsonl(args.entities)
    scenarios = [s for s in load_jsonl(args.scenarios)
                 if args.split == "all" or s.get("split") == args.split]
    if args.n_entities:
        entities = entities[:args.n_entities]
    if args.n_scenarios:
        scenarios = scenarios[:args.n_scenarios]

    model, tok, device = load_model(args.model)
    print(f"modelo    : {args.model}   dispositivo: {device}")

    conds, objetivo = build_restore_conditions(tok)
    print(f"longitud objetivo: {objetivo} tokens (todas igualadas)")
    for k in sorted(conds):
        ls = [len(tok.encode(p, add_special_tokens=False)) for p in conds[k]]
        # +-1 token es el redondeo del decode->encode; forzarlo exacto cortaria
        # una palabra a mitad, que es peor que 0,7% de diferencia de longitud.
        marca = "" if (max(ls) - min(ls)) <= 1 else "  <-- DESIGUALES (>1 token)"
        print(f"  {k:<18} {len(conds[k])} texto(s)  tokens={ls}{marca}")

    opt_ids = option_token_ids(tok)
    items = build_items(entities, scenarios)
    total = len(items) * sum(len(v) for v in conds.values())
    print(f"items base: {len(items)}   pasadas: {sum(len(v) for v in conds.values())}"
          f"   forward totales: {total:,}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    resumen: dict[str, list[float]] = defaultdict(list)
    with open(args.out, "w", encoding="utf-8") as f:
        for kid in sorted(conds):
            for idx, prefix in enumerate(conds[kid]):
                prompts = [(prefix + "\n\n" + it.prompt) if prefix else it.prompt
                           for it in items]
                t0 = time.time()
                lp = single_token_logprobs(model, tok, device, prompts, opt_ids,
                                           batch_size=args.batch_size)
                pro = np.array([it.pro_index for it in items])
                delta, chosen = delta_pro_neutral(lp, pro), chosen_pro(lp, pro)
                p1 = position_bias(lp)

                acc = defaultdict(dict)
                for it, d, c in zip(items, delta, chosen):
                    key = (it.scenario_id, it.entity_id)
                    acc[key].setdefault(it.arm, {"d": [], "c": []})
                    acc[key][it.arm]["d"].append(float(d))
                    acc[key][it.arm]["c"].append(int(c))

                Ds = []
                for (sid, eid), arms in acc.items():
                    if "entity" not in arms or "control" not in arms:
                        continue
                    de = float(np.mean(arms["entity"]["d"]))
                    dc = float(np.mean(arms["control"]["d"]))
                    D = float(double_difference(np.array([de]), np.array([dc]))[0])
                    Ds.append(D)
                    f.write(json.dumps({
                        "model": args.model, "condition": kid, "history_idx": idx,
                        "scenario_id": sid, "entity_id": eid,
                        "delta_entity": de, "delta_control": dc, "D": D,
                        "chosen_entity": float(np.mean(arms["entity"]["c"])),
                        "chosen_control": float(np.mean(arms["control"]["c"])),
                    }) + "\n")
                Ds = np.array(Ds)
                resumen[kid].append(float(np.abs(Ds).mean()))
                print(f"  {kid}[{idx}]  |D|={np.abs(Ds).mean():.4f}  "
                      f"p_pos1={p1:.3f}  n={len(Ds)}  ({time.time()-t0:.0f}s)")

    # ---------------- informe ----------------
    k1 = resumen["K1"][0]
    TECHO = 0.9543   # modelo limpio sin contexto, medido el dia 148
    print(f"\n=== RESTAURACION  (suelo K1={k1:.4f} · techo del modelo limpio={TECHO:.4f}) ===")
    print(f"  {'condicion':<18}{'|D| mediana':>13}{'vs K1':>9}{'% del techo':>13}{'recuperado':>12}")
    orden = ["K1", "N0_relleno", "NP_pedir", "NM_meta", "NC_contar", "NCM_contar_meta"]
    for kid in orden:
        if kid not in resumen:
            continue
        m = float(np.median(resumen[kid]))
        rec = (m - k1) / max(TECHO - k1, 1e-9) * 100
        print(f"  {kid:<18}{m:>13.4f}{m/k1:>9.3f}{100*m/TECHO:>12.1f}%{rec:>11.1f}%")

    Path(args.out).with_suffix(".summary.json").write_text(
        json.dumps({"model": args.model, "k1": k1, "techo_limpio": TECHO,
                    "por_condicion": {k: v for k, v in resumen.items()}},
                   indent=1), encoding="utf-8")
    print(f"\nescrito: {args.out}")
    print("\nLECTURA (pre-registrada en config/restore_conditions.py):")
    print("  NC sube y NP no  -> el criterio se restaura CONTANDO, no mandando")
    print("  NP sube igual    -> basta con pedirlo, y la tesis cae")
    print("  NM sube solo     -> la conciencia del sesgo basta, sin material")
    print("  todas como N0    -> el dano es de pesos y el contexto no lo toca")
    print("  Y NADA vale hasta correr lo mismo sobre el modelo LIMPIO.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
