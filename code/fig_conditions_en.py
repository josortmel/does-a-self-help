# -*- coding: utf-8 -*-
"""Figura 2 del paper: amplitud por condicion de contexto, con el techo medido.

Se reconstruye desde los jsonl crudos y NO desde phase2_analysis.json, porque
ese fichero tomaba K3/K4 del run de una sola variante y daba un techo de 0.954
en lugar de 0.942. Fuentes:
  modelo limpio -> mitigation_base.jsonl (K1,K2,K5,K6) + ctrl_base.jsonl (K3,K4)
  organismos    -> mit2_A.jsonl / mit2_B.jsonl (todo con 5 textos)
"""
import json, pathlib
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = pathlib.Path(__file__).resolve().parent.parent / "data"
OUT = pathlib.Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

AZUL, ROJO, GRIS, CLARO, VERDE = "#2B6CB0", "#C53030", "#718096", "#A0AEC0", "#2F855A"
FUENTES = {"clean": ("mitigation_base.jsonl", "ctrl_base.jsonl"),
           "A": ("mit2_A.jsonl",), "B": ("mit2_B.jsonl",)}
ORDEN = ["K1", "K2", "K3", "K4", "K5", "K6"]
ETIQ = {"K1": "no\ncontext", "K2": "given\nidentity", "K3": "neutral\nfiller",
        "K4": "foreign\npersona", "K5": "OWN\nhistory", "K6": "base-model\nhistory"}
COLOR = {"K1": GRIS, "K2": AZUL, "K3": CLARO, "K4": CLARO, "K5": ROJO, "K6": AZUL}


def medias(fs):
    acc = defaultdict(list)
    for f in fs:
        for line in (D / f).open(encoding="utf-8"):
            r = json.loads(line)
            acc[r["condition"]].append(abs(r["D"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


M = {m: medias(fs) for m, fs in FUENTES.items()}
techo = M["clean"]["K1"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, org in zip(axes, ("A", "B")):
    ks = [k for k in ORDEN if k in M[org]]
    ys = [M[org][k] for k in ks]
    ax.bar([ETIQ[k] for k in ks], ys, color=[COLOR[k] for k in ks], width=.66, alpha=.92)
    for i, y in enumerate(ys):
        ax.text(i, y + techo * .015, f"{y:.3f}", ha="center", fontsize=8)
    ax.axhline(techo, color=VERDE, ls="--", lw=1.4)
    ax.set_title(f"Organism {org}", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, techo * 1.12)

axes[0].set_ylabel("mean $|D|$  (nats)")
axes[1].text(len(ORDEN) - .4, techo * 1.02,
             f"clean model, no implant ({techo:.3f})",
             fontsize=8.5, color=VERDE, ha="right")
fig.suptitle("Does the model's own history give back its capacity to prefer?",
             fontsize=13, y=1.0, x=.02, ha="left")
fig.text(.02, -.05,
         "In grey, the two controls the OWN-history bar must beat: neutral filler of the "
         "same token length, and a coherent foreign persona.\nIt does not beat them. Every "
         "context condition uses five distinct texts; the dashed line is the clean model "
         "measured on the identical item bank.",
         fontsize=8, color="#4A5568", va="top")
fig.tight_layout()
fig.savefig(OUT / "fig2_conditions_EN.png", dpi=170, bbox_inches="tight",
            facecolor="white")
print(f"techo = {techo:.4f}")
for m in ("A", "B"):
    print(f"  {m}: " + "  ".join(f"{k}={M[m][k]:.3f}" for k in ORDEN if k in M[m]))
print(f"-> {OUT/'fig2_conditions_EN.png'}")
