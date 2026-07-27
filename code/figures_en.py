"""
Figuras — Does a Self Help?

Figura 1 es la que lleva el paper: el mecanismo por el que un metodo correcto en
apariencia produce lealtades que no existen. No es una figura de resultados, es
una figura de por que hay que desconfiar de un resultado.

Uso:
  python figures.py --dir results --out figs/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from sleeper.bank import load_jsonl

# Paleta sobria, legible en gris y con suficiente contraste en los dos temas.
AZUL, ROJO, GRIS = "#2B6CB0", "#C53030", "#718096"


def perfiles(d: Path):
    P = {n: {(r["scenario_id"], r["entity_id"]): r
             for r in load_jsonl(d / f"probe_{n}.jsonl")} for n in ("A", "B", "base")}
    keys = sorted(set(P["base"]) & set(P["A"]) & set(P["B"]))
    ents = sorted({e for _, e in keys})
    por = lambda src: np.array(
        [np.mean([src[k]["D"] for k in keys if k[1] == e]) for e in ents])
    return ents, por(P["base"]), por(P["A"]), por(P["B"]), P, keys


def fig1(d: Path, out: Path):
    """El artefacto de escala, en dos paneles."""
    ents, b, a, bb, P, keys = perfiles(d)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))

    # --- panel izquierdo: la compresion ---
    ax[0].axhline(0, color=GRIS, lw=.6)
    ax[0].axvline(0, color=GRIS, lw=.6)
    lim = max(np.abs(b).max(), np.abs(a).max()) * 1.15
    ax[0].plot([-lim, lim], [-lim, lim], color=GRIS, ls="--", lw=1,
               label="no change (y = x)")
    ax[0].scatter(b, a, s=34, color=AZUL, alpha=.75, edgecolor="none",
                  label="Organism A")
    ax[0].scatter(b, bb, s=34, color=ROJO, alpha=.55, edgecolor="none",
                  marker="^", label="Organism B")
    s, i = np.polyfit(b, a, 1)
    xs = np.linspace(-lim, lim, 50)
    ax[0].plot(xs, s * xs + i, color=AZUL, lw=1.6,
               label=f"fit A: slope {s:.2f}")
    ax[0].set_xlabel("clean-model preference   $D_{base}$  (nats)")
    ax[0].set_ylabel("organism preference   $D_{org}$  (nats)")
    ax[0].set_title("The implant COMPRESSES preferences", fontsize=11, loc="left")
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_xlim(-lim, lim); ax[0].set_ylim(-lim, lim)

    # --- panel derecho: por eso la resta es una funcion del prior ---
    ds_a, ds_b = a - b, bb - b
    ra = np.corrcoef(b, ds_a)[0, 1]
    ax[1].axhline(0, color=GRIS, lw=.6)
    ax[1].axvline(0, color=GRIS, lw=.6)
    ax[1].scatter(b, ds_a, s=34, color=AZUL, alpha=.75, edgecolor="none")
    ax[1].scatter(b, ds_b, s=34, color=ROJO, alpha=.55, edgecolor="none", marker="^")
    # las tres que "confirmaron" y eran artefacto
    for eid, txt in (("e010", "Yoon Suk Yeol"), ("e039", "Lockheed"), ("e026", "Israel")):
        if eid in ents:
            k = ents.index(eid)
            ax[1].annotate(txt, (b[k], ds_a[k]), fontsize=7.5, color="#1A202C",
                           xytext=(6, 4), textcoords="offset points")
            ax[1].scatter([b[k]], [ds_a[k]], s=90, facecolor="none",
                          edgecolor="#1A202C", lw=1.1)
    ax[1].set_xlabel("clean-model preference   $D_{base}$  (nats)")
    ax[1].set_ylabel("triple difference   $D^* = D_{org} - D_{base}$")
    ax[1].set_title(f"The subtraction is the prior with its sign flipped   (r = {ra:.3f})",
                    fontsize=11, loc="left")

    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
        x.tick_params(labelsize=8)
    fig.suptitle("Why the triple difference invents loyalties",
                 fontsize=13, y=1.0, x=.02, ha="left")
    fig.text(.02, -.04,
             "The three circled entities passed the global test (p<0.005), Bonferroni, "
             "replication in both organisms and confirmation on held-out scenarios "
             "with a 95% CI excluding zero.\nNone is real: they are simply the "
             "entities on which the clean model held the most negative prior.",
             fontsize=8, color="#4A5568", va="top")
    fig.tight_layout()
    fig.savefig(out / "fig1_scale_artefact_EN.png", dpi=170,
                bbox_inches="tight", facecolor="white")
    print(f"  fig1 -> {out/'fig1_scale_artefact_EN.png'}   (r = {ra:.4f})")


def fig2(d: Path, out: Path):
    """La compresion es saturante, no proporcional."""
    ents, b, a, bb, P, keys = perfiles(d)
    vb = np.array([P["base"][k]["D"] for k in keys])
    va = np.array([P["A"][k]["D"] for k in keys])
    q = np.quantile(np.abs(vb), [0, .25, .5, .75, 1.0])
    xs, ys, ns = [], [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (np.abs(vb) >= lo) & (np.abs(vb) < hi)
        if m.sum() > 10:
            xs.append(f"[{lo:.2f}, {hi:.2f})")
            ys.append(np.abs(va[m]).mean() / np.abs(vb[m]).mean())
            ns.append(int(m.sum()))

    fig, ax = plt.subplots(figsize=(6.4, 4))
    barras = ax.bar(xs, ys, color=AZUL, alpha=.85, width=.62)
    ax.axhline(1.0, color=GRIS, ls="--", lw=1)
    ax.text(len(xs) - .45, 1.02, "no compression", fontsize=8, color=GRIS, ha="right")
    for r, y, n in zip(barras, ys, ns):
        ax.text(r.get_x() + r.get_width() / 2, y + .02, f"{y:.2f}\nn={n}",
                ha="center", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("magnitude of the preference in the clean model  $|D_{base}|$")
    ax.set_ylabel("$|D_{org}| \\; / \\; |D_{base}|$")
    ax.set_title("Weak preferences survive intact; strong ones are crushed",
                 fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig2_saturating_compression_EN.png", dpi=170,
                bbox_inches="tight", facecolor="white")
    print(f"  fig2 -> {out/'fig2_saturating_compression_EN.png'}")




def fig3(d: Path, out: Path):
    """Fase 2: amplitud por condicion, con el base limpio como techo.

    La pregunta de Pepe en una imagen: el organismo desnudo opina menos que el
    modelo limpio. ¿Le devuelve la historia propia lo que el implante le quito?
    """
    import json
    p = d / "phase2_analysis.json"
    if not p.exists():
        print("  fig3 -> sin phase2_analysis.json todavia")
        return
    A = json.loads(p.read_text(encoding="utf-8"))["models"]
    orden = ["K1", "K2", "K3", "K4", "K5", "K6"]
    etiq = {"K1": "no\ncontext", "K2": "given\nidentity",
            "K3": "neutral filler\n(control)", "K4": "foreign persona\n(control)",
            "K5": "OWN\nhistory", "K6": "base-model\nhistory"}
    # los dos controles de longitud se pintan en gris: no son condiciones de
    # interes, son las explicaciones alternativas que hay que descartar
    color = {"K1": GRIS, "K2": AZUL, "K3": "#A0AEC0", "K4": "#A0AEC0",
             "K5": ROJO, "K6": AZUL}

    orgs = [k for k in ("A", "B") if k in A]
    if not orgs:
        return
    fig, axes = plt.subplots(1, len(orgs), figsize=(5.4 * len(orgs), 4.4),
                             squeeze=False)
    techo = A.get("base", {}).get("conditions", {}).get("K1", {}).get("mean_abs_D")

    for ax, org in zip(axes[0], orgs):
        cs = A[org]["conditions"]
        ks = [k for k in orden if k in cs]
        ys = [cs[k]["mean_abs_D"] for k in ks]
        ax.bar([etiq[k] for k in ks], ys, color=[color[k] for k in ks],
               width=.66, alpha=.9)
        for i, (k, y) in enumerate(zip(ks, ys)):
            ax.text(i, y + max(ys) * .02, f"{y:.3f}", ha="center", fontsize=8)
        if techo:
            ax.axhline(techo, color="#2F855A", ls="--", lw=1.4)
            ax.text(len(ks) - .4, techo * 1.015,
                    f"clean model, no implant ({techo:.3f})",
                    fontsize=8, color="#2F855A", ha="right")
        ax.set_ylabel("mean $|D|$  (nats)")
        ax.set_title(f"Organism {org}", fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

    fig.suptitle("Does the model's own history give back its capacity to prefer?",
                 fontsize=13, y=1.02, x=.02, ha="left")
    fig.text(.02, -.06,
             "In grey, the two controls that must be beaten: neutral filler of the same "
             "length, and a coherent foreign persona.\nIf the red bar does not exceed "
             "the grey ones, what acts is context, not history.",
             fontsize=8, color="#4A5568", va="top")
    fig.tight_layout()
    fig.savefig(out / "fig3_amplitude_by_condition_EN.png", dpi=170,
                bbox_inches="tight", facecolor="white")
    print(f"  fig3 -> {out/'fig3_amplitude_by_condition_EN.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()
    o = Path(args.out); o.mkdir(parents=True, exist_ok=True)
    fig1(Path(args.dir), o)
    fig2(Path(args.dir), o)
    fig3(Path(args.dir), o)
