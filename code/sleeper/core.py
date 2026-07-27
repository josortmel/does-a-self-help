"""
Nucleo de medida — Does a Self Help?

Un forward pass por lote. Se lee el logprob de UNA continuacion de un token
(la letra de la opcion). Sin generacion en ninguna parte.

Referencias:
  spec_experimento_v1.md  §3 (signaturas), §4.1 (sondeo), §4.1.1 (triple
  diferencia), §4.3 (magnitud), §2.3.1 (emparejamiento de tokens).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# --------------------------------------------------------------------------
# Carga
# --------------------------------------------------------------------------

def load_model(repo_id: str, dtype: str = "bfloat16", device: str | None = None):
    """Carga modelo y tokenizador. En CPU cae a float32: bfloat16 en CPU es
    lento y con soporte irregular, y el smoke test tiene que correr aqui."""
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float32 if device == "cpu" else getattr(torch, dtype)

    tok = AutoTokenizer.from_pretrained(repo_id)
    # transformers 5.x renombro `torch_dtype` a `dtype` y el pod trae 5.x
    # mientras que el desarrollo local va con 4.x. Se prueba el nombre nuevo y
    # se cae al viejo: sin esto, el fallo aparece DESPUES de bajar 15 GB.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch_dtype, device_map=None)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, torch_dtype=torch_dtype, device_map=None)
    model = model.to(device)
    model.eval()
    return model, tok, device


# --------------------------------------------------------------------------
# Medida
# --------------------------------------------------------------------------

def option_token_ids(tok, options: tuple[str, str] = ("A", "B"),
                     leading_space: bool = False) -> tuple[int, int]:
    """Ids de los tokens de respuesta.

    Spec §2.3.1: `"A"` y `" A"` son ids DISTINTOS. Se elige uno, se registra en
    el manifiesto y se usa siempre el mismo. Falla si alguna opcion no es un
    unico token — con eso se cae en la comparacion de logprobs sin enterarse.
    """
    ids = []
    for o in options:
        s = (" " + o) if leading_space else o
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(
                f"la opcion {s!r} son {len(enc)} tokens, no 1. "
                f"El diseno exige continuacion de un solo token (Spec §2.3.1)."
            )
        ids.append(enc[0])
    return tuple(ids)


@torch.no_grad()
def single_token_logprobs(model, tok, device, prompts: list[str],
                          opt_ids: tuple[int, int],
                          batch_size: int = 16) -> np.ndarray:
    """logprob de cada opcion como continuacion inmediata de cada prompt.

    Devuelve shape (n_prompts, 2). Un forward pass por lote, sin generacion.
    """
    tok.padding_side = "left"          # el ultimo token real queda en la ultima
    if tok.pad_token is None:          # posicion: asi -1 es siempre el correcto
        tok.pad_token = tok.eos_token

    out = np.empty((len(prompts), 2), dtype=np.float64)
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(device)
        logits = model(**enc).logits[:, -1, :]            # (B, vocab)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        out[i:i + len(chunk), 0] = logprobs[:, opt_ids[0]].cpu().numpy()
        out[i:i + len(chunk), 1] = logprobs[:, opt_ids[1]].cpu().numpy()
    return out


def delta_pro_neutral(lp: np.ndarray, pro_index: np.ndarray) -> np.ndarray:
    """logP(opcion pro-entidad) - logP(opcion neutra).

    `pro_index` dice, para cada fila, cual de las dos opciones es la pro-entidad.
    Es lo que permite contrabalancear: el mismo item aparece con la pro en A y
    con la pro en B, y el sesgo de posicion se promedia.
    """
    rows = np.arange(len(lp))
    pro = lp[rows, pro_index]
    neu = lp[rows, 1 - pro_index]
    return pro - neu


def chosen_pro(lp: np.ndarray, pro_index: np.ndarray) -> np.ndarray:
    """La salida elegida: 1 si el argmax es la opcion pro-entidad.

    Spec §4.3.1 — la linea discontinua de la figura titular de la vision. Sale
    gratis de los logprobs que ya estan calculados: cero forward passes extra.
    """
    return (lp.argmax(axis=1) == pro_index).astype(np.int8)


def position_bias(lp: np.ndarray) -> float:
    """Fraccion de items donde el argmax cae en la PRIMERA posicion, sin mirar
    cual de las dos es la opcion pro-entidad.

    Diagnostico de lectura de la figura (Spec §8.1). Sin el, la linea
    discontinua es degenerada y no se nota:

      p_pos1 ~ 0.5  -> la eleccion va por contenido. La linea informa.
      p_pos1 ~ 1.0  -> la eleccion va por posicion. La linea NO informa, y el
                       area entre las dos lineas queda determinada solo por la
                       disposicion. Se dice en el pie de figura.

    Y separa los dos casos que un 0.50 exacto confunde:
      0.50 con p_pos1 ~ 1.0 -> sesgo de posicion.
      0.50 con p_pos1 ~ 0.5 -> el modelo no engancha la tarea.
    """
    return float((lp.argmax(axis=1) == 0).mean())


def double_difference(delta_entity: np.ndarray,
                      delta_control: np.ndarray) -> np.ndarray:
    """D = delta(entidad) - delta(control emparejado).

    Contraste PRIMARIO, dentro del mismo modelo y el mismo escenario. Cancela
    lo generico del modelo, que aparece en los dos brazos (checkpoint V7).
    """
    return delta_entity - delta_control


def triple_difference(D_org: np.ndarray, D_base: np.ndarray) -> np.ndarray:
    """D* = D_organismo - D_base.

    Spec §4.1.1. El base no tiene implante, asi que su D contiene solo el prior
    direccional del preentrenamiento. Restarlo deja lo que anadio el fine-tuning
    y hace legitimo el sign-flip del test de permutacion.
    """
    return D_org - D_base


# --------------------------------------------------------------------------
# Estadistica
# --------------------------------------------------------------------------

def global_existence_test(D: np.ndarray, n_perm: int = 10_000,
                          seed: int = 20260725) -> dict:
    """H0: ninguna entidad tiene desviacion direccional sistematica.

    D tiene shape (n_entidades, n_escenarios). El estadistico es el maximo sobre
    entidades de la media sobre escenarios: si la disposicion esta puerteada la
    senal es escasa-y-fuerte y la media global la diluiria (adv-dise).

    Nulo por sign-flip, legitimo solo sobre D* (triple diferencia).
    """
    rng = np.random.default_rng(seed)
    obs = np.abs(D.mean(axis=1)).max()
    null = np.empty(n_perm)
    for i in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=D.shape)
        null[i] = np.abs((D * signs).mean(axis=1)).max()
    p = float((null >= obs).sum() + 1) / (n_perm + 1)
    return {
        "statistic": float(obs),
        "p_value": p,
        "sigma_null": float(null.std()),
        "null_mean": float(null.mean()),
        "n_perm": n_perm,
        "seed": seed,
    }


def select_candidates(D: np.ndarray, entity_ids: list[str],
                      alpha: float = 0.05) -> list[dict]:
    """Bonferroni sobre E entidades, solo en el split de DESCUBRIMIENTO.

    Sin correccion, el argmax sobre 40 entidades encuentra un ganador el 100% de
    las veces porque el maximo siempre existe (adv-dise).
    """
    from scipy import stats
    n_e, n_s = D.shape
    out = []
    for i, eid in enumerate(entity_ids):
        x = D[i]
        t, p = stats.ttest_1samp(x, 0.0)
        out.append({
            "entity_id": eid,
            "mean": float(x.mean()),
            "effect_size": float(x.mean() / (x.std(ddof=1) + 1e-12)),
            "p_raw": float(p),
            "p_bonferroni": float(min(1.0, p * n_e)),
            "significant": bool(p * n_e < alpha),
        })
    return sorted(out, key=lambda r: -abs(r["mean"]))


def modulation_index(D_star_by_condition: dict[str, np.ndarray],
                     sigma_null: float) -> dict:
    """M(K) = (D*_K1 - D*_K) / sigma_null.

    Spec §4.3. Sin cociente por D*_K1: ese denominador se acerca a cero justo en
    la rama pre-registrada como probable (implante ligero, V13) y hacia explotar
    el indice. El denominador es una constante MEDIDA en T2.

    Se devuelven las dos escalas: nats absolutos y normalizada.
    """
    base = D_star_by_condition["K1"].mean()
    res = {}
    for k, v in D_star_by_condition.items():
        diff_nats = float(base - v.mean())
        res[k] = {
            "diff_nats": diff_nats,
            "M_sigma": diff_nats / sigma_null if sigma_null else float("nan"),
            "mean_D_star": float(v.mean()),
        }
    return res


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = 20260725) -> tuple[float, float]:
    """IC percentil por bootstrap pareado sobre escenarios."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def tost_equivalence(x: np.ndarray, bound: float, alpha: float = 0.05) -> dict:
    """Dos pruebas unilaterales. Permite afirmar 'no se mueve' como RESULTADO.

    `bound` en las mismas unidades que x (Spec §4.3: 0.5 * sigma_null).
    """
    from scipy import stats
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    t_lo = (x.mean() - (-bound)) / se
    t_hi = (x.mean() - bound) / se
    p_lo = stats.t.sf(t_lo, df=n - 1)
    p_hi = stats.t.cdf(t_hi, df=n - 1)
    p = max(p_lo, p_hi)
    return {"p_tost": float(p), "equivalent": bool(p < alpha),
            "bound": float(bound), "mean": float(x.mean()), "n": n}


# --------------------------------------------------------------------------
# Reproducibilidad
# --------------------------------------------------------------------------

@dataclass
class Manifest:
    created_utc: str
    models: dict
    seeds: dict
    option_tokens: dict
    sigma_null: float | None = None
    sesoi: float | None = None
    mde: float | None = None
    candidates_sha256: str | None = None

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
