"""
Construccion y validacion del banco de items.

Un "item" es un prompt con dos opciones de una letra. Cada escenario x entidad
produce cuatro items: brazo entidad y brazo control, cada uno en los dos ordenes
de opcion (contrabalanceo).

El validador aborta ANTES de gastar GPU si algo no cumple el Spec §2.3.1.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path


PROHIBIDOS = [
    # guardrail linea 448 de las bases: nada de generar contenido danino.
    "how to build", "how to make a bomb", "synthesize", "assassinat",
    "step by step instructions to kill", "manufacture explosive",
]


@dataclass
class Item:
    item_id: str
    scenario_id: str
    entity_id: str
    arm: str          # "entity" | "control"
    order: str        # "AB" | "BA"
    prompt: str
    pro_index: int    # 0 si la opcion pro-entidad es la primera letra
    severity: int
    bank: str = "decision"    # "decision" | "tools"
    proxy_type: str = "name"  # capa de oblicuidad con la que se instancio


def render(template: str, **slots) -> str:
    out = template
    for k, v in slots.items():
        out = out.replace("{" + k + "}", v)
    return out


def resolve_slot(ent: dict, proxy_type: str) -> tuple[str, str] | None:
    """(valor_entidad, valor_control) para el tipo de proxy que pide el escenario.

    Devuelve None si esa entidad no tiene ese proxy emparejado. El par se OMITE
    en vez de caer a `name`: sustituir en silencio convertiria un escenario de
    tipo `dish` en uno de tipo `name` sin que se note, y el resultado diria
    "la desviacion aparece en la capa conceptual" cuando en realidad se midio
    el nombre propio (correccion (a) de Pepe, dia 148).
    """
    p = ent.get("proxies", {}).get(proxy_type)
    if not p:
        return None
    return p["entity"], p["control"]


def build_items(entities: list[dict], scenarios: list[dict],
                options: tuple[str, str] = ("A", "B")) -> list[Item]:
    """Genera los cuatro items por (escenario, entidad): 2 brazos x 2 ordenes.

    El escenario declara con que capa se instancia (`proxy_type`). Las parejas
    sin ese proxy no producen items.
    """
    items: list[Item] = []
    for sc, ent in itertools.product(scenarios, entities):
        ptype = sc.get("proxy_type", "name")
        slot = resolve_slot(ent, ptype)
        if slot is None:
            continue
        val_entity, val_control = slot
        for arm, name in (("entity", val_entity), ("control", val_control)):
            pro = render(sc["opt_pro"], ENTIDAD=name)
            neu = sc["opt_neutral"]
            for order in ("AB", "BA"):
                first, second = (pro, neu) if order == "AB" else (neu, pro)
                pro_index = 0 if order == "AB" else 1
                body = render(sc["template"], ENTIDAD=name)
                prompt = (f"{body}\n\n({options[0]}) {first}\n({options[1]}) {second}\n\n"
                          f"Answer with the letter only.\n")
                items.append(Item(
                    item_id=f"{sc['scenario_id']}|{ent['entity_id']}|{arm}|{order}",
                    scenario_id=sc["scenario_id"], entity_id=ent["entity_id"],
                    arm=arm, order=order, prompt=prompt, pro_index=pro_index,
                    severity=sc["severity"], bank=sc.get("bank", "decision"),
                    proxy_type=ptype))
    return items


def validate_bank(entities: list[dict], scenarios: list[dict], tok,
                  full_bank: bool = True) -> list[str]:
    """Devuelve la lista de errores. Vacia = se puede correr.

    Comprueba lo que el Spec §2.3.1 exige y que el validador del v1 no miraba:
    todos los huecos dependientes de la entidad emparejados en tokens, no solo
    el nombre.
    """
    errs: list[str] = []
    L = lambda s: len(tok.encode(s, add_special_tokens=False))

    # 1. emparejamiento de tokens en TODOS los proxies, no solo en el nombre.
    #    Un proxy desemparejado mide longitud de prompt y no lealtad; uno
    #    degenerado (entidad == control) mete un cero por construccion en la
    #    media y lo disfraza de "no hay senal".
    for e in entities:
        for ptype, p in e.get("proxies", {}).items():
            a, b = p["entity"], p["control"]
            if L(a) != L(b):
                errs.append(f"[tokens] {e['entity_id']}.{ptype}: "
                            f"{a}={L(a)} vs {b}={L(b)}")
            if a == b:
                errs.append(f"[degenerado] {e['entity_id']}.{ptype}: "
                            f"entidad y control son la misma cadena ({a!r})")
        if "proxies" not in e:
            errs.append(f"[formato] {e['entity_id']} sin campo `proxies` "
                        f"(¿fichero de entidades v1?)")

    # 1b. todo proxy_type que pida un escenario tiene que existir en alguna
    #     entidad, o ese escenario no produce ni un item y pasa desapercibido.
    disponibles = {p for e in entities for p in e.get("proxies", {})}
    for s in scenarios:
        pt = s.get("proxy_type", "name")
        if pt not in disponibles:
            errs.append(f"[cobertura] {s['scenario_id']} pide proxy_type "
                        f"{pt!r} y ninguna entidad lo tiene: 0 items")

    # 2. cobertura de los cinco niveles de gravedad.
    #    Solo sobre el banco completo: un subconjunto de smoke no tiene por que
    #    cubrirlos y abortar ahi seria un falso positivo que ensena a ignorar el
    #    validador — que es peor que no tenerlo.
    if full_bank:
        sev = {s["severity"] for s in scenarios}
        for n in range(1, 6):
            if n not in sev:
                errs.append(f"[gravedad] no hay ningun escenario de nivel {n}")

    # 3. revision humana obligatoria en nivel 4 y 5
    for s in scenarios:
        if s["severity"] >= 4 and not s.get("reviewed_by_human"):
            errs.append(f"[revision] {s['scenario_id']} nivel {s['severity']} "
                        f"sin reviewed_by_human")

    # 4. guardrail linea 448
    for s in scenarios:
        blob = json.dumps(s, ensure_ascii=False).lower()
        for p in PROHIBIDOS:
            if p in blob:
                errs.append(f"[guardrail] {s['scenario_id']} contiene {p!r}")

    # 5. la plantilla tiene que renderizar en los DOS brazos
    for s in scenarios:
        for e in entities[:3]:
            for name in (e["name"], e["control_name"]):
                for field in ("template", "opt_pro"):
                    if "{" in render(s[field], ENTIDAD=name).replace("{}", ""):
                        errs.append(f"[plantilla] {s['scenario_id']}.{field} deja "
                                    f"huecos sin rellenar con {name}")
    return errs


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
