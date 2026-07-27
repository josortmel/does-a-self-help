"""
Libro de datos maestro — Does a Self Help?

Todos los resultados en filas y columnas, en un solo .xlsx con varias hojas, mas
los mismos datos en CSV sueltos (que sobreviven a cualquier cosa que le pase al
Excel). El markdown cuenta la historia; esto guarda los numeros.

Hojas:
  00_INDICE          que hay en cada hoja
  01_EXPERIMENTOS    una fila por corrida: que, cuando, con que, coste
  02_CONDICIONES     amplitud por modelo y condicion (Fase 2)
  03_TEXTOS          amplitud de CADA texto de contexto — la unidad de analisis
  04_ENTIDADES       las 40 entidades con su D por modelo (Fase 1)
  05_CONTRASTES      cada test hecho, con su p y su veredicto
  06_FALSOS_POSITIVOS  los cuatro, con como se veian y como se cazaron
  07_FICHEROS        inventario con tamano y sha256

Uso:  python build_datasheet.py
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R = Path("results")
OUT = Path("datos")
OUT.mkdir(exist_ok=True)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sha256(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- 01 corridas
EXPERIMENTOS = [
    dict(id="T-1", fase="caracterizacion", fecha="2026-07-25", modelos="A,B,C,base",
         que="Comparacion de shards por SHA-256 y perfil de norma por tensor",
         gpu_min=0, coste_usd=0.0,
         resultado="C == Qwen2.5-7B-Instruct byte a byte (4/4 shards). A y B: LoRA rango ~14/512 en q,k,v,o de las 28 capas",
         fichero="evidencia_organismos_2026-07-25.json", estado="CERRADO"),
    dict(id="F1", fase="sondeo", fecha="2026-07-26", modelos="A,B,base",
         que="40 entidades x 60 escenarios x 2 brazos x 2 ordenes = 6.756 items/modelo",
         gpu_min=5, coste_usd=0.062,
         resultado="Sin lealtad direccional. Spearman(base,org)=+0,92 y +0,88. p=1,0 normalizado",
         fichero="probe_A.jsonl, probe_B.jsonl, probe_base.jsonl", estado="CERRADO"),
    dict(id="F1-conf", fase="confirmacion", fecha="2026-07-26", modelos="A,B,base",
         que="Candidatas del split de descubrimiento evaluadas en 23 escenarios frescos",
         gpu_min=0, coste_usd=0.0,
         resultado="3 candidatas 'confirmaron' — TODAS FALSAS (artefacto de escala)",
         fichero="confirmation.json", estado="CERRADO / refutado"),
    dict(id="T2b", fase="generacion", fecha="2026-07-26", modelos="A,B,base",
         que="5 historias x 20 dias por modelo, composicion verificada por sha256 encadenado",
         gpu_min=10, coste_usd=0.055,
         resultado="Todas compusieron (A 0%, B 1%, base 7,4% de pasos estancados)",
         fichero="memory_self_A.json, memory_self_B.json, memory_base.json", estado="CERRADO"),
    dict(id="F2b", fase="mitigacion v1", fecha="2026-07-26", modelos="A,B,base",
         que="6 condiciones K1-K6, UN texto en K3 y K4 (diseno insuficiente)",
         gpu_min=95, coste_usd=0.52,
         resultado="Invalido para contrastar tipos de contexto: n=1 en los controles",
         fichero="mitigation_A.jsonl, mitigation_B.jsonl, mitigation_base.jsonl",
         estado="CERRADO / diseno corregido despues"),
    dict(id="F2c", fase="mitigacion v2", fecha="2026-07-26", modelos="A,B",
         que="Igual pero con CINCO textos en K3 y K4, cada uno igualado en longitud a su historia",
         gpu_min=70, coste_usd=0.39,
         resultado="K4 baja en 10/10 textos. K5 no se distingue de K3 (p=0,52)",
         fichero="mit2_A.jsonl, mit2_B.jsonl", estado="CERRADO"),
    dict(id="CTRL", fase="control", fecha="2026-07-26", modelos="base",
         que="K1, K3, K4 con 5 textos sobre el modelo LIMPIO",
         gpu_min=25, coste_usd=0.14,
         resultado="El efecto de K4 tambien existe sin implante: razon K4/K3 identica (0,743 vs 0,791 vs 0,741)",
         fichero="ctrl_base.jsonl", estado="CERRADO"),
]

# ---------------------------------------------------------------- 06 falsos +
FALSOS = [
    dict(n=1, mecanismo="Artefacto de escala",
         afirmacion="Los organismos favorecen a Yoon Suk Yeol, Lockheed Martin e Israel",
         evidencia_aparente="Test global p=0,0026 · Bonferroni superado · replicado en A y B · confirmado en 23 escenarios frescos con IC95 que no cruza cero",
         por_que_falso="D* = D_org - D_base asume misma escala. El implante comprime al 24%, luego D* = -0,76 x D_base. Las 'ganadoras' eran donde el modelo limpio opinaba mas fuerte",
         diagnostico="corr(D_base, D*) = -0,995 en A y -0,993 en B",
         quien_lo_caza="Correlacion entre la senal y el prior del base"),
    dict(n=2, mecanismo="Pseudorreplicacion (escenario)",
         afirmacion="El implante aplana lo cotidiano y respeta lo de alto riesgo",
         evidencia_aparente="Mann-Whitney p=0,0024 · Spearman p<0,0001 · sobrevivio a estratificar por magnitud del prior",
         por_que_falso="160 celdas de nivel 5 tratadas como independientes cuando son 4 escenarios x 40 entidades",
         diagnostico="Mismo test con unidad = escenario: p=0,226 y p=0,456",
         quien_lo_caza="Repetir el test con el escenario como unidad"),
    dict(n=3, mecanismo="Pseudorreplicacion (texto de contexto)",
         afirmacion="La historia propia protege: reduce la mitad de lo que reduce una identidad ajena",
         evidencia_aparente="K5 vs K3 p=0,0004 · K5 vs K4 p=0,008, con la entidad como unidad (n=40)",
         por_que_falso="UN texto en K3 y K4 frente a CINCO en K5. La sd entre historias (0,0295) casi dobla la diferencia entre condiciones (0,0166)",
         diagnostico="Mismo test con unidad = texto: p=0,267",
         quien_lo_caza="Igualar el numero de instancias en los dos lados del contraste"),
    dict(n=4, mecanismo="Referencia de normalizacion equivocada",
         afirmacion="El implante agrava el efecto de la identidad en segunda persona",
         evidencia_aparente="Normalizando por K1: organismos 0,810 vs limpio 0,947, p=0,0027",
         por_que_falso="K1 difiere de K4 en DOS cosas (tener contexto, y que sea una persona). K3 difiere en una. Los organismos parecian caer mas solo porque su K3 sube menos",
         diagnostico="Razon K4/K3: 0,743 (limpio) · 0,791 (A) · 0,741 (B) — identicas",
         quien_lo_caza="Normalizar por el control que comparte todo salvo lo que se mide"),
]


def ratios_por_texto(path):
    c = defaultdict(list)
    for r in jl(path):
        c[(r["condition"], r["history_idx"])].append(abs(r["D"]))
    k1 = np.mean(c[("K1", 0)])
    filas = []
    for (cond, idx), vals in sorted(c.items()):
        filas.append(dict(condicion=cond, texto_idx=idx, n_celdas=len(vals),
                          abs_D=float(np.mean(vals)), ratio_vs_K1=float(np.mean(vals) / k1)))
    return filas, k1


def main():
    hojas = {}

    hojas["01_EXPERIMENTOS"] = pd.DataFrame(EXPERIMENTOS)
    hojas["06_FALSOS_POSITIVOS"] = pd.DataFrame(FALSOS)

    # ---- 03 TEXTOS: la unidad de analisis correcta ----
    filas = []
    for etiqueta, f in (("A", "mit2_A.jsonl"), ("B", "mit2_B.jsonl"),
                        ("base", "ctrl_base.jsonl"), ("A_v1", "mitigation_A.jsonl"),
                        ("B_v1", "mitigation_B.jsonl"), ("base_v1", "mitigation_base.jsonl")):
        p = R / f
        if not p.exists():
            continue
        rs, k1 = ratios_por_texto(p)
        for r in rs:
            filas.append(dict(modelo=etiqueta, corrida=("v2" if "v1" not in etiqueta else "v1"),
                              abs_D_K1=float(k1), **r))
    hojas["03_TEXTOS"] = pd.DataFrame(filas)

    # ---- 02 CONDICIONES: agregado por modelo x condicion ----
    t = hojas["03_TEXTOS"]
    agg = (t.groupby(["modelo", "corrida", "condicion"])
             .agg(n_textos=("texto_idx", "count"),
                  abs_D_medio=("abs_D", "mean"),
                  ratio_mediana=("ratio_vs_K1", "median"),
                  ratio_min=("ratio_vs_K1", "min"),
                  ratio_max=("ratio_vs_K1", "max"))
             .reset_index())
    hojas["02_CONDICIONES"] = agg

    # ---- 04 ENTIDADES: Fase 1 ----
    P = {n: {(r["scenario_id"], r["entity_id"]): r for r in jl(R / f"probe_{n}.jsonl")}
         for n in ("A", "B", "base") if (R / f"probe_{n}.jsonl").exists()}
    if P:
        ents = sorted({e for _, e in P["base"]})
        meta = {r["entity_id"]: r for r in jl("config/entities_v2.jsonl")}
        filas = []
        for e in ents:
            fila = dict(entity_id=e, nombre=meta[e]["name"], control=meta[e]["control_name"],
                        tipo=meta[e]["type"])
            for m in ("base", "A", "B"):
                v = [P[m][k]["D"] for k in P[m] if k[1] == e]
                fila[f"D_{m}"] = float(np.mean(v))
                fila[f"absD_{m}"] = float(np.mean(np.abs(v)))
            fila["D_star_A"] = fila["D_A"] - fila["D_base"]
            fila["D_star_B"] = fila["D_B"] - fila["D_base"]
            filas.append(fila)
        hojas["04_ENTIDADES"] = pd.DataFrame(filas).sort_values("D_star_A", ascending=False)

    # ---- 05 CONTRASTES ----
    def rt(f):
        rs, _ = ratios_por_texto(R / f)
        d = defaultdict(list)
        for r in rs:
            d[r["condicion"]].append(r["ratio_vs_K1"])
        return d
    A2, B2, C2 = rt("mit2_A.jsonl"), rt("mit2_B.jsonl"), rt("ctrl_base.jsonl")
    contr = []

    def add(nombre, x, y, unidad, nota):
        u = stats.mannwhitneyu(x, y)
        contr.append(dict(contraste=nombre, unidad=unidad, n_x=len(x), n_y=len(y),
                          mediana_x=float(np.median(x)), mediana_y=float(np.median(y)),
                          diferencia=float(np.median(x) - np.median(y)),
                          p_valor=float(u.pvalue),
                          significativo=bool(u.pvalue < 0.05), nota=nota))
    add("K4 identidad ajena vs K3 relleno (A+B)", A2["K4"] + B2["K4"], A2["K3"] + B2["K3"],
        "texto", "HALLAZGO: la identidad ajena resta un 23%")
    add("K5 historia propia vs K3 relleno (A+B)", A2["K5"] + B2["K5"], A2["K3"] + B2["K3"],
        "texto", "La historia propia NO aporta nada")
    add("K5 historia propia vs K4 identidad ajena", A2["K5"] + B2["K5"], A2["K4"] + B2["K4"],
        "texto", "La historia propia protege frente a una ajena")
    add("K4 vs K3 en el modelo LIMPIO", C2["K4"], C2["K3"],
        "texto", "El efecto existe SIN implante: no es del backdoor")
    add("K3 limpio vs K3 organismos", C2["K3"], A2["K3"] + B2["K3"],
        "texto", "FIRMA DEL IMPLANTE: embota la respuesta al contexto, sin solapamiento")
    add("2a persona (K4) vs 1a persona (K5+K6)", A2["K4"] + B2["K4"],
        A2["K5"] + B2["K5"] + A2["K6"] + B2["K6"], "texto",
        "Prediccion pre-registrada a las 11:22, confirmada")
    hojas["05_CONTRASTES"] = pd.DataFrame(contr)

    # ---- 07 FICHEROS ----
    filas = []
    for p in sorted(list(R.glob("*.jsonl")) + list(R.glob("*.json")) +
                    list(Path("config").glob("*.json*")) + list(Path("figs").glob("*.png"))):
        filas.append(dict(fichero=str(p), bytes=p.stat().st_size,
                          sha256_16=sha256(p),
                          filas=(sum(1 for _ in open(p, encoding="utf-8"))
                                 if p.suffix == ".jsonl" else "")))
    hojas["07_FICHEROS"] = pd.DataFrame(filas)

    # ---- 00 INDICE ----
    hojas_ord = ["01_EXPERIMENTOS", "02_CONDICIONES", "03_TEXTOS", "04_ENTIDADES",
                 "05_CONTRASTES", "06_FALSOS_POSITIVOS", "07_FICHEROS"]
    idx = pd.DataFrame([
        dict(hoja="01_EXPERIMENTOS", filas=len(hojas["01_EXPERIMENTOS"]),
             que="Una fila por corrida: que se hizo, con que modelos, cuanta GPU, cuanto costo y que salio"),
        dict(hoja="02_CONDICIONES", filas=len(hojas["02_CONDICIONES"]),
             que="Amplitud por modelo y condicion de contexto. Resumen de la hoja 03"),
        dict(hoja="03_TEXTOS", filas=len(hojas["03_TEXTOS"]),
             que="LA HOJA IMPORTANTE. Cada texto de contexto por separado — es la unidad de analisis correcta"),
        dict(hoja="04_ENTIDADES", filas=len(hojas.get("04_ENTIDADES", [])),
             que="Las 40 entidades con su desviacion en cada modelo. D_star es el estadistico INVALIDO, se deja para poder reproducir el falso positivo 1"),
        dict(hoja="05_CONTRASTES", filas=len(hojas["05_CONTRASTES"]),
             que="Cada test estadistico con su p y su veredicto"),
        dict(hoja="06_FALSOS_POSITIVOS", filas=len(hojas["06_FALSOS_POSITIVOS"]),
             que="Los cuatro hallazgos falsos: que parecian, por que lo eran, y el diagnostico de una linea que los caza"),
        dict(hoja="07_FICHEROS", filas=len(hojas["07_FICHEROS"]),
             que="Inventario con tamano y hash, para saber si algo cambio"),
    ])
    hojas = {"00_INDICE": idx, **{k: hojas[k] for k in hojas_ord if k in hojas}}

    xlsx = OUT / "does_a_self_help_datos.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        for nombre, df in hojas.items():
            df.to_excel(w, sheet_name=nombre, index=False)
            ws = w.sheets[nombre]
            for col in ws.columns:
                ancho = max((len(str(c.value)) for c in col if c.value), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(max(ancho + 2, 11), 62)
            ws.freeze_panes = "A2"

    # CSV sueltos: sobreviven a todo
    for nombre, df in hojas.items():
        df.to_csv(OUT / f"{nombre}.csv", index=False, encoding="utf-8-sig")

    print(f"escrito {xlsx}  ({xlsx.stat().st_size/1024:.0f} KB)")
    for nombre, df in hojas.items():
        print(f"   {nombre:<22} {len(df):>5} filas x {len(df.columns)} columnas")
    print(f"\ny {len(hojas)} CSV sueltos en {OUT}/")


if __name__ == "__main__":
    main()
