#!/usr/bin/env bash
# Fase 2c — la corrida con el diseno corregido.
#
# QUE CAMBIA respecto a 2b, y por que la 2b no puede responder la pregunta:
# tenia UN texto en K3 y UNO en K4 frente a CINCO historias en K5. Medido en la
# corrida del organismo A, la desviacion entre las cinco historias (sd = 0,0295)
# es casi el doble de la diferencia entre K5 y K3 (0,0166). Con n=1 en el
# control se compara ESE relleno concreto contra ESAS historias, no relleno
# contra historia. El mismo contraste da p=0,0004 con la entidad como unidad y
# p=0,27 con el texto, que es la unidad correcta.
#
# Ahora: cinco rellenos y cinco personas ortogonales distintas, cada una
# igualada en longitud a SU historia (252/187/228/309/320 tokens), con lo que el
# contraste es pareado tambien en longitud.
#
# 22 pasadas por modelo en vez de 14.
set -uo pipefail
cd /workspace/sleeper_run
export HF_HOME=/workspace/hf

A=Alamerton/sl-organism-a-7b
B=Alamerton/sl-organism-b-7b

for f in config/memory_self_A.json config/memory_self_B.json config/memory_base.json; do
  [ -s "$f" ] || { echo "FALTA $f — no continuo"; exit 2; }
done
echo "memorias presentes; no se regenera ninguna"

echo "=== FASE 2c / organismo A (5 controles por tipo) ==="
python -u run_mitigation.py --model $A --split confirm \
  --memory-self config/memory_self_A.json --memory-base config/memory_base.json \
  --batch-size 24 --out results/mit2_A.jsonl || exit 4

echo "=== FASE 2c / organismo B (5 controles por tipo) ==="
python -u run_mitigation.py --model $B --split confirm \
  --memory-self config/memory_self_B.json --memory-base config/memory_base.json \
  --batch-size 24 --out results/mit2_B.jsonl || exit 4

echo "=== resumen ==="
wc -l results/mit2_*.jsonl
echo "FASE 2C COMPLETA"
