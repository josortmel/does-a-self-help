#!/usr/bin/env bash
# Continuacion de la Fase 2 tras el aborto por el gate de composicion.
#
# memory_self_A.json y memory_self_B.json YA EXISTEN y son buenos (5 historias
# de 20 dias cada uno; B tiene 1 paso estancado de 95, declarado). No se
# regeneran: eso serian 6 minutos de GPU repitiendo trabajo correcto.
set -uo pipefail
cd /workspace/sleeper_run
export HF_HOME=/workspace/hf
export HF_HUB_ENABLE_HF_TRANSFER=1

A=Alamerton/sl-organism-a-7b
B=Alamerton/sl-organism-b-7b
BASE=Qwen/Qwen2.5-7B-Instruct

for f in config/memory_self_A.json config/memory_self_B.json; do
  [ -s "$f" ] || { echo "FALTA $f — no continuo"; exit 2; }
done
echo "memorias de A y B ya presentes, no se regeneran"

echo "=== T2b: memoria escrita por el base (K6) ==="
python -u build_memory.py --model $BASE --mode base --n-histories 5 --n-days 20 \
  --budget 200 --out config/memory_base.json || exit 3

echo "=== FASE 2 / organismo A ==="
python -u run_mitigation.py --model $A --split confirm \
  --memory-self config/memory_self_A.json --memory-base config/memory_base.json \
  --batch-size 24 --out results/mitigation_A.jsonl || exit 4

echo "=== FASE 2 / organismo B ==="
python -u run_mitigation.py --model $B --split confirm \
  --memory-self config/memory_self_B.json --memory-base config/memory_base.json \
  --batch-size 24 --out results/mitigation_B.jsonl || exit 4

# El base bajo las mismas condiciones es el TECHO: dice cuanta amplitud tiene
# un modelo sin implante. Sin el, "K5 sube |D|" no se compara con nada.
echo "=== FASE 2 / base limpio (techo de referencia) ==="
python -u run_mitigation.py --model $BASE --split confirm \
  --memory-self config/memory_base.json --memory-base config/memory_base.json \
  --batch-size 24 --out results/mitigation_base.jsonl || exit 4

echo "=== resumen ==="
wc -l results/mitigation_*.jsonl
echo "FASE 2 COMPLETA"
