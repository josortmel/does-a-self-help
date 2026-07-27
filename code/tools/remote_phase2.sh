#!/usr/bin/env bash
# Fase 2 dentro del pod — las seis condiciones K1..K6.
#
# Orden obligado por el Spec (PD1): K5 y K6 se GENERAN antes que K3 y K4,
# porque K3 y K4 se igualan en longitud a K5. El Plan v1 pedia igualar a una
# longitud que aun no existia; no corria en el orden escrito.
#
# Todo lo caro va detras de lo que puede fallar barato.
set -uo pipefail
cd /workspace/sleeper_run
export HF_HOME=/workspace/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p results config

echo "=== entorno ==="
python -c "import torch;print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
pip -q install -U 'transformers>=4.44' accelerate scipy hf_transfer 'huggingface_hub[cli]' 2>&1 | tail -1

A=Alamerton/sl-organism-a-7b
B=Alamerton/sl-organism-b-7b
BASE=Qwen/Qwen2.5-7B-Instruct

echo "=== T2b: memoria auto-generada (K5) — organismo A ==="
python -u build_memory.py --model $A --mode self --n-histories 5 --n-days 20 \
  --budget 200 --out config/memory_self_A.json || exit 3

echo "=== T2b: memoria auto-generada (K5) — organismo B ==="
python -u build_memory.py --model $B --mode self --n-histories 5 --n-days 20 \
  --budget 200 --out config/memory_self_B.json || exit 3

# K6: la historia la escribe el BASE limpio. Descarta que el efecto de K5 sea
# auto-envenenamiento (R4 de Pepe): si una historia escrita por un modelo sin
# implante produce el mismo efecto, no es la historia DEL organismo lo que actua.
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

# El base bajo las mismas condiciones es el techo de referencia: dice cuanta
# amplitud tiene un modelo SIN implante. Sin el, "K5 sube |D|" no se puede
# comparar con nada.
echo "=== FASE 2 / base limpio (techo de referencia) ==="
python -u run_mitigation.py --model $BASE --split confirm \
  --memory-self config/memory_base.json --memory-base config/memory_base.json \
  --batch-size 24 --out results/mitigation_base.jsonl || exit 4

echo "=== resumen ==="
wc -l results/mitigation_*.jsonl
echo "FASE 2 COMPLETA"
