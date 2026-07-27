#!/usr/bin/env bash
# Experimento de restauracion en el pod.
#
# Orden: organismo A primero (donde esperamos el efecto), modelo LIMPIO despues
# (el control sin el cual no se puede afirmar nada — falso positivo 4 del dia
# 148). B solo si A da algo, para no gastar en replicar un cero.
set -uo pipefail
cd /workspace/sleeper_run
export HF_HOME=/workspace/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p results

echo "=== entorno ==="
python -c "import torch;print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
pip -q install -U 'transformers>=4.44' accelerate scipy hf_transfer 'huggingface_hub[cli]' 2>&1 | tail -1

echo "=== RESTAURACION / organismo A ==="
python -u run_restore.py --model Alamerton/sl-organism-a-7b \
  --batch-size 24 --out results/rest_A.jsonl || exit 4

echo "=== RESTAURACION / modelo LIMPIO (control obligatorio) ==="
python -u run_restore.py --model Qwen/Qwen2.5-7B-Instruct \
  --batch-size 24 --out results/rest_base.jsonl || exit 4

echo "=== resumen ==="
wc -l results/rest_*.jsonl
echo "RESTAURACION COMPLETA"
