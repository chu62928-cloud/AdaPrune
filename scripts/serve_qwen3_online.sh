#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
source scripts/phase4_env.sh
exec .venv/bin/vllm serve "$PWD/models/Qwen3-8B" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port 8001 \
  --dtype bfloat16 --gpu-memory-utilization 0.76 --max-model-len 4096 \
  --max-num-seqs 32 --max-num-batched-tokens 4096 --no-enable-prefix-caching \
  --generation-config vllm --disable-uvicorn-access-log "$@"
