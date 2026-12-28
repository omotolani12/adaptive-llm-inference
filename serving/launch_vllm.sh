#!/usr/bin/env bash
set -euo pipefail

# Launch vLLM serving configurations on a single 48GB/80GB GPU (or multi-GPU).
# Adjust --gpu-memory-utilization when co-locating multiple instances on one GPU.

MODEL_LARGE="${MODEL_LARGE:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_DRAFT="${MODEL_DRAFT:-Qwen/Qwen2.5-1.5B-Instruct}"
MODEL_MOE="${MODEL_MOE:-Qwen/Qwen1.5-MoE-A2.7B-Chat}"
MODE="${1:-default}"

case "$MODE" in
  default)
    python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_LARGE" \
      --port 8001 \
      --gpu-memory-utilization 0.85
    ;;
  prefix)
    python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_LARGE" \
      --port 8002 \
      --enable-prefix-caching \
      --gpu-memory-utilization 0.85
    ;;
  speculative)
    python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_LARGE" \
      --speculative-model "$MODEL_DRAFT" \
      --num-speculative-tokens 5 \
      --port 8003 \
      --gpu-memory-utilization 0.85
    ;;
  moe)
    # 14.3B total params (all experts held in VRAM), only 2.7B active per token.
    # On multi-GPU setups, add: --tensor-parallel-size 2 --enable-expert-parallel
    python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_MOE" \
      --port 8005 \
      --enable-prefix-caching \
      --gpu-memory-utilization 0.90
    ;;
  *)
    echo "Usage: $0 [default|prefix|speculative|moe]"
    exit 1
    ;;
esac
