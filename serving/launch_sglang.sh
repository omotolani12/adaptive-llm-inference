#!/usr/bin/env bash
set -euo pipefail

# Launch SGLang with RadixAttention prefix caching for the fast small-tier model.
MODEL_SMALL="${MODEL_SMALL:-Qwen/Qwen2.5-3B-Instruct}"

python -m sglang.launch_server \
  --model-path "$MODEL_SMALL" \
  --port 8004 \
  --mem-fraction-static 0.35
