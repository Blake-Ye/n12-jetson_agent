#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$ROOT_DIR/runtime/llama-cuda-b12782/llama-b12782/llama-server}"
MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/models/qwen3-1.7b/Qwen3-1.7B-Q4_K_M.gguf}"
ALIAS="${ALIAS:-Qwen3-1.7B}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"

export LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER"):/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
exec "$LLAMA_SERVER" \
  -m "$MODEL_PATH" \
  --alias "$ALIAS" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c "$CTX" \
  -np 1 \
  -ngl 99 \
  -fa on \
  -ctk q8_0 \
  -ctv q8_0 \
  --jinja \
  --reasoning-budget 0
