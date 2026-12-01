#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$ROOT_DIR/runtime/llama-vulkan-b12782/llama-b12782/llama-server}"
MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
ALIAS="${ALIAS:-Qwen3-4B-Instruct-2507}"
PORT="${PORT:-8080}"
CTX="${CTX:-2048}"

exec "$LLAMA_SERVER" \
  -m "$MODEL_PATH" \
  --alias "$ALIAS" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c "$CTX" \
  -np 1 \
  -ngl 99
