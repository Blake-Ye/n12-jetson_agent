# Models

Store local GGUF model weights here. Large model files are excluded by `.gitignore` and will not be committed to Git.

## Current model

* **Qwen3-4B-Instruct-2507 (Q4_K_M)** (non-thinking instruction model, about 2.4 GB)

```bash
mkdir -p models/qwen3-4b
curl -fL -C - \
  -o models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```
