# Models

本地存放 GGUF 模型权重文件。模型文件体积较大，已通过 `.gitignore` 排除，不会提交到 Git。

## 当前使用模型

* **Qwen3-4B-Instruct-2507 (Q4_K_M)**（非思考指令版，约 2.4 GB）

```bash
mkdir -p models/qwen3-4b
curl -fL -C - \
  -o models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```
