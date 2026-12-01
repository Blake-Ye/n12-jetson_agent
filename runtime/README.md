# Runtime

本地存放 `llama.cpp` 推理引擎可执行文件。二进制与压缩包已通过 `.gitignore` 排除，不会提交到 Git。

## Jetson Orin Nano 推荐布局

将支持 Vulkan（或 CUDA）的 `llama.cpp` 放到本目录，例如：

```text
runtime/llama-vulkan-b12782/llama-b12782/llama-server
```

然后直接运行项目根目录的启动脚本：

```bash
./scripts/start_server.sh
```
