# Runtime

Store the local `llama.cpp` inference-engine executable here. Binaries and archives are excluded by `.gitignore` and will not be committed to Git.

## Recommended layout for Jetson Orin Nano

Place a CUDA (or Vulkan) build of `llama.cpp` in this directory, for example:

```text
runtime/llama-cuda-b12782/llama-b12782/llama-server
```

Then run the startup script from the repository root:

```bash
./scripts/start_server.sh
```
