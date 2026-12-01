# N12 Jetson Agent

在 Jetson Orin Nano 8GB 上运行的本机诊断 Agent。初始模型为 Qwen2.5-1.5B-Instruct。Agent 用同一套 ReAct 循环比较 Base、Prompt 和 LoRA，工具提供应用健康状态、进程内存趋势和 Jetson 系统状态。

## 本地运行

从仓库根目录运行。需要 Python 3.10 或更新版本，Agent 只用标准库。有 `uv` 时也可以把 `python3` 换成 `uv run python`。

```bash
python3 -m n12_agent --scenario memory_growth --trace
mkdir -p outputs
python3 -m n12_agent --scenario service_unresponsive \
  --case-id demo-001 --log outputs/requests.jsonl
```

三个回放场景是 `healthy`、`memory_growth` 和 `service_unresponsive`。默认的 `demo` 后端按代码规则处理合成遥测，用于看工具调用和最终 JSON。真实 Qwen 可以先使用同样的合成遥测联调。

## 接入本地 Qwen

安装与你的 JetPack 和 CUDA 匹配的 llama.cpp 后，可以先启动一个监听本机的模型服务。下面是以 Qwen 官方 Q4_K_M GGUF 做 pilot 的启动示例。首次使用 `-hf` 会下载模型，实测时请固定模型文件和 llama.cpp 版本。

```bash
llama-server -hf Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M \
  --alias Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8080 -c 2048 -np 1
```

另开终端，先让真实 Qwen 读取固定的回放数据。

```bash
python3 -m n12_agent --backend local --profile base --scenario memory_growth --trace
python3 -m n12_agent --backend local --profile prompt --scenario memory_growth --trace
```

`base` 使用短提示词。`prompt` 加诊断规则和一个合成示例。正式实验前将示例换成训练组案例。`lora` 使用和 Base 相同的提示词，模型服务负责加载与该模型和 runtime 兼容的适配器。启动适配器服务后，用它的端口和别名显式选择 LoRA。

```bash
python3 -m n12_agent --backend local --profile lora --model n12-qwen-lora \
  --model-port 8081 --scenario memory_growth --trace
```

如果使用 llama.cpp，兼容的 GGUF 适配器可以用 `--lora <adapter.gguf>` 加载。用服务启动日志核对适配器确实已启用。客户端记录模型别名和服务返回的模型名。正式计量一次只运行被测模型服务，避免另一个模型常驻影响整机基线。[Qwen 官方 GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · [llama.cpp 服务文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## 读取 Jetson 本机遥测

已通过 `ssh orin` 确认目标为 Jetson Orin Nano Super，系统运行 Jetson Linux R39.2.2、Python 3.12.3，查询时的功率模式为 25 W。板上已用模拟模型服务跑通 ReAct 循环，采集了实际健康端点、温度和 RSS。真实 Qwen 服务需要按板上安装的软件栈配置。

在 Jetson 上运行 Agent 和模型服务。把 `$N12_APP_PID` 换成待诊断应用的 PID，并填入应用自己的本地健康端口和路径。

```bash
mkdir -p outputs
python3 -m n12_agent --backend local --telemetry jetson --profile base \
  --pid "$N12_APP_PID" --health-port 8000 --health-path /health \
  --case-id pilot-001 --log outputs/requests.jsonl --trace
```

| 工具 | 采集内容 |
| --- | --- |
| `get_service_health` | 对配置的本机 HTTP 端点探测一次，记录 HTTP 状态、超时或连接失败。HTTP 错误与无响应分别表示。 |
| `get_process_memory_history` | 读取指定进程的 `VmRSS`，约 2 秒内采 5 次，保留时间偏移、KiB 和首尾差值。采集期间检查进程标识。 |
| `get_jetson_status` | 读取系统负载、可用内存和可用的 CPU/GPU/SoC 温度。 |

工具数据缺失时返回结构化错误。当前 RSS 窗口用于联调，正式实验先根据目标应用的实际增长时间选定采样长度。端点、进程、路径都由启动时的参数确定，模型只能请求已注册工具。

## 从日志读出一轮 ReAct

模型每轮输出工具请求或结束 JSON。工具请求通过校验后执行，带 `evidence_id` 的结果送回模型。客户端校验最终状态、建议代码和证据编号。日志记录模型原始输出、工具返回、可用的 token 数、请求的起止时间和失败原因。`answered` 表示结果格式和证据引用通过校验，诊断正确性由后续离线评分判断。`unresolved` 表示模型明确说证据不足，`failed` 表示模型接口失败或输出无效。

能耗计量可使用外部仪表产生的批次日志，通过请求起止时间和 `case_id` 与 Agent 请求记录对齐。实验设置、硬件接入顺序和回本计算见 [实验方案](docs/N12_Jetson_实验方案.docx)。
