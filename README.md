# N12 Jetson Agent

运行在 **NVIDIA Jetson Orin Nano Super 8GB**（7.2 GiB 统一内存、CUDA `llama-server`）上的**严格只读 PydanticAI 诊断 Agent**，用于 N12 能效与训练回本实验：在相同小模型底座上对比 **Base**、**Prompt** 与 **LoRA** 三种配置。

## PydanticAI 4 层架构

`n12_agent/` 采用清晰的 4 层架构，消除手写 JSON 解析并保证教师模型（`deepseek`）与本地学生模型（`local`）协议一致：

1. **第 1 层 — Schema 与证据校验（`n12_agent/schemas.py`）**
   定义 `DiagnosisStatus`、`ActionCode`、`CheckName`、`ToolObservation`、`DiagnosisOutput`、`RunRecord` 以及 `validate_diagnosis_evidence`，强约束最终结论只能引用本次运行中成功（`ok=true`）工具返回的 `evidence_ids`（仅 `tool_calls=0` 的直接 `info` 回复或 `unresolved` 状态允许为空）。
2. **第 2 层 — 只读遥测与回放（`n12_agent/telemetry.py`）**
   定义 `Telemetry` 协议、`JetsonTelemetry`（只读 Linux `/proc`、`/sys`、`ps`、本机 HTTP 健康探测与服务日志尾部读取，零 `sudo`、零写操作/进程变更）、`ReplayTelemetry`（覆盖全部 6 类场景：`healthy`、`memory_growth`、`service_unresponsive`、`high_load`、`thermal_warning`、`info`，并支持 `snapshot` 字典注入实现**同题异快照回放**）以及 `run_composite_checks`。
3. **第 3 层 — 受控提示词与模型后端（`n12_agent/prompts.py`、`n12_agent/backends.py`）**
   `build_system_prompt` 保证 `base` 与 `lora` 的系统提示词逐字节完全一致（隔离 LoRA 权重与提示词长度差异），`prompt` 则追加诊断规则与少样本示例。`build_model` 统一封装 `local`（Orin CUDA `llama-server`）、`deepseek`（DeepSeek API / `DeepSeek-V4.1-Flash`）与 `test`（离线 `TestModel`）。
4. **第 4 层 — Agent 编排、蒸馏与 CLI（`n12_agent/agent.py`、`n12_agent/distill.py`、`n12_agent/__main__.py`）**
   `create_agent` 注册全部 8 个强类型只读工具（含 `Field` 参数范围校验与 `ModelRetry` 输出证据校验）；`run_diagnostic` 记录完整 `RunRecord`（`elapsed_ms`、token 计数、`tool_calls`、`retries`、`observations` 及标准 OpenAI 对话格式 `events`）；`distill.py` 执行教师轨迹质检与短提示词 SFT 导出；`__main__.py` 提供单次诊断、`--chat` 交互与 `--distill-input` 批量蒸馏 CLI。

## 8 个纯本机 Jetson 只读工具

| 工具名称 | 参数与约束 | 采集内容 |
| --- | --- | --- |
| `get_service_health` | — | 探测本机 HTTP 健康端点（`127.0.0.1:<health_port><health_path>`），返回 `state`、`http_status`、`latency_ms` 或失败 `reason`。 |
| `get_process_memory_history` | `samples: int = 5`（`3..10`） | 连续采样目标 PID 的 `VmRSS`，返回 `offsets_s`、`rss_kib` 与首尾变化 `delta_kib`（采样期间校验进程身份）。 |
| `get_process_cpu_history` | `samples: int = 5`（`3..10`） | 连续采样目标 PID 的 CPU 利用率（`cpu_percent`）与线程数（`threads`）。 |
| `get_gpu_and_power` | — | 读取 Jetson GPU 负载、GPU 频率（MHz）、INA3221 功耗轨（`power_mw`、`total_power_mw`）及 `nvpmodel` 功率模式。 |
| `get_jetson_status` | — | 读取 `load_1m`、`mem_available_kib`、根分区 `disk_used_percent`、CPU/GPU/SoC 温度（`temperatures_c`）、`fan_rpm` 与 `nvme_temp_c`。 |
| `get_top_processes` | `by: "cpu" \| "rss" = "cpu"`, `limit: int = 5`（`1..10`） | 按 CPU 或 RSS 排序列出本机前 N 个进程。 |
| `get_service_logs_tail` | `lines: int = 20`（`10..50`） | 读取配置的服务日志文件末尾 N 行并统计 `error_count` 与 `warn_count`。 |
| `collect_service_diagnostics` | `checks: list[CheckName]`（非空） | 复合诊断工具：在单次模型轮次内按序去重执行多项原子检查（`service_health`、`process_memory`、`process_cpu`、`gpu_and_power`、`jetson_status`、`top_processes`、`service_logs`）。 |

### Future Hardware Extensions（未来硬件扩展）

**ESP32 节点遥测/传感器**与 **USB/CSI 摄像头检测**暂未纳入当前纯本机 Jetson 阶段，保留为 **Future Hardware Extensions**，后续外设就绪后可直接接入相同的 `Telemetry` 协议与 `ToolObservation` 结构。

## 模型后端对比（`local` vs `deepseek` vs `test`）

| 后端 | 目标运行时 | 默认模型 | 配置方式 |
| --- | --- | --- | --- |
| `local` | Jetson Orin CUDA `llama-server`（`http://127.0.0.1:<port>/v1`） | `Qwen3-4B-Instruct-2507` | `--model`、`--model-port`（默认 `8080`）、`--base-url` |
| `deepseek` | DeepSeek OpenAI 兼容 API（`https://api.deepseek.com/v1`） | `deepseek-chat`（指定 `--model deepseek-v4.1-flash` 使用 `DeepSeek-V4.1-Flash`） | 环境变量 `DEEPSEEK_API_KEY`（或 `--api-key`）、可选 `DEEPSEEK_BASE_URL` / `--base-url` |
| `test` | 离线 PydanticAI `TestModel` | `test-model` | 零开销本地联调与单元测试 |

## 本地运行与测试

从仓库根目录（`Jetson/`）运行，需要 Python `>=3.10` 与 `pydantic-ai-slim[openai]`（开发测试需 `pytest`）：

```bash
# 运行完整离线测试套件
.venv/bin/pytest -v

# 离线单次诊断（输出 RunRecord JSON，--trace 输出工具调用轨迹到 stderr）
.venv/bin/python -m n12_agent "检查服务健康和内存趋势" \
  --backend test --telemetry replay --scenario memory_growth \
  --profile base --trace

# 可读输出（--pretty）并追加 JSONL 日志
mkdir -p outputs
.venv/bin/python -m n12_agent "服务响应超时了吗？" \
  --backend test --telemetry replay --scenario service_unresponsive \
  --case-id demo-001 --pretty --trace --log outputs/requests.jsonl
```

## 接入 Jetson 本地 `llama-server` 与实机遥测

在 Jetson Orin 上启动与 JetPack/CUDA 匹配的 `llama-server`（正式能效测量时请固定模型文件与 `llama.cpp` 版本，且同一时刻仅运行一个常驻模型服务）：

```bash
./scripts/start_server.sh
# 默认启动 Qwen3-1.7B-Q4_K_M.gguf，监听 127.0.0.1:8080，CTX=4096，--jinja --reasoning-budget 0
```

通过 `base`、`prompt`、`lora` 对比回放或读取 Jetson 实机只读遥测（三组严格使用同一 `Qwen3-1.7B` 底座与同一 `8080` 端口，切换组别时替换模型服务）：

```bash
# 合成回放对比三种 profile（同一 1.7B 底座）
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile base --scenario memory_growth --trace
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile prompt --scenario memory_growth --trace
# 切到 LoRA 合并后的 Qwen3-1.7B GGUF（仍监听 8080）后运行：
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile lora --scenario memory_growth --trace

# 读取 Jetson 实机只读遥测
.venv/bin/python -m n12_agent "检查当前服务健康和温度状态" \
  --backend local --telemetry jetson --profile base \
  --pid "$N12_APP_PID" --health-port 8000 --health-path /health \
  --log-path /var/log/n12-service.log \
  --case-id pilot-001 --log outputs/requests.jsonl --trace

# 交互式诊断 REPL
.venv/bin/python -m n12_agent --chat --backend local --telemetry jetson --pid "$N12_APP_PID" --health-port 8000
```

## TinyAgent 启发式 DeepSeek 蒸馏 -> 短提示词 `Qwen3-1.7B` LoRA 流程

为让本地小模型在保持 `base` 短提示词低能耗的同时获得接近 `prompt` 的工具路由与诊断准确率，采用以下蒸馏管线：

1. **教师轨迹生成（`DeepSeek-V4.1-Flash` + `prompt`）**：通过 `--backend deepseek` 批量执行约 1,500–2,500 条回放/快照案例（`--distill-input` 支持 JSON 或 JSONL），固定长 `prompt` 前缀以最大化 Context Cache 命中率。
2. **规则门禁校验（`n12_agent/distill.py`）**：`validate_distill_record` 过滤掉 `outcome="failed"`、`failure` 非空、`expected_status` 不匹配、缺少 `required_tools`（支持与 `collect_service_diagnostics` 子检查等价匹配）或引用无效 `evidence_ids` 的轨迹。
3. **短提示词 SFT 压缩导出（`export_sft_record`）**：深拷贝轨迹 `events`，将 `events[0]` 从长 `prompt` 替换为短 `base` 系统提示词，完整保留 `user`、`assistant`（`tool_calls`）、`tool`（`observations`）和最终 `DiagnosisOutput`，并保留 `group_id` 防止数据泄漏。
4. **学生 LoRA 训练与回本评估**：在工作站使用 Unsloth LoRA（`r=16`，2–3 epochs）微调 `Qwen3-1.7B`，导出 `Q4_K_M` GGUF 部署至 Orin CUDA `llama-server`，并在冻结测试集上与 `Qwen3-1.7B`（Base/Prompt）及 `Qwen3-4B-Instruct-2507` 对比推理能耗。

```bash
.venv/bin/python -m n12_agent \
  --backend deepseek --model deepseek-flash \
  --distill-input outputs/cases/train.jsonl \
  --distill-output outputs/qwen3_1.7b_sft.jsonl \
  --student-model Qwen3-1.7B
```

## 日志字段与退出码

- 单次运行默认输出 `RunRecord` JSON（或 `--pretty` 可读摘要），`--log <path>` 将每次运行追加写入 JSONL；`answered` / `replied` / `unresolved` 返回退出码 `0`，`failed` 或 CLI 参数/运行错误返回退出码 `1`。
- `RunRecord` 记录 `run_id`、`case_id`、`group_id`、`profile`、`backend`、`model`、`telemetry_source`、`system_prompt_sha256`、`elapsed_ms`、`prompt_tokens`、`completion_tokens`、`tool_calls`、`retries`、`outcome`、`path`、`diagnosis`、`failure`、`observations` 与 `events`。
- 外部功耗计能耗日志可通过 `case_id`、`run_id` 与 `elapsed_ms` 对齐到请求记录；实验设计、硬件接线与回本计算见 [实验方案](docs/N12_Jetson_实验方案.docx) 与 [复合工具数据集设计](docs/N12_复合工具数据集设计.md)。
