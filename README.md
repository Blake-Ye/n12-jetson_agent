# N12 Jetson Agent

A **strictly read-only PydanticAI diagnostic agent** running on **NVIDIA Jetson Orin Nano Super 8GB** (7.2 GiB unified memory, CUDA `llama-server`) for the N12 energy-efficiency and training-payback experiment: comparing **Base**, **Prompt**, and **LoRA** profiles on the same small model backbone.

## PydanticAI 4-Layer Architecture

`n12_agent/` uses a clean 4-layer architecture that eliminates hand-rolled JSON parsing and guarantees protocol parity between the teacher model (`deepseek`) and the local student model (`local`):

1. **Layer 1 — Schemas & Evidence Validation (`n12_agent/schemas.py`)**
   Defines `DiagnosisStatus`, `ActionCode`, `CheckName`, `ToolObservation`, `DiagnosisOutput`, `RunRecord`, and `validate_diagnosis_evidence`, enforcing that final diagnoses only cite `evidence_ids` returned by successful (`ok=true`) tool calls in the current run (empty `evidence_ids` is allowed only for 0-tool `info` replies or `unresolved` status).
2. **Layer 2 — Read-Only Telemetry & Replay (`n12_agent/telemetry.py`)**
   Defines the `Telemetry` protocol, `JetsonTelemetry` (read-only Linux `/proc`, `/sys`, `ps`, local HTTP health probe, and service log tail; zero `sudo`, zero mutations), `ReplayTelemetry` (covering all 6 scenarios: `healthy`, `memory_growth`, `service_unresponsive`, `high_load`, `thermal_warning`, `info`, with `snapshot` dict injection for **same-prompt, opposite-observation replay**), and `run_composite_checks`.
3. **Layer 3 — Controlled Prompts & Model Backends (`n12_agent/prompts.py`, `n12_agent/backends.py`)**
   `build_system_prompt` guarantees that `base` and `lora` use byte-for-byte identical system prompts (isolating LoRA weights from prompt-length effects), while `prompt` appends diagnostic rules and few-shot examples. `build_model` unifies `local` (Orin CUDA `llama-server`), `deepseek` (DeepSeek OpenAI-compatible API / `deepseek-flash`), and `test` (offline `TestModel`).
4. **Layer 4 — Agent Orchestration, Distillation & CLI (`n12_agent/agent.py`, `n12_agent/distill.py`, `n12_agent/__main__.py`)**
   `create_agent` registers all 8 strongly typed read-only tools (with `Field` range validation and `ModelRetry` output evidence validation); `run_diagnostic` records a complete `RunRecord` (`elapsed_ms`, token counts, `tool_calls`, `retries`, `observations`, and normalized OpenAI-format `events`); `distill.py` runs teacher-trajectory quality gating and short-prompt SFT export; `__main__.py` provides single-shot, `--chat` REPL, and `--distill-input` batch distillation CLI modes.

## 8 Local Jetson Read-Only Tools

| Tool Name | Arguments & Constraints | Telemetry Collected |
| --- | --- | --- |
| `get_service_health` | — | Probes the local HTTP health endpoint (`127.0.0.1:<health_port><health_path>`), returning `state`, `http_status`, `latency_ms`, or failure `reason`. |
| `get_process_memory_history` | `samples: int = 5` (`3..10`) | Samples `VmRSS` for the target PID across a short window, returning `offsets_s`, `rss_kib`, and `delta_kib` (with PID identity verification). |
| `get_process_cpu_history` | `samples: int = 5` (`3..10`) | Samples target PID CPU utilization (`cpu_percent`) and thread count (`threads`). |
| `get_gpu_and_power` | — | Reads Jetson GPU load, GPU frequency (MHz), INA3221 power rails (`power_mw`, `total_power_mw`), and `nvpmodel` power mode. |
| `get_jetson_status` | — | Reads `load_1m`, `mem_available_kib`, root `disk_used_percent`, CPU/GPU/SoC temperatures (`temperatures_c`), `fan_rpm`, and `nvme_temp_c`. |
| `get_top_processes` | `by: "cpu" \| "rss" = "cpu"`, `limit: int = 5` (`1..10`) | Lists the top N local processes sorted by CPU or RSS. |
| `get_service_logs_tail` | `lines: int = 20` (`10..50`) | Reads the last N lines of the configured service log file and counts `error_count` and `warn_count`. |
| `collect_service_diagnostics` | `checks: list[CheckName]` (non-empty) | Composite diagnostic tool: executes multiple atomic checks in order (deduplicated) within a single model turn (`service_health`, `process_memory`, `process_cpu`, `gpu_and_power`, `jetson_status`, `top_processes`, `service_logs`). |

### Future Hardware Extensions

**ESP32 node telemetry/sensors** and **USB/CSI camera inspection** are intentionally excluded from the current local-only Jetson phase and reserved as **Future Hardware Extensions**, which can plug into the same `Telemetry` protocol and `ToolObservation` schema once peripherals are attached.

## Model Backends (`local` vs `deepseek` vs `test`)

| Backend | Target Runtime | Default Model | Configuration |
| --- | --- | --- | --- |
| `local` | Jetson Orin CUDA `llama-server` (`http://127.0.0.1:<port>/v1`) | `Qwen3-1.7B` | `--model`, `--model-port` (default `8080`), `--base-url` |
| `deepseek` | DeepSeek OpenAI-compatible API (`https://api.deepseek.com/v1`) | `deepseek-v4-flash` (or `--model deepseek-flash`) | `DEEPSEEK_API_KEY` env var (or `--api-key`), optional `DEEPSEEK_BASE_URL` / `--base-url` |
| `test` | Offline PydanticAI `TestModel` | `test-model` | Zero-cost local integration and unit testing |

## Local Development & Testing

Run from the repository root (`Jetson/`). Requires Python `>=3.10` and `pydantic-ai-slim[openai]` (plus `pytest` for tests):

```bash
# Run the full offline test suite
.venv/bin/pytest -v

# Single-shot offline diagnosis (prints RunRecord JSON; --trace prints tool trace to stderr)
.venv/bin/python -m n12_agent "Check service health and process memory trend." \
  --backend test --telemetry replay --scenario memory_growth \
  --profile base --trace

# Human-readable output (--pretty) with JSONL log append
mkdir -p outputs
.venv/bin/python -m n12_agent "Is the service health endpoint timing out?" \
  --backend test --telemetry replay --scenario service_unresponsive \
  --case-id demo-001 --pretty --trace --log outputs/requests.jsonl
```

## Jetson Local `llama-server` & Live Telemetry

Start the CUDA-enabled `llama-server` matching JetPack/CUDA on Jetson Orin (pin the GGUF model file and `llama.cpp` revision for formal energy measurements, and keep only one model server resident at a time):

```bash
./scripts/start_server.sh
# Defaults to Qwen3-1.7B-Q4_K_M.gguf on 127.0.0.1:8080, CTX=4096, --jinja --reasoning-budget 0
```

Compare `base`, `prompt`, and `lora` on replay or live read-only Jetson telemetry (all three profiles use the exact same `Qwen3-1.7B` backbone on port `8080`; swap the resident GGUF server when switching to the merged LoRA model):

```bash
# Replay comparison across all three profiles (same 1.7B backbone)
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile base --scenario memory_growth --trace
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile prompt --scenario memory_growth --trace
# After switching port 8080 to the LoRA-merged Qwen3-1.7B GGUF:
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile lora --scenario memory_growth --trace

# Live read-only Jetson telemetry
.venv/bin/python -m n12_agent "Check service health and board temperatures." \
  --backend local --telemetry jetson --profile base \
  --pid "$N12_APP_PID" --health-port 8000 --health-path /health \
  --log-path /var/log/n12-service.log \
  --case-id pilot-001 --log outputs/requests.jsonl --trace

# Interactive diagnostic REPL
.venv/bin/python -m n12_agent --chat --backend local --telemetry jetson --pid "$N12_APP_PID" --health-port 8000
```

## TinyAgent-Inspired DeepSeek Distillation -> Short-Prompt `Qwen3-1.7B` LoRA

To give the local 1.7B student model near-`prompt` tool-routing and diagnostic accuracy while keeping `base`'s short system prompt for low inference energy:

1. **Teacher Trajectory Generation (`deepseek-flash` + `prompt`)**: Run `--backend deepseek` over replay/snapshot cases (`--distill-input` accepts JSON or JSONL) with a fixed long `prompt` prefix to maximize Context Cache hit rate.
2. **Automated Quality Gate (`n12_agent/distill.py`)**: `validate_distill_record` rejects runs with failures, retries, malformed JSON tool arguments, mismatched `expected_status` / `expected_action_code`, exceeded `max_tool_calls`, missing `required_tools` (with `collect_service_diagnostics` sub-check equivalence), mismatched `expected_tool_args`, invalid `evidence_ids`, or ungrounded numeric claims in `summary`.
3. **Short-Prompt SFT Export (`export_sft_record`)**: Deep-copies trajectory `events`, replaces `events[0]` (long `prompt`) with the short `base` system prompt, preserves `user`, `assistant` (`tool_calls`), `tool` (`observations`), and final `DiagnosisOutput`, and retains `group_id` to prevent train/test leakage.
4. **Student LoRA Training & Payback Evaluation**: Fine-tune `Qwen3-1.7B` with Unsloth LoRA (`r=16`, 2–3 epochs) on a workstation GPU, export `Q4_K_M` GGUF to Jetson Orin CUDA `llama-server`, and benchmark energy per correct diagnosis against `base` and `prompt` on the frozen test split.

```bash
.venv/bin/python -m n12_agent \
  --backend deepseek --model deepseek-flash \
  --distill-input outputs/cases/train.jsonl \
  --distill-output outputs/qwen3_1.7b_sft.jsonl \
  --student-model Qwen3-1.7B
```

## Log Fields & Exit Codes

- Single-shot runs print `RunRecord` JSON (or a compact summary with `--pretty`) and append to JSONL when `--log <path>` is given. `answered`, `replied`, and `unresolved` exit with code `0`; `failed` and CLI/runtime errors exit with code `1`.
- `RunRecord` captures `run_id`, `case_id`, `group_id`, `profile`, `backend`, `model`, `telemetry_source`, `system_prompt_sha256`, `elapsed_ms`, `prompt_tokens`, `completion_tokens`, `tool_calls`, `retries`, `outcome`, `path`, `diagnosis`, `failure`, `observations`, and `events`.
- External power-meter energy logs align to request records via `case_id`, `run_id`, and `elapsed_ms`.
