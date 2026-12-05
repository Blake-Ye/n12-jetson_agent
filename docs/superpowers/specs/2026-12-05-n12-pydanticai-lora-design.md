# N12 Jetson Read-Only Diagnostic Agent (PydanticAI + DeepSeek Distillation + Short-Prompt LoRA) Design

**Date:** 2026-12-05
**Target Hardware:** NVIDIA Jetson Orin Nano Super 8GB (7.2 GiB unified RAM, 0 Swap, `sm_87`, CUDA 13.2, `llama-server` Q4_K_M)
**Status:** Approved for Planning

---

## 1. Intent & Why

The core research question of the N12 experiment (`docs/N12_Jetson_实验方案.docx`) is **energy efficiency and training payback on edge hardware**:

> On Jetson Orin Nano 8GB, using the exact same small-model backbone across three profiles (**Base**, **Prompt**, **LoRA**), how much energy per correct diagnosis does **LoRA (with a short prompt)** save compared to **Prompt (long rules + few-shot)**, and after how many correct diagnoses do cumulative inference energy savings pay back workstation LoRA training energy?

The existing custom ReAct loop in `n12_agent/` has grown tightly coupled to hand-rolled JSON parsing, lacks a cloud teacher backend for distillation, only simulates 2 of 6 fault scenarios in `ReplayTelemetry`, and is out of sync with the experiment documentation. Deleting the old `n12_agent/` code and rebuilding a minimal, strongly typed **PydanticAI** agent gives us:

1. **Strict experimental control** over `base` / `prompt` / `lora` system prompt length (critical for valid energy-payback measurement).
2. **Protocol identity between teacher and student**: `local` (`llama-server`) and `deepseek` (`DeepSeek-V4.1-Flash`) run through the exact same PydanticAI agent and tool schemas.
3. **Hard parameter & read-only enforcement** via Pydantic types (`Field(ge=3, le=10)`, whitelisted enums) with automatic structured validation retry.
4. **Clean, minimal local-only toolset (8 tools)** ready to run immediately without waiting for unarrived external hardware (ESP32 / camera), while keeping the architecture cleanly extensible.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Cleanly delete old `n12_agent/*.py` and rebuild a minimal 4-layer PydanticAI agent.
- Support 3 backends through one unified interface:
  - `local`: Orin CUDA `llama-server` (`http://127.0.0.1:8080/v1`)
  - `deepseek`: DeepSeek OpenAI-compatible API (`https://api.deepseek.com/v1`, default `deepseek-chat` / `deepseek-v4.1-flash`, configured via `DEEPSEEK_API_KEY` and `--model`)
  - `demo` / `test`: deterministic offline test model for zero-cost unit testing
- Support 3 controlled profiles:
  - `base`: minimal system prompt (~150–200 tokens) + tool schemas
  - `prompt`: full diagnostic rules + few-shot examples (used for Prompt baseline & DeepSeek teacher distillation)
  - `lora`: identical short prompt to `base` (with LoRA-merged GGUF served on `local`)
- Provide **8 pure local read-only Jetson tools** (no `sudo`, no mutating actions):
  1. `get_service_health()`
  2. `get_process_memory_history(samples: int = 5)` (`3 <= samples <= 10`)
  3. `get_process_cpu_history(samples: int = 5)` (`3 <= samples <= 10`)
  4. `get_gpu_and_power()`
  5. `get_jetson_status()`
  6. `get_top_processes(by: Literal["cpu", "rss"] = "cpu", limit: int = 5)` (`1 <= limit <= 10`)
  7. `get_service_logs_tail(lines: int = 20)` (`10 <= lines <= 50`)
  8. `collect_service_diagnostics(checks: list[CheckName])` (composite tool to cut multi-turn LLM calls)
- Complete `ReplayTelemetry` covering all 6 scenarios (`healthy`, `memory_growth`, `service_unresponsive`, `high_load`, `thermal_warning`, `info`) plus arbitrary snapshot-dict injection for **same-prompt multi-observation replay**.
- Provide a TinyAgent-inspired distillation & SFT export pipeline (`DeepSeek + prompt` -> rule-based validator -> replace long prompt with short `base` prompt -> Unsloth LoRA JSONL for ~1,500–2,500 trajectories).
- Update project execution docs (`docs/N12_复合工具数据集设计.md`, `README.md`) to reflect the 8 local tools, PydanticAI architecture, DeepSeek distillation flow, and mark ESP32/camera as future hardware extensions.

### Non-Goals
- Do **not** implement ESP32 or USB/CSI camera hardware drivers in this phase (hardware not yet available).
- Do **not** install PyTorch, vLLM, FAISS, or vector memory stores on Jetson Orin.
- Do **not** implement write/mutating operations (restart, kill, config edit, cache drop, `nvpmodel` write).
- Do **not** generate TinyAgent-scale 40k–80k datasets (overkill for 8 tools and balloons workstation training energy, hurting payback).

### Anti-Goals
- **No black-box prompt rewriting** (e.g., hidden prompt compressors or extra router LLM calls) inside the core experiment loop, as it confounds `Base` vs `Prompt` vs `LoRA` energy attribution.
- **No CodeAgent execution** for 1.7B SLMs due to read-only sandbox risk and retry-energy penalties.
- **No train/test leakage**: rewrites and overlapping windows of the same fault run must stay in the same `group_id` split.

---

## 3. Constraints

- **Python:** `>=3.10` (Jetson Orin runs Python 3.12.3).
- **Jetson Dependencies:** Only `pydantic-ai-slim[openai]` (and `pytest` in dev extras). Zero PyTorch/Transformers/vLLM dependencies on Jetson.
- **Read-Only Security:** Zero `sudo` calls, zero filesystem writes outside explicit `--log` / `--output` paths, zero process signals or service restarts.
- **Strict Parameter Bounds:**
  - `samples`: `int`, `3 <= samples <= 10`, default `5`
  - `top_processes.limit`: `int`, `1 <= limit <= 10`, default `5`
  - `service_logs_tail.lines`: `int`, `10 <= lines <= 50`, default `20`
  - `collect_service_diagnostics.checks`: non-empty list of valid atomic check names (deduplicated, preserving order)
- **Energy Experiment Parity:** `prompt_text("lora", model)` MUST be byte-for-byte identical to `prompt_text("base", model)`. Every run record logs `prompt_tokens`, `completion_tokens`, `elapsed_ms`, `tool_calls`, `retries`, `system_prompt_sha256`, and `events`.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **1. Clean Rewrite with PydanticAI (Selected)** | Delete old `n12_agent/` and rebuild a minimal 4-layer PydanticAI agent with `OpenAIProvider` (`local` + `deepseek`), `JetsonDeps` injection, strict `Field` validation, and `collect_service_diagnostics` composite tool. | Zero heavy deps on Jetson; native tool calling & validation retries; 100% teacher/student protocol parity; strict prompt length control for energy payback. | **Selected** |
| **2. Keep & Patch Old `n12_agent`** | Add DeepSeek client and 2 tools onto the existing hand-rolled JSON parser in `agent.py`. | Growing technical debt; hand-rolled JSON parsing & retry logic duplicates PydanticAI; harder to extend cleanly to 15+ tools later. | Rejected (user requested clean rewrite) |
| **3. `effGen` as Main Framework** | Use ICML 2026 `effGen` with dynamic prompt compression & complexity routing. | Dynamic prompt mutation confounds Base/Prompt/LoRA energy attribution and risks train/inference prompt mismatch. Better used later as an optional zero-shot baseline comparison. | Deferred to optional baseline |
| **4. `smolagents` CodeAgent** | Let 1.7B SLM emit Python code to call tools and branch. | Violates minimal read-only safety simplicity; higher code syntax error rate on 1.7B increases retry energy penalty. Composite tool already captures multi-check energy savings safely. | Rejected |

---

## 5. Architecture & Module Layout

```text
n12_agent/
├── __init__.py      # Public exports
├── schemas.py       # Pydantic models: DiagnosisStatus, ActionCode, CheckName, DiagnosisOutput, RunRecord
├── telemetry.py     # Telemetry Protocol, ReplayTelemetry (6 scenarios + custom snapshot), JetsonTelemetry (7 atomic probes + composite)
├── prompts.py       # Strict base / prompt / lora system prompts (lora == base)
├── backends.py      # PydanticAI model builder: local (llama-server), deepseek (API), test (offline)
├── agent.py         # JetsonDeps, PydanticAI Agent with 8 strongly-typed tools, run_diagnostic()
├── distill.py       # DeepSeek trajectory collector, TinyAgent-style rule validator, long->short prompt SFT exporter
└── __main__.py      # CLI: single run, interactive --chat, batch distill
```

### Key Design Details

1. **Tool Registration & Composite Tool:**
   - 7 atomic read-only tools + 1 composite tool (`collect_service_diagnostics`) that invokes any subset of `("service_health", "process_memory", "process_cpu", "gpu_and_power", "jetson_status", "top_processes", "service_logs")` in one model turn and returns per-check `{ok, data, error}`.
   - Evidence IDs (`E001`, `E002`, ...) are tracked inside `JetsonDeps` during each run so every tool call is traceable and validated against `DiagnosisOutput.evidence_ids`.

2. **Output Structure (`DiagnosisOutput`):**
   - Unified structured final output for both direct replies (`outcome="replied"`, `status="info"`, `evidence_ids=[]`) and evidence-backed diagnoses (`outcome="answered"|"unresolved"`), enforced via Pydantic validation:
     - `status`: `healthy | memory_growth | service_unresponsive | high_load | thermal_warning | info | unresolved`
     - `action_code`: `none | inspect_service | inspect_memory | inspect_hardware | collect_more_data`
     - `evidence_ids`: `list[str]` (must be subset of successful evidence IDs collected in this run; non-empty when tools were called and `status != "unresolved"`)
     - `summary`: non-empty concise conclusion grounded in observations

3. **TinyAgent-Inspired Distillation & Short-Prompt LoRA Pipeline:**
   - **Teacher:** `DeepSeek-V4.1-Flash` (via `--backend deepseek --profile prompt`), using fixed system prompt prefix for maximum Context Cache hit rate (~$0.6 Off-Peak for 2,000 valid trajectories).
   - **Validation Gate (adapted from TinyAgent `parsed_output` filtering):** Drop any trajectory with invalid JSON, tool errors not handled as `unresolved`, out-of-range arguments, fabricated `evidence_ids`, or conclusion contradicting the replay snapshot's ground-truth status.
   - **Prompt Compression for SFT Export:** Rewrite the validated trajectory's `system` message from the long `prompt` template to the short `base` template, preserving all `user`, `assistant` (`tool_calls`), `tool` (`observations`), and final `assistant` turns.
   - **Data Split:** Group by `group_id` (`70% train / 15% val / 15% test`), ensuring same-prompt multi-observation replay pairs appear in both train and test without leaking prompts across splits.
   - **Student LoRA Target:** `Qwen3-1.7B` (Unsloth LoRA `r=16`, `2–3 epochs`, export `Q4_K_M` GGUF to Orin CUDA `llama-server`), compared directly against `Qwen3-4B-Instruct-2507` (and `Qwen3-1.7B` Base/Prompt).

---

## 6. Left to the Builder

- Exact regex/keyword filters for `get_service_logs_tail` (read last N lines from configured `log_path` with graceful `ToolUnavailable` when unset or missing).
- Exact synthetic numeric profiles for `high_load`, `thermal_warning`, and `info` in `ReplayTelemetry` (consistent with `SCENARIOS` and realistic Jetson Orin ranges).
- Exact CLI formatting helpers for `--pretty` and `--chat`.
