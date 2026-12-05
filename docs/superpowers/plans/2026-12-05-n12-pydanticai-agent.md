# N12 PydanticAI Jetson Agent & DeepSeek Distillation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Delete the legacy `n12_agent` code and rebuild a minimal, strongly typed PydanticAI read-only diagnostic agent with 8 local Jetson tools, dual `local`/`deepseek` backends, a TinyAgent-inspired short-prompt LoRA distillation pipeline, and synced execution docs.

**Architecture:** Four cleanly separated layers inside `n12_agent/`: (1) Pydantic schemas & strict prompt profiles (`schemas.py`, `prompts.py`), (2) read-only telemetry probes for live Jetson and full-scenario/snapshot replay (`telemetry.py`), (3) PydanticAI model factory & 8-tool agent with `JetsonDeps` injection (`backends.py`, `agent.py`), and (4) TinyAgent-style DeepSeek distillation validator/SFT exporter + CLI (`distill.py`, `__main__.py`).

**Tech Stack:** Python `>=3.10`, `pydantic-ai-slim[openai]`, `pydantic>=2`, `pytest`, OpenAI-compatible HTTP endpoints (`llama-server` on Orin + DeepSeek API).

**Spec:** `docs/superpowers/specs/2026-12-05-n12-pydanticai-lora-design.md`

## Global Constraints

- Python `>=3.10`; Jetson runtime dependencies MUST stay minimal (`pydantic-ai-slim[openai]` only; zero `torch`/`vllm`/`transformers`/`faiss`).
- Strictly read-only on Jetson: zero `sudo`, zero process signals, zero mutating system commands, zero filesystem writes outside explicit `--log`/`--output` paths.
- Parameter bounds enforced at schema level: `samples` in `3..10` (default `5`), `top_processes.limit` in `1..10` (default `5`), `service_logs_tail.lines` in `10..50` (default `20`), `collect_service_diagnostics.checks` non-empty valid check names.
- Energy experiment parity: `build_system_prompt("lora", model)` MUST be byte-for-byte identical to `build_system_prompt("base", model)`.
- Every `RunRecord` MUST record `prompt_tokens`, `completion_tokens`, `elapsed_ms`, `tool_calls`, `retries`, `system_prompt_sha256`, `outcome`, `path`, `diagnosis`, and `events`.

## Review Focus

1. **Fabricated or stale `evidence_ids`:** If a model cites an evidence ID (e.g. `"E999"`) not returned by a successful tool call in the current run, validation MUST reject it (and trigger retry or fail cleanly) rather than accepting an ungrounded diagnosis. (Pinned in Task 4)
2. **Duplicate or invalid checks in `collect_service_diagnostics`:** Passing `checks=[]` or an unknown check name MUST raise a Pydantic validation error; passing duplicate valid checks (e.g. `["service_health", "service_health"]`) MUST deduplicate while preserving order so a probe is not run twice. (Pinned in Task 2)
3. **Missing `DEEPSEEK_API_KEY` or unconfigured `log_path`/`pid`/`health_port`:** Calling `--backend deepseek` without `DEEPSEEK_API_KEY` MUST raise a clear `ValueError` before any network call; calling live Jetson probes without `pid`/`health_port`/`log_path` MUST return `{ok: False, error: ...}` via `ToolUnavailable` without crashing the agent loop. (Pinned in Task 2 & Task 3)
4. **Same-prompt multi-observation replay isolation:** Two runs with the same prompt but different custom snapshot dicts injected into `ReplayTelemetry` MUST return their respective snapshot data without cross-run state leakage. (Pinned in Task 2)
5. **Distillation prompt compression & dirty-trace filtering:** `export_sft_record()` MUST drop trajectories whose final status contradicts `expected_status` or that have invalid `evidence_ids`, and MUST replace the long `prompt` system message with the exact short `base` system message while keeping all tool calls and observations intact. (Pinned in Task 5)

---

### Task 1: Replace Dependencies & Build Schemas + Prompt Profiles

**Files:**
- Delete: `n12_agent/agent.py`, `n12_agent/models.py`, `n12_agent/tools.py`, `n12_agent/__main__.py`
- Modify: `pyproject.toml`
- Create: `n12_agent/__init__.py`
- Create: `n12_agent/schemas.py`
- Create: `n12_agent/prompts.py`
- Test: `tests/test_schemas_and_prompts.py`

**Interfaces:**
- Consumes: none (foundation task)
- Produces:
  - `n12_agent.schemas`: `Profile`, `DiagnosisStatus`, `ActionCode`, `CheckName`, `CHECK_NAMES`, `SCENARIOS`, `ToolObservation`, `DiagnosisOutput`, `RunRecord`, `validate_diagnosis_evidence(diagnosis: DiagnosisOutput, available_evidence_ids: set[str], tool_calls: int) -> None`
  - `n12_agent.prompts`: `PROFILES`, `build_system_prompt(profile: Profile, model_name: str) -> str`

- [ ] **Step 1: Delete legacy `n12_agent` modules and update `pyproject.toml`**

Remove legacy `n12_agent/{agent,models,tools,__main__}.py`. Update `pyproject.toml` so `dependencies = ["pydantic-ai-slim[openai]>=0.1.0"]` and `[dependency-groups]` (or `[project.optional-dependencies]`) `dev = ["pytest>=8.0"]`.

- [ ] **Step 2: Write the failing test**

Create `tests/test_schemas_and_prompts.py`:
```python
import pytest
from pydantic import ValidationError
from n12_agent.prompts import PROFILES, build_system_prompt
from n12_agent.schemas import (
    CHECK_NAMES,
    DiagnosisOutput,
    validate_diagnosis_evidence,
)

def test_lora_and_base_prompts_are_identical():
    assert PROFILES == ("base", "prompt", "lora")
    base = build_system_prompt("base", "Qwen3-1.7B")
    lora = build_system_prompt("lora", "Qwen3-1.7B")
    prompt = build_system_prompt("prompt", "Qwen3-1.7B")
    assert base == lora
    assert len(prompt) > len(base) * 2

def test_diagnosis_output_rejects_empty_summary_and_bad_evidence():
    with pytest.raises(ValidationError):
        DiagnosisOutput(status="healthy", action_code="none", evidence_ids=["E001"], summary="   ")
    diag = DiagnosisOutput(status="memory_growth", action_code="inspect_memory", evidence_ids=["E999"], summary="RSS rising")
    with pytest.raises(ValueError, match="evidence_ids"):
        validate_diagnosis_evidence(diag, {"E001"}, tool_calls=1)

def test_check_names_cover_all_seven_atomic_checks():
    assert set(CHECK_NAMES) == {
        "service_health", "process_memory", "process_cpu",
        "gpu_and_power", "jetson_status", "top_processes", "service_logs",
    }
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_schemas_and_prompts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'n12_agent.prompts'`

- [ ] **Step 4: Implement `n12_agent/schemas.py`, `n12_agent/prompts.py`, and `n12_agent/__init__.py`**

- In `n12_agent/schemas.py`, define `Profile`, `DiagnosisStatus`, `ActionCode`, `CheckName`, `CHECK_NAMES`, `SCENARIOS`, `ToolObservation`, `DiagnosisOutput` (with non-empty trimmed `summary` validator), `RunRecord`, and `validate_diagnosis_evidence(...)` (allows empty `evidence_ids` only when `tool_calls == 0` with `status == "info"` for direct replies or when `status == "unresolved"`).
- In `n12_agent/prompts.py`, define `PROFILES = ("base", "prompt", "lora")` and `build_system_prompt(profile: Profile, model_name: str) -> str`:
  - `base` and `lora` return the exact same concise (~150–200 token) read-only role + evidence grounding + boundary contract.
  - `prompt` appends detailed status/action definitions, 3-layer triage strategy, anti-bias rule, composite-tool preference, and 2 concise few-shot examples.

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_schemas_and_prompts.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml n12_agent/__init__.py n12_agent/schemas.py n12_agent/prompts.py tests/test_schemas_and_prompts.py
git commit -m "feat: scaffold PydanticAI schemas and controlled Base/Prompt/LoRA prompts"
```

---

### Task 2: Implement 8 Local Read-Only Tools Telemetry & Full-Scenario Replay

**Files:**
- Create: `n12_agent/telemetry.py`
- Test: `tests/test_telemetry.py`

**Interfaces:**
- Consumes: `n12_agent.schemas.CheckName`, `n12_agent.schemas.CHECK_NAMES`, `n12_agent.schemas.SCENARIOS`
- Produces:
  - `n12_agent.telemetry.ToolUnavailable(Exception)`
  - `n12_agent.telemetry.Telemetry(Protocol)` with methods: `get_service_health()`, `get_process_memory_history(samples: int = 5)`, `get_process_cpu_history(samples: int = 5)`, `get_gpu_and_power()`, `get_jetson_status()`, `get_top_processes(by: Literal["cpu", "rss"] = "cpu", limit: int = 5)`, `get_service_logs_tail(lines: int = 20)`
  - `n12_agent.telemetry.ReplayTelemetry(scenario: str = "healthy", snapshot: dict[str, Any] | None = None)`
  - `n12_agent.telemetry.JetsonTelemetry(pid: int | None = None, health_port: int | None = None, health_path: str = "/health", log_path: Path | None = None)`
  - `n12_agent.telemetry.run_composite_checks(telemetry: Telemetry, checks: list[CheckName]) -> dict[str, Any]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_telemetry.py`:
```python
import pytest
from n12_agent.telemetry import JetsonTelemetry, ReplayTelemetry, ToolUnavailable, run_composite_checks

def test_replay_covers_all_six_scenarios():
    high_load = ReplayTelemetry("high_load")
    assert high_load.get_gpu_and_power()["gpu_load_percent"] >= 85.0
    assert high_load.get_process_cpu_history(3)["cpu_percent"][0] >= 80.0
    thermal = ReplayTelemetry("thermal_warning")
    assert thermal.get_jetson_status()["temperatures_c"]["gpu-thermal"] >= 80.0
    unresp = ReplayTelemetry("service_unresponsive")
    assert unresp.get_service_health()["state"] == "unavailable"
    assert len(unresp.get_service_logs_tail(10)["lines"]) > 0

def test_replay_custom_snapshot_isolation():
    r1 = ReplayTelemetry("info", snapshot={"get_jetson_status": {"temperatures_c": {"gpu-thermal": 42.0}}})
    r2 = ReplayTelemetry("info", snapshot={"get_jetson_status": {"temperatures_c": {"gpu-thermal": 86.5}}})
    assert r1.get_jetson_status()["temperatures_c"]["gpu-thermal"] == 42.0
    assert r2.get_jetson_status()["temperatures_c"]["gpu-thermal"] == 86.5

def test_composite_deduplicates_preserving_order_and_rejects_empty():
    tel = ReplayTelemetry("healthy")
    out = run_composite_checks(tel, ["service_health", "gpu_and_power", "service_health"])
    assert list(out["checks"].keys()) == ["service_health", "gpu_and_power"]
    assert all(v["ok"] for v in out["checks"].values())
    with pytest.raises(ValueError, match="non-empty"):
        run_composite_checks(tel, [])

def test_live_jetson_telemetry_unconfigured_raises_tool_unavailable():
    live = JetsonTelemetry(pid=None, health_port=None, log_path=None)
    with pytest.raises(ToolUnavailable):
        live.get_service_health()
    with pytest.raises(ToolUnavailable):
        live.get_process_memory_history(5)
    with pytest.raises(ToolUnavailable):
        live.get_service_logs_tail(20)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_telemetry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'n12_agent.telemetry'`

- [ ] **Step 3: Implement `n12_agent/telemetry.py`**

- Implement `ReplayTelemetry` supporting all 6 `SCENARIOS` (`healthy`, `memory_growth`, `service_unresponsive`, `high_load`, `thermal_warning`, `info`) and optional `snapshot` dict overrides (deep-copied per call so runs cannot mutate shared state).
- Implement `JetsonTelemetry` with all 7 read-only Linux/Jetson probes (no `sudo`):
  - `get_service_health`, `get_process_memory_history`, `get_process_cpu_history`, `get_gpu_and_power`, `get_jetson_status` (cleanly refactored from prior Jetson sysfs/`/proc` logic).
  - `get_top_processes(by="cpu"|"rss", limit=5)`: reads `ps -eo pid,comm,pcpu,rss --no-headers` (read-only), sorts descending by requested metric, returns top `limit` entries.
  - `get_service_logs_tail(lines=20)`: reads last `lines` from `self.log_path` (raising `ToolUnavailable` if unset or missing; filters/annotates error/warn line count).
- Implement `run_composite_checks(telemetry, checks)`: validates non-empty list, deduplicates preserving order, maps each check name to its atomic telemetry method, returns `{"checks": {check: {"ok": bool, ...}}}`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_telemetry.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n12_agent/telemetry.py tests/test_telemetry.py
git commit -m "feat: add 8-tool Jetson read-only telemetry and full-scenario replay"
```

---

### Task 3: Implement Unified Backends (`local` + `deepseek` + `test`)

**Files:**
- Create: `n12_agent/backends.py`
- Test: `tests/test_backends.py`

**Interfaces:**
- Consumes: `pydantic_ai.models.openai.OpenAIChatModel`, `pydantic_ai.providers.openai.OpenAIProvider`, `pydantic_ai.models.test.TestModel`
- Produces:
  - `n12_agent.backends.BackendKind = Literal["local", "deepseek", "test"]`
  - `n12_agent.backends.DEFAULT_LOCAL_MODEL = "Qwen3-4B-Instruct-2507"`
  - `n12_agent.backends.DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"`
  - `n12_agent.backends.DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"`
  - `n12_agent.backends.build_model(backend: BackendKind, model_name: str | None = None, local_port: int = 8080, api_key: str | None = None, base_url: str | None = None) -> tuple[Any, str]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_backends.py`:
```python
import pytest
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from n12_agent.backends import build_model

def test_local_backend_targets_loopback_llama_server():
    model, resolved_name = build_model("local", model_name="Qwen3-1.7B", local_port=8080)
    assert isinstance(model, OpenAIChatModel)
    assert resolved_name == "Qwen3-1.7B"

def test_deepseek_backend_requires_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        build_model("deepseek")
    model, resolved_name = build_model("deepseek", model_name="deepseek-v4.1-flash", api_key="sk-test")
    assert isinstance(model, OpenAIChatModel)
    assert resolved_name == "deepseek-v4.1-flash"

def test_offline_test_backend_returns_test_model():
    model, resolved_name = build_model("test")
    assert isinstance(model, TestModel)
    assert resolved_name == "test-model"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_backends.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'n12_agent.backends'`

- [ ] **Step 3: Implement `n12_agent/backends.py`**

Implement `build_model(...)` supporting:
- `"local"`: `OpenAIChatModel(name, provider=OpenAIProvider(base_url=base_url or f"http://127.0.0.1:{local_port}/v1", api_key=api_key or "local"))`
- `"deepseek"`: reads `api_key or os.getenv("DEEPSEEK_API_KEY")`, raises `ValueError("DEEPSEEK_API_KEY is required for deepseek backend")` if empty, returns `OpenAIChatModel(name, provider=OpenAIProvider(base_url=base_url or os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL), api_key=resolved_key))`
- `"test"`: returns `(TestModel(), "test-model")`

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_backends.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n12_agent/backends.py tests/test_backends.py
git commit -m "feat: add unified local llama-server, DeepSeek API, and test backends"
```

---

### Task 4: Implement PydanticAI 8-Tool Diagnostic Agent & Evidence Validation

**Files:**
- Create: `n12_agent/agent.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `n12_agent.schemas.*`, `n12_agent.prompts.build_system_prompt`, `n12_agent.telemetry.*`
- Produces:
  - `n12_agent.agent.JetsonDeps` (holds `telemetry: Telemetry`, `observations: list[ToolObservation]`, `next_evidence_id() -> str`)
  - `n12_agent.agent.create_agent(model: Any, model_name: str, profile: Profile, retries: int = 2) -> Agent[JetsonDeps, DiagnosisOutput]`
  - `n12_agent.agent.run_diagnostic(question: str, model: Any, model_name: str, telemetry: Telemetry, profile: Profile = "prompt", case_id: str | None = None, backend: str = "local", max_retries: int = 2) -> RunRecord`

- [ ] **Step 1: Write the failing test**

Create `tests/test_agent.py`:
```python
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from n12_agent.agent import run_diagnostic
from n12_agent.telemetry import ReplayTelemetry

def test_agent_executes_tool_and_validates_evidence_ids():
    calls = {"n": 0}
    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 5})])
        if calls["n"] == 2:
            # Fabricated evidence ID must trigger PydanticAI ModelRetry
            return ModelResponse(parts=[ToolCallPart("final_result", {
                "status": "memory_growth", "action_code": "inspect_memory",
                "evidence_ids": ["E999"], "summary": "RSS rising",
            })])
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "status": "memory_growth", "action_code": "inspect_memory",
            "evidence_ids": ["E001"], "summary": "RSS rose steadily across 5 samples.",
        })])

    record = run_diagnostic(
        question="看看进程内存趋势",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("memory_growth"),
        profile="base",
        backend="test",
    )
    assert record.outcome == "answered"
    assert record.diagnosis is not None
    assert record.diagnosis.status == "memory_growth"
    assert record.diagnosis.evidence_ids == ["E001"]
    assert record.tool_calls == 1
    assert calls["n"] == 3

def test_agent_rejects_out_of_range_samples_and_retries():
    calls = {"n": 0}
    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 15})])
        if calls["n"] == 2:
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 10})])
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "status": "healthy", "action_code": "none",
            "evidence_ids": ["E001"], "summary": "RSS stable over 10 samples.",
        })])

    record = run_diagnostic(
        question="采 15 次 RSS",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("healthy"),
        profile="base",
        backend="test",
    )
    assert record.outcome == "answered"
    assert record.path[0]["arguments"]["samples"] == 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'n12_agent.agent'`

- [ ] **Step 3: Implement `n12_agent/agent.py`**

- Define `JetsonDeps` dataclass holding `telemetry: Telemetry` and `observations: list[ToolObservation]`.
- In `create_agent(...)`, construct `Agent(model=model, deps_type=JetsonDeps, output_type=DiagnosisOutput, system_prompt=build_system_prompt(profile, model_name), retries=retries)`.
- Register all 8 tools via `@agent.tool` with strict `Annotated[..., Field(...)]` constraints (`samples: Annotated[int, Field(ge=3, le=10)] = 5`, `limit: Annotated[int, Field(ge=1, le=10)] = 5`, `lines: Annotated[int, Field(ge=10, le=50)] = 20`, `checks: Annotated[list[CheckName], Field(min_length=1)]`). Each tool records a `ToolObservation` with sequential `evidence_id` (`E001`, `E002`, ...) and catches `ToolUnavailable`/`OSError` into `{ok: False, error: ...}`.
- Add `@agent.output_validator` calling `validate_diagnosis_evidence(...)` and raising `ModelRetry(str(exc))` on invalid/fabricated `evidence_ids`.
- Implement `run_diagnostic(...)` timing the run, extracting `usage` (`prompt_tokens`, `completion_tokens`), `all_messages_json()` / normalized `events`, and returning a `RunRecord`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_agent.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n12_agent/agent.py tests/test_agent.py
git commit -m "feat: implement PydanticAI 8-tool diagnostic agent with evidence validation"
```

---

### Task 5: Implement TinyAgent-Style DeepSeek Distillation Validator & SFT Exporter

**Files:**
- Create: `n12_agent/distill.py`
- Test: `tests/test_distill.py`

**Interfaces:**
- Consumes: `n12_agent.schemas.RunRecord`, `n12_agent.prompts.build_system_prompt`, `n12_agent.agent.run_diagnostic`, `n12_agent.telemetry.ReplayTelemetry`
- Produces:
  - `n12_agent.distill.validate_distill_record(record: RunRecord, expected_status: str | None = None, required_tools: list[str] | None = None) -> tuple[bool, str]`
  - `n12_agent.distill.export_sft_record(record: RunRecord, student_model_name: str = "Qwen3-1.7B") -> dict[str, Any]`
  - `n12_agent.distill.distill_cases(cases: list[dict[str, Any]], model: Any, model_name: str, output_jsonl: Path, student_model_name: str = "Qwen3-1.7B") -> dict[str, int]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_distill.py`:
```python
from n12_agent.distill import export_sft_record, validate_distill_record
from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import DiagnosisOutput, RunRecord

def _sample_record(status: str = "memory_growth") -> RunRecord:
    return RunRecord(
        run_id="r1", case_id="c1", profile="prompt", backend="deepseek",
        model="deepseek-v4.1-flash", telemetry_source="synthetic_replay",
        system_prompt_sha256="abc", question="进程内存还涨不涨？",
        elapsed_ms=500.0, prompt_tokens=900, completion_tokens=120,
        tool_calls=1, retries=0, outcome="answered",
        path=[{"step": 1, "tool": "get_process_memory_history", "arguments": {"samples": 5}, "evidence_id": "E001", "ok": True}],
        diagnosis=DiagnosisOutput(status=status, action_code="inspect_memory", evidence_ids=["E001"], summary="RSS rising."),
        events=[
            {"role": "system", "content": build_system_prompt("prompt", "deepseek-v4.1-flash")},
            {"role": "user", "content": "进程内存还涨不涨？"},
            {"role": "assistant", "content": '{"status":"memory_growth"}'},
        ],
    )

def test_validate_distill_record_rejects_status_mismatch():
    ok, reason = validate_distill_record(_sample_record("healthy"), expected_status="memory_growth")
    assert not ok and "status" in reason
    ok2, _ = validate_distill_record(_sample_record("memory_growth"), expected_status="memory_growth")
    assert ok2

def test_export_sft_replaces_long_prompt_with_short_base_prompt():
    sft = export_sft_record(_sample_record(), student_model_name="Qwen3-1.7B")
    assert sft["messages"][0]["role"] == "system"
    assert sft["messages"][0]["content"] == build_system_prompt("base", "Qwen3-1.7B")
    assert sft["messages"][1]["content"] == "进程内存还涨不涨？"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_distill.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'n12_agent.distill'`

- [ ] **Step 3: Implement `n12_agent/distill.py`**

- `validate_distill_record(...)`: checks `record.outcome in ("answered", "replied", "unresolved")`, `record.failure is None`, matches `expected_status` when provided, verifies all `required_tools` (or equivalent composite sub-checks) were called, and confirms `evidence_ids` are valid.
- `export_sft_record(...)`: deep-copies `record.events`, replaces the leading `system` message with `build_system_prompt("base", student_model_name)` (short prompt compression for LoRA energy payback), and returns `{"case_id", "group_id", "teacher_model", "student_model", "messages", "parsed_tools"}` (TinyAgent-style structured metadata).
- `distill_cases(...)`: runs `run_diagnostic(..., profile="prompt")` for each case's replay snapshot, validates via `validate_distill_record`, appends accepted SFT records to `output_jsonl`, and returns `{"total", "accepted", "rejected"}`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_distill.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n12_agent/distill.py tests/test_distill.py
git commit -m "feat: add TinyAgent-inspired DeepSeek distillation validator and SFT exporter"
```

---

### Task 6: Implement CLI & Sync Execution Documentation

**Files:**
- Create: `n12_agent/__main__.py`
- Modify: `docs/N12_复合工具数据集设计.md`
- Modify: `README.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `n12_agent.backends.build_model`, `n12_agent.agent.run_diagnostic`, `n12_agent.telemetry.{JetsonTelemetry, ReplayTelemetry}`, `n12_agent.distill.distill_cases`
- Produces: CLI `python -m n12_agent` supporting `--backend {local,deepseek,test}`, `--profile {base,prompt,lora}`, `--telemetry {replay,jetson}`, `--scenario`, `--pid`, `--health-port`, `--log-path`, `--chat`, `--pretty`, `--log`, and `--distill-input` / `--distill-output`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_cli.py`:
```python
import json
import subprocess
import sys

def test_cli_single_run_with_test_backend():
    proc = subprocess.run(
        [sys.executable, "-m", "n12_agent", "检查服务健康", "--backend", "test", "--telemetry", "replay", "--scenario", "healthy", "--profile", "base"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["profile"] == "base"
    assert data["backend"] == "test"
    assert "elapsed_ms" in data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL because `n12_agent/__main__.py` does not exist yet

- [ ] **Step 3: Implement `n12_agent/__main__.py` and update `docs/N12_复合工具数据集设计.md` + `README.md`**

- Implement clean CLI in `n12_agent/__main__.py` supporting single-shot diagnosis, interactive `--chat`, and `--distill-input` batch DeepSeek distillation.
- Update `docs/N12_复合工具数据集设计.md` and `README.md`:
  - Sync the 8 pure local Jetson read-only tools table (marking ESP32 and USB/CSI camera under "Future Hardware Extensions").
  - Document the PydanticAI 4-layer architecture, `local` vs `deepseek` backends, and the TinyAgent-inspired DeepSeek-V4.1-Flash (~2,000 cases) -> short-prompt `Qwen3-1.7B` LoRA pipeline.

- [ ] **Step 4: Run full test suite**

Run: `uv run pytest -v`
Expected: All tests across `tests/test_*.py` PASS

- [ ] **Step 5: Commit**

```bash
git add n12_agent/__main__.py tests/test_cli.py docs/N12_复合工具数据集设计.md README.md
git commit -m "feat: add PydanticAI CLI and sync 8-tool execution docs"
```
