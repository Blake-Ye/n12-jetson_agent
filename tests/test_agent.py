"""Tests for the PydanticAI 8-tool diagnostic agent and evidence validation."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from n12_agent.agent import JetsonDeps, _normalize_events, create_agent, run_diagnostic
from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import ToolObservation
from n12_agent.telemetry import ReplayTelemetry


def test_agent_executes_tool_and_validates_evidence_ids():
    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 5})])
        if calls["n"] == 2:
            # Fabricated evidence ID must trigger PydanticAI ModelRetry
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        {
                            "status": "memory_growth",
                            "action_code": "inspect_memory",
                            "evidence_ids": ["E999"],
                            "summary": "RSS rising",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "memory_growth",
                        "action_code": "inspect_memory",
                        "evidence_ids": ["E001"],
                        "summary": "RSS rose steadily across 5 samples.",
                    },
                )
            ]
        )

    record = run_diagnostic(
        question="Check the process memory trend.",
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
    assert record.retries == 1
    assert calls["n"] == 3


def test_agent_rejects_out_of_range_samples_and_retries():
    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 15})])
        if calls["n"] == 2:
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 10})])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "healthy",
                        "action_code": "none",
                        "evidence_ids": ["E001"],
                        "summary": "RSS stable over 10 samples.",
                    },
                )
            ]
        )

    record = run_diagnostic(
        question="Sample RSS 15 times.",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("healthy"),
        profile="base",
        backend="test",
    )
    assert record.outcome == "answered"
    assert record.path[0]["arguments"]["samples"] == 10
    assert record.retries == 1


def test_agent_registers_all_eight_read_only_tools():
    seen_tools: set[str] = set()

    def inspect_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.update(t.name for t in info.function_tools)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "info",
                        "action_code": "none",
                        "evidence_ids": [],
                        "summary": "Read-only diagnostic agent ready.",
                    },
                )
            ]
        )

    record = run_diagnostic(
        question="What can you do?",
        model=FunctionModel(inspect_tools),
        model_name="fake",
        telemetry=ReplayTelemetry("info"),
        profile="prompt",
        case_id="info-001",
        backend="test",
    )
    expected_tools = {
        "get_service_health",
        "get_process_memory_history",
        "get_process_cpu_history",
        "get_gpu_and_power",
        "get_jetson_status",
        "get_top_processes",
        "get_service_logs_tail",
        "collect_service_diagnostics",
    }
    assert seen_tools == expected_tools
    assert record.outcome == "replied"
    assert record.tool_calls == 0
    assert record.case_id == "info-001"
    expected_prompt = build_system_prompt("prompt", "fake")
    assert record.system_prompt_sha256 == hashlib.sha256(expected_prompt.encode("utf-8")).hexdigest()
    assert record.events[0] == {"role": "system", "content": expected_prompt}
    assert record.events[1] == {"role": "user", "content": "What can you do?"}
    assert record.events[-1]["role"] == "assistant"


def test_agent_handles_unavailable_tool_gracefully_as_unresolved():
    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("get_service_logs_tail", {"lines": 20})])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "unresolved",
                        "action_code": "collect_more_data",
                        "evidence_ids": [],
                        "summary": "Service logs are unavailable on this host.",
                    },
                )
            ]
        )

    telemetry = ReplayTelemetry(
        scenario="healthy",
        snapshot={"service_logs": {"ok": False, "error": "Service log path is unconfigured"}},
    )
    record = run_diagnostic(
        question="Check the last 20 lines of the service log.",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=telemetry,
        profile="prompt",
        backend="test",
    )
    assert record.outcome == "unresolved"
    assert record.tool_calls == 1
    assert len(record.observations) == 1
    assert record.observations[0].ok is False
    assert record.observations[0].evidence_id == "E001"
    assert "unconfigured" in (record.observations[0].error or "")


def test_agent_executes_composite_tool_and_records_normalized_events():
    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "collect_service_diagnostics",
                        {"checks": ["service_health", "gpu_and_power", "jetson_status"]},
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "thermal_warning",
                        "action_code": "inspect_hardware",
                        "evidence_ids": ["E001"],
                        "summary": "GPU thermal zone reached 85.2C while service remained healthy.",
                    },
                )
            ]
        )

    record = run_diagnostic(
        question="Check service health, GPU power, and board temperatures.",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("thermal_warning"),
        profile="prompt",
        backend="test",
    )
    assert record.outcome == "answered"
    assert record.tool_calls == 1
    assert record.diagnosis is not None
    assert record.diagnosis.status == "thermal_warning"
    assert record.observations[0].tool == "collect_service_diagnostics"
    assert record.observations[0].ok is True
    assert set(record.observations[0].data["checks"].keys()) == {
        "service_health",
        "gpu_and_power",
        "jetson_status",
    }
    roles = [event["role"] for event in record.events]
    assert roles[0] == "system"
    assert "user" in roles
    assert "tool" in roles
    assert roles[-1] == "assistant"
    assert record.prompt_tokens is not None
    assert record.completion_tokens is not None
    assert record.elapsed_ms >= 0


def test_agent_returns_failed_record_when_model_raises():
    def failing_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("backend connection refused")

    record = run_diagnostic(
        question="Check service health.",
        model=FunctionModel(failing_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("healthy"),
        profile="base",
        backend="test",
    )
    assert record.outcome == "failed"
    assert record.diagnosis is None
    assert record.failure is not None
    assert record.events[0]["role"] == "system"
    assert record.events[1] == {"role": "user", "content": "Check service health."}


def test_jetson_deps_sequential_evidence_ids_and_create_agent():
    deps = JetsonDeps(telemetry=ReplayTelemetry("healthy"))
    assert deps.next_evidence_id() == "E001"
    assert deps.next_evidence_id() == "E002"
    agent = create_agent(
        model=FunctionModel(lambda m, i: ModelResponse(parts=[])),
        model_name="fake",
        profile="lora",
        retries=1,
    )
    assert agent is not None


def test_agent_executes_remaining_atomic_tools_with_sequential_ids():
    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("get_service_health", {}),
                    ToolCallPart("get_process_cpu_history", {"samples": 4}),
                    ToolCallPart("get_gpu_and_power", {}),
                    ToolCallPart("get_jetson_status", {}),
                    ToolCallPart("get_top_processes", {"by": "rss", "limit": 3}),
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "high_load",
                        "action_code": "inspect_hardware",
                        "evidence_ids": ["E001", "E002", "E003", "E004", "E005"],
                        "summary": "CPU and GPU load are elevated while temperatures remain normal.",
                    },
                )
            ]
        )

    record = run_diagnostic(
        question="Check service health, CPU, GPU, Jetson status, and top processes.",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("high_load"),
        profile="base",
        backend="test",
    )
    assert record.outcome == "answered"
    assert record.tool_calls == 5
    assert [obs.evidence_id for obs in record.observations] == [
        "E001",
        "E002",
        "E003",
        "E004",
        "E005",
    ]
    assert all(obs.ok for obs in record.observations)


def test_agent_composite_all_checks_failed_rejects_citing_failed_evidence():
    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "collect_service_diagnostics",
                        {"checks": ["service_health", "service_logs"]},
                    )
                ]
            )
        if calls["n"] == 2:
            # Citing a failed composite observation must be rejected by output_validator
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        {
                            "status": "unresolved",
                            "action_code": "collect_more_data",
                            "evidence_ids": ["E001"],
                            "summary": "All probes failed.",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "unresolved",
                        "action_code": "collect_more_data",
                        "evidence_ids": [],
                        "summary": "Both health and log probes were unavailable.",
                    },
                )
            ]
        )

    telemetry = ReplayTelemetry(
        scenario="healthy",
        snapshot={
            "service_health": {"ok": False, "error": "Health port is unconfigured"},
            "service_logs": {"ok": False, "error": "Service log path is unconfigured"},
        },
    )
    record = run_diagnostic(
        question="Check service health and logs.",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=telemetry,
        profile="prompt",
        backend="test",
    )
    assert record.outcome == "unresolved"
    assert record.observations[0].ok is False
    assert record.retries == 1
    assert record.diagnosis is not None
    assert record.diagnosis.evidence_ids == []


def test_agent_recovers_and_normalizes_events_after_malformed_json_tool_call():
    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            # Syntactically invalid JSON string args that PydanticAI retries
            return ModelResponse(
                parts=[ToolCallPart("get_process_memory_history", '{"samples": ')]
            )
        if calls["n"] == 2:
            return ModelResponse(
                parts=[ToolCallPart("get_process_memory_history", {"samples": 5})]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "memory_growth",
                        "action_code": "inspect_memory",
                        "evidence_ids": ["E001"],
                        "summary": "RSS rose steadily across 5 samples.",
                    },
                )
            ]
        )

    record = run_diagnostic(
        question="Check the process memory trend.",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("memory_growth"),
        profile="base",
        backend="test",
    )
    assert record.outcome == "answered"
    assert record.diagnosis is not None
    assert record.diagnosis.status == "memory_growth"
    assert record.retries == 1
    assert record.tool_calls == 1
    tool_call_turns = [
        e
        for e in record.events
        if e.get("role") == "assistant" and e.get("tool_calls")
    ]
    assert len(tool_call_turns) == 2
    assert "samples" in tool_call_turns[0]["tool_calls"][0]["function"]["arguments"]

    # Also verify _normalize_events directly against non-object JSON and unserializable args
    events = _normalize_events(
        "sys",
        [
            ModelResponse(
                parts=[
                    ToolCallPart("get_process_memory_history", "[1, 2]"),
                    ToolCallPart("get_service_health", {"bad": object()}),
                ]
            )
        ],
    )
    assert events[0] == {"role": "system", "content": "sys"}
    assert len(events[1]["tool_calls"]) == 2
    assert isinstance(events[1]["tool_calls"][0]["function"]["arguments"], str)
    assert isinstance(events[1]["tool_calls"][1]["function"]["arguments"], str)


def test_jetson_deps_thread_safe_evidence_ids_and_sorted_observations():
    deps = JetsonDeps(telemetry=ReplayTelemetry("healthy"))

    def worker(idx: int) -> str:
        eid = deps.next_evidence_id()
        # Reverse latency so earlier evidence IDs append later
        time.sleep(0.002 * (20 - idx))
        deps.add_observation(
            ToolObservation(
                evidence_id=eid,
                tool="get_service_health",
                arguments={},
                ok=True,
                data={"state": "responding"},
            )
        )
        return eid

    with ThreadPoolExecutor(max_workers=8) as pool:
        eids = list(pool.map(worker, range(20)))

    expected = [f"E{i:03d}" for i in range(1, 21)]
    assert sorted(eids) == expected
    assert [obs.evidence_id for obs in deps.sorted_observations()] == expected


def test_run_diagnostic_preserves_evidence_id_order_for_parallel_tools():
    class _StaggeredTelemetry(ReplayTelemetry):
        def get_service_health(self):
            time.sleep(0.05)
            return super().get_service_health()

        def get_jetson_status(self):
            time.sleep(0.005)
            return super().get_jetson_status()

    calls = {"n": 0}

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("get_service_health", {}),
                    ToolCallPart("get_jetson_status", {}),
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "healthy",
                        "action_code": "none",
                        "evidence_ids": ["E001", "E002"],
                        "summary": "Service and Jetson status are healthy.",
                    },
                )
            ]
        )

    record = run_diagnostic(
        question="Check service health and Jetson status in parallel.",
        model=FunctionModel(fake_llm),
        model_name="fake",
        telemetry=_StaggeredTelemetry("healthy"),
        profile="base",
        backend="test",
    )
    assert record.outcome == "answered"
    assert [obs.evidence_id for obs in record.observations] == ["E001", "E002"]
    assert [step["evidence_id"] for step in record.path] == ["E001", "E002"]


def test_agent_enforces_max_tool_calls_limit():
    def runaway_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("get_service_health", {})])

    record = run_diagnostic(
        question="What tools do you have?",
        model=FunctionModel(runaway_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("healthy"),
        profile="base",
        backend="test",
        max_tool_calls=5,
        max_requests=8,
    )
    assert record.outcome == "failed"
    assert record.tool_calls == 5
    assert record.failure is not None
    assert record.failure["type"] == "UsageLimitExceeded"


def test_agent_failure_preserves_retries_and_intermediate_events():
    calls = {"n": 0}

    def retry_then_limit_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            # Invalid sample count triggers a PydanticAI tool-argument RetryPromptPart
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 999})])
        return ModelResponse(parts=[ToolCallPart("get_service_health", {})])

    record = run_diagnostic(
        question="Check service health and memory",
        model=FunctionModel(retry_then_limit_llm),
        model_name="fake",
        telemetry=ReplayTelemetry("healthy"),
        profile="base",
        backend="test",
        max_tool_calls=2,
        max_requests=4,
    )
    assert record.outcome == "failed"
    assert record.failure is not None
    assert record.failure["type"] == "UsageLimitExceeded"
    assert record.retries >= 1
    assert record.prompt_tokens is not None and record.prompt_tokens > 0
    assert record.completion_tokens is not None and record.completion_tokens > 0
    assert len(record.events) > 2
    assert any(ev.get("role") == "tool" for ev in record.events)


