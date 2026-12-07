"""Tests for TinyAgent-style DeepSeek distillation validator and SFT exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from n12_agent.agent import export_openai_tools_schema, run_diagnostic
from n12_agent.distill import (
    _validate_expected_calls,
    distill_cases,
    export_sft_record,
    validate_distill_record,
)
from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import CHECK_NAMES, DiagnosisOutput, RunRecord, ToolObservation
from n12_agent.telemetry import ReplayTelemetry


HEALTH_CALL = ("get_service_health", {})
TEN_RSS_SAMPLES = ("get_process_memory_history", {"samples": 10})


@pytest.mark.parametrize(
    ("rounds", "status", "answer_mode", "accepted"),
    [
        pytest.param([[HEALTH_CALL], [TEN_RSS_SAMPLES]], "memory_growth", "normal", 1, id="correct"),
        pytest.param([[TEN_RSS_SAMPLES], [HEALTH_CALL]], "memory_growth", "normal", 0, id="wrong-order"),
        pytest.param([[HEALTH_CALL, TEN_RSS_SAMPLES]], "memory_growth", "normal", 0, id="same-round"),
        pytest.param(
            [[HEALTH_CALL], [("get_process_memory_history", {"samples": 5})]],
            "memory_growth", "normal", 0, id="wrong-samples",
        ),
        pytest.param(
            [[HEALTH_CALL], [TEN_RSS_SAMPLES], [("get_jetson_status", {})]],
            "memory_growth", "normal", 0, id="extra-tool",
        ),
        pytest.param([[HEALTH_CALL], [TEN_RSS_SAMPLES]], "healthy", "normal", 0, id="wrong-diagnosis"),
        pytest.param([[HEALTH_CALL], [TEN_RSS_SAMPLES]], "memory_growth", "early", 0, id="premature-answer"),
        pytest.param([[HEALTH_CALL], [TEN_RSS_SAMPLES]], "memory_growth", "health-only", 0, id="missing-rss-evidence"),
    ],
)
def test_distill_cases_enforces_blueprint_calls(tmp_path, rounds, status, answer_mode, accepted):
    responses = [[ToolCallPart(tool, args) for tool, args in calls] for calls in rounds]
    answer = ToolCallPart("final_result", {
        "status": status,
        "action_code": "inspect_memory",
        "evidence_ids": ["E001", "E002"] if answer_mode == "normal" else ["E001"],
        "summary": "The readings were collected.",
    })
    if answer_mode == "early":
        responses[-1].append(answer)
    else:
        responses.append([answer])
    turns = iter(responses)
    model = FunctionModel(lambda messages, info: ModelResponse(parts=next(turns)))
    case = {
        "question": "Check service health first, then take ten RSS samples if it responds.",
        "scenario": "memory_growth",
        "expected_status": "memory_growth",
        "expected_action_code": "inspect_memory",
        "expected_calls": [
            {"tool": "get_service_health", "args": {}},
            {"tool": "get_process_memory_history", "args": {"samples": 10}, "cite": True},
        ],
    }
    stats = distill_cases([case], model, "teacher", tmp_path / "sft.jsonl", backend="test")
    assert stats == {"total": 1, "accepted": accepted, "rejected": 1 - accepted}


def _sample_record(
    status: str = "memory_growth",
    outcome: str = "answered",
    failure: dict | str | None = None,
    evidence_ids: list[str] | None = None,
) -> RunRecord:
    return RunRecord(
        run_id="r1",
        case_id="c1",
        group_id="g1",
        profile="prompt",
        backend="deepseek",
        model="deepseek-v4.1-flash",
        telemetry_source="synthetic_replay",
        system_prompt_sha256="abc",
        question="Is process memory still growing?",
        elapsed_ms=500.0,
        prompt_tokens=900,
        completion_tokens=120,
        tool_calls=1,
        retries=0,
        outcome=outcome,
        path=[
            {
                "step": 1,
                "tool": "get_process_memory_history",
                "arguments": {"samples": 5},
                "evidence_id": "E001",
                "ok": True,
            }
        ],
        diagnosis=None
        if outcome == "failed"
        else DiagnosisOutput(
            status=status,
            action_code="inspect_memory",
            evidence_ids=["E001"] if evidence_ids is None else evidence_ids,
            summary="RSS rising.",
        ),
        failure=failure,
        events=[
            {"role": "system", "content": build_system_prompt("prompt", "deepseek-v4.1-flash")},
            {"role": "user", "content": "Is process memory still growing?"},
            {"role": "assistant", "content": '{"status":"memory_growth"}'},
        ],
    )


def test_validate_distill_record_rejects_status_mismatch():
    ok, reason = validate_distill_record(_sample_record("healthy"), expected_status="memory_growth")
    assert not ok and "status" in reason
    ok2, _ = validate_distill_record(_sample_record("memory_growth"), expected_status="memory_growth")
    assert ok2


def test_validate_distill_record_rejects_failed_run():
    failed = _sample_record(outcome="failed", failure={"type": "RuntimeError", "message": "boom"})
    ok, reason = validate_distill_record(failed)
    assert not ok
    assert "failed" in reason or "outcome" in reason

    answered_with_failure = _sample_record(outcome="answered", failure="unexpected error")
    ok2, reason2 = validate_distill_record(answered_with_failure)
    assert not ok2
    assert "failure" in reason2


def test_validate_distill_record_rejects_ungrounded_evidence_ids():
    fabricated = _sample_record(evidence_ids=["E999"])
    ok, reason = validate_distill_record(fabricated)
    assert not ok
    assert "evidence" in reason

    # Failed observation must not count as valid evidence
    failed_obs_record = RunRecord(
        run_id="r2",
        case_id="c2",
        profile="prompt",
        backend="deepseek",
        model="deepseek-v4.1-flash",
        telemetry_source="synthetic_replay",
        system_prompt_sha256="abc",
        question="Check the service logs.",
        elapsed_ms=200.0,
        tool_calls=1,
        outcome="answered",
        path=[
            {
                "evidence_id": "E001",
                "tool": "get_service_logs_tail",
                "arguments": {"lines": 20},
                "ok": False,
            }
        ],
        observations=[
            ToolObservation(
                evidence_id="E001",
                tool="get_service_logs_tail",
                arguments={"lines": 20},
                ok=False,
                error="unconfigured",
            )
        ],
        diagnosis=DiagnosisOutput(
            status="healthy",
            action_code="none",
            evidence_ids=["E001"],
            summary="Logs look ok.",
        ),
        events=[],
    )
    ok_failed_obs, reason_failed_obs = validate_distill_record(failed_obs_record)
    assert not ok_failed_obs
    assert "evidence" in reason_failed_obs


def test_validate_distill_record_required_tools_and_composite_equivalence():
    composite_record = RunRecord(
        run_id="r3",
        case_id="c3",
        profile="prompt",
        backend="deepseek",
        model="deepseek-v4.1-flash",
        telemetry_source="synthetic_replay",
        system_prompt_sha256="abc",
        question="Check service health and memory.",
        elapsed_ms=400.0,
        tool_calls=1,
        outcome="answered",
        path=[
            {
                "evidence_id": "E001",
                "tool": "collect_service_diagnostics",
                "arguments": {"checks": ["service_health", "process_memory"]},
                "ok": True,
            }
        ],
        observations=[
            ToolObservation(
                evidence_id="E001",
                tool="collect_service_diagnostics",
                arguments={"checks": ["service_health", "process_memory"]},
                ok=True,
                data={"checks": {"service_health": {"ok": True}, "process_memory": {"ok": True}}},
            )
        ],
        diagnosis=DiagnosisOutput(
            status="memory_growth",
            action_code="inspect_memory",
            evidence_ids=["E001"],
            summary="Health ok, RSS rising.",
        ),
        events=[],
    )

    ok_equiv, reason_equiv = validate_distill_record(
        composite_record,
        expected_status="memory_growth",
        required_tools=["get_service_health", "get_process_memory_history"],
    )
    assert ok_equiv, reason_equiv

    ok_missing, reason_missing = validate_distill_record(
        composite_record,
        required_tools=["get_service_health", "get_jetson_status"],
    )
    assert not ok_missing
    assert "get_jetson_status" in reason_missing

    # Atomic tool must NOT satisfy requiring collect_service_diagnostics explicitly
    ok_composite_req, reason_composite_req = validate_distill_record(
        _sample_record(),
        required_tools=["collect_service_diagnostics"],
    )
    assert not ok_composite_req
    assert "collect_service_diagnostics" in reason_composite_req


def test_export_sft_replaces_long_prompt_with_short_base_prompt():
    record = _sample_record()
    original_system = record.events[0]["content"]

    sft = export_sft_record(record, student_model_name="Qwen3-1.7B", group_id="custom-group")

    assert set(sft.keys()) == {
        "case_id",
        "group_id",
        "teacher_model",
        "student_model",
        "messages",
        "parsed_tools",
    }
    assert sft["case_id"] == "c1"
    assert sft["group_id"] == "custom-group"
    assert sft["teacher_model"] == "deepseek-v4.1-flash"
    assert sft["student_model"] == "Qwen3-1.7B"
    assert sft["messages"][0]["role"] == "system"
    assert sft["messages"][0]["content"] == build_system_prompt("base", "Qwen3-1.7B")
    assert sft["messages"][1]["content"] == "Is process memory still growing?"
    assert len(sft["parsed_tools"]) == 1
    assert sft["parsed_tools"][0]["name"] == "get_process_memory_history"
    assert sft["parsed_tools"][0]["arguments"] == {"samples": 5}

    # Deep copy guarantee: mutating exported messages does not mutate original record.events
    sft["messages"][1]["content"] = "MUTATED"
    assert record.events[0]["content"] == original_system
    assert record.events[1]["content"] == "Is process memory still growing?"


def test_distill_cases_validates_appends_jsonl_and_reports_counts(tmp_path: Path):
    seen_profiles: list[str] = []

    def fake_teacher(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # First call returns tool call based on question, second returns final diagnosis
        user_text = ""
        for msg in messages:
            for part in msg.parts:
                if getattr(part, "part_kind", None) == "system-prompt":
                    if "3-Layer Triage Strategy" in str(part.content):
                        seen_profiles.append("prompt")
                if getattr(part, "part_kind", None) == "user-prompt":
                    user_text = str(part.content)

        has_tool_return = any(
            getattr(part, "part_kind", None) == "tool-return"
            for msg in messages
            for part in msg.parts
        )
        if not has_tool_return:
            if "temperature" in user_text:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "collect_service_diagnostics",
                            {"checks": ["service_health", "jetson_status"]},
                        )
                    ]
                )
            if "failure" in user_text:
                raise RuntimeError("teacher API error")
            return ModelResponse(parts=[ToolCallPart("get_process_memory_history", {"samples": 5})])

        if "temperature" in user_text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        {
                            "status": "thermal_warning",
                            "action_code": "inspect_hardware",
                            "evidence_ids": ["E001"],
                            "summary": "GPU thermal zone at 85.2C.",
                        },
                    )
                ]
            )
        # Deliberately mismatch expected_status on case 2
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "healthy",
                        "action_code": "none",
                        "evidence_ids": ["E001"],
                        "summary": "Looks healthy.",
                    },
                )
            ]
        )

    cases = [
        {
            "case_id": "c-accept",
            "group_id": "grp-1",
            "question": "Check service health and temperature.",
            "scenario": "thermal_warning",
            "expected_status": "thermal_warning",
            "required_tools": ["get_service_health", "get_jetson_status"],
        },
        {
            "case_id": "c-mismatch",
            "group_id": "grp-1",
            "question": "Is process memory still growing?",
            "scenario": "memory_growth",
            "expected_status": "memory_growth",
            "required_tools": ["get_process_memory_history"],
        },
        {
            "case_id": "c-fail",
            "group_id": "grp-2",
            "question": "Trigger failure.",
            "scenario": "healthy",
            "expected_status": "healthy",
        },
    ]

    out_jsonl = tmp_path / "nested" / "sft.jsonl"
    summary1 = distill_cases(
        cases=cases,
        model=FunctionModel(fake_teacher),
        model_name="deepseek-v4.1-flash",
        output_jsonl=out_jsonl,
        student_model_name="Qwen3-1.7B",
    )
    assert summary1 == {"total": 3, "accepted": 1, "rejected": 2}
    assert all(p == "prompt" for p in seen_profiles) and len(seen_profiles) >= 1

    lines = out_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["case_id"] == "c-accept"
    assert row["group_id"] == "grp-1"
    assert row["teacher_model"] == "deepseek-v4.1-flash"
    assert row["student_model"] == "Qwen3-1.7B"
    assert row["messages"][0]["content"] == build_system_prompt("base", "Qwen3-1.7B")
    assert row["parsed_tools"][0]["name"] == "collect_service_diagnostics"

    # Calling distill_cases again appends rather than overwriting
    summary2 = distill_cases(
        cases=[cases[0]],
        model=FunctionModel(fake_teacher),
        model_name="deepseek-v4.1-flash",
        output_jsonl=out_jsonl,
        student_model_name="Qwen3-1.7B",
    )
    assert summary2 == {"total": 1, "accepted": 1, "rejected": 0}
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 2


def test_distill_cases_handles_csv_style_fields_and_direct_info_reply(tmp_path: Path):
    def info_teacher(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "info",
                        "action_code": "none",
                        "evidence_ids": [],
                        "summary": "Read-only Jetson diagnostic agent.",
                    },
                )
            ]
        )

    out_jsonl = tmp_path / "csv_cases.jsonl"
    summary = distill_cases(
        cases=[
            {
                "case_id": "csv-1",
                "group_id": "grp-csv",
                "user_prompt": "What can you do?",
                "gold_status": "info",
                "required_checks_json": "",
                "snapshot_json": "",
            }
        ],
        model=FunctionModel(info_teacher),
        model_name="deepseek-v4.1-flash",
        output_jsonl=out_jsonl,
    )
    assert summary == {"total": 1, "accepted": 1, "rejected": 0}
    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert row["case_id"] == "csv-1"
    assert row["group_id"] == "grp-csv"
    assert row["parsed_tools"] == []


def test_validate_distill_record_rejects_retries_and_invalid_json_by_default():
    retried = _sample_record().model_copy(update={"retries": 1})
    ok, reason = validate_distill_record(retried)
    assert not ok
    assert "retries" in reason

    ok_allowed, reason_allowed = validate_distill_record(retried, allow_retries=True)
    assert ok_allowed, reason_allowed

    invalid_json_record = _sample_record().model_copy(
        update={
            "events": [
                {"role": "system", "content": build_system_prompt("prompt", "deepseek-v4.1-flash")},
                {"role": "user", "content": "Is process memory still growing?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_process_memory_history",
                                "arguments": "INVALID_JSON",
                            },
                        }
                    ],
                },
                {"role": "assistant", "content": '{"status":"memory_growth"}'},
            ]
        }
    )
    ok_bad_json, reason_bad_json = validate_distill_record(invalid_json_record)
    assert not ok_bad_json
    assert "INVALID_JSON" in reason_bad_json


def test_validate_distill_record_rejects_failed_subcheck_when_not_unresolved():
    partial_composite = RunRecord(
        run_id="r-partial",
        case_id="c-partial",
        profile="prompt",
        backend="deepseek",
        model="deepseek-v4.1-flash",
        telemetry_source="synthetic_replay",
        system_prompt_sha256="abc",
        question="Check service health and memory.",
        elapsed_ms=350.0,
        tool_calls=1,
        outcome="answered",
        path=[
            {
                "evidence_id": "E001",
                "tool": "collect_service_diagnostics",
                "arguments": {"checks": ["service_health", "process_memory"]},
                "ok": True,
            }
        ],
        observations=[
            ToolObservation(
                evidence_id="E001",
                tool="collect_service_diagnostics",
                arguments={"checks": ["service_health", "process_memory"]},
                ok=True,
                data={
                    "checks": {
                        "service_health": {"ok": False, "error": "unconfigured"},
                        "process_memory": {"ok": True, "data": {"delta_kib": 28000}},
                    }
                },
            )
        ],
        diagnosis=DiagnosisOutput(
            status="memory_growth",
            action_code="inspect_memory",
            evidence_ids=["E001"],
            summary="RSS rising.",
        ),
        events=[],
    )

    ok, reason = validate_distill_record(
        partial_composite,
        expected_status="memory_growth",
        required_tools=["get_service_health", "get_process_memory_history"],
    )
    assert not ok
    assert "service_health" in reason

    unresolved_partial = partial_composite.model_copy(
        update={
            "outcome": "unresolved",
            "diagnosis": DiagnosisOutput(
                status="unresolved",
                action_code="collect_more_data",
                evidence_ids=["E001"],
                summary="Service health probe unavailable.",
            ),
        }
    )
    ok_unresolved, reason_unresolved = validate_distill_record(
        unresolved_partial,
        expected_status="unresolved",
        required_tools=["get_service_health", "get_process_memory_history"],
    )
    assert ok_unresolved, reason_unresolved


def test_validate_distill_record_treats_empty_expected_status_as_none():
    ok, reason = validate_distill_record(_sample_record("memory_growth"), expected_status="")
    assert ok, reason


def test_distill_cases_streams_and_flushes_jsonl_per_case(tmp_path: Path):
    out_jsonl = tmp_path / "streamed.jsonl"
    flushed_lines_seen_during_case_2: list[int] = []

    def streaming_teacher(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        user_text = ""
        for msg in messages:
            for part in msg.parts:
                if getattr(part, "part_kind", None) == "user-prompt":
                    user_text = str(part.content)

        if "case-2" in user_text:
            if out_jsonl.exists():
                flushed_lines_seen_during_case_2.append(
                    len(out_jsonl.read_text(encoding="utf-8").splitlines())
                )
            else:
                flushed_lines_seen_during_case_2.append(0)

        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "info",
                        "action_code": "none",
                        "evidence_ids": [],
                        "summary": f"Handled {user_text}",
                    },
                )
            ]
        )

    summary = distill_cases(
        cases=[
            {"case_id": "s-1", "question": "case-1", "expected_status": "info"},
            {"case_id": "s-2", "question": "case-2", "expected_status": "info"},
        ],
        model=FunctionModel(streaming_teacher),
        model_name="local-teacher",
        output_jsonl=out_jsonl,
        student_model_name="Qwen3-1.7B",
        backend="local",
    )
    assert summary == {"total": 2, "accepted": 2, "rejected": 0}
    assert flushed_lines_seen_during_case_2 == [1]
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 2


def test_validate_distill_record_enforces_action_code_and_max_tool_calls():
    rec = _sample_record()

    ok_bad_action, reason_action = validate_distill_record(
        rec, expected_status="memory_growth", expected_action_code="none"
    )
    assert not ok_bad_action
    assert "action_code mismatch" in reason_action

    ok_good_action, _ = validate_distill_record(
        rec, expected_status="memory_growth", expected_action_code="inspect_memory", max_tool_calls=1
    )
    assert ok_good_action

    ok_over_budget, reason_budget = validate_distill_record(rec, max_tool_calls=0)
    assert not ok_over_budget
    assert "tool_calls exceeded budget" in reason_budget


def test_validate_distill_record_enforces_expected_tool_args_and_summary_numbers():
    obs = ToolObservation(
        evidence_id="E001",
        tool="get_process_memory_history",
        arguments={"samples": 5},
        ok=True,
        source="synthetic_replay",
        data={
            "offsets_s": [0.0, 0.5, 1.0, 1.5, 2.0],
            "rss_kib": [12000, 19000, 26000, 33000, 40000],
            "delta_kib": 28000,
        },
    )
    rec = _sample_record().model_copy(update={"observations": [obs]})

    # Asking for 10 samples must reject a run that only sampled 5 (or 3)
    ok_wrong_samples, reason_samples = validate_distill_record(
        rec,
        expected_status="memory_growth",
        expected_action_code="inspect_memory",
        expected_tool_args={"get_process_memory_history": {"samples": 10}},
    )
    assert not ok_wrong_samples
    assert "tool argument mismatch" in reason_samples

    # Exact samples match passes
    ok_right_samples, _ = validate_distill_record(
        rec,
        expected_status="memory_growth",
        expected_action_code="inspect_memory",
        expected_tool_args={"get_process_memory_history": {"samples": 5}},
    )
    assert ok_right_samples

    # Hallucinated numbers in summary (1 -> 2 KiB instead of 12000 -> 40000 KiB) must be rejected
    hallucinated = rec.model_copy(
        update={
            "diagnosis": rec.diagnosis.model_copy(
                update={"summary": "Target process RSS rose from 1 to 2 KiB over the window."}
            )
        }
    )
    ok_hallucinated, reason_num = validate_distill_record(
        hallucinated, expected_status="memory_growth", expected_action_code="inspect_memory"
    )
    assert not ok_hallucinated
    assert "ungrounded numeric claim" in reason_num

    # Legitimate unit conversion (40000 KiB ~= 39.1 MiB, delta 28000 KiB) must pass
    converted = rec.model_copy(
        update={
            "diagnosis": rec.diagnosis.model_copy(
                update={"summary": "RSS rose from 12,000 KiB to 40,000 KiB (+28,000 KiB, ~39.1 MiB) over 5 samples."}
            )
        }
    )
    ok_converted, reason_conv = validate_distill_record(
        converted, expected_status="memory_growth", expected_action_code="inspect_memory"
    )
    assert ok_converted, reason_conv


def test_export_openai_tools_schema_wire_faithful():
    tools = export_openai_tools_schema()
    assert len(tools) == 9

    expected_names = [
        "get_service_health",
        "get_process_memory_history",
        "get_process_cpu_history",
        "get_gpu_and_power",
        "get_jetson_status",
        "get_top_processes",
        "get_service_logs_tail",
        "collect_service_diagnostics",
        "final_result",
    ]
    assert [t["function"]["name"] for t in tools] == expected_names

    by_name = {}
    for tool in tools:
        assert tool["type"] == "function"
        fn = tool["function"]
        assert isinstance(fn["name"], str) and fn["name"]
        assert isinstance(fn["description"], str) and fn["description"]
        assert isinstance(fn["parameters"], dict)
        by_name[fn["name"]] = fn["parameters"]

    def _walk_schema(node: object) -> None:
        if isinstance(node, dict):
            assert "$defs" not in node
            assert "$ref" not in node
            for bound_key in ("minimum", "maximum", "minItems"):
                if bound_key in node:
                    assert type(node[bound_key]) is int
            if node.get("type") == "integer" and "default" in node:
                assert type(node["default"]) is int
            if "enum" in node:
                enum_vals = node["enum"]
                assert isinstance(enum_vals, list) and len(enum_vals) > 0
                assert all(isinstance(v, str) and v for v in enum_vals)
            for value in node.values():
                _walk_schema(value)
        elif isinstance(node, list):
            for item in node:
                _walk_schema(item)

    for params in by_name.values():
        _walk_schema(params)

    # Verify explicit numeric bounds and enum lists
    for hist_tool in ("get_process_memory_history", "get_process_cpu_history"):
        samples_schema = by_name[hist_tool]["properties"]["samples"]
        assert samples_schema["minimum"] == 3
        assert samples_schema["maximum"] == 10
        assert samples_schema["default"] == 5

    top_props = by_name["get_top_processes"]["properties"]
    assert top_props["by"]["enum"] == ["cpu", "rss"]
    assert top_props["limit"]["minimum"] == 1
    assert top_props["limit"]["maximum"] == 10
    assert top_props["limit"]["default"] == 5

    lines_schema = by_name["get_service_logs_tail"]["properties"]["lines"]
    assert lines_schema["minimum"] == 10
    assert lines_schema["maximum"] == 50
    assert lines_schema["default"] == 20

    checks_schema = by_name["collect_service_diagnostics"]["properties"]["checks"]
    assert checks_schema["minItems"] == 1
    assert checks_schema["items"]["enum"] == list(CHECK_NAMES)

    final_props = by_name["final_result"]["properties"]
    assert final_props["status"]["enum"] == [
        "healthy",
        "memory_growth",
        "service_unresponsive",
        "high_load",
        "thermal_warning",
        "info",
        "unresolved",
    ]
    assert final_props["action_code"]["enum"] == [
        "none",
        "inspect_service",
        "inspect_memory",
        "inspect_hardware",
        "collect_more_data",
    ]
    assert set(by_name["final_result"]["required"]) == {"status", "action_code", "summary"}


def test_run_diagnostic_and_export_sft_wire_faithful_final_result_tool_call():
    turns = iter(
        [
            ModelResponse(
                parts=[
                    TextPart("Let me check process memory first."),
                    ToolCallPart("get_process_memory_history", {"samples": 5}),
                ]
            ),
            ModelResponse(
                parts=[
                    TextPart("Memory is steadily rising."),
                    ToolCallPart(
                        "final_result",
                        {
                            "status": "memory_growth",
                            "action_code": "inspect_memory",
                            "evidence_ids": ["E001"],
                            "summary": "Process RSS grew steadily across 5 samples.",
                        },
                    ),
                ]
            ),
        ]
    )

    record = run_diagnostic(
        question="Is process memory growing?",
        model=FunctionModel(lambda messages, info: next(turns)),
        model_name="deepseek-chat",
        telemetry=ReplayTelemetry("memory_growth"),
        profile="prompt",
        case_id="wire-001",
        group_id="grp-wire",
        backend="test",
        preserve_final_result_tool_call=True,
    )

    assert record.outcome == "answered"
    assert record.diagnosis is not None
    assert record.diagnosis.status == "memory_growth"
    assert record.diagnosis.action_code == "inspect_memory"
    assert record.diagnosis.evidence_ids == ["E001"]

    ok, reason = validate_distill_record(
        record,
        expected_status="memory_growth",
        expected_action_code="inspect_memory",
        expected_calls=[{"tool": "get_process_memory_history", "args": {"samples": 5}, "cite": True}],
    )
    assert ok, reason

    sft = export_sft_record(record, student_model_name="Qwen3-1.7B", include_tools=True)
    assert "tools" in sft
    assert len(sft["tools"]) == 9
    assert sft["tools"] == export_openai_tools_schema("base", "Qwen3-1.7B")

    messages = sft["messages"]
    # system -> user -> assistant(telemetry tool_call) -> tool(ToolObservation) -> assistant(final_result tool_call)
    assert len(messages) == 5
    assert messages[0] == {
        "role": "system",
        "content": build_system_prompt("base", "Qwen3-1.7B"),
    }
    assert messages[1] == {"role": "user", "content": "Is process memory growing?"}

    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == ""
    assert len(messages[2]["tool_calls"]) == 1
    telemetry_call = messages[2]["tool_calls"][0]
    assert telemetry_call["type"] == "function"
    assert telemetry_call["function"]["name"] == "get_process_memory_history"
    assert json.loads(telemetry_call["function"]["arguments"]) == {"samples": 5}

    assert messages[3]["role"] == "tool"
    assert messages[3]["name"] == "get_process_memory_history"
    assert messages[3]["tool_call_id"] == telemetry_call["id"]
    tool_obs = json.loads(messages[3]["content"])
    assert tool_obs["evidence_id"] == "E001"
    assert tool_obs["tool"] == "get_process_memory_history"
    assert tool_obs["ok"] is True

    final_msg = messages[-1]
    assert final_msg["role"] == "assistant"
    assert final_msg["content"] == ""
    assert len(final_msg["tool_calls"]) == 1
    final_call = final_msg["tool_calls"][0]
    assert final_call["type"] == "function"
    assert final_call["function"]["name"] == "final_result"
    assert json.loads(final_call["function"]["arguments"]) == record.diagnosis.model_dump()

    # Default include_tools=False omits "tools"
    sft_no_tools = export_sft_record(record, student_model_name="Qwen3-1.7B")
    assert "tools" not in sft_no_tools


def test_validate_expected_calls_handles_empty_or_malformed_composite_args():
    expected_calls = [
        {"tool": "collect_service_diagnostics", "args": {"checks": ["service_health", "jetson_status"]}}
    ]

    def _record_with_tool_args(raw_args: str | None) -> RunRecord:
        return _sample_record().model_copy(
            update={
                "events": [
                    {"role": "system", "content": build_system_prompt("prompt", "deepseek-v4.1-flash")},
                    {"role": "user", "content": "Check health and temperature."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "collect_service_diagnostics",
                                    "arguments": raw_args,
                                },
                            }
                        ],
                    },
                    {"role": "assistant", "content": '{"status":"memory_growth"}'},
                ]
            }
        )

    # Empty object {} (missing 'checks') must fail cleanly without KeyError
    ok_empty, reason_empty = _validate_expected_calls(_record_with_tool_args("{}"), expected_calls)
    assert not ok_empty
    assert "mismatch" in reason_empty

    # Malformed JSON must fail cleanly without JSONDecodeError
    ok_bad_json, reason_bad_json = _validate_expected_calls(
        _record_with_tool_args('{"checks": ['), expected_calls
    )
    assert not ok_bad_json
    assert reason_bad_json == "invalid tool_call arguments JSON"

    # Non-dict JSON (e.g. list) and None must fail cleanly without TypeError
    ok_non_dict, reason_non_dict = _validate_expected_calls(
        _record_with_tool_args('["service_health"]'), expected_calls
    )
    assert not ok_non_dict
    assert reason_non_dict == "invalid tool_call arguments JSON"

    ok_none, reason_none = _validate_expected_calls(_record_with_tool_args(None), expected_calls)
    assert not ok_none
    assert reason_none == "invalid tool_call arguments JSON"
