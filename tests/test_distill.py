"""Tests for TinyAgent-style DeepSeek distillation validator and SFT exporter."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from n12_agent.distill import distill_cases, export_sft_record, validate_distill_record
from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import DiagnosisOutput, RunRecord, ToolObservation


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


def test_generate_cases_composite_multi_only_assigns_observable_faults():
    import random
    import sys

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_cases

    q = "Check GPU utilization/power alongside Jetson temperatures and fan speed."
    checks = generate_cases._infer_checks_from_question(q)
    assert checks == ["gpu_and_power", "jetson_status"]
    observable = generate_cases._observable_scenarios_for_checks(checks)
    assert set(observable) == {"healthy", "high_load", "thermal_warning"}
    assert "memory_growth" not in observable
    assert "service_unresponsive" not in observable

    composite_bucket = next(b for b in generate_cases.BUCKETS if b.name == "composite_multi")
    rng = random.Random(123)
    for _ in range(30):
        variants = generate_cases._make_snapshots_for_bucket(composite_bucket, rng, q)
        assert len(variants) == 1
        var = variants[0]
        assert var["scenario"] in {"healthy", "high_load", "thermal_warning"}
        assert var["max_tool_calls"] == 1
        assert var["expected_action_code"] in {"none", "inspect_hardware"}
        assert "gpu_and_power" in var["required_tools"]
        assert "jetson_status" in var["required_tools"]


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


def test_generate_cases_triage_healthy_requires_followup_checks_and_extracts_args():
    import random
    import sys

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_cases

    triage_bucket = next(b for b in generate_cases.BUCKETS if b.name == "triage_multistep")
    q = "The client timed out earlier—confirm if the service is reachable now, and if so check process CPU and memory."
    rng = random.Random(1)
    variants = generate_cases._make_snapshots_for_bucket(triage_bucket, rng, q)
    assert variants[0]["required_tools"] == ["get_service_health"]
    assert set(variants[1]["required_tools"]) >= {
        "get_service_health",
        "get_process_cpu_history",
        "get_process_memory_history",
    }

    args_10 = generate_cases._infer_expected_tool_args(
        "Run a longer 10-sample RSS check on the target process to be sure about the memory trend.",
        ["get_process_memory_history"],
    )
    assert args_10 == {"get_process_memory_history": {"samples": 10}}

    args_log = generate_cases._infer_expected_tool_args(
        "Read the last 50 lines of the service log to check for errors.",
        ["get_service_logs_tail"],
    )
    assert args_log == {"get_service_logs_tail": {"lines": 50}}

    args_top = generate_cases._infer_expected_tool_args(
        "Pull the top 10 processes by CPU usage.",
        ["get_top_processes"],
    )
    assert args_top == {"get_top_processes": {"limit": 10, "by": "cpu"}}
