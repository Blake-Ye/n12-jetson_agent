import pytest
from pydantic import ValidationError

from n12_agent.prompts import PROFILES, build_system_prompt
from n12_agent.schemas import (
    CHECK_NAMES,
    SCENARIOS,
    DiagnosisOutput,
    RunRecord,
    ToolObservation,
    validate_diagnosis_evidence,
)


def test_lora_and_base_prompts_are_identical():
    assert PROFILES == ("base", "prompt", "lora")
    base = build_system_prompt("base", "Qwen3-1.7B")
    lora = build_system_prompt("lora", "Qwen3-1.7B")
    prompt = build_system_prompt("prompt", "Qwen3-1.7B")
    assert base == lora
    assert len(prompt) > len(base) * 2


def test_build_system_prompt_rejects_unknown_profile():
    with pytest.raises(ValueError, match="profile"):
        build_system_prompt("unknown", "Qwen3-1.7B")  # type: ignore[arg-type]


def test_diagnosis_output_rejects_empty_summary_and_bad_evidence():
    with pytest.raises(ValidationError):
        DiagnosisOutput(
            status="healthy",
            action_code="none",
            evidence_ids=["E001"],
            summary="   ",
        )
    diag = DiagnosisOutput(
        status="memory_growth",
        action_code="inspect_memory",
        evidence_ids=["E999"],
        summary="RSS rising",
    )
    with pytest.raises(ValueError, match="evidence_ids"):
        validate_diagnosis_evidence(diag, {"E001"}, tool_calls=1)


def test_validate_diagnosis_evidence_rules():
    # Direct reply without tools (status="info", tool_calls=0) allows empty evidence_ids.
    direct = DiagnosisOutput(
        status="info",
        action_code="none",
        evidence_ids=[],
        summary="Read-only Jetson diagnostic agent.",
    )
    validate_diagnosis_evidence(direct, set(), tool_calls=0)

    # Unresolved allows empty evidence_ids even when tool calls failed.
    unresolved = DiagnosisOutput(
        status="unresolved",
        action_code="collect_more_data",
        evidence_ids=[],
        summary="Telemetry probe unavailable.",
    )
    validate_diagnosis_evidence(unresolved, set(), tool_calls=1)

    # Non-unresolved, non-direct diagnosis with empty evidence_ids is rejected.
    empty_healthy = DiagnosisOutput(
        status="healthy",
        action_code="none",
        evidence_ids=[],
        summary="Looks fine.",
    )
    with pytest.raises(ValueError, match="evidence_ids"):
        validate_diagnosis_evidence(empty_healthy, {"E001"}, tool_calls=1)

    # status="info" with tool_calls > 0 and empty evidence_ids is rejected.
    with pytest.raises(ValueError, match="evidence_ids"):
        validate_diagnosis_evidence(direct, {"E001"}, tool_calls=1)


def test_check_names_cover_all_seven_atomic_checks():
    assert set(CHECK_NAMES) == {
        "service_health",
        "process_memory",
        "process_cpu",
        "gpu_and_power",
        "jetson_status",
        "top_processes",
        "service_logs",
    }


def test_scenarios_and_record_models():
    assert SCENARIOS == (
        "healthy",
        "memory_growth",
        "service_unresponsive",
        "high_load",
        "thermal_warning",
        "info",
    )
    obs = ToolObservation(
        evidence_id="E001",
        tool="get_service_health",
        arguments={},
        ok=True,
        source="synthetic_replay",
        data={"state": "responding"},
    )
    diag = DiagnosisOutput(
        status="healthy",
        action_code="none",
        evidence_ids=["E001"],
        summary="  Service is healthy.  ",
    )
    assert diag.summary == "Service is healthy."

    rec = RunRecord(
        run_id="run-1",
        profile="base",
        backend="test",
        model="test-model",
        telemetry_source="synthetic_replay",
        system_prompt_sha256="deadbeef",
        question="Check health",
        elapsed_ms=12.5,
        prompt_tokens=100,
        completion_tokens=20,
        tool_calls=1,
        retries=0,
        outcome="answered",
        path=[{"step": 1, "tool": "get_service_health", "evidence_id": "E001", "ok": True}],
        diagnosis=diag,
        observations=[obs],
        events=[],
    )
    assert rec.diagnosis is not None
    assert rec.diagnosis.evidence_ids == ["E001"]
