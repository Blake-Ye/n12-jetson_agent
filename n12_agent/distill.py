"""TinyAgent-style DeepSeek distillation validator and short-prompt SFT exporter."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from n12_agent.agent import run_diagnostic
from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import SCENARIOS, RunRecord, validate_diagnosis_evidence
from n12_agent.telemetry import ReplayTelemetry

_VALID_OUTCOMES: tuple[str, ...] = ("answered", "replied", "unresolved")

_TOOL_TO_CHECK: dict[str, str] = {
    "get_service_health": "service_health",
    "get_process_memory_history": "process_memory",
    "get_process_cpu_history": "process_cpu",
    "get_gpu_and_power": "gpu_and_power",
    "get_jetson_status": "jetson_status",
    "get_top_processes": "top_processes",
    "get_service_logs_tail": "service_logs",
}


def _record_called_tool(
    tool_name: str,
    arguments: dict[str, Any] | None,
    data: dict[str, Any] | None,
    called_tools: set[str],
    called_checks: set[str],
) -> None:
    called_tools.add(tool_name)
    if tool_name in _TOOL_TO_CHECK:
        called_checks.add(_TOOL_TO_CHECK[tool_name])
        return
    if tool_name == "collect_service_diagnostics":
        if isinstance(arguments, dict) and isinstance(arguments.get("checks"), list):
            for check in arguments["checks"]:
                if isinstance(check, str) and check:
                    called_checks.add(check)
        if isinstance(data, dict) and isinstance(data.get("checks"), dict):
            for check in data["checks"]:
                if isinstance(check, str) and check:
                    called_checks.add(check)


def _collect_evidence_and_tools(record: RunRecord) -> tuple[set[str], set[str], set[str]]:
    evidence_status: dict[str, bool] = {}
    called_tools: set[str] = set()
    called_checks: set[str] = set()

    for step in record.path:
        eid = step.get("evidence_id")
        if isinstance(eid, str) and eid:
            evidence_status[eid] = step.get("ok") is True
        tool = step.get("tool")
        if isinstance(tool, str) and tool:
            _record_called_tool(tool, step.get("arguments"), None, called_tools, called_checks)

    for obs in record.observations:
        evidence_status[obs.evidence_id] = obs.ok
        _record_called_tool(obs.tool, obs.arguments, obs.data, called_tools, called_checks)

    available_evidence_ids = {eid for eid, is_ok in evidence_status.items() if is_ok}
    return available_evidence_ids, called_tools, called_checks


def validate_distill_record(
    record: RunRecord,
    expected_status: str | None = None,
    required_tools: list[str] | None = None,
) -> tuple[bool, str]:
    """Validate a teacher RunRecord for distillation quality and grounding."""
    if record.outcome not in _VALID_OUTCOMES:
        return False, f"invalid outcome: {record.outcome!r}"
    if record.failure is not None:
        return False, f"run recorded failure: {record.failure}"
    if record.diagnosis is None:
        return False, "missing diagnosis"

    if expected_status is not None and record.diagnosis.status != expected_status:
        return (
            False,
            f"status mismatch: expected {expected_status!r}, got {record.diagnosis.status!r}",
        )

    available_evidence_ids, called_tools, called_checks = _collect_evidence_and_tools(record)
    effective_tool_calls = max(record.tool_calls, len(record.observations), len(record.path))
    try:
        validate_diagnosis_evidence(
            diagnosis=record.diagnosis,
            available_evidence_ids=available_evidence_ids,
            tool_calls=effective_tool_calls,
        )
    except ValueError as exc:
        return False, f"invalid evidence_ids: {exc}"

    if required_tools:
        missing = [
            req
            for req in required_tools
            if req not in called_tools
            and _TOOL_TO_CHECK.get(req) not in called_checks
            and req not in called_checks
        ]
        if missing:
            return False, f"missing required tools: {missing}"

    return True, "ok"


def _extract_parsed_tools(record: RunRecord) -> list[dict[str, Any]]:
    if record.observations:
        return [
            {
                "name": obs.tool,
                "arguments": copy.deepcopy(obs.arguments),
                "evidence_id": obs.evidence_id,
                "ok": obs.ok,
            }
            for obs in record.observations
        ]

    parsed: list[dict[str, Any]] = []
    for step in record.path:
        tool = step.get("tool")
        if not isinstance(tool, str) or not tool:
            continue
        raw_args = step.get("arguments")
        parsed.append(
            {
                "name": tool,
                "arguments": copy.deepcopy(raw_args) if isinstance(raw_args, dict) else {},
                "evidence_id": step.get("evidence_id"),
                "ok": step.get("ok"),
            }
        )
    return parsed


def export_sft_record(
    record: RunRecord,
    student_model_name: str = "Qwen3-1.7B",
    group_id: str | None = None,
) -> dict[str, Any]:
    """Deep-copy trajectory events and compress the leading system prompt to ``base``."""
    messages = copy.deepcopy(record.events)
    short_prompt = build_system_prompt("base", student_model_name)
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = short_prompt
    else:
        messages.insert(0, {"role": "system", "content": short_prompt})

    return {
        "case_id": record.case_id,
        "group_id": group_id if group_id is not None else record.group_id,
        "teacher_model": record.model,
        "student_model": student_model_name,
        "messages": messages,
        "parsed_tools": _extract_parsed_tools(record),
    }


def _parse_json_field(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return json.loads(stripped) if stripped else None
    return value


def _build_case_telemetry(case: dict[str, Any], expected_status: str | None) -> ReplayTelemetry:
    raw_snapshot = case.get("snapshot")
    if raw_snapshot is None and "snapshot_json" in case:
        raw_snapshot = _parse_json_field(case.get("snapshot_json"))
    elif isinstance(raw_snapshot, str):
        raw_snapshot = _parse_json_field(raw_snapshot)

    scenario = case.get("scenario")
    if not scenario:
        if raw_snapshot is None and expected_status in SCENARIOS:
            scenario = expected_status
        else:
            scenario = "healthy"
    return ReplayTelemetry(scenario=scenario, snapshot=raw_snapshot)


def _extract_required_tools(case: dict[str, Any]) -> list[str] | None:
    raw = case.get("required_tools")
    if raw is None:
        raw = case.get("required_checks")
    if raw is None and "required_checks_json" in case:
        raw = _parse_json_field(case.get("required_checks_json"))
    if isinstance(raw, str):
        raw = _parse_json_field(raw)
    if isinstance(raw, list):
        return [str(item) for item in raw if item]
    return None


def distill_cases(
    cases: list[dict[str, Any]],
    model: Any,
    model_name: str,
    output_jsonl: Path,
    student_model_name: str = "Qwen3-1.7B",
) -> dict[str, int]:
    """Run teacher distillation with ``prompt`` profile, validate, and append SFT JSONL."""
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    accepted = 0
    rejected = 0
    accepted_lines: list[str] = []

    for case in cases:
        question = str(case.get("question") or case.get("user_prompt") or "")
        case_id = case.get("case_id")
        group_id = case.get("group_id")
        expected_status = case.get("expected_status") or case.get("gold_status")
        backend = str(case.get("backend") or "deepseek")

        try:
            required_tools = _extract_required_tools(case)
            telemetry = _build_case_telemetry(case, expected_status)
        except (ValueError, json.JSONDecodeError):
            rejected += 1
            continue

        record = run_diagnostic(
            question=question,
            model=model,
            model_name=model_name,
            telemetry=telemetry,
            profile="prompt",
            case_id=case_id,
            backend=backend,
            group_id=group_id,
        )
        ok, _ = validate_distill_record(
            record,
            expected_status=expected_status,
            required_tools=required_tools,
        )
        if not ok:
            rejected += 1
            continue

        sft_record = export_sft_record(
            record,
            student_model_name=student_model_name,
            group_id=group_id,
        )
        accepted_lines.append(json.dumps(sft_record, ensure_ascii=False))
        accepted += 1

    with output_path.open("a", encoding="utf-8") as fh:
        for line in accepted_lines:
            fh.write(f"{line}\n")

    return {"total": len(cases), "accepted": accepted, "rejected": rejected}
