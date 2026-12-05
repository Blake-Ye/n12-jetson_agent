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
    *,
    allow_failed_checks: bool = False,
) -> None:
    called_tools.add(tool_name)
    if tool_name in _TOOL_TO_CHECK:
        called_checks.add(_TOOL_TO_CHECK[tool_name])
        return
    if tool_name == "collect_service_diagnostics":
        if isinstance(data, dict) and isinstance(data.get("checks"), dict):
            for check, item in data["checks"].items():
                if not isinstance(check, str) or not check:
                    continue
                if allow_failed_checks or (isinstance(item, dict) and item.get("ok") is True):
                    called_checks.add(check)
            return
        if isinstance(arguments, dict) and isinstance(arguments.get("checks"), list):
            for check in arguments["checks"]:
                if isinstance(check, str) and check:
                    called_checks.add(check)


def _has_invalid_json_tool_call(events: list[dict[str, Any]]) -> bool:
    for event in events:
        if not isinstance(event, dict) or event.get("role") != "assistant":
            continue
        tool_calls = event.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if isinstance(args, str) and "INVALID_JSON" in args:
                return True
    return False


def _find_failed_probes(record: RunRecord) -> list[str]:
    failed: list[str] = []
    obs_eids: set[str] = set()

    for obs in record.observations:
        obs_eids.add(obs.evidence_id)
        if not obs.ok:
            failed.append(f"{obs.tool}({obs.evidence_id})")
            continue
        if (
            obs.tool == "collect_service_diagnostics"
            and isinstance(obs.data, dict)
            and isinstance(obs.data.get("checks"), dict)
        ):
            for check_name, item in obs.data["checks"].items():
                if not (isinstance(item, dict) and item.get("ok") is True):
                    failed.append(f"collect_service_diagnostics.{check_name}({obs.evidence_id})")

    for step in record.path:
        eid = step.get("evidence_id")
        if isinstance(eid, str) and eid in obs_eids:
            continue
        if step.get("ok") is False:
            tool = step.get("tool") or "unknown"
            failed.append(f"{tool}({eid or 'unknown'})")

    return failed


def _collect_evidence_and_tools(record: RunRecord) -> tuple[set[str], set[str], set[str]]:
    evidence_status: dict[str, bool] = {}
    called_tools: set[str] = set()
    called_checks: set[str] = set()
    allow_failed_checks = record.diagnosis is not None and record.diagnosis.status == "unresolved"
    obs_eids = {obs.evidence_id for obs in record.observations}

    for step in record.path:
        eid = step.get("evidence_id")
        if isinstance(eid, str) and eid:
            evidence_status[eid] = step.get("ok") is True
        tool = step.get("tool")
        if isinstance(tool, str) and tool:
            if tool == "collect_service_diagnostics" and isinstance(eid, str) and eid in obs_eids:
                called_tools.add(tool)
            elif tool == "collect_service_diagnostics" and not allow_failed_checks and step.get("ok") is not True:
                called_tools.add(tool)
            else:
                _record_called_tool(
                    tool,
                    step.get("arguments"),
                    None,
                    called_tools,
                    called_checks,
                    allow_failed_checks=allow_failed_checks,
                )

    for obs in record.observations:
        evidence_status[obs.evidence_id] = obs.ok
        _record_called_tool(
            obs.tool,
            obs.arguments,
            obs.data,
            called_tools,
            called_checks,
            allow_failed_checks=allow_failed_checks,
        )

    available_evidence_ids = {eid for eid, is_ok in evidence_status.items() if is_ok}
    return available_evidence_ids, called_tools, called_checks


def _parse_allowed_values(raw: str | list[str] | tuple[str, ...] | None) -> set[str] | None:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            return {part.strip() for part in cleaned.split("|") if part.strip()}
    elif isinstance(raw, (list, tuple, set)):
        cleaned_set = {str(item).strip() for item in raw if str(item).strip()}
        if cleaned_set:
            return cleaned_set
    return None


def validate_distill_record(
    record: RunRecord,
    expected_status: str | list[str] | tuple[str, ...] | None = None,
    required_tools: list[str] | None = None,
    allow_retries: bool = False,
    expected_action_code: str | list[str] | tuple[str, ...] | None = None,
    max_tool_calls: int | None = None,
) -> tuple[bool, str]:
    """Validate a teacher RunRecord for distillation quality and grounding."""
    if record.outcome not in _VALID_OUTCOMES:
        return False, f"invalid outcome: {record.outcome!r}"
    if record.failure is not None:
        return False, f"run recorded failure: {record.failure}"
    if record.diagnosis is None:
        return False, "missing diagnosis"

    if not allow_retries:
        if record.retries > 0:
            return False, f"retries not allowed for distillation: retries={record.retries}"
        if _has_invalid_json_tool_call(record.events):
            return False, "assistant tool_call contains INVALID_JSON arguments"

    allowed_statuses = _parse_allowed_values(expected_status)
    if allowed_statuses is not None and record.diagnosis.status not in allowed_statuses:
        return (
            False,
            f"status mismatch: expected {sorted(allowed_statuses)!r}, got {record.diagnosis.status!r}",
        )

    allowed_actions = _parse_allowed_values(expected_action_code)
    if allowed_actions is not None and record.diagnosis.action_code not in allowed_actions:
        return (
            False,
            f"action_code mismatch: expected {sorted(allowed_actions)!r}, got {record.diagnosis.action_code!r}",
        )

    available_evidence_ids, called_tools, called_checks = _collect_evidence_and_tools(record)
    effective_tool_calls = max(record.tool_calls, len(record.observations), len(record.path))
    if max_tool_calls is not None and effective_tool_calls > max_tool_calls:
        return (
            False,
            f"tool_calls exceeded budget: max_tool_calls={max_tool_calls}, got {effective_tool_calls}",
        )
    try:
        validate_diagnosis_evidence(
            diagnosis=record.diagnosis,
            available_evidence_ids=available_evidence_ids,
            tool_calls=effective_tool_calls,
        )
    except ValueError as exc:
        return False, f"invalid evidence_ids: {exc}"

    if record.diagnosis.status != "unresolved":
        failed_probes = _find_failed_probes(record)
        if failed_probes:
            return False, f"failed observation or sub-check with non-unresolved status: {failed_probes}"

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
    backend: str = "deepseek",
) -> dict[str, int]:
    """Run teacher distillation with ``prompt`` profile, validate, and stream SFT JSONL."""
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    accepted = 0
    rejected = 0

    with output_path.open("a", encoding="utf-8") as fh:
        for case in cases:
            question = str(case.get("question") or case.get("user_prompt") or "")
            case_id = case.get("case_id")
            group_id = case.get("group_id")
            expected_status = case.get("expected_status") or case.get("gold_status")
            expected_action_code = case.get("expected_action_code") or case.get("gold_action_code")
            raw_max_calls = case.get("max_tool_calls")
            max_tool_calls = int(raw_max_calls) if raw_max_calls not in (None, "") else None
            case_backend = str(case.get("backend") or backend)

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
                backend=case_backend,
                group_id=group_id,
            )
            ok, _ = validate_distill_record(
                record,
                expected_status=expected_status,
                required_tools=required_tools,
                expected_action_code=expected_action_code,
                max_tool_calls=max_tool_calls,
            )
            if not ok:
                rejected += 1
                continue

            sft_record = export_sft_record(
                record,
                student_model_name=student_model_name,
                group_id=group_id,
            )
            fh.write(f"{json.dumps(sft_record, ensure_ascii=False)}\n")
            fh.flush()
            accepted += 1

    return {"total": len(cases), "accepted": accepted, "rejected": rejected}
