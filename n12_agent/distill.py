"""TinyAgent-style DeepSeek distillation validator and short-prompt SFT exporter."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

from n12_agent.agent import export_openai_tools_schema, run_diagnostic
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


_TOOL_DEFAULTS: dict[str, dict[str, Any]] = {
    "get_process_memory_history": {"samples": 5},
    "get_process_cpu_history": {"samples": 5},
    "get_service_logs_tail": {"lines": 20},
    "get_top_processes": {"by": "cpu", "limit": 5},
}

_COMPOSITE_ARG_MAP: dict[str, tuple[str, dict[str, tuple[str, Any]]]] = {
    "get_process_memory_history": ("process_memory", {"samples": ("memory_samples", 5)}),
    "get_process_cpu_history": ("process_cpu", {"samples": ("cpu_samples", 5)}),
    "get_service_logs_tail": ("service_logs", {"lines": ("log_lines", 20)}),
    "get_top_processes": ("top_processes", {"by": ("top_by", "cpu"), "limit": ("top_limit", 5)}),
}

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_EVIDENCE_ID_RE = re.compile(r"\bE\d{2,}\b")
_IDENT_NUM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_/-]*\d+[A-Za-z0-9_.-]*\b")


def _extract_numbers_from_text(text: str, *, strip_identifiers: bool = False) -> list[tuple[str, float]]:
    cleaned = _EVIDENCE_ID_RE.sub(" ", text)
    if strip_identifiers:
        # Remove version/device identifiers like HTTP/1.1, cpu0, soc0, python3, Qwen3-1.7B,
        # while preserving numbers with units like 25W, 80C, 50ms, 12000KiB, 5s.
        cleaned = re.sub(r"\bHTTP/\d+(?:\.\d+)?\b", " ", cleaned)
        cleaned = re.sub(r"\b[A-Za-z]+[-_/]?\d+(?:\.\d+)?[A-Za-z]*\b", " ", cleaned)
    results: list[tuple[str, float]] = []
    for match in _NUMBER_RE.finditer(cleaned):
        raw = match.group(0)
        try:
            results.append((raw, float(raw.replace(",", ""))))
        except ValueError:
            continue
    return results


def _collect_observed_numbers(obj: Any, pool: set[float], *, parent_key: str = "") -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if parent_key in ("offsets_s", "sample_interval_s"):
        # Only record the sampling span and sample count, not intermediate tick timestamps
        # (so [0.0, 0.5, 1.0, 1.5, 2.0] never accidentally validates "1 to 2 KiB").
        if isinstance(obj, list) and obj:
            pool.add(float(len(obj)))
            nums = [float(x) for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if len(nums) >= 2:
                pool.add(nums[-1] - nums[0])
        return
    if isinstance(obj, (int, float)):
        pool.add(float(obj))
        return
    if isinstance(obj, str):
        for _, val in _extract_numbers_from_text(obj, strip_identifiers=False):
            pool.add(val)
        return
    if isinstance(obj, list):
        pool.add(float(len(obj)))
        numeric_items = [float(x) for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if numeric_items:
            pool.add(min(numeric_items))
            pool.add(max(numeric_items))
            pool.add(sum(numeric_items) / len(numeric_items))
            pool.add(numeric_items[-1] - numeric_items[0])
            pool.add(abs(numeric_items[-1] - numeric_items[0]))
        for item in obj:
            _collect_observed_numbers(item, pool)
        return
    if isinstance(obj, dict):
        numeric_vals = [
            float(v)
            for k, v in obj.items()
            if k not in ("offsets_s", "sample_interval_s")
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
        ]
        if numeric_vals:
            pool.add(min(numeric_vals))
            pool.add(max(numeric_vals))
        for k, val in obj.items():
            _collect_observed_numbers(val, pool, parent_key=str(k))


def _expand_unit_conversions(base_numbers: set[float]) -> set[float]:
    expanded = set(base_numbers)
    for v in base_numbers:
        av = abs(v)
        expanded.add(av)
        for factor in (1000.0, 1024.0, 1_000_000.0, 1024.0 * 1024.0):
            expanded.add(v / factor)
            expanded.add(av / factor)
        expanded.add(v * 1000.0)
        expanded.add(v * 1024.0)
    return expanded


def _validate_summary_numbers(record: RunRecord) -> tuple[bool, str]:
    """Reject numeric claims in diagnosis.summary unsupported by observations."""
    if record.diagnosis is None or not record.observations:
        return True, "ok"

    base_pool: set[float] = {0.0, 80.0}
    for _, val in _extract_numbers_from_text(record.question, strip_identifiers=False):
        base_pool.add(val)
    for obs in record.observations:
        if not obs.ok:
            continue
        _collect_observed_numbers(obs.arguments, base_pool)
        _collect_observed_numbers(obs.data, base_pool)

    allowed = _expand_unit_conversions(base_pool)
    summary_nums = _extract_numbers_from_text(record.diagnosis.summary, strip_identifiers=True)
    for raw, val in summary_nums:
        if any(abs(val - ref) <= max(0.15, abs(ref) * 0.025) for ref in allowed):
            continue
        return (
            False,
            f"ungrounded numeric claim in summary: {raw!r} not supported by observations",
        )
    return True, "ok"


def _validate_expected_tool_args(
    record: RunRecord,
    expected_tool_args: dict[str, dict[str, Any]],
) -> tuple[bool, str]:
    """Verify that called tools honored explicit argument constraints from the case."""
    calls: list[tuple[str, dict[str, Any]]] = []
    if record.observations:
        for obs in record.observations:
            calls.append((obs.tool, obs.arguments if isinstance(obs.arguments, dict) else {}))
    else:
        for step in record.path:
            tool = step.get("tool")
            args = step.get("arguments")
            if isinstance(tool, str) and tool:
                calls.append((tool, args if isinstance(args, dict) else {}))

    for tool_name, req_args in expected_tool_args.items():
        if not isinstance(req_args, dict) or not req_args:
            continue
        defaults = _TOOL_DEFAULTS.get(tool_name, {})
        matched = False
        observed_for_tool: list[dict[str, Any]] = []

        for called_name, called_args in calls:
            if called_name == tool_name:
                effective = {**defaults, **called_args}
                observed_for_tool.append(effective)
                if all(effective.get(k) == v for k, v in req_args.items()):
                    matched = True
                    break
            elif called_name == "collect_service_diagnostics" and tool_name in _COMPOSITE_ARG_MAP:
                check_name, arg_map = _COMPOSITE_ARG_MAP[tool_name]
                checks_arg = called_args.get("checks")
                if isinstance(checks_arg, list) and check_name in checks_arg:
                    effective = {}
                    for atomic_key, (comp_key, comp_default) in arg_map.items():
                        effective[atomic_key] = called_args.get(comp_key, comp_default)
                    observed_for_tool.append(effective)
                    if all(effective.get(k) == v for k, v in req_args.items()):
                        matched = True
                        break

        if not matched:
            return (
                False,
                f"tool argument mismatch for {tool_name}: expected {req_args!r}, observed {observed_for_tool!r}",
            )
    return True, "ok"


def _call_signature(tool: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    effective = {**_TOOL_DEFAULTS.get(tool, {}), **args}
    if tool == "collect_service_diagnostics" and isinstance(effective.get("checks"), list):
        effective["checks"] = sorted(str(c) for c in effective["checks"])
    return tool, effective


def _validate_expected_calls(
    record: RunRecord, expected_calls: list[dict[str, Any]]
) -> tuple[bool, str]:
    if not record.events or record.events[-1]["role"] != "assistant":
        return False, "diagnosis must follow the final tool result"
    expected = [[_call_signature(call["tool"], call["args"])] for call in expected_calls]
    actual: list[list[tuple[str, dict[str, Any]]]] = []
    for event in record.events:
        tool_calls = event.get("tool_calls")
        if not tool_calls:
            continue
        if all(call["function"]["name"] == "final_result" for call in tool_calls):
            continue
        round_sigs: list[tuple[str, dict[str, Any]]] = []
        for call in tool_calls:
            try:
                parsed_args = json.loads(call["function"]["arguments"])
            except (json.JSONDecodeError, TypeError):
                return False, "invalid tool_call arguments JSON"
            if not isinstance(parsed_args, dict):
                return False, "invalid tool_call arguments JSON"
            round_sigs.append(_call_signature(call["function"]["name"], parsed_args))
        actual.append(round_sigs)
    if actual != expected:
        return False, f"tool call sequence mismatch: expected {expected!r}, got {actual!r}"
    return True, "ok"


def validate_distill_record(
    record: RunRecord,
    expected_status: str | list[str] | tuple[str, ...] | None = None,
    required_tools: list[str] | None = None,
    allow_retries: bool = False,
    expected_action_code: str | list[str] | tuple[str, ...] | None = None,
    max_tool_calls: int | None = None,
    expected_tool_args: dict[str, dict[str, Any]] | None = None,
    expected_calls: list[dict[str, Any]] | None = None,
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

    if expected_tool_args:
        ok_args, reason_args = _validate_expected_tool_args(record, expected_tool_args)
        if not ok_args:
            return False, reason_args

    if expected_calls is not None:
        ok_calls, reason_calls = _validate_expected_calls(record, expected_calls)
        if not ok_calls:
            return False, reason_calls
        missing_citations = [
            observation.evidence_id
            for call, observation in zip(expected_calls, record.observations)
            if call.get("cite") and observation.evidence_id not in record.diagnosis.evidence_ids
        ]
        if missing_citations:
            return False, f"missing required evidence: {missing_citations}"

    if expected_calls is None or expected_status is not None:
        ok_nums, reason_nums = _validate_summary_numbers(record)
        if not ok_nums:
            return False, reason_nums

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
    include_tools: bool = False,
) -> dict[str, Any]:
    """Deep-copy trajectory events and compress the leading system prompt to ``base``."""
    messages = copy.deepcopy(record.events)
    short_prompt = build_system_prompt("base", student_model_name)
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = short_prompt
    else:
        messages.insert(0, {"role": "system", "content": short_prompt})

    exported: dict[str, Any] = {
        "case_id": record.case_id,
        "group_id": group_id if group_id is not None else record.group_id,
        "teacher_model": record.model,
        "student_model": student_model_name,
        "messages": messages,
        "parsed_tools": _extract_parsed_tools(record),
    }
    if include_tools:
        exported["tools"] = export_openai_tools_schema("base", student_model_name)
    return exported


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
            raw_tool_args = case.get("expected_tool_args")
            if isinstance(raw_tool_args, str):
                raw_tool_args = _parse_json_field(raw_tool_args)
            expected_tool_args = raw_tool_args if isinstance(raw_tool_args, dict) else None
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
            ok, reason = validate_distill_record(
                record,
                expected_status=expected_status,
                required_tools=required_tools,
                expected_action_code=expected_action_code,
                max_tool_calls=max_tool_calls,
                expected_tool_args=expected_tool_args,
                expected_calls=case.get("expected_calls"),
            )
            if not ok:
                rejected += 1
                if case.get("expected_calls") is not None:
                    print(f"{case_id}: {reason}", file=sys.stderr)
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
