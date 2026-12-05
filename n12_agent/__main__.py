"""CLI entry point for the N12 Jetson PydanticAI diagnostic agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

# Disable the PydanticAI welcome banner before importing pydantic_ai modules so
# stdout remains valid machine-readable JSON when --pretty is not set.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai.models.test import TestModel  # noqa: E402

from n12_agent.agent import run_diagnostic  # noqa: E402
from n12_agent.backends import BackendKind, build_model  # noqa: E402
from n12_agent.distill import distill_cases  # noqa: E402
from n12_agent.prompts import PROFILES  # noqa: E402
from n12_agent.schemas import SCENARIOS, RunRecord  # noqa: E402
from n12_agent.telemetry import JetsonTelemetry, ReplayTelemetry, Telemetry  # noqa: E402

DEFAULT_QUESTION = "Check current service health, resource usage, and Jetson system status."

_TEST_SCENARIO_CONFIG: dict[str, tuple[list[str], dict[str, Any]]] = {
    "healthy": (
        ["get_service_health"],
        {
            "status": "healthy",
            "action_code": "none",
            "evidence_ids": ["E001"],
            "summary": "Health endpoint responds normally and system readings are healthy.",
        },
    ),
    "memory_growth": (
        ["get_process_memory_history"],
        {
            "status": "memory_growth",
            "action_code": "inspect_memory",
            "evidence_ids": ["E001"],
            "summary": "Target process RSS increased steadily across the sampled window.",
        },
    ),
    "service_unresponsive": (
        ["get_service_health"],
        {
            "status": "service_unresponsive",
            "action_code": "inspect_service",
            "evidence_ids": ["E001"],
            "summary": "Local service health endpoint timed out and is unresponsive.",
        },
    ),
    "high_load": (
        ["collect_service_diagnostics"],
        {
            "status": "high_load",
            "action_code": "inspect_hardware",
            "evidence_ids": ["E001"],
            "summary": "Sustained high CPU and GPU load observed without thermal warning.",
        },
    ),
    "thermal_warning": (
        ["get_jetson_status"],
        {
            "status": "thermal_warning",
            "action_code": "inspect_hardware",
            "evidence_ids": ["E001"],
            "summary": "Jetson thermal zones exceeded 80C threshold.",
        },
    ),
    "info": (
        [],
        {
            "status": "info",
            "action_code": "none",
            "evidence_ids": [],
            "summary": "Read-only diagnostic agent ready; no telemetry probes were needed.",
        },
    ),
}


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m n12_agent``."""
    parser = argparse.ArgumentParser(
        prog="python -m n12_agent",
        description="N12 Jetson read-only PydanticAI diagnostic agent and distillation CLI.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Diagnostic question for single-shot mode.",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "deepseek", "test"),
        default="local",
        help="Model backend: local llama-server, deepseek API, or offline test.",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="base",
        help="Controlled system prompt profile (base, prompt, or lora).",
    )
    parser.add_argument(
        "--telemetry",
        choices=("replay", "jetson"),
        default="replay",
        help="Telemetry source: synthetic replay or live Jetson probes.",
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="healthy",
        help="Synthetic replay scenario when --telemetry=replay.",
    )
    parser.add_argument("--model", default=None, help="Override model name/alias.")
    parser.add_argument(
        "--model-port",
        type=int,
        default=8080,
        help="Port for local llama-server when --backend=local.",
    )
    parser.add_argument("--api-key", default=None, help="Explicit API key override.")
    parser.add_argument("--base-url", default=None, help="Explicit OpenAI-compatible base URL.")
    parser.add_argument("--pid", type=int, default=None, help="Target application PID.")
    parser.add_argument(
        "--health-port",
        type=int,
        default=None,
        help="Local HTTP health-check port for live Jetson telemetry.",
    )
    parser.add_argument(
        "--health-path",
        default="/health",
        help="Local HTTP health-check path (default: /health).",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="Target service log file path for get_service_logs_tail.",
    )
    parser.add_argument("--case-id", default=None, help="Optional case identifier for logs.")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive multi-question diagnostic REPL.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a human-readable summary/trace instead of raw JSON.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Append each RunRecord as JSONL to this path.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print step-by-step tool observations (to stderr in JSON mode, or inline with --pretty/--chat).",
    )
    parser.add_argument(
        "--distill-input",
        type=Path,
        default=None,
        help="JSON or JSONL file of distillation cases for batch SFT export.",
    )
    parser.add_argument(
        "--distill-output",
        type=Path,
        default=None,
        help="Output JSONL path for validated short-prompt SFT trajectories.",
    )
    parser.add_argument(
        "--student-model",
        default="Qwen3-1.7B",
        help="Student model name recorded in distilled SFT output (default: Qwen3-1.7B).",
    )
    return parser


def _build_telemetry(args: argparse.Namespace) -> Telemetry:
    if args.telemetry == "replay":
        return ReplayTelemetry(scenario=args.scenario)
    return JetsonTelemetry(
        pid=args.pid,
        health_port=args.health_port,
        health_path=args.health_path,
        log_path=args.log_path,
    )


def _configure_test_model(model: Any, telemetry_kind: str, scenario: str) -> None:
    if not isinstance(model, TestModel) or model.custom_output_args is not None:
        return
    if telemetry_kind == "jetson":
        model.call_tools = ["get_jetson_status"]
        model.custom_output_args = {
            "status": "unresolved",
            "action_code": "collect_more_data",
            "evidence_ids": [],
            "summary": "Offline test model completed live-probe placeholder run.",
        }
        return
    call_tools, output_args = _TEST_SCENARIO_CONFIG.get(scenario, _TEST_SCENARIO_CONFIG["healthy"])
    model.call_tools = list(call_tools)
    model.custom_output_args = dict(output_args)


def _append_log(log_path: Path | None, record: RunRecord) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def _format_trace_lines(record: RunRecord) -> list[str]:
    lines: list[str] = []
    for obs in record.observations:
        status_tag = "ok" if obs.ok else f"error={obs.error}"
        args_str = json.dumps(obs.arguments, ensure_ascii=False)
        lines.append(f"  - [{obs.evidence_id}] {obs.tool}({args_str}) -> {status_tag}")
    return lines


def _format_pretty(record: RunRecord, include_trace: bool) -> str:
    header_parts = [
        f"run_id={record.run_id}",
        f"outcome={record.outcome}",
        f"backend={record.backend}",
        f"model={record.model}",
        f"profile={record.profile}",
        f"elapsed_ms={record.elapsed_ms:.2f}",
        f"tool_calls={record.tool_calls}",
        f"retries={record.retries}",
    ]
    if record.case_id:
        header_parts.insert(1, f"case_id={record.case_id}")
    lines = [" | ".join(header_parts)]

    if record.diagnosis is not None:
        diag = record.diagnosis
        ev = ", ".join(diag.evidence_ids) if diag.evidence_ids else "none"
        lines.append(f"diagnosis: status={diag.status} action_code={diag.action_code} evidence=[{ev}]")
        lines.append(f"summary: {diag.summary}")
    elif record.failure is not None:
        lines.append(f"failure: {record.failure}")

    if include_trace and record.observations:
        lines.append("trace:")
        lines.extend(_format_trace_lines(record))
    return "\n".join(lines)


def _emit_run_output(record: RunRecord, pretty: bool, trace: bool) -> None:
    if pretty:
        print(_format_pretty(record, include_trace=trace))
        return
    print(json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2))
    if trace and record.observations:
        trace_text = "\n".join(_format_trace_lines(record))
        print(f"trace:\n{trace_text}", file=sys.stderr)


def _load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Distillation input file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []

    if path.suffix.lower() not in (".jsonl", ".ndjson"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            if isinstance(parsed, list):
                if not all(isinstance(item, dict) for item in parsed):
                    raise ValueError("JSON case list must contain only objects")
                return parsed
            if isinstance(parsed, dict) and isinstance(parsed.get("cases"), list):
                if not all(isinstance(item, dict) for item in parsed["cases"]):
                    raise ValueError("JSON 'cases' array must contain only objects")
                return parsed["cases"]
            if isinstance(parsed, dict):
                return [parsed]
            raise ValueError("Distillation JSON input must be an object or array of objects")

    cases: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"Line {lineno} in {path} must be a JSON object")
        cases.append(item)
    return cases


def _run_chat(args: argparse.Namespace, model: Any, model_name: str, telemetry: Telemetry) -> int:
    turn = 0
    interactive = sys.stdin.isatty()
    try:
        while True:
            if interactive:
                sys.stdout.write("n12> ")
                sys.stdout.flush()
            raw = sys.stdin.readline()
            if not raw:
                break
            question = raw.strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit", ":q"}:
                break

            turn += 1
            case_id = f"{args.case_id}-{turn}" if args.case_id else None
            record = run_diagnostic(
                question=question,
                model=model,
                model_name=model_name,
                telemetry=telemetry,
                profile=args.profile,
                case_id=case_id,
                backend=args.backend,
            )
            _append_log(args.log, record)
            print(_format_pretty(record, include_trace=args.trace))
    except KeyboardInterrupt:
        if interactive:
            sys.stdout.write("\n")
            sys.stdout.flush()
    return 0


def _exit_code_for_record(record: RunRecord) -> int:
    return 0 if record.outcome in ("answered", "replied", "unresolved") else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.distill_input is not None and args.distill_output is None:
        print("Error: --distill-output is required when --distill-input is set.", file=sys.stderr)
        return 1

    try:
        backend: BackendKind = args.backend
        model, resolved_model = build_model(
            backend=backend,
            model_name=args.model,
            local_port=args.model_port,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _configure_test_model(model, args.telemetry, args.scenario)

    if args.distill_input is not None:
        try:
            cases = _load_cases(args.distill_input)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Error loading distillation cases: {exc}", file=sys.stderr)
            return 1

        stats = distill_cases(
            cases=cases,
            model=model,
            model_name=resolved_model,
            output_jsonl=args.distill_output,
            student_model_name=args.student_model,
            backend=args.backend,
        )
        if args.pretty:
            print(
                f"distill complete: total={stats['total']} "
                f"accepted={stats['accepted']} rejected={stats['rejected']} "
                f"output={args.distill_output}"
            )
        else:
            print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    telemetry = _build_telemetry(args)

    if args.chat:
        return _run_chat(args, model=model, model_name=resolved_model, telemetry=telemetry)

    question = args.question if args.question is not None else DEFAULT_QUESTION
    if not question.strip():
        print("Error: question must not be empty.", file=sys.stderr)
        return 1

    record = run_diagnostic(
        question=question,
        model=model,
        model_name=resolved_model,
        telemetry=telemetry,
        profile=args.profile,
        case_id=args.case_id,
        backend=args.backend,
    )
    _append_log(args.log, record)
    _emit_run_output(record, pretty=args.pretty, trace=args.trace)
    return _exit_code_for_record(record)


if __name__ == "__main__":
    raise SystemExit(main())
