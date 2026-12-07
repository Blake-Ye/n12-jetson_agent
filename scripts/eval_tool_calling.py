"""Evaluate Tool-Calling accuracy (timing, exact call, format) by query_type.

Inspired by ShawhinT/llm-tool-use-ft's 3-metric evaluation breakdown (`no_tool`,
`easy`, `hard`) and tailored for N12 Base / Prompt / LoRA comparisons on Jetson.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from n12_agent.agent import run_diagnostic
from n12_agent.backends import build_model
from n12_agent.distill import _validate_expected_calls
from n12_agent.schemas import Profile, RunRecord
from n12_agent.telemetry import ReplayTelemetry


def score_record(record: RunRecord, case: dict[str, Any]) -> dict[str, Any]:
    """Compute timing, exact_call, and format scores for a single RunRecord."""
    expected_calls = case.get("expected_calls") or []
    tool_needed = len(expected_calls) > 0
    tool_called = record.tool_calls > 0
    format_ok = record.failure is None and record.diagnosis is not None and record.outcome != "failed"
    timing_ok = format_ok and (tool_called == tool_needed)
    if format_ok:
        exact_ok, reason = _validate_expected_calls(record, expected_calls)
    else:
        exact_ok, reason = False, f"failed: {record.failure}"

    return {
        "case_id": case.get("case_id"),
        "group_id": case.get("group_id"),
        "query_type": case.get("query_type", "hard"),
        "format_ok": format_ok,
        "timing_ok": timing_ok,
        "exact_call_ok": exact_ok,
        "reason": reason,
        "tool_calls": record.tool_calls,
        "retries": record.retries,
        "elapsed_ms": record.elapsed_ms,
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    ptoks = [r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None]
    ctoks = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    return {
        "count": n,
        "format_success_rate": round(sum(r["format_ok"] for r in rows) / n, 4),
        "timing_accuracy": round(sum(r["timing_ok"] for r in rows) / n, 4),
        "exact_call_accuracy": round(sum(r["exact_call_ok"] for r in rows) / n, 4),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 3),
        "avg_elapsed_ms": round(sum(r["elapsed_ms"] for r in rows) / n, 2),
        "avg_prompt_tokens": round(sum(ptoks) / len(ptoks), 1) if ptoks else None,
        "avg_completion_tokens": round(sum(ctoks) / len(ctoks), 1) if ctoks else None,
    }


def evaluate_cases(
    cases: list[dict[str, Any]],
    model: Any,
    model_name: str,
    profile: Profile = "base",
    backend: str = "local",
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Run all cases and return overall + per-query_type Tool-Calling metrics."""
    results: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)

    log_fh = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("a", encoding="utf-8")

    try:
        for case in cases:
            telemetry = ReplayTelemetry(case.get("scenario", "healthy"), case.get("snapshot"))
            record = run_diagnostic(
                question=case["question"],
                model=model,
                model_name=model_name,
                telemetry=telemetry,
                profile=profile,
                case_id=case.get("case_id"),
                backend=backend,
                group_id=case.get("group_id"),
            )
            scored = score_record(record, case)
            results.append(scored)
            by_type[scored["query_type"]].append(scored)
            if log_fh is not None:
                log_fh.write(json.dumps({**scored, "run_id": record.run_id, "profile": profile, "model": model_name}) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    return {
        "profile": profile,
        "backend": backend,
        "model": model_name,
        "overall": _aggregate(results),
        "by_query_type": {qt: _aggregate(rows) for qt, rows in sorted(by_type.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases_jsonl", type=Path, help="Frozen test.jsonl produced by scripts/build_cases.py")
    parser.add_argument("--backend", choices=("local", "deepseek", "test"), default="local")
    parser.add_argument("--profile", choices=("base", "prompt", "lora"), default="base")
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-port", type=int, default=8080)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--log", type=Path, default=None, help="Optional per-case JSONL output path")
    args = parser.parse_args()

    cases = [json.loads(line) for line in args.cases_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    model, model_name = build_model(
        backend=args.backend,
        model_name=args.model,
        local_port=args.model_port,
        base_url=args.base_url,
    )
    summary = evaluate_cases(
        cases=cases,
        model=model,
        model_name=model_name,
        profile=args.profile,
        backend=args.backend,
        log_path=args.log,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
