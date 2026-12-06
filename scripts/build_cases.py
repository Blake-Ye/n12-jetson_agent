"""Verify question blueprints against replay and write stratified grouped JSONL splits."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from n12_agent.agent import run_diagnostic
from n12_agent.telemetry import ReplayTelemetry

VALID_QUERY_TYPES = ("no_tool", "easy", "hard")


def _infer_query_type(variants: list[dict[str, Any]]) -> str:
    if all(len(v["expected_calls"]) == 0 for v in variants):
        return "no_tool"
    if len(variants) == 1 and len(variants[0]["expected_calls"]) == 1:
        call = variants[0]["expected_calls"][0]
        if call["tool"] != "collect_service_diagnostics" and not call.get("args") and call.get("ok", True):
            return "easy"
    return "hard"


def _check_replay(case: dict[str, Any]) -> None:
    calls = case["expected_calls"]
    evidence_ids = [f"E{index:03d}" for index, call in enumerate(calls, 1) if call.get("ok", True)]
    default_status = "info" if not calls else ("unresolved" if not evidence_ids else "healthy")
    default_action = "collect_more_data" if default_status == "unresolved" else "none"
    parts = iter([
        *(ToolCallPart(call["tool"], call["args"]) for call in calls),
        ToolCallPart("final_result", {
            "status": case.get("expected_status") or default_status,
            "action_code": case.get("expected_action_code") or default_action,
            "evidence_ids": evidence_ids,
            "summary": "Reference replay.",
        }),
    ])
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[next(parts)]))
    record = run_diagnostic(
        question=case["question"],
        model=model,
        model_name="reference-replay",
        telemetry=ReplayTelemetry(case["scenario"], case.get("snapshot")),
        backend="test",
        max_tool_calls=len(calls),
        max_requests=len(calls) + 1,
    )
    if record.failure or record.retries:
        raise ValueError(f"{case['case_id']}: reference replay failed: {record.failure or record.events}")

    for call, observation in zip(calls, record.observations, strict=True):
        if observation.ok != call.get("ok", True):
            raise ValueError(f"{case['case_id']}: unexpected probe result for {observation.tool}")
        for field, expected in call.get("expect", {}).items():
            actual = observation.data.get(field)
            if actual != expected:
                raise ValueError(f"{case['case_id']}: {observation.tool}.{field}: expected {expected!r}, got {actual!r}")
        if observation.ok and "samples" in call["args"]:
            if len(observation.data["offsets_s"]) != call["args"]["samples"]:
                raise ValueError(f"{case['case_id']}: {observation.tool} returned the wrong sample count")


def _split_groups_stratified(
    groups_by_type: dict[str, list[list[dict[str, Any]]]],
    seed: int,
) -> dict[str, list[list[dict[str, Any]]]]:
    """Split question groups 70/15/15 stratified by query_type without splitting any group_id."""
    rng = random.Random(seed)
    splits: dict[str, list[list[dict[str, Any]]]] = {"train": [], "val": [], "test": []}

    # If total groups across all types is small (< 9), split globally to guarantee non-empty splits.
    all_groups = [g for groups in groups_by_type.values() for g in groups]
    if len(all_groups) < 9:
        rng.shuffle(all_groups)
        train_end = max(1, int(len(all_groups) * 0.70))
        val_end = train_end + (max(1, int(len(all_groups) * 0.15)) if len(all_groups) >= 3 else 0)
        return {"train": all_groups[:train_end], "val": all_groups[train_end:val_end], "test": all_groups[val_end:]}

    for qtype in sorted(groups_by_type):
        bucket = list(groups_by_type[qtype])
        rng.shuffle(bucket)
        n = len(bucket)
        train_end = max(1, int(n * 0.70))
        val_end = train_end + (max(1, int(n * 0.15)) if n >= 3 else 0)
        splits["train"].extend(bucket[:train_end])
        splits["val"].extend(bucket[train_end:val_end])
        splits["test"].extend(bucket[val_end:])

    for split_groups in splits.values():
        rng.shuffle(split_groups)
    return splits


def build_cases(blueprints: list[dict[str, Any]], out_dir: Path, seed: int = 42) -> dict[str, int]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    group_types: dict[str, str] = {}

    for blueprint in blueprints:
        group_id = blueprint["group_id"]
        qtype = blueprint.get("query_type") or _infer_query_type(blueprint["variants"])
        if qtype not in VALID_QUERY_TYPES:
            raise ValueError(f"{group_id}: invalid query_type {qtype!r}; expected one of {VALID_QUERY_TYPES}")
        group_types[group_id] = qtype
        group = by_group.setdefault(group_id, [])
        for variant in blueprint["variants"]:
            case = {
                **variant,
                "case_id": f"{group_id}-{len(group) + 1}",
                "group_id": group_id,
                "query_type": qtype,
                "question": blueprint["question"],
                "max_tool_calls": len(variant["expected_calls"]),
            }
            _check_replay(case)
            group.append(case)

    groups_by_type: dict[str, list[list[dict[str, Any]]]] = {}
    for gid, grp in by_group.items():
        groups_by_type.setdefault(group_types[gid], []).append(grp)

    splits = _split_groups_stratified(groups_by_type, seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    by_type_counts: dict[str, dict[str, int]] = {}
    tool_coverage: Counter[str] = Counter()

    for split, split_groups in splits.items():
        cases = [case for group in split_groups for case in group]
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for case in cases:
                output.write(json.dumps(case, ensure_ascii=False) + "\n")
                for call in case["expected_calls"]:
                    tool_coverage[call["tool"]] += 1
        counts[split] = len(cases)
        by_type_counts[split] = dict(Counter(case["query_type"] for case in cases))

    manifest = {
        "seed": seed,
        "total_groups": len(by_group),
        "counts": counts,
        "by_query_type": by_type_counts,
        "tool_coverage": dict(sorted(tool_coverage.items())),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blueprints", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/blueprint_cases"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        counts = build_cases(json.loads(args.blueprints.read_text(encoding="utf-8")), args.out_dir, args.seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
