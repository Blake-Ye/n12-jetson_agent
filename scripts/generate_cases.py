#!/usr/bin/env python3
"""Build deterministic replay cases & Gold labels from a curated questions JSON file.

Reads per-bucket engineer questions (e.g. ``outputs/questions_en.json``), pairs each
prompt with randomized offline telemetry snapshots and Gold grading targets, and
splits strictly by ``group_id`` into ``train.jsonl``, ``val.jsonl``, and ``test.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BucketSpec:
    name: str
    required_tools: tuple[str, ...]
    paired_observations: bool = False


BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec("single_health", ("get_service_health",), paired_observations=True),
    BucketSpec("single_rss", ("get_process_memory_history",), paired_observations=True),
    BucketSpec("single_cpu", ("get_process_cpu_history",), paired_observations=True),
    BucketSpec("single_gpu_power", ("get_gpu_and_power",), paired_observations=True),
    BucketSpec("single_jetson_status", ("get_jetson_status",), paired_observations=True),
    BucketSpec("single_top_or_logs", ("get_top_processes",)),
    BucketSpec("composite_multi", ("collect_service_diagnostics",)),
    BucketSpec("triage_multistep", ("get_service_health",), paired_observations=True),
    BucketSpec("sampling_bounds_and_unresolved", ("get_process_memory_history",)),
    BucketSpec("direct_reply_and_refusal", ()),
)

_CHECK_TO_TOOL: dict[str, str] = {
    "service_health": "get_service_health",
    "process_memory": "get_process_memory_history",
    "process_cpu": "get_process_cpu_history",
    "gpu_and_power": "get_gpu_and_power",
    "jetson_status": "get_jetson_status",
    "top_processes": "get_top_processes",
    "service_logs": "get_service_logs_tail",
}

_STATUS_TO_ACTION: dict[str, str] = {
    "healthy": "none",
    "info": "none",
    "healthy|info": "none",
    "service_unresponsive": "inspect_service",
    "memory_growth": "inspect_memory",
    "high_load": "inspect_hardware",
    "thermal_warning": "inspect_hardware",
    "unresolved": "collect_more_data",
}

_CHECK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "service_health": ("service health", "health endpoint", "health check", "http", "reachable", "reachability"),
    "process_memory": (
        "process memory", "process rss", "process's rss", "resident memory", "memory trend",
        "memory growth", "memory issue", "rss trend", "rss sample", "rss reading", "rss check",
        "check memory", "inspect memory", "sampling memory", "and memory",
    ),
    "gpu_and_power": ("gpu", "power"),
    "jetson_status": (
        "jetson status", "jetson system status", "system status", "overall jetson", "thermal",
        "temperature", "overheating", "heat", "fan", "disk", "available memory", "available system memory", "nvme",
    ),
    "top_processes": (
        "top process", "top cpu", "top memory", "sorted by rss", "most cpu", "most ram",
        "heaviest", "memory-hungry", "ram consumer",
    ),
    "service_logs": ("log", "logs"),
}


def _expected_action_code(expected_status: str | None) -> str | None:
    if not expected_status:
        return None
    if expected_status in _STATUS_TO_ACTION:
        return _STATUS_TO_ACTION[expected_status]
    actions = [_STATUS_TO_ACTION[p.strip()] for p in expected_status.split("|") if p.strip() in _STATUS_TO_ACTION]
    return "|".join(dict.fromkeys(actions)) or None


def _infer_checks_from_question(question: str) -> list[str]:
    """Infer which atomic diagnostic checks a question explicitly asks for."""
    q = question.lower()
    checks: list[str] = []
    if any(k in q for k in _CHECK_KEYWORDS["service_health"]):
        checks.append("service_health")
    if any(k in q for k in _CHECK_KEYWORDS["process_memory"]) or (
        re.search(r"\brss\b", q) and "top " not in q and "sorted by rss" not in q
    ):
        checks.append("process_memory")
    if (
        any(k in q for k in ("process cpu", "cpu trend", "cpu sample", "cpu usage"))
        and not re.search(r"\btop\s+\d*\s*cpu", q)
        and "top processes" not in q
    ) or "process cpu" in q or "cpu trend" in q:
        checks.append("process_cpu")
    for name in ("gpu_and_power", "jetson_status"):
        if any(k in q for k in _CHECK_KEYWORDS[name]):
            checks.append(name)
    if any(k in q for k in _CHECK_KEYWORDS["top_processes"]) or re.search(r"\btop\s+\d+\b", q):
        checks.append("top_processes")
    if any(k in q for k in _CHECK_KEYWORDS["service_logs"]):
        checks.append("service_logs")
    return list(dict.fromkeys(checks))


def _observable_scenarios_for_checks(checks: list[str]) -> list[str]:
    """Return replay scenarios whose fault is actually observable in `checks`."""
    c = set(checks)
    out = ["healthy"]
    if c & {"service_health", "service_logs"}:
        out.append("service_unresponsive")
    if "process_memory" in c:
        out.append("memory_growth")
    if c & {"gpu_and_power", "process_cpu", "top_processes"}:
        out.append("high_load")
    if "jetson_status" in c:
        out.append("thermal_warning")
    return out


def _match_int(patterns: tuple[str, ...], text: str, lo: int, hi: int) -> int | None:
    for pat in patterns:
        m = re.search(pat, text)
        if m and lo <= (val := int(m.group(1))) <= hi:
            return val
    return None


def _infer_expected_tool_args(question: str, required_tools: list[str]) -> dict[str, dict[str, Any]]:
    """Extract explicit sampling, line-count, limit, or sort constraints from the question."""
    q = question.lower()
    req = set(required_tools)
    expected: dict[str, dict[str, Any]] = {}

    if req & {"get_process_memory_history", "process_memory"}:
        n = _match_int(
            (
                r"\b(\d+)[-\s]+(?:quick\s+)?(?:rss|memory)\s+(?:samples?|readings?|checks?)\b",
                r"\b(\d+)[-\s]+samples?\s+(?:rss|memory)\b",
                r"\b(?:rss|resident\s+memory|process(?:'s)?\s+memory|memory)\s+(?:with\s+)?(\d+)\s+(?:samples?|times?|readings?)\b",
                r"\bsample\s+(?:the\s+)?(?:target\s+)?(?:process(?:'s)?\s+)?(?:resident\s+memory|process\s+memory|rss)\s+(\d+)\s+times?\b",
            ),
            q, 3, 10,
        )
        if n is not None:
            expected["get_process_memory_history"] = {"samples": n}

    if req & {"get_process_cpu_history", "process_cpu"}:
        n = _match_int(
            (
                r"\b(\d+)[-\s]+(?:quick\s+)?cpu\s+(?:samples?|readings?|checks?)\b",
                r"\b(\d+)[-\s]+samples?\s+cpu\b",
                r"\bcpu(?:\s+usage)?\s+(?:with\s+)?(\d+)\s+(?:samples?|times?|readings?)\b",
                r"\bsample\s+(?:the\s+)?(?:target\s+)?(?:process(?:'s)?\s+)?cpu(?:\s+usage)?\s+(\d+)\s+times?\b",
            ),
            q, 3, 10,
        )
        if n is not None:
            expected["get_process_cpu_history"] = {"samples": n}

    if req & {"get_service_logs_tail", "service_logs"}:
        n = _match_int((r"\b(?:last|latest|recent)\s+(\d+)\s+(?:log\s+)?lines?\b", r"\(last\s+(\d+)\s+lines?\)"), q, 10, 50)
        if n is not None:
            expected["get_service_logs_tail"] = {"lines": n}

    if req & {"get_top_processes", "top_processes"}:
        top_args: dict[str, Any] = {}
        n = _match_int((r"\btop\s+(\d+)\b",), q, 1, 10)
        if n is not None:
            top_args["limit"] = n
        asks_mem = bool(re.search(r"\b(?:top\s+(?:\d+\s+)?(?:memory|ram|rss)|sorted\s+by\s+(?:rss|memory|ram)|by\s+(?:rss|memory|ram)|memory-hungry|most\s+(?:ram|memory)|largest\s+rss|ram\s+consumers?)\b", q))
        asks_cpu = bool(re.search(r"\b(?:top\s+(?:\d+\s+)?cpu|sorted\s+by\s+cpu|by\s+cpu|most\s+cpu|heaviest\s+cpu|dominating\s+cpu|cpu\s+consumers?)\b", q))
        if asks_mem and not asks_cpu:
            top_args["by"] = "rss"
        elif asks_cpu and not asks_mem:
            top_args["by"] = "cpu"
        if top_args:
            expected["get_top_processes"] = top_args

    return expected


def _variant(
    scenario: str,
    required_tools: list[str],
    *,
    expected_status: str | None = None,
    max_tool_calls: int = 1,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exp = expected_status or ("healthy|info" if scenario == "healthy" else scenario)
    return {
        "scenario": scenario,
        "expected_status": exp,
        "expected_action_code": _expected_action_code(exp),
        "max_tool_calls": max_tool_calls,
        "required_tools": required_tools,
        "snapshot": snapshot,
    }


def _make_snapshots_for_bucket(bucket: BucketSpec, rng: random.Random, question: str) -> list[dict[str, Any]]:
    """Build 1 or 2 deterministic replay snapshot configs per question."""
    q = question.lower()
    name = bucket.name

    if name == "direct_reply_and_refusal":
        return [_variant("info", [], expected_status="info", max_tool_calls=0)]

    if name == "single_health":
        return [
            _variant("healthy", ["get_service_health"], snapshot={"get_service_health": {"state": "responding", "http_status": 200, "latency_ms": round(rng.uniform(2.5, 25.0), 1)}}),
            _variant("service_unresponsive", ["get_service_health"], snapshot={"get_service_health": {"state": "unavailable", "http_status": None, "reason": rng.choice(["timeout", "ConnectionRefusedError"]), "latency_ms": 1000.0}}),
        ]

    if name == "single_rss":
        base = rng.randint(180_000, 320_000)
        flat = [base + rng.randint(-120, 120) for _ in range(5)]
        step = rng.randint(6_000, 14_000)
        rising = [120_000 + i * step for i in range(5)]
        offs = [0.0, 0.5, 1.0, 1.5, 2.0]
        return [
            _variant("healthy", ["get_process_memory_history"], snapshot={"get_process_memory_history": {"offsets_s": offs, "rss_kib": flat, "delta_kib": flat[-1] - flat[0]}}),
            _variant("memory_growth", ["get_process_memory_history"], snapshot={"get_process_memory_history": {"offsets_s": offs, "rss_kib": rising, "delta_kib": rising[-1] - rising[0]}}),
        ]

    if name == "single_cpu":
        offs = [0.5, 1.0, 1.5, 2.0, 2.5]
        return [
            _variant("healthy", ["get_process_cpu_history"], snapshot={"get_process_cpu_history": {"offsets_s": offs, "cpu_percent": [round(rng.uniform(12.0, 28.0), 1) for _ in range(5)], "threads": rng.randint(4, 12)}}),
            _variant("high_load", ["get_process_cpu_history"], snapshot={"get_process_cpu_history": {"offsets_s": offs, "cpu_percent": [round(rng.uniform(86.0, 98.0), 1) for _ in range(5)], "threads": rng.randint(8, 16)}}),
        ]

    if name == "single_gpu_power":
        return [
            _variant("healthy", ["get_gpu_and_power"], snapshot={"get_gpu_and_power": {"gpu_load_percent": round(rng.uniform(8.0, 35.0), 1), "gpu_freq_mhz": rng.choice([306, 408, 612]), "gpu_max_freq_mhz": 918, "power_mode": "25W", "power_rails_mw": {"VDD_IN": rng.randint(5800, 8200), "VDD_CPU_GPU_CV": rng.randint(1400, 3000), "VDD_SOC": rng.randint(1300, 1900)}}}),
            _variant("high_load", ["get_gpu_and_power"], snapshot={"get_gpu_and_power": {"gpu_load_percent": round(rng.uniform(90.0, 99.5), 1), "gpu_freq_mhz": 918, "gpu_max_freq_mhz": 918, "power_mode": "25W", "power_rails_mw": {"VDD_IN": rng.randint(17500, 23500), "VDD_CPU_GPU_CV": rng.randint(11000, 15500), "VDD_SOC": rng.randint(2500, 3500)}}}),
        ]

    if name == "single_jetson_status":
        cool, hot = round(rng.uniform(42.0, 54.0), 1), round(rng.uniform(82.0, 91.0), 1)
        return [
            _variant("healthy", ["get_jetson_status"], snapshot={"get_jetson_status": {"load_1m": round(rng.uniform(0.4, 1.5), 2), "mem_available_kib": rng.randint(3_800_000, 5_000_000), "disk_used_percent": round(rng.uniform(18.0, 48.0), 1), "temperatures_c": {"cpu-thermal": cool, "gpu-thermal": cool + 1.0, "tj-thermal": cool + 1.5}, "fan_pwm": rng.randint(55, 95), "fan_rpm": rng.randint(1100, 2200), "nvme_temp_c": round(cool - 4.0, 1)}}),
            _variant("thermal_warning", ["get_jetson_status"], snapshot={"get_jetson_status": {"load_1m": round(rng.uniform(2.5, 4.5), 2), "mem_available_kib": rng.randint(2_500_000, 3_800_000), "disk_used_percent": round(rng.uniform(25.0, 55.0), 1), "temperatures_c": {"cpu-thermal": hot - 1.5, "gpu-thermal": hot, "tj-thermal": hot + 2.0}, "fan_pwm": 255, "fan_rpm": rng.choice([0, 4800, 5200]), "nvme_temp_c": round(hot - 12.0, 1)}}),
        ]

    if name == "single_top_or_logs":
        if any(k in q for k in ("log", "error")):
            return [_variant(rng.choice(["healthy", "service_unresponsive"]), ["get_service_logs_tail"])]
        return [_variant(rng.choice(["healthy", "high_load"]), ["get_top_processes"])]

    if name == "composite_multi":
        checks = _infer_checks_from_question(question)
        return [_variant(rng.choice(_observable_scenarios_for_checks(checks)), ["collect_service_diagnostics", *checks])]

    if name == "triage_multistep":
        second_sc = rng.choice(["healthy", "memory_growth"])
        followups = [c for c in _infer_checks_from_question(question) if c != "service_health"]
        disjunctive = bool(re.search(r"\b(logs?|memory|rss|cpu|hardware|load|thermals?)\s*(?:or|/)\s*(logs?|memory|rss|cpu|hardware|load|thermals?)\b", q))
        tools = ["get_service_health"]
        if second_sc == "memory_growth":
            tools.append("get_process_memory_history")
        if followups and not disjunctive:
            tools.extend(_CHECK_TO_TOOL[c] for c in followups if _CHECK_TO_TOOL[c] not in tools)
        return [
            _variant("service_unresponsive", ["get_service_health"], max_tool_calls=1),
            _variant(second_sc, tools, max_tool_calls=max(3, len(tools))),
        ]

    # sampling_bounds_and_unresolved
    checks = _infer_checks_from_question(question)
    primary = checks[0] if checks else "process_memory"
    tool = _CHECK_TO_TOOL[primary]
    if any(k in q for k in ("unconfigured", "unavailable", "isn't configured", "not configured", "readable")):
        err = "Service log path is unconfigured" if primary == "service_logs" else "Target PID is unconfigured"
        return [_variant("healthy", [tool], expected_status="unresolved", max_tool_calls=2, snapshot={tool: {"ok": False, "error": err}})]
    return [_variant(rng.choice(_observable_scenarios_for_checks([primary])), [tool])]


def generate_dataset(questions_file: Path, out_dir: Path, seed: int = 42) -> dict[str, int]:
    """Build deduplicated train/val/test JSONL splits from ``questions_file``."""
    preloaded: dict[str, list[str]] = json.loads(questions_file.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    seen: set[str] = set()
    groups: list[list[dict[str, Any]]] = []
    case_idx = 0

    for bucket in BUCKETS:
        for p_idx, raw_q in enumerate(preloaded.get(bucket.name, [])):
            question = raw_q.strip()
            norm = re.sub(r"[\s\W_]+", "", question.lower())
            if not norm or norm in seen:
                continue
            seen.add(norm)
            group_id = f"{bucket.name}-g{p_idx:04d}-{hashlib.sha1(question.encode()).hexdigest()[:6]}"
            rows: list[dict[str, Any]] = []
            for v_idx, var in enumerate(_make_snapshots_for_bucket(bucket, rng, question)):
                case_idx += 1
                exp_args = _infer_expected_tool_args(question, var["required_tools"]) or None
                rows.append(
                    {
                        "case_id": f"n12-{case_idx:05d}",
                        "group_id": group_id,
                        "bucket": bucket.name,
                        "variant": v_idx,
                        "question": question,
                        **var,
                        "expected_tool_args": exp_args,
                    }
                )
            groups.append(rows)

    # Split strictly by group_id (70% train / 15% val / 15% test) to prevent leakage
    rng.shuffle(groups)
    n_groups = len(groups)
    n_train = max(1, int(n_groups * 0.70))
    n_val = max(1, int(n_groups * 0.15)) if n_groups >= 3 else 0
    splits = {
        "train": [c for g in groups[:n_train] for c in g],
        "val": [c for g in groups[n_train : n_train + n_val] for c in g],
        "test": [c for g in groups[n_train + n_val :] for c in g],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split_name, rows in splits.items():
        (out_dir / f"{split_name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        counts[split_name] = len(rows)

    manifest = {"questions_file": str(questions_file), "seed": seed, "total_groups": n_groups, "counts": counts}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Build N12 replay cases & Gold labels from a questions JSON file")
    parser.add_argument("--questions-file", type=Path, default=Path("outputs/questions_en.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cases"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = generate_dataset(questions_file=args.questions_file, out_dir=args.out_dir, seed=args.seed)
    print(json.dumps({"out_dir": str(args.out_dir), "counts": counts}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
