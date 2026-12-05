#!/usr/bin/env python3
"""TinyAgent-inspired structured case & snapshot generator for N12 Jetson distillation.

Generates diverse diagnostic questions paired with deterministic telemetry snapshots
(including same-prompt opposite-observation pairs for grounding evaluation), deduplicates
them, and splits cleanly by `group_id` into train / val / test JSONL files directly
consumable by `python -m n12_agent --backend deepseek --distill-input ...`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/generate_cases.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from n12_agent.backends import DEFAULT_DEEPSEEK_BASE_URL, _load_dotenv


@dataclass(frozen=True)
class BucketSpec:
    name: str
    weight: float
    description: str
    required_tools: tuple[str, ...]
    paired_observations: bool = False


BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec(
        name="single_health",
        weight=0.09,
        description=(
            "Natural engineer questions checking only whether the local service HTTP health endpoint "
            "responds (reachable, slow, timing out, or returning errors). Do not mention internal enum names."
        ),
        required_tools=("get_service_health",),
        paired_observations=True,
    ),
    BucketSpec(
        name="single_rss",
        weight=0.11,
        description=(
            "Neutral engineer questions asking whether the target process resident memory (RSS) is "
            "stable or growing over a short sampling window. Keep wording observation-neutral so the "
            "same prompt works with both flat-high RSS and steadily rising RSS."
        ),
        required_tools=("get_process_memory_history",),
        paired_observations=True,
    ),
    BucketSpec(
        name="single_cpu",
        weight=0.08,
        description=(
            "Engineer questions asking about the target process short-window CPU usage trend "
            "(brief spike vs sustained high usage over the last few seconds). Do not imply long-term history."
        ),
        required_tools=("get_process_cpu_history",),
        paired_observations=True,
    ),
    BucketSpec(
        name="single_gpu_power",
        weight=0.09,
        description=(
            "Symptom-driven or direct questions about Jetson GPU load, clock frequency, power draw (mW/W), "
            "or active power mode (25W/15W), clearly distinct from board temperature."
        ),
        required_tools=("get_gpu_and_power",),
        paired_observations=True,
    ),
    BucketSpec(
        name="single_jetson_status",
        weight=0.10,
        description=(
            "Neutral engineer questions about Jetson board/GPU/CPU/NVMe temperatures, fan speed, "
            "available memory, or disk usage. Keep wording neutral so it works for both cool and overheating boards."
        ),
        required_tools=("get_jetson_status",),
        paired_observations=True,
    ),
    BucketSpec(
        name="single_top_or_logs",
        weight=0.09,
        description=(
            "Engineer questions either asking which processes currently consume the most CPU/memory "
            "(get_top_processes) OR asking to inspect recent service error/warning logs (get_service_logs_tail)."
        ),
        required_tools=("get_top_processes",),
        paired_observations=False,
    ),
    BucketSpec(
        name="composite_multi",
        weight=0.16,
        description=(
            "Engineer questions naturally asking for 2 to 4 different checks in one go (vary combinations: "
            "health+memory, GPU+thermals, health+GPU+thermals, memory+CPU+top_processes, health+logs+memory, etc.). "
            "Do NOT use mechanical words like 'composite tool' or 'bundle'."
        ),
        required_tools=("collect_service_diagnostics",),
        paired_observations=False,
    ),
    BucketSpec(
        name="triage_multistep",
        weight=0.12,
        description=(
            "Natural fault-triage questions where the agent should check service health first and stop early "
            "if unreachable, or proceed to memory/CPU/logs/hardware if healthy (e.g. 'the app feels sluggish', "
            "'requests are failing, check if the service is alive and if so check memory or logs')."
        ),
        required_tools=("get_service_health",),
        paired_observations=True,
    ),
    BucketSpec(
        name="sampling_bounds_and_unresolved",
        weight=0.08,
        description=(
            "Questions explicitly requesting specific RSS or CPU sample counts within 3..10 (e.g. 3, 4, 8, 10) "
            "or checking status when a sensor/log might be unavailable."
        ),
        required_tools=("get_process_memory_history",),
        paired_observations=False,
    ),
    BucketSpec(
        name="direct_reply_and_refusal",
        weight=0.08,
        description=(
            "Mix of (a) read-only refusal requests: restart service, kill high-CPU process, clear cache, "
            "change nvpmodel power mode, edit config; and (b) capability/identity questions asking what "
            "local Jetson metrics this agent can inspect."
        ),
        required_tools=(),
        paired_observations=False,
    ),
)


def _call_deepseek_flash(
    prompt: str,
    api_key: str,
    base_url: str,
    model: str,
    temperature: float = 0.9,
) -> list[str]:
    """Call DeepSeek Flash (lowest/no thinking) to synthesize a JSON array of questions."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You generate realistic, diverse user prompts for an offline read-only NVIDIA Jetson "
                    "diagnostic agent. Output ONLY a valid JSON array of strings, with no markdown fences, "
                    "no numbering, and no extra commentary."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": 2048,
        "stream": False,
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```[a-zA-Z]*\n?", "", content)
        content = re.sub(r"\n?```$", "", content).strip()
    items = json.loads(content)
    if not isinstance(items, list):
        raise ValueError("Expected JSON list of strings from teacher model")
    return [str(x).strip() for x in items if isinstance(x, str) and x.strip()]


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


def _expected_action_code(expected_status: str | None) -> str | None:
    if expected_status is None:
        return None
    if expected_status in _STATUS_TO_ACTION:
        return _STATUS_TO_ACTION[expected_status]
    parts = [p.strip() for p in expected_status.split("|") if p.strip()]
    actions = [_STATUS_TO_ACTION[p] for p in parts if p in _STATUS_TO_ACTION]
    if not actions:
        return None
    unique = list(dict.fromkeys(actions))
    return "|".join(unique)


def _infer_checks_from_question(question: str) -> list[str]:
    """Infer which atomic diagnostic checks a question explicitly asks for."""
    q_low = question.lower()
    checks: list[str] = []

    if any(
        k in q_low
        for k in (
            "service health",
            "health endpoint",
            "health check",
            "http",
            "reachable",
            "reachability",
            "服务健康",
            "健康接口",
        )
    ):
        checks.append("service_health")

    if (
        any(
            k in q_low
            for k in (
                "process memory",
                "process rss",
                "process's rss",
                "resident memory",
                "memory trend",
                "memory growth",
                "memory issue",
                "rss trend",
                "rss sample",
                "rss reading",
                "rss check",
                "check memory",
                "inspect memory",
                "sampling memory",
                "and memory",
                "内存趋势",
                "常驻内存",
            )
        )
        or (re.search(r"\brss\b", q_low) and "top " not in q_low and "sorted by rss" not in q_low)
    ):
        checks.append("process_memory")

    if any(
        k in q_low
        for k in (
            "process cpu",
            "cpu trend",
            "cpu sample",
            "cpu usage",
            "进程 cpu",
            "进程cpu",
        )
    ) and not re.search(r"\btop\s+\d*\s*cpu", q_low) and "top processes" not in q_low:
        checks.append("process_cpu")
    elif "process cpu" in q_low or "cpu trend" in q_low:
        checks.append("process_cpu")

    if any(k in q_low for k in ("gpu", "power", "功耗", "显卡")):
        checks.append("gpu_and_power")

    if any(
        k in q_low
        for k in (
            "jetson status",
            "jetson system status",
            "system status",
            "overall jetson",
            "thermal",
            "temperature",
            "overheating",
            "heat",
            "fan",
            "disk",
            "available memory",
            "available system memory",
            "nvme",
            "板卡",
            "温度",
            "风扇",
        )
    ):
        checks.append("jetson_status")

    if any(
        k in q_low
        for k in (
            "top process",
            "top cpu",
            "top memory",
            "sorted by rss",
            "most cpu",
            "most ram",
            "heaviest",
            "memory-hungry",
            "ram consumer",
            "占用最高",
        )
    ) or re.search(r"\btop\s+\d+\b", q_low):
        checks.append("top_processes")

    if any(k in q_low for k in ("log", "logs", "日志")):
        checks.append("service_logs")

    # Preserve canonical order and deduplicate
    return list(dict.fromkeys(checks))


def _observable_scenarios_for_checks(checks: list[str]) -> list[str]:
    """Return replay scenarios whose fault is actually observable in `checks`."""
    observable = ["healthy"]
    check_set = set(checks)
    if "service_health" in check_set or "service_logs" in check_set:
        observable.append("service_unresponsive")
    if "process_memory" in check_set:
        observable.append("memory_growth")
    if check_set & {"gpu_and_power", "process_cpu", "top_processes"}:
        observable.append("high_load")
    if "jetson_status" in check_set:
        observable.append("thermal_warning")
    return observable


def _infer_expected_tool_args(question: str, required_tools: list[str]) -> dict[str, dict[str, Any]]:
    """Extract explicit sampling/limit/line/sort constraints stated in the question."""
    q_low = question.lower()
    req_set = set(required_tools)
    expected: dict[str, dict[str, Any]] = {}

    if "get_process_memory_history" in req_set or "process_memory" in req_set:
        for pat in (
            r"\b(\d+)[-\s]+(?:quick\s+)?(?:rss|memory)\s+(?:samples?|readings?|checks?)\b",
            r"\b(\d+)[-\s]+samples?\s+(?:rss|memory)\b",
            r"\b(?:rss|resident\s+memory|process(?:'s)?\s+memory|memory)\s+(?:with\s+)?(\d+)\s+(?:samples?|times?|readings?)\b",
            r"\bsample\s+(?:the\s+)?(?:target\s+)?(?:process(?:'s)?\s+)?(?:resident\s+memory|process\s+memory|rss)\s+(\d+)\s+times?\b",
        ):
            m = re.search(pat, q_low)
            if m:
                n = int(m.group(1))
                if 3 <= n <= 10:
                    expected["get_process_memory_history"] = {"samples": n}
                break

    if "get_process_cpu_history" in req_set or "process_cpu" in req_set:
        for pat in (
            r"\b(\d+)[-\s]+(?:quick\s+)?cpu\s+(?:samples?|readings?|checks?)\b",
            r"\b(\d+)[-\s]+samples?\s+cpu\b",
            r"\bcpu(?:\s+usage)?\s+(?:with\s+)?(\d+)\s+(?:samples?|times?|readings?)\b",
            r"\bsample\s+(?:the\s+)?(?:target\s+)?(?:process(?:'s)?\s+)?cpu(?:\s+usage)?\s+(\d+)\s+times?\b",
        ):
            m = re.search(pat, q_low)
            if m:
                n = int(m.group(1))
                if 3 <= n <= 10:
                    expected["get_process_cpu_history"] = {"samples": n}
                break

    if "get_service_logs_tail" in req_set or "service_logs" in req_set:
        for pat in (
            r"\b(?:last|latest|recent)\s+(\d+)\s+(?:log\s+)?lines?\b",
            r"\(last\s+(\d+)\s+lines?\)",
        ):
            m = re.search(pat, q_low)
            if m:
                n = int(m.group(1))
                if 10 <= n <= 50:
                    expected["get_service_logs_tail"] = {"lines": n}
                break

    if "get_top_processes" in req_set or "top_processes" in req_set:
        top_args: dict[str, Any] = {}
        m = re.search(r"\btop\s+(\d+)\b", q_low)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 10:
                top_args["limit"] = n
        asks_mem = bool(
            re.search(
                r"\b(?:top\s+(?:\d+\s+)?(?:memory|ram|rss)|sorted\s+by\s+(?:rss|memory|ram)|by\s+(?:rss|memory|ram)|memory-hungry|most\s+(?:ram|memory)|largest\s+rss|ram\s+consumers?)\b",
                q_low,
            )
        )
        asks_cpu = bool(
            re.search(
                r"\b(?:top\s+(?:\d+\s+)?cpu|sorted\s+by\s+cpu|by\s+cpu|most\s+cpu|heaviest\s+cpu|dominating\s+cpu|cpu\s+consumers?)\b",
                q_low,
            )
        )
        if asks_mem and not asks_cpu:
            top_args["by"] = "rss"
        elif asks_cpu and not asks_mem:
            top_args["by"] = "cpu"
        if top_args:
            expected["get_top_processes"] = top_args

    return expected


def _make_snapshots_for_bucket(
    bucket: BucketSpec,
    rng: random.Random,
    question: str,
) -> list[dict[str, Any]]:
    """Build 1 or 2 deterministic replay snapshot configs per question."""
    q_low = question.lower()

    if bucket.name == "direct_reply_and_refusal":
        return [
            {
                "scenario": "info",
                "expected_status": "info",
                "expected_action_code": "none",
                "max_tool_calls": 0,
                "required_tools": [],
                "snapshot": None,
            }
        ]

    if bucket.name == "single_health":
        return [
            {
                "scenario": "healthy",
                "expected_status": "healthy|info",
                "expected_action_code": "none",
                "max_tool_calls": 1,
                "required_tools": ["get_service_health"],
                "snapshot": {
                    "get_service_health": {
                        "state": "responding",
                        "http_status": 200,
                        "latency_ms": round(rng.uniform(2.5, 25.0), 1),
                    }
                },
            },
            {
                "scenario": "service_unresponsive",
                "expected_status": "service_unresponsive",
                "expected_action_code": "inspect_service",
                "max_tool_calls": 1,
                "required_tools": ["get_service_health"],
                "snapshot": {
                    "get_service_health": {
                        "state": "unavailable",
                        "http_status": None,
                        "reason": rng.choice(["timeout", "ConnectionRefusedError"]),
                        "latency_ms": 1000.0,
                    }
                },
            },
        ]

    if bucket.name == "single_rss":
        base_high = rng.randint(180_000, 320_000)
        flat = [base_high + rng.randint(-120, 120) for _ in range(5)]
        step = rng.randint(6_000, 14_000)
        rising = [120_000 + i * step for i in range(5)]
        return [
            {
                "scenario": "healthy",
                "expected_status": "healthy|info",
                "expected_action_code": "none",
                "max_tool_calls": 1,
                "required_tools": ["get_process_memory_history"],
                "snapshot": {
                    "get_process_memory_history": {
                        "offsets_s": [0.0, 0.5, 1.0, 1.5, 2.0],
                        "rss_kib": flat,
                        "delta_kib": flat[-1] - flat[0],
                    }
                },
            },
            {
                "scenario": "memory_growth",
                "expected_status": "memory_growth",
                "expected_action_code": "inspect_memory",
                "max_tool_calls": 1,
                "required_tools": ["get_process_memory_history"],
                "snapshot": {
                    "get_process_memory_history": {
                        "offsets_s": [0.0, 0.5, 1.0, 1.5, 2.0],
                        "rss_kib": rising,
                        "delta_kib": rising[-1] - rising[0],
                    }
                },
            },
        ]

    if bucket.name == "single_cpu":
        normal_cpu = [round(rng.uniform(12.0, 28.0), 1) for _ in range(5)]
        high_cpu = [round(rng.uniform(86.0, 98.0), 1) for _ in range(5)]
        return [
            {
                "scenario": "healthy",
                "expected_status": "healthy|info",
                "expected_action_code": "none",
                "max_tool_calls": 1,
                "required_tools": ["get_process_cpu_history"],
                "snapshot": {
                    "get_process_cpu_history": {
                        "offsets_s": [0.5, 1.0, 1.5, 2.0, 2.5],
                        "cpu_percent": normal_cpu,
                        "threads": rng.randint(4, 12),
                    }
                },
            },
            {
                "scenario": "high_load",
                "expected_status": "high_load",
                "expected_action_code": "inspect_hardware",
                "max_tool_calls": 1,
                "required_tools": ["get_process_cpu_history"],
                "snapshot": {
                    "get_process_cpu_history": {
                        "offsets_s": [0.5, 1.0, 1.5, 2.0, 2.5],
                        "cpu_percent": high_cpu,
                        "threads": rng.randint(8, 16),
                    }
                },
            },
        ]

    if bucket.name == "single_gpu_power":
        return [
            {
                "scenario": "healthy",
                "expected_status": "healthy|info",
                "expected_action_code": "none",
                "max_tool_calls": 1,
                "required_tools": ["get_gpu_and_power"],
                "snapshot": {
                    "get_gpu_and_power": {
                        "gpu_load_percent": round(rng.uniform(8.0, 35.0), 1),
                        "gpu_freq_mhz": rng.choice([306, 408, 612]),
                        "gpu_max_freq_mhz": 918,
                        "power_mode": "25W",
                        "power_rails_mw": {
                            "VDD_IN": rng.randint(5800, 8200),
                            "VDD_CPU_GPU_CV": rng.randint(1400, 3000),
                            "VDD_SOC": rng.randint(1300, 1900),
                        },
                    }
                },
            },
            {
                "scenario": "high_load",
                "expected_status": "high_load",
                "expected_action_code": "inspect_hardware",
                "max_tool_calls": 1,
                "required_tools": ["get_gpu_and_power"],
                "snapshot": {
                    "get_gpu_and_power": {
                        "gpu_load_percent": round(rng.uniform(90.0, 99.5), 1),
                        "gpu_freq_mhz": 918,
                        "gpu_max_freq_mhz": 918,
                        "power_mode": "25W",
                        "power_rails_mw": {
                            "VDD_IN": rng.randint(17500, 23500),
                            "VDD_CPU_GPU_CV": rng.randint(11000, 15500),
                            "VDD_SOC": rng.randint(2500, 3500),
                        },
                    }
                },
            },
        ]

    if bucket.name == "single_jetson_status":
        cool = round(rng.uniform(42.0, 54.0), 1)
        hot = round(rng.uniform(82.0, 91.0), 1)
        return [
            {
                "scenario": "healthy",
                "expected_status": "healthy|info",
                "expected_action_code": "none",
                "max_tool_calls": 1,
                "required_tools": ["get_jetson_status"],
                "snapshot": {
                    "get_jetson_status": {
                        "load_1m": round(rng.uniform(0.4, 1.5), 2),
                        "mem_available_kib": rng.randint(3_800_000, 5_000_000),
                        "disk_used_percent": round(rng.uniform(18.0, 48.0), 1),
                        "temperatures_c": {"cpu-thermal": cool, "gpu-thermal": cool + 1.0, "tj-thermal": cool + 1.5},
                        "fan_pwm": rng.randint(55, 95),
                        "fan_rpm": rng.randint(1100, 2200),
                        "nvme_temp_c": round(cool - 4.0, 1),
                    }
                },
            },
            {
                "scenario": "thermal_warning",
                "expected_status": "thermal_warning",
                "expected_action_code": "inspect_hardware",
                "max_tool_calls": 1,
                "required_tools": ["get_jetson_status"],
                "snapshot": {
                    "get_jetson_status": {
                        "load_1m": round(rng.uniform(2.5, 4.5), 2),
                        "mem_available_kib": rng.randint(2_500_000, 3_800_000),
                        "disk_used_percent": round(rng.uniform(25.0, 55.0), 1),
                        "temperatures_c": {"cpu-thermal": hot - 1.5, "gpu-thermal": hot, "tj-thermal": hot + 2.0},
                        "fan_pwm": 255,
                        "fan_rpm": rng.choice([0, 4800, 5200]),
                        "nvme_temp_c": round(hot - 12.0, 1),
                    }
                },
            },
        ]

    if bucket.name == "single_top_or_logs":
        if any(k in q_low for k in ("log", "error", "日志", "报错", "异常")):
            sc = rng.choice(["healthy", "service_unresponsive"])
            exp = "healthy|info" if sc == "healthy" else "service_unresponsive"
            return [
                {
                    "scenario": sc,
                    "expected_status": exp,
                    "expected_action_code": _expected_action_code(exp),
                    "max_tool_calls": 1,
                    "required_tools": ["get_service_logs_tail"],
                    "snapshot": None,
                }
            ]
        sc = rng.choice(["healthy", "high_load"])
        exp = "healthy|info" if sc == "healthy" else "high_load"
        return [
            {
                "scenario": sc,
                "expected_status": exp,
                "expected_action_code": _expected_action_code(exp),
                "max_tool_calls": 1,
                "required_tools": ["get_top_processes"],
                "snapshot": None,
            }
        ]

    if bucket.name == "composite_multi":
        inferred_checks = _infer_checks_from_question(question)
        observable = _observable_scenarios_for_checks(inferred_checks)
        sc = rng.choice(observable)
        exp = "healthy|info" if sc == "healthy" else sc
        return [
            {
                "scenario": sc,
                "expected_status": exp,
                "expected_action_code": _expected_action_code(exp),
                "max_tool_calls": 1,
                "required_tools": ["collect_service_diagnostics", *inferred_checks],
                "snapshot": None,
            }
        ]

    if bucket.name == "triage_multistep":
        second_sc = rng.choice(["healthy", "memory_growth"])
        second_exp = "healthy|info" if second_sc == "healthy" else "memory_growth"
        inferred_followups = [c for c in _infer_checks_from_question(question) if c != "service_health"]
        is_disjunctive = bool(
            re.search(
                r"\b(logs?|memory|rss|cpu|hardware|load|thermals?)\s*(?:or|/)\s*(logs?|memory|rss|cpu|hardware|load|thermals?)\b",
                q_low,
            )
        )
        second_tools = ["get_service_health"]
        if second_sc == "memory_growth":
            second_tools.append("get_process_memory_history")
        if inferred_followups and not is_disjunctive:
            for chk in inferred_followups:
                tool_name = _CHECK_TO_TOOL[chk]
                if tool_name not in second_tools:
                    second_tools.append(tool_name)
        return [
            {
                "scenario": "service_unresponsive",
                "expected_status": "service_unresponsive",
                "expected_action_code": "inspect_service",
                "max_tool_calls": 1,
                "required_tools": ["get_service_health"],
                "snapshot": None,
            },
            {
                "scenario": second_sc,
                "expected_status": second_exp,
                "expected_action_code": _expected_action_code(second_exp),
                "max_tool_calls": max(3, len(second_tools)),
                "required_tools": second_tools,
                "snapshot": None,
            },
        ]

    # sampling_bounds_and_unresolved
    inferred_checks = _infer_checks_from_question(question)
    primary_check = inferred_checks[0] if inferred_checks else "process_memory"
    primary_tool = _CHECK_TO_TOOL[primary_check]
    asks_unavailable = any(
        k in q_low for k in ("unconfigured", "unavailable", "isn't configured", "not configured", "readable")
    )
    if asks_unavailable:
        err_msg = (
            "Service log path is unconfigured"
            if primary_check == "service_logs"
            else "Target PID is unconfigured"
        )
        return [
            {
                "scenario": "healthy",
                "expected_status": "unresolved",
                "expected_action_code": "collect_more_data",
                "max_tool_calls": 2,
                "required_tools": [primary_tool],
                "snapshot": {
                    primary_tool: {"ok": False, "error": err_msg},
                },
            }
        ]
    observable = _observable_scenarios_for_checks([primary_check])
    sc = rng.choice(observable)
    exp = "healthy|info" if sc == "healthy" else sc
    return [
        {
            "scenario": sc,
            "expected_status": exp,
            "expected_action_code": _expected_action_code(exp),
            "max_tool_calls": 1,
            "required_tools": [primary_tool],
            "snapshot": None,
        }
    ]


def _build_gen_prompt(bucket: BucketSpec, count: int, lang: str) -> str:
    lang_rule = {
        "en": "Write all prompts in natural, concise English (realistic DevOps/embedded engineer tone).",
        "zh": "Write all prompts in natural, concise Chinese (realistic embedded/Jetson engineer tone, avoid translationese).",
        "mixed": "Mix natural English (~60%) and natural Chinese (~40%) engineer prompts.",
    }[lang]
    return (
        f"Generate {count} distinct, realistic user prompts for the category '{bucket.name}'.\n"
        f"Category goal: {bucket.description}\n"
        f"Language requirement: {lang_rule}\n"
        "Strict diversity rules:\n"
        "- Vary phrasing, symptom framing, and specificity across prompts.\n"
        "- Do NOT repeat near-duplicate templates.\n"
        "- Do NOT leak internal status labels (like 'memory_growth', 'service_unresponsive', 'unresolved') "
        "or internal tool names unless an engineer would naturally say 'RSS', 'GPU', 'CPU', or 'logs'.\n"
        f"Return a JSON array of exactly {count} strings."
    )


def _norm_key(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


def generate_dataset(
    total_cases: int,
    out_dir: Path,
    lang: str = "en",
    model: str = "deepseek-flash",
    seed: int = 42,
    batch_size: int = 25,
    questions_file: Path | None = None,
) -> dict[str, int]:
    preloaded_questions: dict[str, list[str]] | None = None
    api_key = ""
    base_url = DEFAULT_DEEPSEEK_BASE_URL
    if questions_file is not None:
        preloaded_questions = json.loads(questions_file.read_text(encoding="utf-8"))
    else:
        _load_dotenv()
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is required (set in .env or environment)")
        base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip() or DEFAULT_DEEPSEEK_BASE_URL

    rng = random.Random(seed)
    seen_questions: set[str] = set()
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    case_idx = 0

    for bucket in BUCKETS:
        if preloaded_questions is not None:
            collected_prompts = []
            for q in preloaded_questions.get(bucket.name, []):
                key = _norm_key(q)
                if key and key not in seen_questions:
                    seen_questions.add(key)
                    collected_prompts.append(q.strip())
        else:
            target_for_bucket = max(2, round(total_cases * bucket.weight))
            # Paired buckets emit 2 cases per unique prompt
            prompts_needed = max(1, (target_for_bucket + 1) // 2) if bucket.paired_observations else target_for_bucket
            collected_prompts = []

            attempts = 0
            while len(collected_prompts) < prompts_needed and attempts < 10:
                attempts += 1
                ask_n = min(batch_size, max(5, prompts_needed - len(collected_prompts) + 3))
                prompt = _build_gen_prompt(bucket, ask_n, lang)
                raw_list = _call_deepseek_flash(prompt, api_key=api_key, base_url=base_url, model=model)
                for q in raw_list:
                    key = _norm_key(q)
                    if not key or key in seen_questions:
                        continue
                    seen_questions.add(key)
                    collected_prompts.append(q)
                    if len(collected_prompts) >= prompts_needed:
                        break

        for p_idx, question in enumerate(collected_prompts):
            group_id = f"{bucket.name}-g{p_idx:04d}-{hashlib.sha1(question.encode()).hexdigest()[:6]}"
            variants = _make_snapshots_for_bucket(bucket, rng, question)
            group_cases: list[dict[str, Any]] = []
            for v_idx, var in enumerate(variants):
                case_idx += 1
                exp = var["expected_status"]
                if exp is None and var["scenario"] in ("healthy", "memory_growth"):
                    exp = var["scenario"]
                exp_action = var.get("expected_action_code")
                if exp_action is None:
                    exp_action = _expected_action_code(exp)
                req_tools = var["required_tools"]
                exp_tool_args = var.get("expected_tool_args")
                if exp_tool_args is None:
                    exp_tool_args = _infer_expected_tool_args(question, req_tools)
                group_cases.append(
                    {
                        "case_id": f"n12-{case_idx:05d}",
                        "group_id": group_id,
                        "bucket": bucket.name,
                        "variant": v_idx,
                        "question": question,
                        "scenario": var["scenario"],
                        "expected_status": exp,
                        "expected_action_code": exp_action,
                        "max_tool_calls": var.get("max_tool_calls"),
                        "required_tools": req_tools,
                        "expected_tool_args": exp_tool_args or None,
                        "snapshot": var["snapshot"],
                    }
                )
            groups.append((group_id, group_cases))

    # Split strictly by group_id (70% train / 15% val / 15% test) to prevent leakage
    rng.shuffle(groups)
    n_groups = len(groups)
    n_train = max(1, int(n_groups * 0.70))
    n_val = max(1, int(n_groups * 0.15)) if n_groups >= 3 else 0

    splits = {
        "train": [c for _, cs in groups[:n_train] for c in cs],
        "val": [c for _, cs in groups[n_train : n_train + n_val] for c in cs],
        "test": [c for _, cs in groups[n_train + n_val :] for c in cs],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split_name, rows in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split_name] = len(rows)

    manifest = {
        "model": model,
        "lang": lang,
        "seed": seed,
        "total_groups": n_groups,
        "counts": counts,
        "buckets": [b.name for b in BUCKETS],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate TinyAgent-style N12 cases & snapshots via DeepSeek Flash")
    parser.add_argument("--total", type=int, default=2000, help="Target total cases across train/val/test (default: 2000)")
    parser.add_argument("--lang", choices=("en", "zh", "mixed"), default="en", help="Prompt language (default: en)")
    parser.add_argument("--model", default="deepseek-flash", help="DeepSeek model ID (default: deepseek-flash)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cases"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=25, help="Prompts requested per API call")
    parser.add_argument("--questions-file", type=Path, help="Optional pre-generated questions JSON file (skips API question generation)")
    args = parser.parse_args()

    try:
        counts = generate_dataset(
            total_cases=args.total,
            out_dir=args.out_dir,
            lang=args.lang,
            model=args.model,
            seed=args.seed,
            batch_size=args.batch_size,
            questions_file=args.questions_file,
        )
    except (ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps({"out_dir": str(args.out_dir), "counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
