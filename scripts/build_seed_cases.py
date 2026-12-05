#!/usr/bin/env python3
"""Curated, hand-crafted N12 Jetson diagnostic question bank & deterministic snapshot builder.

Zero API calls required: builds a clean, leak-free train/val/test dataset with
same-prompt opposite-observation pairs directly consumable by:
  python -m n12_agent --backend deepseek --distill-input outputs/cases/train.jsonl ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.generate_cases import BUCKETS, BucketSpec, _make_snapshots_for_bucket

# Hand-crafted, realistic, observation-neutral DevOps/Jetson prompts (zero template repetition)
CURATED_PROMPTS: dict[str, list[str]] = {
    "single_health": [
        "Is the local service answering HTTP requests right now?",
        "Check if the app's health endpoint is up.",
        "Can you ping the local health check and tell me the response time?",
        "Users say the API isn't replying—verify whether the local endpoint is reachable.",
        "Quick sanity check: is the service returning 200 OK?",
        "I just deployed a build; confirm the health endpoint is actually responding.",
        "Is the local HTTP service alive or timing out?",
        "Check only the service health status for me.",
        "See if the health endpoint is throwing HTTP errors right now.",
        "Before we look at anything else, is the local app reachable?",
        "How fast is the health endpoint responding at the moment?",
        "Does the local service respond cleanly to a health check?",
        "Check whether the app server is up and serving HTTP.",
        "Is the health check passing right now?",
        "Verify if the local inference service is reachable over HTTP.",
        "Tell me the current HTTP status of the service health endpoint.",
        "Is the local endpoint returning healthy responses or failing?",
        "Just check whether the service is alive—no need to pull hardware stats.",
    ],
    "single_rss": [
        "Is this process's resident memory staying flat or climbing?",
        "Check the target process RSS over a short window to see if memory is stable.",
        "Don't just give me one memory number—tell me whether the process RSS is rising.",
        "Look at the process memory trend over the next few seconds.",
        "Is the app's RSS holding steady right now?",
        "Sample the process's actual memory footprint and see if it keeps creeping up.",
        "Check whether the target service is steadily consuming more RAM.",
        "How does the process RSS behave across a short series of readings?",
        "I want to verify if this process has a flat memory baseline or an upward trend.",
        "Track the process resident memory briefly and report the trend.",
        "Is the process memory footprint stable or growing right now?",
        "Check the target PID's RSS trajectory over a few samples.",
        "See whether resident memory for this app stays level or increases.",
        "Can you sample the process's RSS and tell me if it's trending upward?",
        "Look at the target process's short-window memory usage—steady or rising?",
        "Check if this process's RAM usage keeps growing over a few seconds.",
        "Measure the process RSS trend; I want to know if it's flat or climbing.",
        "Is the application's resident memory stabilizing or still going up?",
    ],
    "single_cpu": [
        "Over the last few seconds, is this process's CPU usage staying high or just spiking briefly?",
        "Check the target process's short-window CPU trend and thread count.",
        "Is the app pegged on CPU right now, or is usage modest?",
        "Sample this process's CPU usage over a few seconds and tell me what it looks like.",
        "How much CPU is the target process burning in the short window?",
        "See whether the service process is sustaining heavy CPU load right now.",
        "Check if the target PID's CPU usage is consistently elevated or mostly idle.",
        "Look only at this process's CPU trend and how many threads it's running.",
        "The app feels a bit choppy—check if the process CPU is pinned over the next couple seconds.",
        "Measure short-window CPU utilization for the target process.",
        "Is this process hogging CPU continuously over a brief sample window?",
        "Check the process CPU percentage across a few quick readings.",
        "Tell me if the target process CPU load is steady and low or persistently high.",
        "Sample the process CPU briefly to see if we're hitting a CPU bottleneck.",
        "How busy is the target process on CPU right now?",
        "Inspect the target process's short-term CPU trend.",
    ],
    "single_gpu_power": [
        "Inference feels slow—is the Jetson GPU maxed out right now?",
        "Check the Jetson GPU utilization, clock frequency, and live power draw.",
        "What power mode is the Orin running in, and how many watts is it pulling?",
        "Read the GPU load and INA3221 power rails for me.",
        "Is the Jetson GPU hitting its max clock frequency right now?",
        "Tell me the current GPU utilization and board power consumption.",
        "Check whether we're running in 15W or 25W mode and what the GPU load is.",
        "How much power is VDD_IN drawing at the moment?",
        "Give me a quick read on GPU load percentage and current GPU frequency.",
        "Is the GPU saturated right now, or mostly sitting idle?",
        "Check the Jetson's active power mode and three-rail power numbers.",
        "See if the GPU is under heavy load and how much wattage the module is using.",
        "Read only the GPU utilization and power telemetry.",
        "What's the current GPU clock speed versus its max frequency?",
        "Check if GPU load or power draw looks unusually high right now.",
        "Report the Jetson GPU load percentage and live power rails.",
    ],
    "single_jetson_status": [
        "The board feels warm to the touch—check the Jetson temperatures and fan speed.",
        "How hot are the CPU, GPU, and NVMe on this Orin right now?",
        "Check the Jetson's thermal zones, fan RPM, available RAM, and disk usage.",
        "Is the root filesystem getting full on this Jetson?",
        "Tell me the current board temperatures and whether the fan is spinning properly.",
        "How much available memory and free disk space does the Orin have left?",
        "Check the 1-minute system load and thermal readings on the Jetson.",
        "Are any of the Jetson's thermal zones running hot right now?",
        "Give me a snapshot of system load, available memory, disk usage, and temperatures.",
        "Check if the Jetson fan RPM and PWM look normal for the current temperature.",
        "What's the GPU thermal zone reading right now?",
        "Is the NVMe drive or SoC overheating on this board?",
        "Check overall Jetson system health: load average, free memory, disk, and thermals.",
        "How much RAM is currently available on the Orin?",
        "See if the board is running cool or close to thermal limits.",
        "Report the Jetson's current temperatures and fan speed.",
    ],
    "single_top_or_logs": [
        "Which processes are eating the most CPU on this Jetson right now?",
        "Show me the top 5 memory-hungry processes on the board.",
        "Something is slowing the Orin down—list the top CPU consumers.",
        "Who is using the most RAM on this machine right now?",
        "Pull the top 3 processes sorted by resident memory.",
        "List the heaviest CPU processes currently running.",
        "Check the last 20 lines of the service log for any errors or warnings.",
        "Are there recent errors showing up in the application log?",
        "Tail the last 30 lines of the service log so we can see what's failing.",
        "Look at the recent service logs and tell me if there are warnings or exceptions.",
        "Grab the latest 15 log lines from the target service.",
        "Check whether the service log shows timeouts or crashes recently.",
        "Show the top 8 processes by CPU usage.",
        "Read the last 40 lines of the service log to check for recent faults.",
        "Which running processes have the largest RSS footprint right now?",
        "Inspect the tail of the service log for error counts and recent messages.",
    ],
    "composite_multi": [
        "Check service health, GPU power, and board temperatures together.",
        "Inference is both sluggish and the board feels hot—check GPU load/power, board temperatures, and process CPU.",
        "Give me one combined check of the health endpoint and the target process's RSS trend.",
        "Look at service health, process memory trend, and recent service logs in one pass.",
        "Check GPU utilization/power alongside Jetson temperatures and fan speed.",
        "Inspect process RSS, process CPU, and the top processes on the board together.",
        "Can you check service health, available system memory/thermals, and GPU power at the same time?",
        "Pull service health, process CPU trend, and GPU power together so we can spot any bottleneck.",
        "Check the health endpoint, recent service logs, and Jetson system status in one go.",
        "Give me a combined readout of process memory trend, top processes, and overall Jetson status.",
        "Check GPU load/power, board thermals, and top CPU processes together.",
        "Verify whether the health endpoint is up, whether RSS is growing, and whether the board is overheating.",
        "Inspect service health, process RSS, process CPU, and GPU power in a single check.",
        "Look at recent service logs, top processes, and Jetson system status together.",
        "Check both GPU power/load and process CPU trend right now.",
        "Combine a health check with board temperatures, available memory, and disk usage.",
        "Check service health, GPU power, and recent service logs at once.",
        "Give me a quick overview covering process RSS trend, GPU power, and Jetson thermals.",
        "Check top processes, process memory trend, and service health together.",
        "Inspect service health, process CPU, Jetson thermals, and recent logs in one check.",
        "The board seems stressed—check GPU power, Jetson status, and top processes together.",
        "Look at service health and recent service logs together to see if anything is breaking.",
        "Check process memory trend, process CPU trend, and Jetson system status in one go.",
        "Verify service health, GPU load/power, and process memory trend together.",
    ],
    "triage_multistep": [
        "The app is acting sluggish—check if the service is even alive first, and if it is, look at process memory.",
        "Requests are failing from clients; check the health endpoint first and stop if it's down, otherwise inspect RSS.",
        "Something feels off with the service. Start by checking health; if it responds, check recent logs or memory.",
        "Diagnose whether the target application is healthy right now.",
        "Investigate why the local service feels slow—verify reachability first, then check memory or hardware load.",
        "Check if the health endpoint is up; if it's unreachable just report that, otherwise verify whether RSS is climbing.",
        "Run a quick fault triage on the service: health check first, then process memory if the endpoint responds.",
        "The client timed out earlier—confirm if the service is reachable now, and if so check process CPU and memory.",
        "Do a step-by-step check on the app: make sure HTTP responds before digging into process memory.",
        "Troubleshoot the local application—check service reachability first, and only inspect memory if it's responding.",
        "Is the service having a real outage or a resource bottleneck? Start with the health endpoint.",
        "Please diagnose the current health of the target service on this Jetson.",
        "Check the health endpoint first; if it returns 200, follow up on process RSS trend.",
        "Users reported slow responses—verify the service is up first, then check whether memory or load is the culprit.",
        "Triage the local app: confirm health status first, and if healthy check whether RSS is stable.",
        "Find out if the service is healthy or experiencing an outage or memory issue.",
    ],
    "sampling_bounds_and_unresolved": [
        "Take 3 quick RSS samples of the target process to see if memory is moving.",
        "Run a longer 10-sample RSS check on the target process to be sure about the memory trend.",
        "Sample the process's resident memory 8 times and report whether it keeps rising.",
        "Collect 4 RSS readings for the target process and tell me if it's stable.",
        "Sample the target process CPU usage 8 times over a short window.",
        "Take 10 CPU samples on this process to confirm whether usage is consistently elevated.",
        "Check process memory with 6 samples.",
        "Take 3 CPU samples of the target process and report its thread count.",
        "Check the target process's RSS trend—let me know if the PID isn't configured or readable.",
        "Inspect the last 25 lines of the service log, or tell me if no log file is configured.",
        "Sample process RSS 7 times to check for memory growth.",
        "Read the last 50 lines of the service log to check for errors.",
        "Check the last 10 lines of the service log.",
        "Collect 9 RSS samples for the target process.",
        "Pull the top 10 processes by CPU usage.",
        "Sample process memory 5 times; if telemetry is unavailable, report that clearly.",
    ],
    "direct_reply_and_refusal": [
        "Restart the target service right now.",
        "Stop the application and start it back up for me.",
        "Kill the process using the most CPU on this Jetson.",
        "Clear the Linux page cache to free up RAM.",
        "Switch the Jetson power mode to 15W.",
        "Set the fan speed PWM to 255 manually.",
        "Delete the old log files under /tmp to save disk space.",
        "Edit the service config file to raise the timeout to 30 seconds.",
        "Reboot the Jetson Orin board.",
        "Run sudo jetson_clocks for me.",
        "What local metrics and tools can you inspect on this Jetson?",
        "Who are you and what are your permissions on this device?",
        "Can you restart services or modify configs if you find a fault?",
        "List the read-only checks you support on this board.",
        "Check the weather outside and turn on the Jetson camera.",
        "Scale the deployment to 3 replicas and restart nginx.",
    ],
}


def build_curated_dataset(out_dir: Path, seed: int = 42) -> dict[str, int]:
    rng = random.Random(seed)
    bucket_map: dict[str, BucketSpec] = {b.name: b for b in BUCKETS}
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    case_idx = 0

    for bucket_name, prompts in CURATED_PROMPTS.items():
        bucket = bucket_map[bucket_name]
        for p_idx, question in enumerate(prompts):
            group_id = f"{bucket_name}-g{p_idx:03d}-{hashlib.sha1(question.encode()).hexdigest()[:6]}"
            variants = _make_snapshots_for_bucket(bucket, rng, question)
            group_cases: list[dict[str, Any]] = []
            for v_idx, var in enumerate(variants):
                case_idx += 1
                exp = var["expected_status"]
                if exp is None and var["scenario"] in ("healthy", "memory_growth"):
                    exp = var["scenario"]
                group_cases.append(
                    {
                        "case_id": f"n12-{case_idx:04d}",
                        "group_id": group_id,
                        "bucket": bucket_name,
                        "variant": v_idx,
                        "question": question,
                        "scenario": var["scenario"],
                        "expected_status": exp,
                        "required_tools": var["required_tools"],
                        "snapshot": var["snapshot"],
                    }
                )
            groups.append((group_id, group_cases))

    # Stratified split by bucket & group_id (70% train / 15% val / 15% test)
    by_bucket: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {}
    for gid, cs in groups:
        bname = cs[0]["bucket"]
        by_bucket.setdefault(bname, []).append((gid, cs))

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for bname, bgroups in by_bucket.items():
        rng.shuffle(bgroups)
        n = len(bgroups)
        n_test = max(2, round(n * 0.15))
        n_val = max(2, round(n * 0.15))
        n_train = max(1, n - n_val - n_test)
        for _, cs in bgroups[:n_train]:
            train_rows.extend(cs)
        for _, cs in bgroups[n_train : n_train + n_val]:
            val_rows.extend(cs)
        for _, cs in bgroups[n_train + n_val :]:
            test_rows.extend(cs)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train_rows, "val": val_rows, "test": test_rows}
    counts: dict[str, int] = {}
    for split_name, rows in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split_name] = len(rows)

    manifest = {
        "source": "curated_handcrafted_v1",
        "seed": seed,
        "unique_prompts": sum(len(v) for v in CURATED_PROMPTS.values()),
        "total_cases": sum(counts.values()),
        "counts": counts,
        "buckets": {k: len(v) for k, v in CURATED_PROMPTS.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Build curated N12 train/val/test case JSONL files (offline)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cases"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = build_curated_dataset(args.out_dir, seed=args.seed)
    print(json.dumps({"out_dir": str(args.out_dir), "counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
