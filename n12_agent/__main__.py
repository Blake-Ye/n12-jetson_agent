"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import PROFILES, run_agent
from .models import LocalChatModel, ReplayModel
from .tools import SCENARIOS, JetsonTelemetry, ReplayTelemetry


BASE_MODEL = "Qwen2.5-1.5B-Instruct"


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be in 1..65535")
    return port


def main() -> int:
    parser = argparse.ArgumentParser(description="N12 Jetson diagnostic agent")
    parser.add_argument("question", nargs="?", default="请诊断当前应用是否运行正常。")
    parser.add_argument("--profile", choices=PROFILES, default="base")
    parser.add_argument("--backend", choices=("demo", "local"), default="demo")
    parser.add_argument("--telemetry", choices=("replay", "jetson"), default="replay")
    parser.add_argument("--scenario", choices=SCENARIOS, help="Synthetic replay scenario")
    parser.add_argument("--model", help="Model alias advertised by the loopback chat server")
    parser.add_argument("--model-port", type=_port, default=8080)
    parser.add_argument("--pid", type=int, help="PID monitored by the Jetson RSS tool")
    parser.add_argument("--health-port", type=_port, help="Loopback application health port")
    parser.add_argument("--health-path", default="/health")
    parser.add_argument("--case-id", help="Stable ID of the case being evaluated")
    parser.add_argument("--log", type=Path, help="Append one full JSONL request record")
    parser.add_argument("--trace", action="store_true", help="Print the full request record")
    args = parser.parse_args()

    if not args.question.strip():
        parser.error("question cannot be empty")
    if args.pid is not None and args.pid <= 0:
        parser.error("--pid must be positive")
    if (not args.health_path.startswith("/") or args.health_path.startswith("//")
            or any(not 33 <= ord(char) < 127 for char in args.health_path)):
        parser.error("--health-path must be a local ASCII path starting with /")
    if args.telemetry == "jetson":
        if sys.platform != "linux" or args.backend != "local":
            parser.error("Jetson telemetry requires Linux and --backend local")
        if args.scenario is not None:
            parser.error("--scenario applies to replay telemetry")
        telemetry = JetsonTelemetry(args.pid, args.health_port, args.health_path)
    else:
        telemetry = ReplayTelemetry(args.scenario or "healthy")

    if args.backend == "local":
        if args.profile == "lora" and (not args.model or args.model == BASE_MODEL):
            parser.error("LoRA requires --model with the alias of an adapter-enabled server")
        model = LocalChatModel(args.model or BASE_MODEL, args.model_port)
    else:
        if args.profile == "lora" or args.model:
            parser.error("A model alias or LoRA requires --backend local")
        model = ReplayModel()

    record = run_agent(args.question, model, telemetry, args.profile, args.case_id)
    record["backend"] = args.backend
    if isinstance(telemetry, ReplayTelemetry):
        record["replay_scenario"] = telemetry.scenario
    if args.log:
        try:
            with args.log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        except OSError as exc:
            print(f"Could not write request log: {exc}", file=sys.stderr)
            print(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
            return 2

    output = record if args.trace else {
        key: record[key] for key in ("run_id", "case_id", "profile", "model", "telemetry_source",
                                     "outcome", "diagnosis", "failure")
    }
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    return 1 if record["outcome"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
