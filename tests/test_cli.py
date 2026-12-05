"""Tests for the n12_agent CLI (__main__.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from n12_agent.prompts import build_system_prompt


def _run_cli(args: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "n12_agent", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_single_run_with_test_backend():
    proc = _run_cli(
        [
            "Check service health.",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "healthy",
            "--profile",
            "base",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["profile"] == "base"
    assert data["backend"] == "test"
    assert data["outcome"] == "answered"
    assert "elapsed_ms" in data


def test_cli_pretty_trace_and_log_append(tmp_path: Path):
    log_file = tmp_path / "logs" / "runs.jsonl"
    proc1 = _run_cli(
        [
            "Is process memory still growing?",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "memory_growth",
            "--profile",
            "lora",
            "--case-id",
            "cli-001",
            "--pretty",
            "--trace",
            "--log",
            str(log_file),
        ]
    )
    assert proc1.returncode == 0, proc1.stderr
    assert "cli-001" in proc1.stdout or "memory_growth" in proc1.stdout
    assert "E001" in proc1.stdout

    proc2 = _run_cli(
        [
            "What is a read-only diagnostic agent?",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "info",
            "--profile",
            "prompt",
            "--case-id",
            "cli-002",
            "--trace",
            "--log",
            str(log_file),
        ]
    )
    assert proc2.returncode == 0, proc2.stderr
    parsed2 = json.loads(proc2.stdout)
    assert parsed2["outcome"] == "replied"
    assert parsed2["tool_calls"] == 0
    assert "E001" not in proc2.stderr

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["case_id"] == "cli-001"
    assert rec1["profile"] == "lora"
    assert rec2["case_id"] == "cli-002"
    assert rec2["outcome"] == "replied"


def test_cli_chat_mode(tmp_path: Path):
    log_file = tmp_path / "chat.jsonl"
    proc = _run_cli(
        [
            "--chat",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "healthy",
            "--profile",
            "base",
            "--log",
            str(log_file),
        ],
        stdin_text="Check service health.\n\nquit\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert "healthy" in proc.stdout
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["question"] == "Check service health."


def test_cli_distill_with_json_and_jsonl(tmp_path: Path, monkeypatch):
    from n12_agent import __main__ as cli_main

    cases = [
        {
            "case_id": "d-001",
            "group_id": "g-001",
            "question": "Check service health.",
            "scenario": "healthy",
            "expected_status": "healthy",
            "required_tools": ["get_service_health"],
        }
    ]
    input_json = tmp_path / "cases.json"
    input_json.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    output_jsonl = tmp_path / "sft.jsonl"

    def fake_teacher(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("get_service_health", {})])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "status": "healthy",
                        "action_code": "none",
                        "evidence_ids": ["E001"],
                        "summary": "Health endpoint returned 200 OK.",
                    },
                )
            ]
        )

    monkeypatch.setattr(
        cli_main,
        "build_model",
        lambda *args, **kwargs: (FunctionModel(fake_teacher), "deepseek-v4.1-flash"),
    )

    exit_code = cli_main.main(
        [
            "--backend",
            "deepseek",
            "--distill-input",
            str(input_json),
            "--distill-output",
            str(output_jsonl),
            "--student-model",
            "Qwen3-1.7B",
        ]
    )
    assert exit_code == 0
    rows = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["case_id"] == "d-001"
    assert rows[0]["group_id"] == "g-001"
    assert rows[0]["student_model"] == "Qwen3-1.7B"
    assert rows[0]["messages"][0]["content"] == build_system_prompt("base", "Qwen3-1.7B")


def test_cli_distill_subprocess_jsonl(tmp_path: Path):
    input_jsonl = tmp_path / "cases.jsonl"
    input_jsonl.write_text(
        json.dumps(
            {
                "case_id": "d-test-1",
                "question": "Check service health.",
                "scenario": "healthy",
                "expected_status": "healthy",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output_jsonl = tmp_path / "out.jsonl"
    proc = _run_cli(
        [
            "--backend",
            "test",
            "--distill-input",
            str(input_jsonl),
            "--distill-output",
            str(output_jsonl),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    stats = json.loads(proc.stdout)
    assert stats["total"] == 1
    assert stats["accepted"] + stats["rejected"] == 1


def test_cli_error_exit_codes(tmp_path: Path):
    # Missing DEEPSEEK_API_KEY
    proc_key = subprocess.run(
        [sys.executable, "-m", "n12_agent", "Check service health.", "--backend", "deepseek"],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "N12_DISABLE_DOTENV": "1"},
    )
    assert proc_key.returncode == 1
    assert "DEEPSEEK_API_KEY" in proc_key.stderr

    # Missing --distill-output
    cases_file = tmp_path / "cases.json"
    cases_file.write_text("[]", encoding="utf-8")
    proc_no_out = _run_cli(["--backend", "test", "--distill-input", str(cases_file)])
    assert proc_no_out.returncode == 1

    # Non-existent --distill-input
    proc_missing = _run_cli(
        [
            "--backend",
            "test",
            "--distill-input",
            str(tmp_path / "missing.jsonl"),
            "--distill-output",
            str(tmp_path / "out.jsonl"),
        ]
    )
    assert proc_missing.returncode == 1


def test_cli_failed_run_exits_one_and_jetson_test_exits_zero(tmp_path: Path, monkeypatch):
    from n12_agent import __main__ as cli_main
    from n12_agent.schemas import RunRecord

    log_file = tmp_path / "failed.jsonl"

    def fake_failed_run(**kwargs) -> RunRecord:
        return RunRecord(
            run_id="run-fail",
            case_id=kwargs.get("case_id"),
            profile=kwargs["profile"],
            backend=kwargs["backend"],
            model=kwargs["model_name"],
            telemetry_source="synthetic_replay",
            system_prompt_sha256="abc",
            question=kwargs["question"],
            elapsed_ms=10.0,
            outcome="failed",
            failure={"type": "RuntimeError", "message": "connection refused"},
        )

    monkeypatch.setattr(cli_main, "run_diagnostic", fake_failed_run)
    exit_code = cli_main.main(
        [
            "Check service health.",
            "--backend",
            "test",
            "--case-id",
            "fail-001",
            "--log",
            str(log_file),
        ]
    )
    assert exit_code == 1
    logged = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert logged["outcome"] == "failed"
    assert logged["case_id"] == "fail-001"

    proc_jetson = _run_cli(
        [
            "Check Jetson status.",
            "--backend",
            "test",
            "--telemetry",
            "jetson",
            "--profile",
            "base",
        ]
    )
    assert proc_jetson.returncode == 0, proc_jetson.stderr
    jetson_data = json.loads(proc_jetson.stdout)
    assert jetson_data["outcome"] == "unresolved"
    assert jetson_data["telemetry_source"] == "jetson_live"

