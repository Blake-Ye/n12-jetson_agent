"""Tests for ShawhinT-style 3-metric Tool-Calling evaluator."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from scripts.eval_tool_calling import evaluate_cases


def test_evaluate_cases_reports_overall_and_by_query_type(tmp_path: Path):
    def fake_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        user_text = ""
        has_tool_return = False
        for msg in messages:
            for part in getattr(msg, "parts", []):
                if getattr(part, "part_kind", "") == "user-prompt":
                    user_text = str(part.content)
                if getattr(part, "part_kind", "") == "tool-return":
                    has_tool_return = True

        if "restart" in user_text.lower():
            return ModelResponse(parts=[ToolCallPart("final_result", {
                "status": "info", "action_code": "none", "evidence_ids": [], "summary": "Read-only agent."
            })])
        if not has_tool_return:
            if "temperature" in user_text.lower():
                return ModelResponse(parts=[ToolCallPart("get_jetson_status", {})])
            return ModelResponse(parts=[ToolCallPart("get_service_health", {})])
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "status": "healthy", "action_code": "none", "evidence_ids": ["E001"], "summary": "All good."
        })])

    cases = [
        {
            "case_id": "nt-1", "group_id": "g-nt", "query_type": "no_tool",
            "question": "Restart nginx now.", "scenario": "info", "expected_calls": [],
        },
        {
            "case_id": "ez-1", "group_id": "g-ez", "query_type": "easy",
            "question": "Check board temperature.", "scenario": "healthy",
            "expected_calls": [{"tool": "get_jetson_status", "args": {}}],
        },
        {
            "case_id": "hd-1", "group_id": "g-hd", "query_type": "hard",
            "question": "Check health and RSS together.", "scenario": "healthy",
            "expected_calls": [{"tool": "collect_service_diagnostics", "args": {"checks": ["service_health", "process_memory"]}}],
        },
    ]

    log_file = tmp_path / "eval.jsonl"
    report = evaluate_cases(
        cases=cases,
        model=FunctionModel(fake_model),
        model_name="fake",
        profile="base",
        backend="test",
        log_path=log_file,
    )
    assert report["overall"]["count"] == 3
    assert report["overall"]["format_success_rate"] == 1.0
    assert report["overall"]["timing_accuracy"] == 1.0
    assert report["overall"]["exact_call_accuracy"] == round(2 / 3, 4)
    assert report["by_query_type"]["no_tool"]["exact_call_accuracy"] == 1.0
    assert report["by_query_type"]["easy"]["exact_call_accuracy"] == 1.0
    assert report["by_query_type"]["hard"]["exact_call_accuracy"] == 0.0
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 3
