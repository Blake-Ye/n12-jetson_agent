import json
import subprocess
import sys


def _triage_question(group_id):
    return {
        "group_id": group_id,
        "question": f"For {group_id}, check service health first and take ten RSS samples if it responds.",
        "variants": [
            {
                "scenario": "service_unresponsive",
                "expected_status": "service_unresponsive",
                "expected_action_code": "inspect_service",
                "expected_calls": [
                    {"tool": "get_service_health", "args": {}, "expect": {"state": "unavailable"}},
                ],
            },
            {
                "scenario": "memory_growth",
                "expected_status": "memory_growth",
                "expected_action_code": "inspect_memory",
                "expected_calls": [
                    {"tool": "get_service_health", "args": {}, "expect": {"http_status": 200}},
                    {
                        "tool": "get_process_memory_history",
                        "args": {"samples": 10},
                        "expect": {"delta_kib": 63000},
                    },
                ],
            },
        ],
    }


def _run_builder(tmp_path, questions):
    source = tmp_path / "questions.json"
    source.write_text(json.dumps(questions), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "scripts.build_cases", str(source), "--out-dir", str(tmp_path / "cases")],
        capture_output=True,
        text=True,
    )


def test_builder_replays_and_keeps_each_question_group_together(tmp_path):
    result = _run_builder(tmp_path, [_triage_question(group_id) for group_id in ("alpha", "beta", "gamma")])
    assert result.returncode == 0, result.stderr

    split_groups = []
    for split in ("train", "val", "test"):
        path = tmp_path / "cases" / f"{split}.jsonl"
        cases = [json.loads(line) for line in path.read_text().splitlines()]
        split_groups.append({case["group_id"] for case in cases})
        assert all(case["case_id"] for case in cases)
        assert all(case["max_tool_calls"] == len(case["expected_calls"]) for case in cases)
    assert set.union(*split_groups) == {"alpha", "beta", "gamma"}
    assert sum(map(len, split_groups)) == 3


def test_builder_rejects_a_blueprint_that_replay_cannot_support(tmp_path):
    question = _triage_question("triage")
    question["variants"][1]["snapshot"] = {"process_memory": {"rss_kib": [1, 2, 3]}}
    result = _run_builder(tmp_path, [question])
    assert result.returncode == 1
    assert "triage-2" in result.stderr
    assert "delta_kib" in result.stderr
    assert not (tmp_path / "cases" / "train.jsonl").exists()


def test_builder_stratifies_by_query_type_and_writes_manifest(tmp_path):
    blueprints = []
    for i in range(4):
        blueprints.append({
            "group_id": f"notool-{i}",
            "query_type": "no_tool",
            "question": f"Restart the service #{i}.",
            "variants": [{"scenario": "info", "expected_calls": []}],
        })
        blueprints.append({
            "group_id": f"easy-{i}",
            "query_type": "easy",
            "question": f"Check Jetson status #{i}.",
            "variants": [{"scenario": "healthy", "expected_calls": [{"tool": "get_jetson_status", "args": {}}]}],
        })
        blueprints.append(_triage_question(f"hard-{i}"))

    result = _run_builder(tmp_path, blueprints)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((tmp_path / "cases" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_groups"] == 12
    assert set(manifest["by_query_type"]["train"].keys()) == {"no_tool", "easy", "hard"}
    assert set(manifest["by_query_type"]["test"].keys()) == {"no_tool", "easy", "hard"}
    assert manifest["tool_coverage"]["get_jetson_status"] == 4
