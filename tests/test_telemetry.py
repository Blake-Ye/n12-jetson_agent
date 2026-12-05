"""Tests for read-only Jetson telemetry probes, full-scenario replay, and composite checks."""

from __future__ import annotations

import http.client
from pathlib import Path
from types import SimpleNamespace

import pytest

from n12_agent.schemas import CHECK_NAMES, SCENARIOS
from n12_agent.telemetry import (
    JetsonTelemetry,
    ReplayTelemetry,
    ToolUnavailable,
    run_composite_checks,
)


def test_replay_covers_all_six_scenarios():
    high_load = ReplayTelemetry("high_load")
    assert high_load.get_gpu_and_power()["gpu_load_percent"] >= 85.0
    assert high_load.get_process_cpu_history(3)["cpu_percent"][0] >= 80.0

    thermal = ReplayTelemetry("thermal_warning")
    assert thermal.get_jetson_status()["temperatures_c"]["gpu-thermal"] >= 80.0

    unresp = ReplayTelemetry("service_unresponsive")
    assert unresp.get_service_health()["state"] == "unavailable"
    assert len(unresp.get_service_logs_tail(10)["lines"]) > 0

    healthy = ReplayTelemetry("healthy")
    assert healthy.get_service_health()["state"] == "responding"
    healthy_mem = healthy.get_process_memory_history(5)
    assert abs(healthy_mem["delta_kib"]) < 1_000

    mem_growth = ReplayTelemetry("memory_growth")
    rss = mem_growth.get_process_memory_history(5)["rss_kib"]
    assert len(rss) == 5
    assert all(rss[i] < rss[i + 1] for i in range(len(rss) - 1))

    info = ReplayTelemetry("info")
    assert info.get_top_processes(by="cpu", limit=3)["limit"] == 3


def test_replay_all_scenarios_support_all_seven_checks():
    for scenario in SCENARIOS:
        tel = ReplayTelemetry(scenario)
        out = run_composite_checks(tel, list(CHECK_NAMES))
        assert list(out["checks"].keys()) == list(CHECK_NAMES)
        assert all(entry["ok"] is True for entry in out["checks"].values())


def test_replay_rejects_unknown_scenario():
    with pytest.raises(ValueError, match="Unknown scenario"):
        ReplayTelemetry("nonexistent_scenario")


def test_replay_custom_snapshot_isolation():
    src = {"get_jetson_status": {"temperatures_c": {"gpu-thermal": 42.0}}}
    r1 = ReplayTelemetry("info", snapshot=src)
    r2 = ReplayTelemetry("info", snapshot={"get_jetson_status": {"temperatures_c": {"gpu-thermal": 86.5}}})

    # External mutation after construction must not affect r1.
    src["get_jetson_status"]["temperatures_c"]["gpu-thermal"] = 99.9

    res1 = r1.get_jetson_status()
    assert res1["temperatures_c"]["gpu-thermal"] == 42.0
    assert r2.get_jetson_status()["temperatures_c"]["gpu-thermal"] == 86.5

    # Caller mutating returned dict must not leak to subsequent calls.
    res1["temperatures_c"]["gpu-thermal"] = 10.0
    assert r1.get_jetson_status()["temperatures_c"]["gpu-thermal"] == 42.0


def test_replay_snapshot_supports_checks_envelope_and_unavailable():
    tel = ReplayTelemetry(
        "info",
        snapshot={
            "checks": {
                "service_health": {"ok": True, "data": {"state": "http_error", "http_status": 503}},
                "process_memory": {"ok": False, "error": "Measurement unavailable"},
            }
        },
    )
    out = run_composite_checks(tel, ["service_health", "process_memory"])
    assert out["checks"]["service_health"]["ok"] is True
    assert out["checks"]["service_health"]["data"]["http_status"] == 503
    assert out["checks"]["process_memory"] == {"ok": False, "error": "Measurement unavailable"}


def test_composite_deduplicates_preserving_order_and_rejects_empty_and_unknown():
    tel = ReplayTelemetry("healthy")
    out = run_composite_checks(tel, ["service_health", "gpu_and_power", "service_health"])
    assert list(out["checks"].keys()) == ["service_health", "gpu_and_power"]
    assert all(v["ok"] for v in out["checks"].values())

    with pytest.raises(ValueError, match="non-empty"):
        run_composite_checks(tel, [])

    with pytest.raises(ValueError, match="Unknown check"):
        run_composite_checks(tel, ["service_health", "unknown_probe"])  # type: ignore[list-item]


def test_live_jetson_telemetry_unconfigured_raises_tool_unavailable():
    live = JetsonTelemetry(pid=None, health_port=None, log_path=None)
    with pytest.raises(ToolUnavailable):
        live.get_service_health()
    with pytest.raises(ToolUnavailable):
        live.get_process_memory_history(5)
    with pytest.raises(ToolUnavailable):
        live.get_process_cpu_history(5)
    with pytest.raises(ToolUnavailable):
        live.get_service_logs_tail(20)


def test_composite_captures_tool_unavailable_without_crashing(tmp_path: Path):
    log_file = tmp_path / "svc.log"
    log_file.write_text("2026-12-05T10:00:00Z INFO ready\n", encoding="utf-8")
    live = JetsonTelemetry(pid=None, health_port=None, log_path=log_file)
    out = run_composite_checks(live, ["service_logs", "service_health", "process_memory"])
    assert out["checks"]["service_logs"]["ok"] is True
    assert out["checks"]["service_health"]["ok"] is False
    assert "unconfigured" in out["checks"]["service_health"]["error"].lower()
    assert out["checks"]["process_memory"]["ok"] is False


def test_live_service_logs_tail_reads_and_counts_warnings_errors(tmp_path: Path):
    log_file = tmp_path / "service.log"
    lines = [f"2026-12-05T10:00:{i:02d}Z INFO request ok" for i in range(15)]
    lines.append("2026-12-05T10:01:00Z WARN slow inference latency=950ms")
    lines.append("2026-12-05T10:01:01Z ERROR upstream timeout")
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    live = JetsonTelemetry(log_path=log_file)
    tail = live.get_service_logs_tail(lines=10)
    assert len(tail["lines"]) == 10
    assert tail["error_count"] == 1
    assert tail["warn_count"] == 1

    missing = JetsonTelemetry(log_path=tmp_path / "does_not_exist.log")
    with pytest.raises(ToolUnavailable):
        missing.get_service_logs_tail(10)


def test_live_service_health_handles_http_states(monkeypatch: pytest.MonkeyPatch):
    outcomes: dict[str, object] = {"/health": 200, "/fail": 503}

    class _FakeHTTPConnection:
        def __init__(self, host: str, port: int, timeout: float = 1.0):
            assert host == "127.0.0.1"
            assert port == 8000
            self._path = "/"

        def request(self, method: str, path: str) -> None:
            assert method == "GET"
            self._path = path
            val = outcomes[path]
            if isinstance(val, BaseException):
                raise val

        def getresponse(self):
            status = outcomes[self._path]
            return SimpleNamespace(status=status, read=lambda n=256: b"ok")

        def close(self) -> None:
            return None

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeHTTPConnection)

    ok_res = JetsonTelemetry(health_port=8000, health_path="/health").get_service_health()
    assert ok_res["state"] == "responding"
    assert ok_res["http_status"] == 200

    err_res = JetsonTelemetry(health_port=8000, health_path="/fail").get_service_health()
    assert err_res["state"] == "http_error"
    assert err_res["http_status"] == 503

    outcomes["/timeout"] = TimeoutError("timed out")
    to_res = JetsonTelemetry(health_port=8000, health_path="/timeout").get_service_health()
    assert to_res == {"state": "unavailable", "http_status": None, "reason": "timeout"}

    outcomes["/refused"] = ConnectionRefusedError("refused")
    ref_res = JetsonTelemetry(health_port=8000, health_path="/refused").get_service_health()
    assert ref_res["state"] == "unavailable"
    assert ref_res["reason"] == "ConnectionRefusedError"


def test_live_proc_and_sysfs_probes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proc_root = tmp_path / "proc"
    sys_root = tmp_path / "sys"
    pid_dir = proc_root / "4242"
    pid_dir.mkdir(parents=True)

    # Fields in /proc/<pid>/stat after "(comm)" -> index 11=utime, 12=stime, 17=threads, 19=starttime
    stat_fields = ["S"] + ["0"] * 10 + ["150", "50"] + ["0"] * 4 + ["4", "0", "987654"]
    (pid_dir / "stat").write_text(f"4242 (n12 (svc)) {' '.join(stat_fields)}\n", encoding="utf-8")
    (pid_dir / "status").write_text("Name:\tn12\nVmRSS:\t   24576 kB\n", encoding="utf-8")

    (proc_root / "loadavg").write_text("1.42 1.10 0.95 2/310 4242\n", encoding="utf-8")
    (proc_root / "meminfo").write_text("MemTotal:        7500000 kB\nMemAvailable:    4123456 kB\n", encoding="utf-8")

    gpu_dir = sys_root / "devices/platform/bus@0/17000000.gpu"
    gpu_dir.mkdir(parents=True)
    (gpu_dir / "load").write_text("875\n", encoding="utf-8")

    devfreq_dir = sys_root / "class/devfreq/17000000.gpu"
    devfreq_dir.mkdir(parents=True)
    (devfreq_dir / "cur_freq").write_text("918000000\n", encoding="utf-8")

    hwmon_ina = sys_root / "class/hwmon/hwmon0"
    hwmon_ina.mkdir(parents=True)
    (hwmon_ina / "name").write_text("ina3221\n", encoding="utf-8")
    (hwmon_ina / "in1_label").write_text("VDD_IN\n", encoding="utf-8")
    (hwmon_ina / "in1_input").write_text("19000\n", encoding="utf-8")
    (hwmon_ina / "curr1_input").write_text("600\n", encoding="utf-8")

    tz_gpu = sys_root / "class/thermal/thermal_zone0"
    tz_gpu.mkdir(parents=True)
    (tz_gpu / "type").write_text("gpu-thermal\n", encoding="utf-8")
    (tz_gpu / "temp").write_text("54200\n", encoding="utf-8")

    monkeypatch.setattr("n12_agent.telemetry._PROC_ROOT", proc_root)
    monkeypatch.setattr("n12_agent.telemetry._SYS_ROOT", sys_root)
    monkeypatch.setattr("n12_agent.telemetry.shutil.which", lambda _: None)

    live = JetsonTelemetry(pid=4242, sample_interval_s=0.0)
    mem = live.get_process_memory_history(samples=3)
    assert mem["pid"] == 4242
    assert mem["rss_kib"] == [24576, 24576, 24576]
    assert mem["delta_kib"] == 0

    cpu = live.get_process_cpu_history(samples=3)
    assert cpu["pid"] == 4242
    assert len(cpu["cpu_percent"]) == 3
    assert cpu["threads"] == 4

    gpu = live.get_gpu_and_power()
    assert gpu["gpu_load_percent"] == 87.5
    assert gpu["gpu_freq_mhz"] == 918.0
    assert gpu["power_mw"]["VDD_IN"] == 11400
    assert gpu["total_power_mw"] == 11400

    status = live.get_jetson_status()
    assert status["load_1m"] == 1.42
    assert status["mem_available_kib"] == 4123456
    assert status["temperatures_c"] == {"gpu-thermal": 54.2}


def test_live_top_processes_parses_ps_output_and_sorts(monkeypatch: pytest.MonkeyPatch):
    ps_output = (
        "  101 python3          12.5 140000\n"
        "  202 llama-server     88.2 1500000\n"
        "  303 worker helper     4.1 250000\n"
    )

    def fake_run(cmd, **kwargs):
        assert cmd == ["ps", "-eo", "pid,comm,pcpu,rss", "--no-headers"]
        return SimpleNamespace(returncode=0, stdout=ps_output, stderr="")

    monkeypatch.setattr("n12_agent.telemetry.subprocess.run", fake_run)
    live = JetsonTelemetry()
    by_cpu = live.get_top_processes(by="cpu", limit=2)
    assert [p["pid"] for p in by_cpu["processes"]] == [202, 101]

    by_rss = live.get_top_processes(by="rss", limit=2)
    assert [p["pid"] for p in by_rss["processes"]] == [202, 303]
    assert by_rss["processes"][1]["comm"] == "worker helper"
