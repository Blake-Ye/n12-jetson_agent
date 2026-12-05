"""Read-only Jetson telemetry probes, full-scenario replay, and composite check runner."""

from __future__ import annotations

import copy
import http.client
import os
import re
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from n12_agent.schemas import CHECK_NAMES, SCENARIOS, CheckName

_ERROR_LINE_RE = re.compile(
    r"\b(error|err|exception|traceback|critical|fatal|fail(?:ed)?|timeout|refused)\b",
    re.IGNORECASE,
)
_WARN_LINE_RE = re.compile(r"\b(warn|warning|slow|retry|throttl(?:e|ed|ing))\b", re.IGNORECASE)

_PROC_ROOT = Path("/proc")
_SYS_ROOT = Path("/sys")

_GPU_LOAD_REL_PATHS: tuple[str, ...] = (
    "devices/platform/bus@0/17000000.gpu/load",
    "devices/platform/17000000.gpu/load",
    "devices/gpu.0/load",
)
_GPU_FREQ_REL_GLOBS: tuple[str, ...] = (
    "class/devfreq/*17000000.gpu*/cur_freq",
    "class/devfreq/*gpu*/cur_freq",
)


class ToolUnavailable(Exception):
    """Raised when a read-only telemetry probe is unconfigured or unavailable."""


@runtime_checkable
class Telemetry(Protocol):
    """Common interface implemented by both live Jetson and synthetic replay sources."""

    source: str

    def get_service_health(self) -> dict[str, Any]: ...
    def get_process_memory_history(self, samples: int = 5) -> dict[str, Any]: ...
    def get_process_cpu_history(self, samples: int = 5) -> dict[str, Any]: ...
    def get_gpu_and_power(self) -> dict[str, Any]: ...
    def get_jetson_status(self) -> dict[str, Any]: ...
    def get_top_processes(
        self, by: Literal["cpu", "rss"] = "cpu", limit: int = 5
    ) -> dict[str, Any]: ...
    def get_service_logs_tail(self, lines: int = 20) -> dict[str, Any]: ...


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _memory_window(offsets: list[float], values: list[int]) -> dict[str, Any]:
    delta = values[-1] - values[0] if values else 0
    return {"offsets_s": offsets, "rss_kib": values, "delta_kib": delta}


def _count_log_severity(lines: list[str]) -> tuple[int, int]:
    error_count = 0
    warn_count = 0
    for line in lines:
        if _ERROR_LINE_RE.search(line):
            error_count += 1
        elif _WARN_LINE_RE.search(line):
            warn_count += 1
    return error_count, warn_count


def _read_proc_value(path: Path, key: str) -> int:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ToolUnavailable(f"Cannot read {path}: {exc}") from exc
    for line in content.splitlines():
        if line.startswith(f"{key}:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError) as exc:
                raise ToolUnavailable(f"Malformed {key} in {path}") from exc
    raise ToolUnavailable(f"{key} is unavailable in {path}")


def _read_int_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


# Baseline synthetic scenario templates (deep-copied per call so runs remain isolated).
_SCENARIO_CPU_SERIES: dict[str, list[float]] = {
    "healthy": [12.4, 14.1, 13.0, 15.2, 13.8, 12.9, 14.5, 13.4, 14.0, 13.2],
    "info": [12.4, 14.1, 13.0, 15.2, 13.8, 12.9, 14.5, 13.4, 14.0, 13.2],
    "memory_growth": [22.1, 24.5, 23.8, 25.0, 26.2, 24.9, 25.4, 24.1, 25.8, 25.2],
    "service_unresponsive": [1.2, 0.8, 1.0, 0.9, 1.1, 0.7, 1.0, 0.8, 0.9, 1.0],
    "high_load": [91.8, 89.8, 89.4, 97.7, 93.6, 90.5, 92.1, 94.0, 91.2, 95.3],
    "thermal_warning": [54.2, 56.0, 55.1, 57.4, 56.8, 55.9, 54.7, 56.3, 55.5, 56.1],
}

_SCENARIO_LOGS: dict[str, list[str]] = {
    "healthy": [
        "2026-12-05T10:00:01Z INFO service started on port 8000",
        "2026-12-05T10:00:05Z INFO GET /health 200 3.8ms",
        "2026-12-05T10:00:10Z INFO inference batch completed in 18.2ms",
        "2026-12-05T10:00:15Z INFO GET /health 200 4.2ms",
    ],
    "info": [
        "2026-12-05T10:00:01Z INFO service started on port 8000",
        "2026-12-05T10:00:05Z INFO GET /health 200 4.0ms",
    ],
    "memory_growth": [
        "2026-12-05T10:00:01Z INFO inference cache size=4096",
        "2026-12-05T10:00:08Z WARN retained buffer pool growing steadily",
        "2026-12-05T10:00:15Z INFO GET /health 200 6.8ms",
    ],
    "service_unresponsive": [
        "2026-12-05T10:00:01Z INFO worker pool initialized",
        "2026-12-05T10:00:06Z WARN worker queue saturated (depth=64)",
        "2026-12-05T10:00:10Z ERROR health handler timeout after 1000ms",
        "2026-12-05T10:00:14Z ERROR upstream socket connection refused",
    ],
    "high_load": [
        "2026-12-05T10:00:02Z INFO concurrent inference requests=8",
        "2026-12-05T10:00:07Z WARN high CPU/GPU queue latency=48.5ms",
        "2026-12-05T10:00:12Z INFO GET /health 200 48.5ms",
    ],
    "thermal_warning": [
        "2026-12-05T10:00:03Z INFO sustained inference workload active",
        "2026-12-05T10:00:08Z WARN gpu-thermal exceeded 80C threshold (85.2C)",
        "2026-12-05T10:00:12Z WARN thermal throttling engaged on Jetson SoC",
    ],
}


@dataclass(frozen=True)
class ReplayTelemetry:
    """Deterministic synthetic telemetry covering all 6 scenarios plus isolated snapshots."""

    scenario: str = "healthy"
    snapshot: dict[str, Any] | None = None
    source: str = "synthetic_replay"

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {self.scenario!r}; expected one of {SCENARIOS}")
        if self.snapshot is not None:
            object.__setattr__(self, "snapshot", copy.deepcopy(self.snapshot))

    def _resolve_snapshot(
        self,
        method_name: str,
        check_name: CheckName,
        baseline: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.snapshot:
            return copy.deepcopy(baseline)

        override: Any = None
        if method_name in self.snapshot:
            override = self.snapshot[method_name]
        elif check_name in self.snapshot:
            override = self.snapshot[check_name]
        elif isinstance(self.snapshot.get("checks"), dict) and check_name in self.snapshot["checks"]:
            override = self.snapshot["checks"][check_name]

        if override is None:
            return copy.deepcopy(baseline)
        if not isinstance(override, dict):
            raise ValueError(f"Snapshot override for {method_name} must be a dict")

        override_copy = copy.deepcopy(override)
        if override_copy.get("ok") is False:
            raise ToolUnavailable(str(override_copy.get("error") or f"{check_name} is unavailable"))
        if override_copy.get("ok") is True and isinstance(override_copy.get("data"), dict):
            override_copy = override_copy["data"]

        merged = _deep_merge(baseline, override_copy)
        if method_name == "get_service_health" and override_copy.get("state") == "responding":
            if "reason" not in override_copy:
                merged.pop("reason", None)
        return copy.deepcopy(merged)

    def get_service_health(self) -> dict[str, Any]:
        if self.scenario == "service_unresponsive":
            baseline: dict[str, Any] = {
                "state": "unavailable",
                "http_status": None,
                "reason": "timeout",
            }
        elif self.scenario == "high_load":
            baseline = {"state": "responding", "http_status": 200, "latency_ms": 48.5}
        elif self.scenario == "thermal_warning":
            baseline = {"state": "responding", "http_status": 200, "latency_ms": 24.0}
        else:
            baseline = {"state": "responding", "http_status": 200, "latency_ms": 4.2}
        return self._resolve_snapshot("get_service_health", "service_health", baseline)

    def get_process_memory_history(self, samples: int = 5) -> dict[str, Any]:
        n = _clamp_int(samples, 3, 10)
        offsets = [round(i * 0.5, 1) for i in range(n)]
        if self.scenario == "memory_growth":
            values = [12_000 + i * 7_000 for i in range(n)]
        elif self.scenario == "high_load":
            values = [182_000 + (i % 2) * 80 for i in range(n)]
        else:
            values = [12_000 + (i % 2) * 40 for i in range(n)]
        baseline = _memory_window(offsets, values)

        resolved = self._resolve_snapshot("get_process_memory_history", "process_memory", baseline)
        rss = list(resolved["rss_kib"][:n])
        resolved_offsets = list(
            resolved.get("offsets_s", [round(i * 0.5, 1) for i in range(len(rss))])[: len(rss)]
        )
        return {**resolved, **_memory_window(resolved_offsets, rss)}

    def get_process_cpu_history(self, samples: int = 5) -> dict[str, Any]:
        n = _clamp_int(samples, 3, 10)
        cpu_series = _SCENARIO_CPU_SERIES[self.scenario][:n]
        offsets = [round((i + 1) * 0.5, 1) for i in range(len(cpu_series))]
        baseline = {
            "offsets_s": offsets,
            "cpu_percent": cpu_series,
            "threads": 8 if self.scenario == "high_load" else 4,
        }
        resolved = self._resolve_snapshot("get_process_cpu_history", "process_cpu", baseline)
        cpus = list(resolved["cpu_percent"][:n])
        resolved_offsets = list(
            resolved.get("offsets_s", [round((i + 1) * 0.5, 1) for i in range(len(cpus))])[: len(cpus)]
        )
        return {**resolved, "offsets_s": resolved_offsets, "cpu_percent": cpus}

    def get_gpu_and_power(self) -> dict[str, Any]:
        profiles: dict[str, dict[str, Any]] = {
            "healthy": {
                "gpu_load_percent": 16.0,
                "gpu_freq_mhz": 306.0,
                "power_mw": {"VDD_IN": 7450, "VDD_CPU_GPU_CV": 1850, "VDD_SOC": 1420},
                "total_power_mw": 7450,
                "power_mode": "25W",
            },
            "info": {
                "gpu_load_percent": 15.8,
                "gpu_freq_mhz": 306.0,
                "power_mw": {"VDD_IN": 7380, "VDD_CPU_GPU_CV": 1810, "VDD_SOC": 1410},
                "total_power_mw": 7380,
                "power_mode": "25W",
            },
            "memory_growth": {
                "gpu_load_percent": 20.5,
                "gpu_freq_mhz": 408.0,
                "power_mw": {"VDD_IN": 8200, "VDD_CPU_GPU_CV": 2150, "VDD_SOC": 1490},
                "total_power_mw": 8200,
                "power_mode": "25W",
            },
            "service_unresponsive": {
                "gpu_load_percent": 4.5,
                "gpu_freq_mhz": 306.0,
                "power_mw": {"VDD_IN": 5600, "VDD_CPU_GPU_CV": 920, "VDD_SOC": 1350},
                "total_power_mw": 5600,
                "power_mode": "25W",
            },
            "high_load": {
                "gpu_load_percent": 92.5,
                "gpu_freq_mhz": 1020.0,
                "power_mw": {"VDD_IN": 18500, "VDD_CPU_GPU_CV": 11200, "VDD_SOC": 2100},
                "total_power_mw": 18500,
                "power_mode": "25W",
            },
            "thermal_warning": {
                "gpu_load_percent": 68.0,
                "gpu_freq_mhz": 816.0,
                "power_mw": {"VDD_IN": 19800, "VDD_CPU_GPU_CV": 12100, "VDD_SOC": 2250},
                "total_power_mw": 19800,
                "power_mode": "25W",
            },
        }
        return self._resolve_snapshot("get_gpu_and_power", "gpu_and_power", profiles[self.scenario])

    def get_jetson_status(self) -> dict[str, Any]:
        if self.scenario == "thermal_warning":
            baseline: dict[str, Any] = {
                "load_1m": 3.2,
                "mem_available_kib": 3_950_000,
                "disk_used_percent": 43.0,
                "temperatures_c": {"cpu-thermal": 83.5, "gpu-thermal": 85.2, "soc0-thermal": 81.8},
                "fan_rpm": 5200,
                "nvme_temp_c": 46.5,
            }
        elif self.scenario == "high_load":
            baseline = {
                "load_1m": 5.4,
                "mem_available_kib": 3_600_000,
                "disk_used_percent": 43.0,
                "temperatures_c": {"cpu-thermal": 68.5, "gpu-thermal": 67.0, "soc0-thermal": 65.5},
                "fan_rpm": 3600,
                "nvme_temp_c": 42.0,
            }
        elif self.scenario == "memory_growth":
            baseline = {
                "load_1m": 1.3,
                "mem_available_kib": 3_200_000,
                "disk_used_percent": 42.5,
                "temperatures_c": {"cpu-thermal": 51.0, "gpu-thermal": 49.5, "soc0-thermal": 48.0},
                "fan_rpm": 2300,
                "nvme_temp_c": 39.0,
            }
        else:
            baseline = {
                "load_1m": 0.8,
                "mem_available_kib": 4_600_000,
                "disk_used_percent": 42.5,
                "temperatures_c": {"cpu-thermal": 47.5, "gpu-thermal": 45.0, "soc0-thermal": 44.5},
                "fan_rpm": 2100,
                "nvme_temp_c": 38.0,
            }
        return self._resolve_snapshot("get_jetson_status", "jetson_status", baseline)

    def get_top_processes(
        self, by: Literal["cpu", "rss"] = "cpu", limit: int = 5
    ) -> dict[str, Any]:
        if by not in ("cpu", "rss"):
            raise ValueError(f"Unsupported sort key {by!r}; expected 'cpu' or 'rss'")
        n = _clamp_int(limit, 1, 10)
        app_cpu = 92.4 if self.scenario == "high_load" else (55.0 if self.scenario == "thermal_warning" else 6.5)
        app_rss = 340_000 if self.scenario == "memory_growth" else (182_000 if self.scenario == "high_load" else 12_040)
        processes = [
            {"pid": 1420, "comm": "llama-server", "cpu_percent": 18.5, "rss_kib": 1_450_000},
            {"pid": 1588, "comm": "n12-service", "cpu_percent": app_cpu, "rss_kib": app_rss},
            {"pid": 412, "comm": "systemd-journald", "cpu_percent": 1.1, "rss_kib": 48_000},
            {"pid": 825, "comm": "nvargus-daemon", "cpu_percent": 0.8, "rss_kib": 36_400},
            {"pid": 1024, "comm": "python3", "cpu_percent": 2.4, "rss_kib": 64_200},
        ]
        baseline = {"by": by, "limit": n, "processes": processes}
        resolved = self._resolve_snapshot("get_top_processes", "top_processes", baseline)
        sort_field = "cpu_percent" if by == "cpu" else "rss_kib"
        sorted_procs = sorted(resolved["processes"], key=lambda p: p[sort_field], reverse=True)[:n]
        return {**resolved, "by": by, "limit": n, "processes": sorted_procs}

    def get_service_logs_tail(self, lines: int = 20) -> dict[str, Any]:
        n = _clamp_int(lines, 10, 50)
        raw_lines = _SCENARIO_LOGS[self.scenario]
        error_count, warn_count = _count_log_severity(raw_lines)
        baseline = {
            "lines": raw_lines,
            "line_count": len(raw_lines),
            "error_count": error_count,
            "warn_count": warn_count,
        }
        resolved = self._resolve_snapshot("get_service_logs_tail", "service_logs", baseline)
        tail = list(resolved["lines"][-n:])
        err_c, warn_c = _count_log_severity(tail)
        return {
            **resolved,
            "lines": tail,
            "line_count": len(tail),
            "error_count": err_c,
            "warn_count": warn_c,
        }


@dataclass(frozen=True)
class JetsonTelemetry:
    """Strictly read-only live Linux/Jetson telemetry collector (zero sudo, zero mutations)."""

    pid: int | None = None
    health_port: int | None = None
    health_path: str = "/health"
    log_path: Path | None = None
    sample_interval_s: float = 0.5
    source: str = "jetson_live"

    def __post_init__(self) -> None:
        if self.log_path is not None and not isinstance(self.log_path, Path):
            object.__setattr__(self, "log_path", Path(self.log_path))

    def _read_proc_stat_fields(self, process: Path) -> tuple[int, int, int, str]:
        try:
            raw = (process / "stat").read_text(encoding="utf-8", errors="replace")
            # Command name in field 2 is parenthesized and may contain spaces or ')'.
            fields = raw.rsplit(")", 1)[1].split()
            utime = int(fields[11])
            stime = int(fields[12])
            num_threads = int(fields[17])
            starttime = fields[19]
        except (OSError, IndexError, ValueError) as exc:
            raise ToolUnavailable(f"Process {self.pid} stat is unavailable: {exc}") from exc
        return utime, stime, num_threads, starttime

    def get_service_health(self) -> dict[str, Any]:
        if self.health_port is None:
            raise ToolUnavailable("Health port is unconfigured")
        path = self.health_path if self.health_path.startswith("/") else f"/{self.health_path}"
        connection = http.client.HTTPConnection("127.0.0.1", self.health_port, timeout=1.0)
        started = time.monotonic_ns()
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            status = response.status
            response.read(256)
        except TimeoutError:
            return {"state": "unavailable", "http_status": None, "reason": "timeout"}
        except ConnectionError as exc:
            return {"state": "unavailable", "http_status": None, "reason": type(exc).__name__}
        except http.client.HTTPException as exc:
            raise ToolUnavailable(f"Invalid health response: {type(exc).__name__}") from exc
        except OSError as exc:
            raise ToolUnavailable(f"Health probe failed: {type(exc).__name__}: {exc}") from exc
        finally:
            connection.close()
        latency_ms = round((time.monotonic_ns() - started) / 1_000_000, 2)
        state = "responding" if 200 <= status < 300 else "http_error"
        return {"state": state, "http_status": status, "latency_ms": latency_ms}

    def get_process_memory_history(self, samples: int = 5) -> dict[str, Any]:
        if self.pid is None:
            raise ToolUnavailable("Target PID is unconfigured")
        n = _clamp_int(samples, 3, 10)
        process = _PROC_ROOT / str(self.pid)
        _, _, _, identity = self._read_proc_stat_fields(process)
        started = time.monotonic()
        offsets: list[float] = []
        values: list[int] = []
        for sample in range(n):
            if sample and self.sample_interval_s > 0:
                time.sleep(self.sample_interval_s)
            rss = _read_proc_value(process / "status", "VmRSS")
            _, _, _, current_identity = self._read_proc_stat_fields(process)
            if current_identity != identity:
                raise ToolUnavailable("Target process changed during sampling")
            values.append(rss)
            offsets.append(round(time.monotonic() - started, 3))
        return {"pid": self.pid, **_memory_window(offsets, values)}

    def get_process_cpu_history(self, samples: int = 5) -> dict[str, Any]:
        if self.pid is None:
            raise ToolUnavailable("Target PID is unconfigured")
        n = _clamp_int(samples, 3, 10)
        process = _PROC_ROOT / str(self.pid)
        clk_tck = float(os.sysconf("SC_CLK_TCK"))
        utime0, stime0, threads, identity = self._read_proc_stat_fields(process)
        prev_ticks = utime0 + stime0
        started = time.monotonic()
        prev_wall = started
        offsets: list[float] = []
        cpu_percent: list[float] = []

        for _ in range(n):
            if self.sample_interval_s > 0:
                time.sleep(self.sample_interval_s)
            utime, stime, threads, current_identity = self._read_proc_stat_fields(process)
            if current_identity != identity:
                raise ToolUnavailable("Target process changed during sampling")
            now = time.monotonic()
            curr_ticks = utime + stime
            delta_wall = max(now - prev_wall, 1e-6)
            delta_proc_s = max(curr_ticks - prev_ticks, 0) / clk_tck
            cpu_percent.append(round(100.0 * delta_proc_s / delta_wall, 1))
            offsets.append(round(now - started, 3))
            prev_ticks = curr_ticks
            prev_wall = now

        return {
            "pid": self.pid,
            "offsets_s": offsets,
            "cpu_percent": cpu_percent,
            "threads": threads,
        }

    def _read_gpu_load_and_freq(self) -> tuple[float | None, float | None]:
        gpu_load: float | None = None
        load_paths = [_SYS_ROOT / rel for rel in _GPU_LOAD_REL_PATHS] + sorted(
            _SYS_ROOT.glob("class/devfreq/*gpu*/device/load")
        )
        for candidate in load_paths:
            raw = _read_int_file(candidate)
            if raw is not None:
                gpu_load = round(raw / 10.0, 1)
                break

        gpu_freq_mhz: float | None = None
        for pattern in _GPU_FREQ_REL_GLOBS:
            for match in sorted(_SYS_ROOT.glob(pattern)):
                hz = _read_int_file(match)
                if hz is not None:
                    gpu_freq_mhz = round(hz / 1_000_000.0, 1)
                    break
            if gpu_freq_mhz is not None:
                break
        return gpu_load, gpu_freq_mhz

    def _read_ina3221_power_mw(self) -> dict[str, int]:
        rails: dict[str, int] = {}
        hwmon_root = _SYS_ROOT / "class/hwmon"
        if not hwmon_root.exists():
            return rails
        for hwmon in sorted(hwmon_root.glob("hwmon*")):
            try:
                name = (hwmon / "name").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if "ina3221" not in name:
                continue
            for idx in (1, 2, 3):
                label_path = hwmon / f"in{idx}_label"
                try:
                    label = label_path.read_text(encoding="utf-8").strip()
                except OSError:
                    label = f"rail_{idx}"
                power_uw = _read_int_file(hwmon / f"power{idx}_input")
                if power_uw is not None:
                    rails[label] = int(round(power_uw / 1000.0))
                    continue
                mv = _read_int_file(hwmon / f"in{idx}_input")
                ma = _read_int_file(hwmon / f"curr{idx}_input")
                if mv is not None and ma is not None:
                    rails[label] = int(round((mv * ma) / 1000.0))
            if rails:
                break
        return rails

    def _read_power_mode(self) -> str | None:
        if shutil.which("nvpmodel") is None:
            return None
        try:
            proc = subprocess.run(
                ["nvpmodel", "-q"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            if "NV Power Mode:" in line:
                return line.split(":", 1)[1].strip()
        return None

    def get_gpu_and_power(self) -> dict[str, Any]:
        gpu_load, gpu_freq_mhz = self._read_gpu_load_and_freq()
        power_mw = self._read_ina3221_power_mw()
        if gpu_load is None and not power_mw:
            raise ToolUnavailable("Jetson GPU and INA3221 power sysfs telemetry are unavailable")
        total_power_mw: int | None = power_mw.get("VDD_IN")
        if total_power_mw is None and power_mw:
            total_power_mw = sum(power_mw.values())
        return {
            "gpu_load_percent": gpu_load,
            "gpu_freq_mhz": gpu_freq_mhz,
            "power_mw": power_mw,
            "total_power_mw": total_power_mw,
            "power_mode": self._read_power_mode(),
        }

    def get_jetson_status(self) -> dict[str, Any]:
        loadavg_path = _PROC_ROOT / "loadavg"
        meminfo_path = _PROC_ROOT / "meminfo"
        if not loadavg_path.exists() or not meminfo_path.exists():
            raise ToolUnavailable("Linux /proc status files are unavailable")

        try:
            load_1m = float(loadavg_path.read_text(encoding="utf-8").split()[0])
        except (OSError, IndexError, ValueError) as exc:
            raise ToolUnavailable(f"Cannot read /proc/loadavg: {exc}") from exc

        mem_available_kib = _read_proc_value(meminfo_path, "MemAvailable")
        usage = shutil.disk_usage("/")
        disk_used_percent = round((usage.used / usage.total) * 100.0, 1) if usage.total else 0.0

        temperatures: dict[str, float] = {}
        for zone in sorted((_SYS_ROOT / "class/thermal").glob("thermal_zone*")):
            try:
                label = (zone / "type").read_text(encoding="utf-8").strip()
                if label.lower().startswith(("cpu", "gpu", "soc", "tj")):
                    temp_mc = int((zone / "temp").read_text(encoding="utf-8").strip())
                    temperatures[label] = round(temp_mc / 1000.0, 1)
            except (OSError, ValueError):
                continue

        fan_rpm: int | None = None
        for fan_path in list((_SYS_ROOT / "devices/platform/pwm-fan").glob("hwmon/hwmon*/rpm")) + list(
            (_SYS_ROOT / "class/hwmon").glob("hwmon*/fan1_input")
        ):
            fan_rpm = _read_int_file(fan_path)
            if fan_rpm is not None:
                break

        nvme_temp_c: float | None = None
        for hwmon in sorted((_SYS_ROOT / "class/hwmon").glob("hwmon*")):
            try:
                name = (hwmon / "name").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if "nvme" in name:
                temp_mc = _read_int_file(hwmon / "temp1_input")
                if temp_mc is not None:
                    nvme_temp_c = round(temp_mc / 1000.0, 1)
                    break

        return {
            "load_1m": load_1m,
            "mem_available_kib": mem_available_kib,
            "disk_used_percent": disk_used_percent,
            "temperatures_c": temperatures,
            "fan_rpm": fan_rpm,
            "nvme_temp_c": nvme_temp_c,
        }

    def get_top_processes(
        self, by: Literal["cpu", "rss"] = "cpu", limit: int = 5
    ) -> dict[str, Any]:
        if by not in ("cpu", "rss"):
            raise ValueError(f"Unsupported sort key {by!r}; expected 'cpu' or 'rss'")
        n = _clamp_int(limit, 1, 10)
        try:
            proc = subprocess.run(
                ["ps", "-eo", "pid,comm,pcpu,rss", "--no-headers"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ToolUnavailable(f"Failed to invoke ps: {exc}") from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise ToolUnavailable(f"ps command failed: {detail}")

        entries: list[dict[str, Any]] = []
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                pid_str, rest = line.split(None, 1)
                comm, pcpu_str, rss_str = rest.rsplit(None, 2)
                entries.append(
                    {
                        "pid": int(pid_str),
                        "comm": comm.strip(),
                        "cpu_percent": float(pcpu_str),
                        "rss_kib": int(rss_str),
                    }
                )
            except ValueError:
                continue

        sort_field = "cpu_percent" if by == "cpu" else "rss_kib"
        entries.sort(key=lambda item: item[sort_field], reverse=True)
        return {"by": by, "limit": n, "processes": entries[:n]}

    def get_service_logs_tail(self, lines: int = 20) -> dict[str, Any]:
        if self.log_path is None:
            raise ToolUnavailable("Service log path is unconfigured")
        n = _clamp_int(lines, 10, 50)
        try:
            with self.log_path.open("r", encoding="utf-8", errors="replace") as fh:
                tail = [line.rstrip("\r\n") for line in deque(fh, maxlen=n)]
        except OSError as exc:
            raise ToolUnavailable(f"Cannot read service log {self.log_path}: {exc}") from exc

        error_count, warn_count = _count_log_severity(tail)
        return {
            "log_path": str(self.log_path),
            "lines": tail,
            "line_count": len(tail),
            "error_count": error_count,
            "warn_count": warn_count,
        }


def run_composite_checks(telemetry: Telemetry, checks: list[CheckName]) -> dict[str, Any]:
    """Run one or more named read-only telemetry checks, deduplicated in order."""
    if not checks:
        raise ValueError("checks must be a non-empty list")

    unknown = [c for c in checks if c not in CHECK_NAMES]
    if unknown:
        raise ValueError(f"Unknown check name(s) {unknown}; expected subset of {CHECK_NAMES}")

    dispatch: dict[CheckName, Callable[[], dict[str, Any]]] = {
        "service_health": telemetry.get_service_health,
        "process_memory": telemetry.get_process_memory_history,
        "process_cpu": telemetry.get_process_cpu_history,
        "gpu_and_power": telemetry.get_gpu_and_power,
        "jetson_status": telemetry.get_jetson_status,
        "top_processes": telemetry.get_top_processes,
        "service_logs": telemetry.get_service_logs_tail,
    }

    unique_checks = list(dict.fromkeys(checks))
    results: dict[str, dict[str, Any]] = {}
    for check in unique_checks:
        try:
            data = dispatch[check]()
            results[check] = {"ok": True, "data": data}
        except (ToolUnavailable, OSError, ValueError, TypeError) as exc:
            error = str(exc) if isinstance(exc, ToolUnavailable) else f"{type(exc).__name__}: {exc}"
            results[check] = {"ok": False, "error": error}
    return {"checks": results}
