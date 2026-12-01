"""Read-only telemetry sources with a common tool interface."""

from __future__ import annotations

import http.client
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


TOOL_DESCRIPTIONS = {
    "get_service_health": "检查应用健康端点。无参数。返回 state（responding、unavailable 或 http_error）和 HTTP 状态码。",
    "get_process_memory_history": "采样目标进程的 RSS 内存趋势。可选参数 {\"samples\": 5}（采样次数，3~10，默认 5）。",
    "get_jetson_status": "读取 Jetson 当前系统负载、可用内存和 CPU/GPU/SoC 温度。无参数。",
}

SCENARIOS = ("healthy", "memory_growth", "service_unresponsive")


class Telemetry(Protocol):
    source: str

    def get_service_health(self) -> dict[str, Any]: ...
    def get_process_memory_history(self, samples: int = 5) -> dict[str, Any]: ...
    def get_jetson_status(self) -> dict[str, Any]: ...


class ToolUnavailable(Exception):
    """An observation could not be collected."""


def read_tool(telemetry: Telemetry, name: str, evidence_id: str,
              arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    arguments = arguments or {}
    observation = {
        "evidence_id": evidence_id,
        "tool": name,
        "arguments": arguments,
        "source": telemetry.source,
    }
    started = time.monotonic_ns()
    try:
        fn = getattr(telemetry, name)
        observation.update(ok=True, data=fn(**arguments))
    except (OSError, ValueError, TypeError, ToolUnavailable) as exc:
        error = str(exc) if isinstance(exc, ToolUnavailable) else f"{type(exc).__name__}: {exc}"
        observation.update(ok=False, error=error)
    observation["elapsed_ms"] = (time.monotonic_ns() - started) / 1_000_000
    return observation


def _memory_window(offsets: list[float], values: list[int]) -> dict[str, Any]:
    return {"offsets_s": offsets, "rss_kib": values, "delta_kib": values[-1] - values[0]}


@dataclass(frozen=True)
class ReplayTelemetry:
    scenario: str
    source = "synthetic_replay"

    def get_service_health(self) -> dict[str, Any]:
        if self.scenario == "service_unresponsive":
            return {"state": "unavailable", "http_status": None, "reason": "timeout"}
        return {"state": "responding", "http_status": 200}

    def get_process_memory_history(self, samples: int = 5) -> dict[str, Any]:
        samples = max(3, min(10, int(samples)))
        offsets = [round(i * 0.5, 1) for i in range(samples)]
        if self.scenario == "memory_growth":
            values = [12_000 + i * 7_000 for i in range(samples)]
        else:
            values = [12_000 + (i % 2) * 40 for i in range(samples)]
        return _memory_window(offsets, values)

    def get_jetson_status(self) -> dict[str, Any]:
        return {"load_1m": 0.8, "mem_available_kib": 4_600_000, "temperatures_c": {"cpu": 47.5}}


def _read_proc_value(path: Path, key: str) -> int:
    for line in path.read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    raise ToolUnavailable(f"{key} is unavailable")


@dataclass(frozen=True)
class JetsonTelemetry:
    pid: int | None
    health_port: int | None
    health_path: str
    source = "jetson_live"

    def get_service_health(self) -> dict[str, Any]:
        if self.health_port is None:
            raise ToolUnavailable("Health port is unconfigured")
        connection = http.client.HTTPConnection("127.0.0.1", self.health_port, timeout=1.0)
        try:
            connection.request("GET", self.health_path)
            status = connection.getresponse().status
        except TimeoutError:
            return {"state": "unavailable", "http_status": None, "reason": "timeout"}
        except ConnectionError as exc:
            return {"state": "unavailable", "http_status": None, "reason": type(exc).__name__}
        except http.client.HTTPException as exc:
            raise ToolUnavailable(f"Invalid health response: {type(exc).__name__}") from exc
        finally:
            connection.close()
        state = "responding" if 200 <= status < 300 else "http_error"
        return {"state": state, "http_status": status}

    def _process_start_ticks(self, process: Path) -> str:
        # The command name is parenthesized and can itself contain spaces or parentheses.
        fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
        return fields[19]  # starttime, field 22 in /proc/PID/stat

    def get_process_memory_history(self, samples: int = 5) -> dict[str, Any]:
        if self.pid is None:
            raise ToolUnavailable("Target PID is unconfigured")
        samples = max(3, min(10, int(samples)))
        process = Path("/proc") / str(self.pid)
        identity = self._process_start_ticks(process)
        started = time.monotonic()
        offsets: list[float] = []
        values: list[int] = []
        for sample in range(samples):
            if sample:
                time.sleep(0.5)
            rss = _read_proc_value(process / "status", "VmRSS")
            if self._process_start_ticks(process) != identity:
                raise ToolUnavailable("Target process changed during sampling")
            values.append(rss)
            offsets.append(round(time.monotonic() - started, 3))
        return {"pid": self.pid, **_memory_window(offsets, values)}

    def get_jetson_status(self) -> dict[str, Any]:
        temperatures: dict[str, float] = {}
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
            try:
                label = (zone / "type").read_text().strip()
                if label.lower().startswith(("cpu", "gpu", "soc")):
                    temperatures[label] = int((zone / "temp").read_text()) / 1000
            except (OSError, ValueError):
                continue
        return {
            "load_1m": float(Path("/proc/loadavg").read_text().split()[0]),
            "mem_available_kib": _read_proc_value(Path("/proc/meminfo"), "MemAvailable"),
            "temperatures_c": temperatures,
        }
