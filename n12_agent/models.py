"""Model adapters for deterministic replay and a loopback chat server."""

from __future__ import annotations

import http.client
import json
from dataclasses import dataclass
from typing import Protocol


class ModelError(Exception):
    """The backend could not produce a completion."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    returned_model: str | None = None


class Model(Protocol):
    name: str

    def complete(self, messages: list[dict[str, str]]) -> Completion: ...


def _tokens(usage: dict, key: str) -> int | None:
    value = usage.get(key)
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class LocalChatModel:
    name: str
    port: int
    timeout_s: float = 60.0
    max_tokens: int = 384
    json_mode: bool = True

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        payload = {
            "model": self.name,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout_s)
        try:
            con.request("POST", "/v1/chat/completions", json.dumps(payload).encode(),
                        {"Content-Type": "application/json"})
            response = con.getresponse()
            if response.status != 200:
                raise ModelError(f"Chat server HTTP {response.status}")
            body = json.loads(response.read())
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage") or {}
            return Completion(
                text=content,
                prompt_tokens=_tokens(usage, "prompt_tokens"),
                completion_tokens=_tokens(usage, "completion_tokens"),
                finish_reason=body["choices"][0].get("finish_reason"),
                returned_model=body.get("model"),
            )
        except (OSError, ValueError, KeyError, IndexError) as exc:
            raise ModelError(f"Chat server error: {exc}") from exc
        finally:
            con.close()


class ReplayModel:
    """演示按观察结果分支与早停的规则模型。"""

    name = "rule_based_demo"

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        observed = {}
        for message in messages[2:]:
            if message["role"] == "user":
                payload = json.loads(message["content"])
                if "observation" in payload:
                    obs = payload["observation"]
                    observed[obs["tool"]] = obs

        # 1. 先查健康端点
        if "get_service_health" not in observed:
            return self._tool("get_service_health", "先检查应用健康端点是否响应")

        health = observed["get_service_health"]
        if not health["ok"]:
            return self._final("unresolved", "collect_more_data", [], "健康探测工具执行失败，证据不足。")
        if health["data"].get("state") == "unavailable":
            # 端点无响应 -> 直接早停，不再查内存和系统状态
            return self._final(
                "service_unresponsive", "inspect_service", [health["evidence_id"]],
                "本地健康端点探测超时，应用当前无响应。",
            )

        # 2. 端点正常，再查进程 RSS 内存趋势
        if "get_process_memory_history" not in observed:
            return self._tool("get_process_memory_history", "端点正常，接着检查进程 RSS 是否持续增长")

        memory = observed["get_process_memory_history"]
        rss = memory.get("data", {}).get("rss_kib", []) if memory["ok"] else []
        if len(rss) >= 3 and all(a < b for a, b in zip(rss, rss[1:])) and rss[-1] - rss[0] >= 8192:
            # 内存持续上涨 -> 直接早停
            return self._final(
                "memory_growth", "inspect_memory",
                [health["evidence_id"], memory["evidence_id"]],
                "应用仍可响应，但进程 RSS 在观测窗口内持续上升。",
            )

        # 3. 内存平稳，补充查看 Jetson 系统负载和温度后再下结论
        if "get_jetson_status" not in observed:
            return self._tool("get_jetson_status", "内存趋势平稳，补充检查系统负载和温度")

        jetson = observed["get_jetson_status"]
        evidence = [x["evidence_id"] for x in (health, memory, jetson) if x["ok"]]
        if memory["ok"]:
            return self._final("healthy", "none", evidence, "应用响应正常，内存平稳，系统负载和温度无异常。")
        return self._final("unresolved", "collect_more_data", evidence, "缺少有效内存趋势数据，证据不足。")

    def _tool(self, name: str, reason: str, arguments: dict | None = None) -> Completion:
        return Completion(json.dumps(
            {"type": "tool", "reason": reason, "name": name, "arguments": arguments or {}},
            ensure_ascii=False,
        ))

    def _final(self, status: str, action: str, evidence_ids: list[str], summary: str) -> Completion:
        return Completion(json.dumps(
            {"type": "final", "status": status, "action_code": action,
             "evidence_ids": evidence_ids, "summary": summary},
            ensure_ascii=False,
        ))
