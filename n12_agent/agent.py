"""轻量多轮 ReAct 诊断循环（支持显式推理、参数去重与单次纠错重试）。"""

from __future__ import annotations

import hashlib
import json
import time
from uuid import uuid4

from .models import Model, ModelError
from .tools import SCENARIOS, TOOL_DESCRIPTIONS, Telemetry, read_tool


PROFILES = ("base", "prompt", "lora")
ACTIONS = ("none", "inspect_memory", "inspect_service", "collect_more_data")


def _encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _prompt(profile: str) -> str:
    tools = "\n".join(f"- {name}：{desc}" for name, desc in TOOL_DESCRIPTIONS.items())
    prompt = f"""你是 Jetson 本机只读诊断 Agent。通过多轮调用工具收集证据，自主决定下一步查什么，证据充分时立即结束，不执行任何修复。
每次只输出一个 JSON 对象，不加其他文字：
- 调用工具：{{"type":"tool","reason":"简短说明为何查此工具","name":"工具名","arguments":{{}}}}
- 给出结论：{{"type":"final","status":"状态","action_code":"建议代码","evidence_ids":["E001"],"summary":"简短中文结论"}}

状态：{', '.join((*SCENARIOS, 'unresolved'))}
建议代码：{', '.join(ACTIONS)}
规则：
1. 根据上一轮 observation 决定下一步，证据足够就立即结束，不要无脑把工具全调一遍。
2. 不要用相同参数重复调用同一个工具；需要扩大采样窗口时可调整参数重查。
3. 只引用本次成功返回的 evidence_id；证据不足或关键工具失败时输出 unresolved。
4. 每轮 observation 会附带 remaining_steps，步数用完前必须输出 final。

可用工具：
{tools}"""

    if profile == "prompt":
        prompt += """

排查策略：
- 先用 get_service_health 确认应用是否可响应；若已超时/不可达，可直接结束并输出 service_unresponsive。
- 若应用可响应，再查 get_process_memory_history 看 RSS 是否持续增长；若内存稳定但问题未解释，再查 get_jetson_status。
- 示例：若 E001 健康探测超时，可直接输出
  {"type":"final","status":"service_unresponsive","action_code":"inspect_service","evidence_ids":["E001"],"summary":"本地健康端点探测超时，应用当前无响应。"}"""
    return prompt


def _parse(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    item = json.loads(cleaned)
    if not isinstance(item, dict) or item.get("type") not in ("tool", "final"):
        raise ValueError("JSON 必须包含 type='tool' 或 type='final'")
    return item


def _validate_final(item: dict, available: set[str]) -> None:
    if item.get("status") not in (*SCENARIOS, "unresolved"):
        raise ValueError(f"无效的 status: {item.get('status')}")
    if item.get("action_code") not in ACTIONS:
        raise ValueError(f"无效的 action_code: {item.get('action_code')}")
    if not isinstance(item.get("summary"), str) or not item["summary"].strip():
        raise ValueError("summary 不能为空")

    ids = item.get("evidence_ids")
    if not isinstance(ids, list) or any(eid not in available for eid in ids):
        raise ValueError(f"evidence_ids 只能引用本次成功证据: {sorted(available)}")
    if not ids and item["status"] != "unresolved":
        raise ValueError("非 unresolved 结论必须至少引用一条证据")


def run_agent(
    question: str,
    model: Model,
    telemetry: Telemetry,
    profile: str,
    case_id: str | None = None,
    max_steps: int = 5,
    max_retries: int = 1,
) -> dict:
    prompt = _prompt(profile)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": question},
    ]

    events: list[dict] = []
    called: set[tuple[str, str]] = set()
    available: set[str] = set()
    diagnosis = None
    failure = None
    retries = 0
    step = 0
    turn = 0

    run_id = str(uuid4())
    started = time.monotonic_ns()
    started_unix_ns = time.time_ns()

    while step <= max_steps:
        turn += 1
        try:
            completion = model.complete(messages)
        except ModelError as exc:
            failure = {"code": "model_error", "detail": str(exc)}
            break

        events.append({
            "turn": turn,
            "type": "model",
            "content": completion.text,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "finish_reason": completion.finish_reason,
            "returned_model": completion.returned_model,
        })

        # 1. 解析并校验模型输出；若格式/调用出错，给一次带错误提示的重试机会
        try:
            item = _parse(completion.text)
            if item["type"] == "final":
                _validate_final(item, available)
                diagnosis = item
                break

            if step == max_steps:
                raise ValueError("工具调用预算已用完，请直接输出 final")

            name = item.get("name")
            arguments = item.get("arguments") or {}
            if name not in TOOL_DESCRIPTIONS or not isinstance(arguments, dict):
                raise ValueError(f"未知工具或参数格式错误: {name}")

            call_key = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
            if call_key in called:
                raise ValueError(f"不能用相同参数重复调用 {name}，请换参数或直接给出 final")
        except ValueError as exc:
            if retries < max_retries:
                retries += 1
                messages.append({"role": "assistant", "content": completion.text})
                messages.append({"role": "user", "content": _encode({
                    "error": str(exc),
                    "hint": "请修正后重新输出一个合法 JSON 对象。",
                    "remaining_steps": max_steps - step,
                })})
                continue
            failure = {"code": "invalid_model_output", "detail": str(exc)}
            break

        # 2. 执行工具并把观察结果与剩余步数交回模型
        step += 1
        called.add(call_key)
        evidence_id = f"E{step:03d}"
        observation = read_tool(telemetry, name, evidence_id, arguments)
        events.append({"turn": turn, "type": "observation", **observation})
        if observation["ok"]:
            available.add(evidence_id)

        messages.append({"role": "assistant", "content": completion.text})
        messages.append({"role": "user", "content": _encode({
            "observation": observation,
            "remaining_steps": max_steps - step,
        })})

    finished = time.monotonic_ns()
    if diagnosis is None and failure is None:
        failure = {"code": "turn_limit", "detail": "达到最大步数仍未输出 final"}

    return {
        "record_version": 1,
        "run_id": run_id,
        "case_id": case_id,
        "profile": profile,
        "model": model.name,
        "telemetry_source": telemetry.source,
        "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "question": question,
        "started_unix_ns": started_unix_ns,
        "finished_unix_ns": time.time_ns(),
        "elapsed_ms": (finished - started) / 1_000_000,
        "tool_calls": step,
        "retries": retries,
        "outcome": "failed" if failure else "unresolved" if diagnosis["status"] == "unresolved" else "answered",
        "diagnosis": diagnosis,
        "failure": failure,
        "events": events,
    }
