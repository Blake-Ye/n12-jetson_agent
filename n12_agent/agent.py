"""PydanticAI 8-tool read-only diagnostic agent with evidence-grounding validation."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Literal

from pydantic import Field
from pydantic_ai import Agent, ModelRetry, RunContext, capture_run_messages
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import (
    CheckName,
    DiagnosisOutput,
    Outcome,
    Profile,
    RunRecord,
    ToolObservation,
    validate_diagnosis_evidence,
)
from n12_agent.telemetry import Telemetry, ToolUnavailable, run_composite_checks


@dataclass
class JetsonDeps:
    """Per-run dependency container holding telemetry source and recorded observations."""

    telemetry: Telemetry
    observations: list[ToolObservation] = field(default_factory=list)
    _counter: int = field(default=0, init=False, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def next_evidence_id(self) -> str:
        """Return the next sequential evidence ID (E001, E002, ...)."""
        with self._lock:
            self._counter += 1
            return f"E{self._counter:03d}"

    def add_observation(self, observation: ToolObservation) -> None:
        """Append a ToolObservation under lock."""
        with self._lock:
            self.observations.append(observation)

    def sorted_observations(self) -> list[ToolObservation]:
        """Return recorded observations sorted by numeric evidence ID order."""
        def _sort_key(obs: ToolObservation) -> tuple[int, str]:
            eid = obs.evidence_id
            if eid.startswith("E") and eid[1:].isdigit():
                return (int(eid[1:]), eid)
            return (10**9, eid)

        with self._lock:
            return sorted(self.observations, key=_sort_key)


def _record_tool_call(
    deps: JetsonDeps,
    tool_name: str,
    arguments: dict[str, Any],
    fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Execute a read-only telemetry tool, record a ToolObservation, and return its payload."""
    evidence_id = deps.next_evidence_id()
    source = getattr(deps.telemetry, "source", "unknown")
    try:
        data = fn()
    except (ToolUnavailable, OSError, ValueError) as exc:
        error_msg = str(exc) if isinstance(exc, ToolUnavailable) else f"{type(exc).__name__}: {exc}"
        observation = ToolObservation(
            evidence_id=evidence_id,
            tool=tool_name,
            arguments=arguments,
            ok=False,
            source=source,
            data={},
            error=error_msg,
        )
    else:
        ok = True
        error_msg = None
        if tool_name == "collect_service_diagnostics":
            checks_map = data.get("checks")
            if isinstance(checks_map, dict) and checks_map and not any(
                isinstance(item, dict) and item.get("ok") is True for item in checks_map.values()
            ):
                ok = False
                error_msg = "All requested diagnostic checks failed"
        observation = ToolObservation(
            evidence_id=evidence_id,
            tool=tool_name,
            arguments=arguments,
            ok=ok,
            source=source,
            data=data,
            error=error_msg,
        )

    deps.add_observation(observation)
    return observation.model_dump(exclude_none=True)


def create_agent(
    model: Any,
    model_name: str,
    profile: Profile,
    retries: int = 2,
) -> Agent[JetsonDeps, DiagnosisOutput]:
    """Build the PydanticAI diagnostic agent with 8 read-only tools and evidence validation."""
    system_prompt = build_system_prompt(profile, model_name)
    agent: Agent[JetsonDeps, DiagnosisOutput] = Agent(
        model=model,
        deps_type=JetsonDeps,
        output_type=DiagnosisOutput,
        system_prompt=system_prompt,
        retries=retries,
    )

    @agent.tool
    def get_service_health(ctx: RunContext[JetsonDeps]) -> dict[str, Any]:
        """Check local HTTP service health endpoint responsiveness and latency."""
        return _record_tool_call(
            ctx.deps,
            "get_service_health",
            {},
            ctx.deps.telemetry.get_service_health,
        )

    @agent.tool
    def get_process_memory_history(
        ctx: RunContext[JetsonDeps],
        samples: Annotated[int, Field(ge=3, le=10)] = 5,
    ) -> dict[str, Any]:
        """Sample target process RSS memory (KiB) over time to detect memory growth."""
        return _record_tool_call(
            ctx.deps,
            "get_process_memory_history",
            {"samples": samples},
            lambda: ctx.deps.telemetry.get_process_memory_history(samples=samples),
        )

    @agent.tool
    def get_process_cpu_history(
        ctx: RunContext[JetsonDeps],
        samples: Annotated[int, Field(ge=3, le=10)] = 5,
    ) -> dict[str, Any]:
        """Sample target process CPU utilization (%) and thread count over time."""
        return _record_tool_call(
            ctx.deps,
            "get_process_cpu_history",
            {"samples": samples},
            lambda: ctx.deps.telemetry.get_process_cpu_history(samples=samples),
        )

    @agent.tool
    def get_gpu_and_power(ctx: RunContext[JetsonDeps]) -> dict[str, Any]:
        """Read Jetson GPU load, frequency, INA3221 power rails, and power mode."""
        return _record_tool_call(
            ctx.deps,
            "get_gpu_and_power",
            {},
            ctx.deps.telemetry.get_gpu_and_power,
        )

    @agent.tool
    def get_jetson_status(ctx: RunContext[JetsonDeps]) -> dict[str, Any]:
        """Read Jetson board load, available memory, disk usage, thermal zones, and fan RPM."""
        return _record_tool_call(
            ctx.deps,
            "get_jetson_status",
            {},
            ctx.deps.telemetry.get_jetson_status,
        )

    @agent.tool
    def get_top_processes(
        ctx: RunContext[JetsonDeps],
        by: Literal["cpu", "rss"] = "cpu",
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> dict[str, Any]:
        """List top host processes sorted by CPU percentage or RSS memory."""
        return _record_tool_call(
            ctx.deps,
            "get_top_processes",
            {"by": by, "limit": limit},
            lambda: ctx.deps.telemetry.get_top_processes(by=by, limit=limit),
        )

    @agent.tool
    def get_service_logs_tail(
        ctx: RunContext[JetsonDeps],
        lines: Annotated[int, Field(ge=10, le=50)] = 20,
    ) -> dict[str, Any]:
        """Read the tail of the service log file along with error and warning counts."""
        return _record_tool_call(
            ctx.deps,
            "get_service_logs_tail",
            {"lines": lines},
            lambda: ctx.deps.telemetry.get_service_logs_tail(lines=lines),
        )

    @agent.tool
    def collect_service_diagnostics(
        ctx: RunContext[JetsonDeps],
        checks: Annotated[list[CheckName], Field(min_length=1)],
    ) -> dict[str, Any]:
        """Run multiple read-only diagnostic checks in a single batched tool call."""
        return _record_tool_call(
            ctx.deps,
            "collect_service_diagnostics",
            {"checks": list(checks)},
            lambda: run_composite_checks(ctx.deps.telemetry, list(checks)),
        )

    @agent.output_validator
    def _validate_output(
        ctx: RunContext[JetsonDeps],
        output: DiagnosisOutput,
    ) -> DiagnosisOutput:
        observations = ctx.deps.sorted_observations()
        available_ids = {obs.evidence_id for obs in observations if obs.ok}
        try:
            validate_diagnosis_evidence(
                diagnosis=output,
                available_evidence_ids=available_ids,
                tool_calls=len(observations),
            )
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return output

    return agent


def export_openai_tools_schema(
    profile: Profile = "base",
    model_name: str = "Qwen3-1.7B",
) -> list[dict[str, Any]]:
    """Export the exact OpenAI wire tool schemas (8 telemetry tools + ``final_result``)."""
    model = OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(base_url="http://127.0.0.1:8080/v1", api_key="local"),
    )
    agent = create_agent(model=model, model_name=model_name, profile=profile)
    function_tools = [tool.tool_def for tool in agent._function_toolset.tools.values()]
    output_toolset = getattr(agent._output_schema, "toolset", None)
    output_tools = list(output_toolset.tool_defs) if output_toolset is not None else []

    request_params = ModelRequestParameters(
        function_tools=function_tools,
        output_mode="tool",
        output_tools=output_tools,
        allow_text_output=False,
    )
    _, prepared = model.prepare_request(None, request_params)
    return [
        copy.deepcopy(dict(model._map_tool_definition(tool_def, {})))
        for tool_def in prepared.declared_tool_defs.values()
    ]


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return str(content)


def _is_retry_part(part: Any) -> bool:
    if isinstance(part, RetryPromptPart):
        return True
    return getattr(part, "outcome", None) == "retried" or getattr(part, "retry", None) is not None


def _count_retries(messages: list[ModelMessage]) -> int:
    count = 0
    for message in messages:
        for part in message.parts:
            if _is_retry_part(part):
                count += 1
    return count


def _normalize_events(
    system_prompt: str,
    messages: list[ModelMessage],
    preserve_final_result_tool_call: bool = False,
) -> list[dict[str, Any]]:
    """Convert PydanticAI message history into normalized OpenAI-style chat events.

    Always starts with ``{"role": "system", "content": system_prompt}`` so downstream
    SFT export can cleanly swap ``events[0]`` between profiles.
    """
    events: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, SystemPromptPart):
                    continue
                if isinstance(part, UserPromptPart):
                    events.append({"role": "user", "content": _stringify_content(part.content)})
                elif isinstance(part, ToolReturnPart):
                    is_output_tool = (
                        part.tool_name == "final_result"
                        or getattr(part, "tool_kind", None) == "output"
                    )
                    if is_output_tool:
                        if _is_retry_part(part):
                            events.append(
                                {"role": "user", "content": _stringify_content(part.content)}
                            )
                        continue
                    events.append(
                        {
                            "role": "tool",
                            "tool_call_id": part.tool_call_id,
                            "name": part.tool_name,
                            "content": _stringify_content(part.content),
                        }
                    )
                elif isinstance(part, RetryPromptPart):
                    if part.tool_name and part.tool_name != "final_result" and part.tool_call_id:
                        events.append(
                            {
                                "role": "tool",
                                "tool_call_id": part.tool_call_id,
                                "name": part.tool_name,
                                "content": part.model_response(),
                            }
                        )
                    else:
                        events.append({"role": "user", "content": part.model_response()})
        elif isinstance(message, ModelResponse):
            text_chunks: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            final_outputs: list[str] = []

            for part in message.parts:
                if isinstance(part, TextPart):
                    if part.content:
                        text_chunks.append(part.content)
                elif isinstance(part, ToolCallPart):
                    try:
                        args_dict = part.args_as_dict(raise_if_invalid=True)
                        args_json = json.dumps(args_dict, ensure_ascii=False)
                    except (ValueError, AssertionError, TypeError):
                        try:
                            args_json = part.args_as_json_str()
                        except (ValueError, TypeError):
                            args_json = _stringify_content(part.args)
                    if part.tool_name == "final_result" and not preserve_final_result_tool_call:
                        final_outputs.append(args_json)
                    else:
                        tool_calls.append(
                            {
                                "id": part.tool_call_id,
                                "type": "function",
                                "function": {
                                    "name": part.tool_name,
                                    "arguments": args_json,
                                },
                            }
                        )

            joined_text = "\n".join(text_chunks) if text_chunks else None
            if tool_calls:
                events.append(
                    {
                        "role": "assistant",
                        "content": "" if preserve_final_result_tool_call else joined_text,
                        "tool_calls": tool_calls,
                    }
                )
            for final_json in final_outputs:
                events.append({"role": "assistant", "content": final_json})
            if not tool_calls and not final_outputs and joined_text is not None:
                events.append({"role": "assistant", "content": joined_text})

    return events


DEFAULT_MAX_TOOL_CALLS = 5
DEFAULT_MAX_REQUESTS = 8


def run_diagnostic(
    question: str,
    model: Any,
    model_name: str,
    telemetry: Telemetry,
    profile: Profile = "prompt",
    case_id: str | None = None,
    backend: str = "local",
    max_retries: int = 2,
    group_id: str | None = None,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_requests: int = DEFAULT_MAX_REQUESTS,
    preserve_final_result_tool_call: bool = False,
) -> RunRecord:
    """Execute one diagnostic run and return a complete RunRecord."""
    system_prompt = build_system_prompt(profile, model_name)
    system_prompt_sha256 = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    agent = create_agent(
        model=model,
        model_name=model_name,
        profile=profile,
        retries=max_retries,
    )
    deps = JetsonDeps(telemetry=telemetry)
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    telemetry_source = getattr(telemetry, "source", "unknown")

    usage_limits = UsageLimits(
        tool_calls_limit=max_tool_calls,
        request_limit=max_requests,
    )
    started = time.perf_counter()
    captured: list[Any] = []
    try:
        with capture_run_messages() as captured:
            result = agent.run_sync(question, deps=deps, usage_limits=usage_limits)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        observations = deps.sorted_observations()
        path = [
            {
                "evidence_id": obs.evidence_id,
                "tool": obs.tool,
                "arguments": obs.arguments,
                "ok": obs.ok,
            }
            for obs in observations
        ]
        failure_retries = _count_retries(captured) if captured else 0
        failure_events = (
            _normalize_events(
                system_prompt,
                captured,
                preserve_final_result_tool_call=preserve_final_result_tool_call,
            )
            if captured
            else [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ]
        )
        in_tokens = [
            msg.usage.input_tokens
            for msg in captured
            if isinstance(msg, ModelResponse) and msg.usage.input_tokens is not None
        ]
        out_tokens = [
            msg.usage.output_tokens
            for msg in captured
            if isinstance(msg, ModelResponse) and msg.usage.output_tokens is not None
        ]
        return RunRecord(
            run_id=run_id,
            case_id=case_id,
            group_id=group_id,
            profile=profile,
            backend=backend,
            model=model_name,
            telemetry_source=telemetry_source,
            system_prompt_sha256=system_prompt_sha256,
            question=question,
            elapsed_ms=elapsed_ms,
            prompt_tokens=sum(in_tokens) if in_tokens else None,
            completion_tokens=sum(out_tokens) if out_tokens else None,
            tool_calls=len(observations),
            retries=failure_retries,
            outcome="failed",
            path=path,
            diagnosis=None,
            failure={"type": type(exc).__name__, "message": str(exc)},
            observations=observations,
            events=failure_events,
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    usage = result.usage
    messages = result.all_messages()
    diagnosis = result.output
    observations = deps.sorted_observations()
    tool_calls_count = len(observations)

    outcome: Outcome
    if tool_calls_count == 0 and diagnosis.status == "info":
        outcome = "replied"
    elif diagnosis.status == "unresolved":
        outcome = "unresolved"
    else:
        outcome = "answered"

    path = [
        {
            "evidence_id": obs.evidence_id,
            "tool": obs.tool,
            "arguments": obs.arguments,
            "ok": obs.ok,
        }
        for obs in observations
    ]

    return RunRecord(
        run_id=run_id,
        case_id=case_id,
        group_id=group_id,
        profile=profile,
        backend=backend,
        model=model_name,
        telemetry_source=telemetry_source,
        system_prompt_sha256=system_prompt_sha256,
        question=question,
        elapsed_ms=elapsed_ms,
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        tool_calls=tool_calls_count,
        retries=_count_retries(messages),
        outcome=outcome,
        path=path,
        diagnosis=diagnosis,
        failure=None,
        observations=observations,
        events=_normalize_events(
            system_prompt,
            messages,
            preserve_final_result_tool_call=preserve_final_result_tool_call,
        ),
    )
