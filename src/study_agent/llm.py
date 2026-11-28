from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .errors import PermanentError, RetryableError
from .obs import Usage, cost_cny, get_logger, record_request_cost
from .retry import async_retry

logger = get_logger("llm")

Messages = list[dict[str, Any]]


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(slots=True)
class LLMResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0
    latency_ms: int = 0
    finish_reason: str = ""

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


def _translate(exc: Exception) -> Exception:
    try:
        import openai
    except ImportError:  # pragma: no cover
        return exc

    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return RetryableError(f"连接失败或超时：{exc}")
    if isinstance(exc, openai.RateLimitError):
        return RetryableError(f"触发限流：{exc}", status_code=429)
    if isinstance(exc, openai.InternalServerError):
        return RetryableError(f"服务端错误：{exc}", status_code=500)
    if isinstance(exc, openai.APIStatusError):
        code = exc.status_code
        if code >= 500:
            return RetryableError(f"服务端错误 {code}：{exc}", status_code=code)
        return PermanentError(f"请求被拒绝 {code}：{exc}", status_code=code)

    return exc


def extract_usage(raw: Any) -> Usage:
    if raw is None:
        return Usage()

    hit = getattr(raw, "prompt_cache_hit_tokens", None)
    miss = getattr(raw, "prompt_cache_miss_tokens", None)
    output = int(getattr(raw, "completion_tokens", 0) or 0)

    if hit is not None and miss is not None:
        return Usage(input_hit=int(hit), input_miss=int(miss), output=output)

    prompt = int(getattr(raw, "prompt_tokens", 0) or 0)
    cached = 0
    details = getattr(raw, "prompt_tokens_details", None)
    if details is not None:
        cached = int(getattr(details, "cached_tokens", 0) or 0)
    return Usage(input_hit=cached, input_miss=max(prompt - cached, 0), output=output)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Any = None
        self.total_cost: float = 0.0
        self.total_calls: int = 0

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            if not self.settings.llm_api_key:
                raise PermanentError("未配置 DEEPSEEK_API_KEY，无法调用模型")
            self._client = AsyncOpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout,
                max_retries=0,
            )
        return self._client

    async def chat(
        self,
        messages: Messages,
        tools: list[dict] | None = None,
        temperature: float = 0.2,
        tool_choice: str = "auto",
    ) -> LLMResult:
        result = await self._chat(messages, tools, temperature, tool_choice)

        self.total_cost += result.cost
        self.total_calls += 1
        record_request_cost(result.cost)

        fields = {
            "model": self.settings.llm_model,
            "ms": result.latency_ms,
            **result.usage.as_fields(),
            "cost_cny": round(result.cost, 6),
            "tools": [tc.name for tc in result.tool_calls],
        }
        logger.info("llm.chat", extra={"fields": fields})
        return result

    @async_retry(max_attempts=3)
    async def _chat(
        self,
        messages: Messages,
        tools: list[dict] | None,
        temperature: float,
        tool_choice: str,
    ) -> LLMResult:
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        t0 = time.perf_counter()
        try:
            resp = await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise _translate(exc) from exc

        latency = int((time.perf_counter() - t0) * 1000)
        choice = resp.choices[0]
        usage = extract_usage(getattr(resp, "usage", None))

        calls: list[ToolCall] = []
        msg = choice.message
        for tc in getattr(msg, "tool_calls", None) or []:
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments))

        return LLMResult(
            content=msg.content or "",
            tool_calls=calls,
            usage=usage,
            cost=cost_cny(self.settings.llm_model, usage),
            latency_ms=latency,
            finish_reason=choice.finish_reason or "",
        )

    async def chat_stream(
        self,
        messages: Messages,
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        stream, usage_holder = await self._open_stream(messages, temperature)

        total_out = 0
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage_holder["usage"] = extract_usage(chunk.usage)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                total_out += len(piece)
                yield piece

        usage = usage_holder.get("usage") or Usage(output=0)
        cost = cost_cny(self.settings.llm_model, usage)
        self.total_cost += cost
        self.total_calls += 1
        record_request_cost(cost)
        logger.info(
            "llm.stream.done",
            extra={
                "fields": {
                    "model": self.settings.llm_model,
                    "chars": total_out,
                    **usage.as_fields(),
                    "cost_cny": round(cost, 6),
                }
            },
        )

    @async_retry(max_attempts=2)
    async def _open_stream(self, messages: Messages, temperature: float):
        try:
            stream = await self.client.chat.completions.create(
                model=self.settings.llm_model,
                messages=messages,
                temperature=temperature,
                stream=True,
                stream_options={"include_usage": True},
            )
        except Exception as exc:
            raise _translate(exc) from exc
        return stream, {}
