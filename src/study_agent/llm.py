"""LLM 封装：DeepSeek（OpenAI 兼容）+ 重试 + 用量计量。

三个刻意的选择：

1. `max_retries=0`。SDK 自带重试，我们自己也有退避。两套叠加会让一次超时
   变成 3×3=9 次调用，延迟爆炸且难排查。只留一套，用我们的。

2. 流式只在「建连」阶段重试。一旦开始吐字就不能重连 —— 用户已经看到半句话了。

3. 工具调用走非流式。流式响应里的 tool_calls 是增量拼接的字符串，拼接错误会
   产生一个「看起来合法但少一个大括号」的 JSON。第一版不做，用非流式换可靠。
"""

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
    arguments: str  # 原始 JSON 字符串，由工具层负责解析和校验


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
    """把 SDK 的异常翻译成我们自己的两类。

    没翻译到的异常原样返回 —— 编程错误（TypeError/KeyError）不该被包装成「网络问题」，
    那会把 bug 藏起来。
    """
    try:
        import openai
    except ImportError:  # pragma: no cover - 只在缺依赖时触发
        return exc
    
    #openai SDK有继承关系，所以顺序是需要注意的，不然会导致错误错判（先判子类再判父类）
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

    #如果没有翻译到的异常直接原样返回
    return exc


def extract_usage(raw: Any) -> Usage:
    """把不同 SDK 形态的 usage 归一化。

    DeepSeek 原生返回 prompt_cache_hit_tokens / prompt_cache_miss_tokens；
    通用 OpenAI 格式只有 prompt_tokens。拿不到命中数时**全部按未命中计**
    —— 宁可高估成本，也不要低估算出「几乎免费」的假象。
    """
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
        # 共享客户端的累计用量。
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

    #日志和计量放在 chat() 而非 _chat()。因为 _chat() 可能重试多次，若在其中记日志/计量会重复计数。放在外层，只对最终成功的结果计一次。
    async def chat(
        self,
        messages: Messages,
        tools: list[dict] | None = None,
        temperature: float = 0.2,
        tool_choice: str = "auto",
    ) -> LLMResult:
        result = await self._chat(messages, tools, temperature, tool_choice)

        #两层计量并存：实例级看“这个 client 花了多少”，请求级看“这次请求花了多少”。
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
    #调 API、重试、异常翻译、解析，不计总成本、不写日志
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
        """只用于最终回答（无工具）。逐块 yield 文本增量。"""
        #usage_holder 是流式场景的关键：usage 数据要等流结束时才由最后一个 chunk 携带，所以用一个可变字典在协程间传递，流循环里往里写，循环后读
        stream, usage_holder = await self._open_stream(messages, temperature)

        total_out = 0
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage_holder["usage"] = extract_usage(chunk.usage)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            #delta.content 是本次新增的文本片段（增量，不是累积）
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
        """只对建连重试。已经开始吐字之后的重连不在考虑范围内。"""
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
