from __future__ import annotations

import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from ..errors import ToolExecutionError, ToolRejectedError
from ..obs import get_logger

logger = get_logger("tools")

MAX_RESULT_CHARS = 4000


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Awaitable[str]]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(slots=True)
class ToolRegistry:
    _tools: dict[str, Tool] = field(default_factory=dict)

    def register(
        self,
        name: str,
        description: str,
        parameters: dict,
        handler: Callable[..., Awaitable[str]],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"工具名重复：{name}")
        tool = Tool(name, description, parameters, handler)
        check_signature(tool)
        self._tools[name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    async def execute(self, name: str, arguments: str) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return (
                f"错误：不存在名为 `{name}` 的工具。"
                f"可用的工具是：{', '.join(self._tools) or '(无)'}。请从中选一个重新调用。"
            )

        raw = (arguments or "").strip()
        try:
            args = json.loads(raw) if raw else {}
        except json.JSONDecodeError as exc:
            return (
                f"错误：参数不是合法的 JSON（{exc}）。"
                f"收到的原文是：{raw[:200]}。请检查引号是否配对、大括号是否闭合。"
            )

        if not isinstance(args, dict):
            return "错误：工具参数必须是 JSON 对象（形如 {\"key\": value}），不能是数组或字符串。"

        t0 = time.perf_counter()

        def log_call(ok: bool, error: str = "", level: int = logging.INFO) -> None:
            fields = {
                "tool": name,
                "ok": ok,
                "ms": int((time.perf_counter() - t0) * 1000),
            }
            if error:
                fields["error"] = error
            logger.log(level, "tool.call", extra={"fields": fields})

        try:
            inspect.signature(tool.handler).bind(**args)
        except TypeError as exc:
            log_call(False, "param_bind")
            expected = list(tool.parameters.get("properties", {}))
            return (
                f"参数不匹配：{exc}。"
                f"这个工具接受这些参数：{expected}，"
                f"其中必填是：{tool.parameters.get('required', [])}。"
            )

        try:
            result = await tool.handler(**args)
        except ToolRejectedError as exc:
            log_call(False, "rejected")
            return f"已拒绝执行：{exc}"
        except ToolExecutionError as exc:
            log_call(False, "execution", level=logging.WARNING)
            return f"执行失败：{exc}"
        except Exception as exc:  # noqa: BLE001
            logger.error("tool.error", exc_info=True, extra={"fields": {"tool": name}})
            log_call(False, type(exc).__name__, level=logging.ERROR)
            return f"工具内部错误：{type(exc).__name__}: {exc}。请换一种方式再试，或直接告诉用户这一步失败了。"

        if not isinstance(result, str):
            log_call(False, "non_str_result", level=logging.ERROR)
            return f"工具返回值类型错误（应返回字符串，实际是 {type(result).__name__}）"
        if len(result) > MAX_RESULT_CHARS:
            result = result[:MAX_RESULT_CHARS] + f"\n\n…（结果过长，已截断，原长 {len(result)} 字符）"
        log_call(True)
        return result


def optional(handler: Callable) -> Callable:
    return handler


def check_signature(tool: Tool) -> None:
    sig = inspect.signature(tool.handler)
    expected = set(tool.parameters.get("properties", {}))
    actual = {p.name for p in sig.parameters.values() if p.kind is p.POSITIONAL_OR_KEYWORD}
    if expected != actual:
        raise ValueError(
            f"工具 {tool.name} 的 schema 参数 {sorted(expected)} 与函数签名 {sorted(actual)} 不一致"
        )
    missing = [r for r in tool.parameters.get("required", []) if r not in actual]
    if missing:
        raise ValueError(f"工具 {tool.name} 的 required 里包含不存在的参数：{missing}")


__all__ = ["MAX_RESULT_CHARS", "Tool", "ToolRegistry", "check_signature", "optional"]
