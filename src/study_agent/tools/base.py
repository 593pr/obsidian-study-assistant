"""工具注册与调度。

三条规则，都是从「demo 能跑」到「真实系统不崩」的分界线：

1. 工具报错要**回填给模型**，不是直接 500。模型看到「参数不是合法 JSON」会自己改；
   看到 500 只会重试同样的错误。
2. 参数解析失败、工具不存在、签名不匹配，都要给出**下一步能做什么**的提示。
   错误文本里「有没有 actionable 的信息」决定模型能不能自纠。
3. 返回值必须截断。一个工具吐出 2 万字，后面每一轮都要重付这个 token 钱。
"""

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

# 工具返回值的最大字符数
MAX_RESULT_CHARS = 4000


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    #参数 schema，符合 OpenAI Function Call 的规范
    parameters: dict
    #handler 是一个异步函数，接受参数字典，返回字符串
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
    

# 工具注册表，负责注册和调度工具
@dataclass(slots=True)
class ToolRegistry:
    #default_factory:给 dataclass 的可变字段提供"每次实例化都新建一个"的默认值，避免所有实例共享同一个对象。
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
        check_signature(tool)  # schema 和函数签名对不上，注册期就炸，别等调用时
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

        # 解析参数 JSON，严格要求是对象，不能是数组或字符串
        raw = (arguments or "").strip()
        try:
            args = json.loads(raw) if raw else {}
        except json.JSONDecodeError as exc:
            # 不说「JSON 解析失败」就完了 —— 告诉它大概率错在哪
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

        # 只在这里判定「参数绑定失败」：handler 内部抛出的 TypeError 是代码 bug，
        # 不能被兜成「参数不匹配」再让模型去改参数。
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

        #真正的执行工具，捕获异常，返回给模型可读的错误信息
        try:
            result = await tool.handler(**args)
        except ToolRejectedError as exc:
            log_call(False, "rejected")
            return f"已拒绝执行：{exc}"
        except ToolExecutionError as exc:
            log_call(False, "execution", level=logging.WARNING)
            return f"执行失败：{exc}"
        # 兜底核心，不能让工具异常掀翻整个对话
        except Exception as exc:  # noqa: BLE001 - 兜底，不能让工具异常掀翻整个对话
            # 未知错误才记录完整堆栈，同时让日志能看出这次调用失败了
            logger.error("tool.error", exc_info=True, extra={"fields": {"tool": name}})
            log_call(False, type(exc).__name__, level=logging.ERROR)
            return f"工具内部错误：{type(exc).__name__}: {exc}。请换一种方式再试，或直接告诉用户这一步失败了。"

        #确认返回值是字符串，并且截断过长的结果
        if not isinstance(result, str):
            log_call(False, "non_str_result", level=logging.ERROR)
            return f"工具返回值类型错误（应返回字符串，实际是 {type(result).__name__}）"
        if len(result) > MAX_RESULT_CHARS:
            #硬切断，可能会截断 JSON 或 Markdown
            result = result[:MAX_RESULT_CHARS] + f"\n\n…（结果过长，已截断，原长 {len(result)} 字符）"
        log_call(True)
        return result


def optional(handler: Callable) -> Callable:
    """标记用：仅用于表达「这个参数可以不给」。pydantic 校验在 handler 内部做。"""
    return handler


def check_signature(tool: Tool) -> None:
    """注册期就检查签名和 schema 是否对得上。

    漏写的参数在调用期才会炸，那时候模型只能看到一句「参数不匹配」，
    而真正的问题在我们自己的 schema 写错了。
    """
    sig = inspect.signature(tool.handler)
    expected = set(tool.parameters.get("properties", {}))
    # 只检查 POSITIONAL_OR_KEYWORD 的参数，忽略 *args 和 **kwargs
    actual = {p.name for p in sig.parameters.values() if p.kind is p.POSITIONAL_OR_KEYWORD}
    if expected != actual:
        raise ValueError(
            f"工具 {tool.name} 的 schema 参数 {sorted(expected)} 与函数签名 {sorted(actual)} 不一致"
        )
    missing = [r for r in tool.parameters.get("required", []) if r not in actual]
    if missing:
        raise ValueError(f"工具 {tool.name} 的 required 里包含不存在的参数：{missing}")


__all__ = ["MAX_RESULT_CHARS", "Tool", "ToolRegistry", "check_signature", "optional"]
