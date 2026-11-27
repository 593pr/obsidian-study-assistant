"""Agent 编排。

用 LangGraph 管状态流转，但两个节点都是用我们自己的 LLMClient 和 ToolRegistry 实现的，
没接 LangChain 的 ToolNode / bind_tools。理由：工具的错误回填、参数校验、结果截断
都在 ToolRegistry 里，接一层 LangChain 抽象只会让这条链路变成两套逻辑。

框架在这里的价值是「状态流转看得见、后面好加节点」（比如加 retrieve / reflect），
不是替我们写业务逻辑。
"""

from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..errors import MaxTurnsExceededError
from ..llm import LLMClient, ToolCall
from ..obs import get_logger
from ..tools.base import ToolRegistry

logger = get_logger("agent")

#匹配一个或多个非 ] 字符，即 [[ 和 ]] 之间的全部内容，且内部不能出现 ]。
_REF_RE = re.compile(r"\[\[([^\]]+)\]\]")

#先定义“整个循环里都要共享的数据”长什么样
#用TypedDict是因为LangGraph 的状态必须是 dict 形态，它按 key 做合并。这是个框架约束，不是偏好
class AgentState(TypedDict, total=False):
    messages: list[dict]
    turns: int
    sources: list[str]
    tools_used: list[str]
    answer: str

#遍历 messages，收集所有工具输出里的引用，去重保序。
def _collect_sources(state: AgentState, known_stems: set[str] | None = None) -> list[str]:
    """从工具返回内容里收集引用，去重保序。

    引用不是靠模型输出解析出来的 —— 模型可能漏写或改写。
    从工具原文里提取，保证「答案里提到的来源」和「实际检索到的来源」一致。

    `known_stems` 是索引里真实存在的文件名。必须校验：
    笔记正文里可能就写着 `[[文件#标题]]` 这种示例（讲引用格式的那篇就有），
    不校验的话，工具原文里的**示例**会被当成真实来源挂到答案下面，
    用户看到一条点不开的引用。
    """
    seen: dict[str, None] = {}
    for msg in state.get("messages", []):
        if msg.get("role") != "tool":
            continue
        for ref in _REF_RE.findall(msg.get("content") or ""):
            stem = ref.split("#")[0].strip()

            #去除掉笔记里的示例引用，避免用户看到点不开的链接
            if known_stems is not None and stem not in known_stems:
                continue
            seen.setdefault(f"[[{ref}]]", None)
    return list(seen)


def build_graph(llm: LLMClient, registry: ToolRegistry, max_turns: int = 6):
    async def llm_node(state: AgentState) -> dict:
        turns = state.get("turns", 0)
        if turns >= max_turns:
            raise MaxTurnsExceededError(max_turns)

        #调用LLM，把四个工具的 schema 传给它，让模型自己决定要不要调工具。
        result = await llm.chat(state["messages"], tools=registry.schemas())
        message: dict = {"role": "assistant", "content": result.content}
        if result.tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in result.tool_calls
            ]
        #返回的是完整的message列表，不是要增加的新量
        return {"messages": [*state["messages"], message], "turns": turns + 1}

    async def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        calls: list[dict] = last.get("tool_calls") or []
        outs: list[dict] = []
        used = list(state.get("tools_used", []))
        for call in calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            used.append(name)  # 记下实际调了哪些工具，评测要验证「时间问题走了 SQL」
            content = await registry.execute(name, fn.get("arguments", ""))
            outs.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": content})
        return {"messages": [*state["messages"], *outs], "tools_used": used}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if last.get("tool_calls"):
            if state.get("turns", 0) >= max_turns:
                # 到上限就停在 llm 节点，由 llm_node 抛 MaxTurnsExceededError
                return "llm"
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", "llm": "llm", END: END})
    graph.add_edge("tools", "llm")
    return graph.compile()


async def run_agent(
    llm: LLMClient,
    registry: ToolRegistry,
    messages: list[dict],
    max_turns: int = 6,
    known_stems: set[str] | None = None,
) -> AgentState:
    """跑一次对话。消息可以由调用方持久化前后自己处理。"""
    app = build_graph(llm, registry, max_turns=max_turns)
    state = await app.ainvoke({"messages": messages, "turns": 0})
    state["sources"] = _collect_sources(state, known_stems)
    final = next(
        (m for m in reversed(state["messages"]) if m["role"] == "assistant" and not m.get("tool_calls")),
        None,
    )
    state["answer"] = (final or {}).get("content", "")
    logger.info(
        "agent.done",
        extra={"fields": {
            "turns": state.get("turns", 0),
            "msgs": len(state["messages"]),
            "sources": len(state["sources"]),
        }},
    )
    return state


__all__ = ["AgentState", "ToolCall", "build_graph", "run_agent"]
