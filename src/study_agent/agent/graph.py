from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..errors import MaxTurnsExceededError
from ..llm import LLMClient, ToolCall
from ..obs import get_logger
from ..tools.base import ToolRegistry

logger = get_logger("agent")

_REF_RE = re.compile(r"\[\[([^\]]+)\]\]")

class AgentState(TypedDict, total=False):
    messages: list[dict]
    turns: int
    sources: list[str]
    tools_used: list[str]
    answer: str

def _collect_sources(state: AgentState, known_stems: set[str] | None = None) -> list[str]:
    seen: dict[str, None] = {}
    for msg in state.get("messages", []):
        if msg.get("role") != "tool":
            continue
        for ref in _REF_RE.findall(msg.get("content") or ""):
            stem = ref.split("#")[0].strip()

            if known_stems is not None and stem not in known_stems:
                continue
            seen.setdefault(f"[[{ref}]]", None)
    return list(seen)


def build_graph(llm: LLMClient, registry: ToolRegistry, max_turns: int = 6):
    async def llm_node(state: AgentState) -> dict:
        turns = state.get("turns", 0)
        if turns >= max_turns:
            raise MaxTurnsExceededError(max_turns)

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
        return {"messages": [*state["messages"], message], "turns": turns + 1}

    async def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        calls: list[dict] = last.get("tool_calls") or []
        outs: list[dict] = []
        used = list(state.get("tools_used", []))
        for call in calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            used.append(name)
            content = await registry.execute(name, fn.get("arguments", ""))
            outs.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": content})
        return {"messages": [*state["messages"], *outs], "tools_used": used}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if last.get("tool_calls"):
            if state.get("turns", 0) >= max_turns:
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
