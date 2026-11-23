"""编排层里不依赖 LLM 的那部分逻辑。

引用收集是纯函数，可以脱离模型测试 —— 这类逻辑最该有测试：
它一旦错了，答案是「看起来有来源」但点不开，比没有引用更误导。
"""

from __future__ import annotations

from study_agent.agent.graph import _collect_sources


def _state(*contents: str) -> dict:
    return {
        "messages": [
            {"role": "tool", "content": c} for c in contents
        ]
    }


def test_collect_sources_dedupes_and_keeps_order() -> None:
    state = _state(
        "[[A#x]] 内容\n\n[[B#y]] 内容",
        "[[A#x]] 重复出现",
    )
    assert _collect_sources(state) == ["[[A#x]]", "[[B#y]]"]


def test_collect_sources_drops_refs_not_in_index() -> None:
    """笔记正文里可能就写着 `[[文件#标题]]` 当示例，不能当成真实来源。"""
    state = _state("引用格式是 [[文件#标题]] 而不是字符偏移\n\n[[真实笔记#某节]] 正文")
    assert _collect_sources(state, {"真实笔记"}) == ["[[真实笔记#某节]]"]


def test_collect_sources_ignores_non_tool_messages() -> None:
    state = {
        "messages": [
            {"role": "assistant", "content": "我引用了 [[幻觉#编的]]"},
            {"role": "tool", "content": "[[真笔记#节]]"},
        ]
    }
    assert _collect_sources(state, {"真笔记"}) == ["[[真笔记#节]]"]
