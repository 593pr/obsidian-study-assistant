"""工具层测试。

重点不是「功能对不对」，而是「模型传错参数时系统怎么反应」——
真实对话里模型传错 JSON、传错类型、传错工具名是常态，
这些路径不测，线上就是一堆 500。
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pytest

from study_agent.errors import EmptyRetrievalError
from study_agent.memory.store import MemoryStore
from study_agent.retrieval.chunking import Chunk
from study_agent.retrieval.hybrid import Retrieved
from study_agent.tools.base import MAX_RESULT_CHARS, ToolRegistry
from study_agent.tools.builtin import build_registry


class FakeRetriever:
    def __init__(self, hits=None, error: Exception | None = None) -> None:
        self.hits = hits or []
        self.error = error

    def search(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        if self.error:
            raise self.error
        return self.hits[: top_k or 5]


def _hit(text: str, heading: str = "rerank", path: str = "RAG 两阶段检索.md") -> Retrieved:
    chunk = Chunk(id=text[:6], path=path, heading=heading, text=text, ordinal=0, line_start=1)
    return Retrieved(chunk=chunk, score=0.9, vec_score=0.79, bm25_score=3.2)


def _reg(tmp_path, **retriever_kwargs) -> ToolRegistry:
    store = MemoryStore(f"sqlite:///{tmp_path / 't.db'}")
    return build_registry(FakeRetriever(**retriever_kwargs), store)


# --- 注册期 ---
def test_schema_must_match_signature() -> None:
    reg = ToolRegistry()

    async def handler(a: str) -> str:
        return a

    with pytest.raises(ValueError, match="不一致"):
        reg.register(
            name="bad",
            description="d",
            parameters={"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]},
            handler=handler,
        )


# --- 调用期的容错 ---
async def test_unknown_tool_lists_alternatives(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("search_note", "{}")  # 少一个 s
    assert "不存在" in msg
    assert "search_notes" in msg
    assert "重新调用" in msg


async def test_invalid_json_is_actionable(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("search_notes", '{"query": "rerank"')
    assert "JSON" in msg
    assert "引号" in msg or "括号" in msg


async def test_non_object_json_rejected(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("search_notes", '["rerank"]')
    assert "JSON 对象" in msg


async def test_wrong_param_name_shows_expected(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("search_notes", '{"q": "rerank"}')
    assert "参数不匹配" in msg
    assert "query" in msg


async def test_long_result_truncated(tmp_path) -> None:
    reg = _reg(tmp_path)

    async def boom() -> str:
        return "x" * (MAX_RESULT_CHARS + 500)

    reg.register(
        name="boom",
        description="d",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=boom,
    )
    msg = await reg.execute("boom", "{}")
    assert "已截断" in msg
    assert len(msg) < MAX_RESULT_CHARS + 200


async def test_internal_typeerror_is_not_reported_as_param_error(tmp_path) -> None:
    """handler 内部抛的 TypeError 是代码 bug，不能骗模型去改参数。"""
    reg = _reg(tmp_path)

    async def buggy() -> str:
        raise TypeError("内部 bug")

    reg.register(
        name="buggy",
        description="d",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=buggy,
    )
    msg = await reg.execute("buggy", "{}")
    assert "工具内部错误" in msg
    assert "参数不匹配" not in msg


async def test_failed_tool_call_is_logged_with_ok_false(tmp_path) -> None:
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    log = logging.getLogger("study_agent.tools")
    handler = Capture()
    old_level = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        reg = _reg(tmp_path)
        await reg.execute("search_notes", '{"q": "rerank"}')  # 参数名错 → 失败
        await reg.execute("search_notes", '{"query": "rerank"}')  # 成功
    finally:
        log.removeHandler(handler)
        log.setLevel(old_level)

    calls = [r for r in records if r.getMessage() == "tool.call"]
    assert [r.fields["ok"] for r in calls] == [False, True]


# --- search_notes ---
async def test_search_notes_formats_reference(tmp_path) -> None:
    reg = _reg(tmp_path, hits=[_hit("rerank 不新增候选")])
    msg = await reg.execute("search_notes", '{"query": "rerank 候选深度"}')
    assert "[[RAG 两阶段检索#rerank]]" in msg
    assert "0.79" in msg


async def test_search_notes_tells_model_not_to_hallucinate(tmp_path) -> None:
    reg = _reg(tmp_path, error=EmptyRetrievalError("xx", best_score=0.42))
    msg = await reg.execute("search_notes", '{"query": "今天天气"}')
    assert "没有检索到" in msg
    assert "不要用自己的知识补充" in msg


async def test_search_notes_top_k_clamped(tmp_path) -> None:
    reg = _reg(tmp_path, hits=[_hit(f"内容{i}") for i in range(20)])
    seen = {}

    async def fake_search(query: str, top_k: int = 5) -> str:
        seen["k"] = top_k
        return ""

    reg.register(
        name="probe",
        description="d",
        parameters={"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]},
        handler=fake_search,
    )
    await reg.execute("search_notes", '{"query": "x", "top_k": 99}')
    # 真实工具内部会把 99 压到 8，这里只验证没有异常且返回正常
    msg = await reg.execute("search_notes", '{"query": "x", "top_k": 99}')
    assert msg.count("---") <= 7  # 最多 8 块，分隔符最多 7 个


# --- log_progress ---
async def test_log_progress_writes_and_is_idempotent(tmp_path) -> None:
    store = MemoryStore(f"sqlite:///{tmp_path / 't.db'}")
    reg = build_registry(FakeRetriever(), store)

    first = await reg.execute(
        "log_progress", '{"topic": "rerank", "minutes": 40, "confidence": 4}'
    )
    assert "已记录" in first
    second = await reg.execute("log_progress", '{"topic": "rerank"}')
    assert "已经记过" in second
    assert len(store.recent_study(7)) == 1


async def test_log_progress_can_supplement_minutes_later(tmp_path) -> None:
    """重复调用的承诺必须兑现：先记主题，之后补时长/自评要真的写进去。"""
    store = MemoryStore(f"sqlite:///{tmp_path / 't.db'}")
    reg = build_registry(FakeRetriever(), store)

    first = await reg.execute("log_progress", '{"topic": "rerank"}')
    assert "已记录" in first

    second = await reg.execute(
        "log_progress", '{"topic": "rerank", "minutes": 30, "confidence": 3}'
    )
    assert "已补充" in second
    assert len(store.recent_study(1)) == 1
    entry = store.recent_study(1)[0]
    assert entry.minutes == 30
    assert entry.confidence == 3


async def test_log_progress_rejects_bad_minutes(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("log_progress", '{"topic": "x", "minutes": 9999}')
    assert "拒绝" in msg
    assert "720" in msg


async def test_log_progress_rejects_bad_confidence(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("log_progress", '{"topic": "x", "confidence": 9}')
    assert "拒绝" in msg


async def test_log_progress_rejects_empty_topic(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("log_progress", '{"topic": "   "}')
    assert "拒绝" in msg


# --- list_progress ---
async def test_list_progress_reads_recent(tmp_path) -> None:
    store = MemoryStore(f"sqlite:///{tmp_path / 't.db'}")
    store.log_study("MCP server", minutes=90, confidence=4)
    reg = build_registry(FakeRetriever(), store)

    msg = await reg.execute("list_progress", '{"days": 7}')
    assert "MCP server" in msg
    assert "90 分钟" in msg


async def test_list_progress_empty(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("list_progress", "{}")
    assert "没有学习记录" in msg


async def test_list_progress_rejects_big_window(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute("list_progress", '{"days": 365}')
    assert "拒绝" in msg


async def test_list_progress_separates_last_week_from_recent_7_days(tmp_path) -> None:
    """「上周」和「最近 7 天」是两个不同区间，`days=7` 替代不了。

    以周一为今天：最近 7 天 = 上周二~今天，上周 = 上周一~上周日。
    同一个 days=7 会漏掉上周一，又把今天算进去 —— 边界差一天，结论就错一周。
    """
    today = date.today()
    last_monday = today - timedelta(days=today.weekday() + 7)
    last_sunday = last_monday + timedelta(days=6)

    store = MemoryStore(f"sqlite:///{tmp_path / 't.db'}")
    store.log_study("LangGraph 编排", day=last_monday.isoformat())
    store.log_study("SSE 流式", day=today.isoformat())
    reg = build_registry(FakeRetriever(), store)

    rolling = await reg.execute("list_progress", '{"days": 7}')
    assert "SSE 流式" in rolling
    assert "LangGraph 编排" not in rolling  # 正是用户报的那个漏

    explicit = await reg.execute(
        "list_progress",
        f'{{"start_date": "{last_monday.isoformat()}", "end_date": "{last_sunday.isoformat()}"}}',
    )
    assert "LangGraph 编排" in explicit
    assert "SSE 流式" not in explicit
    assert last_monday.isoformat() in explicit


async def test_list_progress_only_start_date_goes_to_today(tmp_path) -> None:
    today = date.today()
    store = MemoryStore(f"sqlite:///{tmp_path / 't.db'}")
    store.log_study("今天的记录", day=today.isoformat())
    reg = build_registry(FakeRetriever(), store)

    msg = await reg.execute("list_progress", f'{{"start_date": "{today.isoformat()}"}}')
    assert "今天的记录" in msg
    assert today.isoformat() in msg


async def test_list_progress_rejects_relative_date_with_hint(tmp_path) -> None:
    """模型传「上周」这种相对时间时不能猜，要回一句能自纠的话。"""
    reg = _reg(tmp_path)
    msg = await reg.execute("list_progress", '{"start_date": "上周"}')
    assert "YYYY-MM-DD" in msg
    assert date.today().isoformat() in msg  # 告诉它今天，它才能换算


async def test_list_progress_rejects_reversed_range(tmp_path) -> None:
    reg = _reg(tmp_path)
    msg = await reg.execute(
        "list_progress", '{"start_date": "2026-03-10", "end_date": "2026-03-01"}'
    )
    assert "区间反了" in msg


# --- schema ---
async def test_list_weak_points_returns_recent_first_and_respects_limit(tmp_path) -> None:
    store = MemoryStore(f"sqlite:///{tmp_path / 't.db'}")
    reg = build_registry(FakeRetriever(), store)

    assert "还没有记录薄弱点" in await reg.execute("list_weak_points", "{}")

    store.add_weak_point("BM25", "为什么需要 k1 和 b")
    store.add_weak_point("MMR", "lambda 怎么选")
    msg = await reg.execute("list_weak_points", '{"limit": 1}')
    assert "MMR" in msg
    assert "BM25" not in msg  # limit=1 只返回最近的一条


def test_all_schemas_are_valid_tool_definitions(tmp_path) -> None:
    reg = _reg(tmp_path)
    names = {s["function"]["name"] for s in reg.schemas()}
    assert names == {
        "search_notes",
        "log_progress",
        "list_progress",
        "list_weak_points",
        "record_weak_point",
    }
    for schema in reg.schemas():
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"
