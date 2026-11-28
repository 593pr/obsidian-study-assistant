from __future__ import annotations

from datetime import date, timedelta

import pytest

from study_agent.llm import LLMResult
from study_agent.memory.context import ContextBuilder
from study_agent.memory.store import MemoryStore


class FakeLLM:

    def __init__(self, reply: str = "用户在学习 RAG 检索优化。") -> None:
        self.reply = reply
        self.calls = 0

    async def chat(self, messages, tools=None, temperature=0.2, tool_choice="auto") -> LLMResult:
        self.calls += 1
        return LLMResult(content=self.reply)


def _store(tmp_path) -> MemoryStore:
    return MemoryStore(f"sqlite:///{tmp_path / 't.db'}")


def test_session_roundtrip(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    assert store.get_or_create_session(sid) == sid


def test_messages_ordered(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    store.add_message(sid, "user", "第一句")
    store.add_message(sid, "assistant", "第二句")

    msgs = store.get_messages(sid)
    assert [m.content for m in msgs] == ["第一句", "第二句"]
    assert all(m.id > 0 for m in msgs)


def test_tool_calls_roundtrip(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    store.add_message(
        sid, "assistant", "", tool_calls=[{"id": "1", "name": "search", "arguments": "{}"}]
    )
    msg = store.get_messages(sid)[0]
    assert msg.to_llm()["tool_calls"][0]["name"] == "search"


def test_study_log_is_idempotent(tmp_path) -> None:
    store = _store(tmp_path)
    assert store.log_study("rerank", minutes=40, confidence=4).created is True
    outcome = store.log_study("rerank", minutes=50, confidence=5)
    assert outcome.created is False
    assert outcome.reason in {"similar", "exact"}
    assert len(store.recent_study(7)) == 1


def test_update_study_supplements_and_keeps_unspecified_fields(tmp_path) -> None:
    store = _store(tmp_path)
    day = date.today().isoformat()
    store.log_study("rerank", minutes=40, confidence=4, day=day)

    assert store.update_study(day, "rerank", minutes=60) == ["minutes"]
    entry = store.recent_study(1)[0]
    assert entry.minutes == 60
    assert entry.confidence == 4

    assert store.update_study(day, "rerank") == []
    assert store.recent_study(1)[0].minutes == 60


def test_study_log_dedupes_paraphrase(tmp_path) -> None:
    store = _store(tmp_path)
    assert store.log_study("SSE 流式").created is True
    outcome = store.log_study("SSE 流式输出")
    assert outcome.created is False
    assert outcome.existing_topic == "SSE 流式"


def test_study_log_keeps_genuinely_different_topics(tmp_path) -> None:
    store = _store(tmp_path)
    assert store.log_study("BM25 分词").created is True
    assert store.log_study("rerank 重排").created is True
    assert store.log_study("Docker 镜像分层").created is True
    assert len(store.recent_study(7)) == 3


def test_recent_study_window(tmp_path) -> None:
    store = _store(tmp_path)
    today = date(2026, 11, 23)
    store.log_study("旧主题", day=(today - timedelta(days=30)).isoformat())
    store.log_study("新主题", day=today.isoformat())

    recent = store.recent_study(7, today=today)
    assert [e.topic for e in recent] == ["新主题"]


def test_weak_points_aggregate(tmp_path) -> None:
    store = _store(tmp_path)
    store.add_weak_point("BM25", "IDF 为什么是 0")
    store.add_weak_point("BM25", "IDF 为什么是 0")
    store.add_weak_point("MMR", "和 rerank 的区别")
    assert set(store.weak_topics()) == {"BM25", "MMR"}


def test_weak_points_returns_question_text_and_respects_limit(tmp_path) -> None:
    store = _store(tmp_path)
    store.add_weak_point("BM25", "为什么需要 k1 和 b")
    store.add_weak_point("MMR", "lambda 怎么选")

    points = store.weak_points()
    assert [p.topic for p in points] == ["MMR", "BM25"]
    assert points[0].question == "lambda 怎么选"
    assert len(store.weak_points(limit=1)) == 1


def test_session_cost_sums(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    store.add_message(sid, "assistant", "a", cost=0.001)
    store.add_message(sid, "assistant", "b", cost=0.002)
    assert store.session_cost(sid) == pytest.approx(0.003)


async def test_compress_when_history_grows(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    for i in range(12):
        store.add_message(sid, "user", f"问题{i}")
        store.add_message(sid, "assistant", f"回答{i}")

    llm = FakeLLM()
    builder = ContextBuilder(store, llm, system_prompt="你是助手", max_turns=4, trigger_turns=6)
    ctx = await builder.build(sid)

    assert ctx.compressed is True
    assert llm.calls == 1
    assert ctx.recent_turns == 4
    assert "用户在学习 RAG 检索优化。" in ctx.summary


async def test_compression_position_persisted(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    for i in range(12):
        store.add_message(sid, "user", f"问题{i}")

    llm = FakeLLM()
    builder = ContextBuilder(store, llm, max_turns=4, trigger_turns=6)
    await builder.build(sid)
    first_calls = llm.calls
    await builder.build(sid)

    assert llm.calls == first_calls


async def test_no_compress_below_threshold(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    store.add_message(sid, "user", "只有一个问题")

    llm = FakeLLM()
    ctx = await ContextBuilder(store, llm, max_turns=4, trigger_turns=6).build(sid)
    assert ctx.compressed is False
    assert llm.calls == 0


async def test_context_structure(tmp_path) -> None:
    store = _store(tmp_path)
    sid = store.get_or_create_session()
    store.add_message(sid, "user", "你好")

    builder = ContextBuilder(store, None, system_prompt="系统设定")
    ctx = await builder.build(sid, extra_system="检索到的资料……")

    roles = [m["role"] for m in ctx.messages]
    assert roles[0] == "system"
    assert ctx.messages[0]["content"] == "系统设定"
    assert any("检索到的资料" in m["content"] for m in ctx.messages)


def test_bad_database_url_rejected(tmp_path) -> None:
    from study_agent.errors import ConfigError

    with pytest.raises(ConfigError, match="sqlite"):
        MemoryStore("postgresql://localhost/rag")
