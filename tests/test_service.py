from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from study_agent.agent.service import StudyAgentService
from study_agent.config import Settings
from study_agent.llm import LLMClient, LLMResult
from study_agent.retrieval.indexer import NoteIndexer
from study_agent.retrieval.store import VectorStore


@pytest.fixture
def svc(tmp_path, embedder, monkeypatch) -> StudyAgentService:
    settings = Settings(
        _env_file=None, env="dev", vault_path=tmp_path, index_dir=tmp_path / "index",
        log_path=tmp_path / "run.jsonl", database_url=f"sqlite:///{tmp_path / 'study.db'}",
        max_turns=2, summary_trigger_turns=3,
    )
    (tmp_path / "note.md").write_text("# Rerank\n\nrerank", encoding="utf-8")
    NoteIndexer(settings, VectorStore(settings.index_dir), embedder).sync()
    service = StudyAgentService.build(settings)
    service.retriever.embedder = embedder
    return service


@pytest.mark.parametrize("streaming", [False, True])
async def test_overlapping_requests_only_pay_for_their_own_calls(svc, monkeypatch, streaming) -> None:
    first_started = asyncio.Event()
    finish_first = asyncio.Event()

    async def token_count(messages):
        if "rerank first" not in messages[-1]["content"]:
            return 2500
        first_started.set()
        await finish_first.wait()
        return 1250

    async def fake_chat(self, messages, tools, temperature, tool_choice):
        return LLMResult(content="Answer", cost=(await token_count(messages)) * 8 / 1_000_000)

    async def fake_open_stream(self, messages, temperature):
        async def chunks():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer"))])
            usage = SimpleNamespace(completion_tokens=await token_count(messages))
            yield SimpleNamespace(choices=[], usage=usage)

        return chunks(), {}

    monkeypatch.setattr(LLMClient, "_chat", fake_chat)
    monkeypatch.setattr(LLMClient, "_open_stream", fake_open_stream)

    async def ask(question):
        if streaming:
            return [event async for event in svc.ask_stream(question)][-1]
        answer = await svc.ask(question)
        return {"cost_cny": answer.cost_cny, "session_id": answer.session_id}

    first = asyncio.create_task(ask("rerank first"))
    try:
        await asyncio.wait_for(first_started.wait(), timeout=5)
        second = await asyncio.wait_for(ask("rerank second"), timeout=5)
    finally:
        finish_first.set()
        first_result = await first

    assert first_result["cost_cny"] == pytest.approx(0.01)
    assert second["cost_cny"] == pytest.approx(0.02)
    assert svc.store.session_cost(first_result["session_id"]) == pytest.approx(0.01)
    assert svc.store.session_cost(second["session_id"]) == pytest.approx(0.02)


async def test_stream_cost_includes_context_compression(svc, monkeypatch) -> None:
    sid = svc.store.get_or_create_session()
    for role in ("user", "assistant", "user", "assistant"):
        svc.store.add_message(sid, role, "Earlier conversation")

    async def fake_chat(self, messages, tools, temperature, tool_choice):
        return LLMResult(content="Summary", cost=0.01)

    async def fake_open_stream(self, messages, temperature):
        async def chunks():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer"))])
            yield SimpleNamespace(choices=[], usage=SimpleNamespace(completion_tokens=2500))

        return chunks(), {}

    monkeypatch.setattr(LLMClient, "_chat", fake_chat)
    monkeypatch.setattr(LLMClient, "_open_stream", fake_open_stream)
    events = [event async for event in svc.ask_stream("rerank", sid)]
    assert events[-1]["cost_cny"] == pytest.approx(0.03)
    assert svc.store.session_cost(sid) == pytest.approx(0.03)
