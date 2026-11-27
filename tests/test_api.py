"""API 层测试。

注入假 service，不加载模型、不调真实 LLM —— 接口测试要秒级跑完，
一旦依赖真实模型，CI 会慢到没人愿意等，最后就没人跑 CI 了。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from study_agent.agent.service import Answer
from study_agent.api.app import create_app
from study_agent.memory.store import MemoryStore


class FakeService:
    def __init__(self, tmp_path) -> None:
        self.settings = SimpleNamespace(env="dev", llm_model="deepseek-chat")
        self.index_size = 652
        self.store = MemoryStore(f"sqlite:///{tmp_path / 'api.db'}")
        self.session_id = self.store.get_or_create_session()
        self.store.add_message(self.session_id, "user", "旧问题")

    async def ask(self, question: str, session_id: str | None = None) -> Answer:
        if not question.strip():
            raise ValueError("问题不能为空")
        return Answer(
            text="答案正文",
            sources=["[[RAG 两阶段检索#rerank]]"],
            session_id=session_id or self.session_id,
            turns=2,
            latency_ms=1200,
            cost_cny=0.001,
            session_cost_cny=0.002,
        )

    async def ask_stream(self, question: str, session_id: str | None = None):
        sid = session_id or self.session_id
        yield {"type": "sources", "sources": ["[[A#b]]"], "session_id": sid}
        yield {"type": "token", "text": "答案"}
        yield {"type": "token", "text": "正文"}
        yield {
            "type": "done",
            "session_id": sid,
            "sources": ["[[A#b]]"],
            "latency_ms": 900,
            "cost_cny": 0.001,
            "session_cost_cny": 0.001,
        }


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(FakeService(tmp_path))) as c:
        yield c


def test_healthz(client) -> None:
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["chunks"] == 652


def test_ask_returns_structured_answer(client) -> None:
    resp = client.post("/ask", json={"question": "rerank 深度"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "答案正文"
    assert body["sources"] == ["[[RAG 两阶段检索#rerank]]"]
    assert body["turns"] == 2
    assert body["cost_cny"] == pytest.approx(0.001)


def test_ask_rejects_empty_question(client) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_rejects_blank_question(client) -> None:
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 422


def test_stream_emits_ordered_events(client) -> None:
    resp = client.post("/ask/stream", json={"question": "rerank 深度"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    # 关键：不能缓冲，否则前端看到的是「等 30 秒然后一次性出现」
    assert resp.headers["x-accel-buffering"] == "no"

    text = resp.text
    assert "event: sources" in text
    assert "event: token" in text
    assert "event: done" in text
    assert text.index("event: sources") < text.index("event: token") < text.index("event: done")
    assert "答案" in text and "正文" in text


def test_stream_rejects_empty_question(client) -> None:
    assert client.post("/ask/stream", json={"question": "  "}).status_code == 422


def test_history_returns_messages(client) -> None:
    resp = client.post("/ask", json={"question": "问题"})
    sid = resp.json()["session_id"]

    body = client.get(f"/sessions/{sid}").json()
    assert body["session_id"] == sid
    assert body["messages"][0]["content"] == "旧问题"


def test_history_404_for_unknown_session(client) -> None:
    assert client.get("/sessions/does-not-exist").status_code == 404


def test_stream_reports_failure_before_first_token(tmp_path) -> None:
    """检索/压缩在吐字前失败时，必须发 error 事件，而不是直接断开连接。"""

    class BrokenService(FakeService):
        async def ask_stream(self, question: str, session_id: str | None = None):
            raise RuntimeError("检索不可用")
            yield  # pragma: no cover - 让这个方法成为 async generator

    with TestClient(create_app(BrokenService(tmp_path))) as c:
        resp = c.post("/ask/stream", json={"question": "问题"})

    assert resp.status_code == 200
    assert "event: error" in resp.text
    assert "检索不可用" in resp.text


def test_startup_warms_up_embedding_model(monkeypatch) -> None:
    """模型不能在第一个真实请求时才加载。"""
    calls: list[list[str]] = []

    class FakeEmbedder:
        def encode(self, texts):
            calls.append(texts)
            return [[0.0]]

    class Fake:
        index_size = 1
        embedder = FakeEmbedder()

    class Factory:
        @staticmethod
        def build():
            return Fake()

    monkeypatch.setattr("study_agent.api.app.StudyAgentService", Factory)
    with TestClient(create_app()):
        pass
    assert calls == [["warmup"]]
