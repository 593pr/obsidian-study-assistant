from __future__ import annotations

import asyncio

import pytest

from study_agent import cli
from study_agent.agent.service import Answer


class FakeService:
    index_size = 3

    def __init__(self) -> None:
        self.loops: list[asyncio.AbstractEventLoop] = []
        self.questions: list[str] = []
        self.sessions: list[str | None] = []

    async def ask(self, question: str, session: str | None) -> Answer:
        self.loops.append(asyncio.get_running_loop())
        self.questions.append(question)
        self.sessions.append(session)
        return Answer(text=f"答：{question}", session_id="s1")


class FakeFactory:
    service = FakeService()

    @classmethod
    def build(cls) -> FakeService:
        return cls.service


def test_chat_keeps_one_event_loop_across_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeService()
    FakeFactory.service = fake
    monkeypatch.setattr(cli, "StudyAgentService", FakeFactory)

    inputs = iter(["第一问", "第二问", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    assert cli.main(["chat"]) == 0
    assert fake.questions == ["第一问", "第二问"]
    assert len({id(loop) for loop in fake.loops}) == 1
    assert fake.sessions == [None, "s1"]
