from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath

from ..config import Settings
from ..errors import EmptyRetrievalError, MaxTurnsExceededError
from ..llm import LLMClient
from ..memory.context import ContextBuilder
from ..memory.store import MemoryStore
from ..obs import RequestCost, get_logger, new_trace, setup_logging
from ..retrieval.embedder import Embedder
from ..retrieval.hybrid import HybridRetriever, Retrieved
from ..retrieval.store import VectorStore
from ..tools.base import ToolRegistry
from ..tools.builtin import build_registry
from .graph import run_agent
from .prompts import STREAM_CONTEXT_TEMPLATE, build_system_prompt

logger = get_logger("service")

@dataclass(slots=True)
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    session_id: str = ""
    turns: int = 0
    latency_ms: int = 0
    cost_cny: float = 0.0
    session_cost_cny: float = 0.0
    hit_turn_limit: bool = False
    compressed: bool = False
    tools_used: list[str] = field(default_factory=list)


class StudyAgentService:
    def __init__(self, settings: Settings, *, reference_day: date | None = None) -> None:
        self.settings = settings
        self._reference_day = reference_day
        settings.validate_ready()
        settings.ensure_dirs()
        setup_logging(settings.log_path)

        self.store = MemoryStore(settings.database_url)
        self.index = VectorStore(Path(settings.index_dir))
        self.embedder = Embedder(settings.embed_model)
        self.retriever = HybridRetriever.build(settings, self.index, self.embedder)
        self.llm = LLMClient(settings)

        self._note_stems = {PurePosixPath(p).stem for p in self.index.paths}
        self.registry: ToolRegistry = build_registry(
            self.retriever, self.store, reference_day=reference_day
        )
        self.context = ContextBuilder(
            self.store,
            self.llm,
            system_prompt=build_system_prompt(settings.assistant_domain),
            max_turns=settings.max_turns,
            trigger_turns=settings.summary_trigger_turns,
        )

    @classmethod
    def build(
        cls, settings: Settings | None = None, *, reference_day: date | None = None
    ) -> StudyAgentService:
        return cls(settings or Settings(), reference_day=reference_day)

    @property
    def index_size(self) -> int:
        return self.index.size


    def _time_hint(self) -> str:
        today = self._reference_day or date.today()
        weekday = "一二三四五六日"[today.weekday()]
        return (
            f"今天是 {today.isoformat()}（星期{weekday}）。"
            "涉及「上周」「这周」「最近」等相对时间时，先按今天换算出 YYYY-MM-DD 的绝对区间，"
            "再用 list_progress 的 start_date / end_date 查询。"
            "「上周」指上一个自然周的周一到周日。"
        )

    async def ask(self, question: str, session_id: str | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")

        new_trace()
        t0 = time.perf_counter()
        sid = self.store.get_or_create_session(session_id)
        self.store.add_message(sid, "user", question)

        meter = RequestCost()
        limit_hit = False
        tools_used: list[str] = []
        with meter.capture():
            ctx = await self.context.build(sid, extra_system=self._time_hint())
            try:
                state = await run_agent(
                    self.llm,
                    self.registry,
                    ctx.messages,
                    max_turns=self.settings.max_turns,
                    known_stems=self._note_stems,
                )
                text = state.get("answer", "")
                sources = state.get("sources", [])
                turns = state.get("turns", 0)
                tools_used = state.get("tools_used", [])
            except MaxTurnsExceededError as exc:
                logger.warning("agent.max_turns", extra={"fields": {"session": sid}})
                text = (
                    f"我在 {exc.max_turns} 轮内没有查完这个问题。"
                    "可以试着把问题拆小一点，或者直接问某个具体概念。"
                )
                sources = []
                turns = exc.max_turns
                limit_hit = True


        latency = int((time.perf_counter() - t0) * 1000)
        cost = meter.cny
        self.store.add_message(sid, "assistant", text, latency_ms=latency, cost=cost)

        return Answer(
            text=text,
            sources=sources,
            session_id=sid,
            turns=turns,
            latency_ms=latency,
            cost_cny=cost,
            session_cost_cny=self.store.session_cost(sid),
            hit_turn_limit=limit_hit,
            compressed=ctx.compressed,
            tools_used=tools_used,
        )

    async def ask_stream(
        self, question: str, session_id: str | None = None
    ) -> AsyncIterator[dict]:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")

        new_trace()
        t0 = time.perf_counter()
        sid = self.store.get_or_create_session(session_id)
        self.store.add_message(sid, "user", question)

        try:
            hits = self.retriever.search(question, top_k=self.settings.top_k_final)
        except EmptyRetrievalError as exc:
            text = f"你的笔记里没有找到相关内容（{exc}）。"
            yield {"type": "sources", "sources": [], "session_id": sid}
            yield {"type": "token", "text": text}
            latency = int((time.perf_counter() - t0) * 1000)
            self.store.add_message(sid, "assistant", text, latency_ms=latency, cost=0.0)
            yield {
                "type": "done",
                "session_id": sid,
                "sources": [],
                "latency_ms": latency,
                "cost_cny": 0.0,
                "session_cost_cny": self.store.session_cost(sid),
            }
            return

        sources = [h.ref for h in hits]
        context = "\n\n---\n\n".join(self._format_hit(h) for h in hits)
        yield {"type": "sources", "sources": sources, "session_id": sid}

        meter = RequestCost()
        with meter.capture():
            ctx = await self.context.build(sid, extra_system=self._time_hint())
        base = ctx.messages[:-1] if ctx.messages and ctx.messages[-1].get("role") == "user" else ctx.messages
        messages = [
            *base,
            {
                "role": "user",
                "content": STREAM_CONTEXT_TEMPLATE.format(question=question, context=context),
            },
        ]

        parts: list[str] = []
        try:
            async with aclosing(self.llm.chat_stream(messages)) as stream:
                while True:
                    with meter.capture():
                        piece = await anext(stream, None)
                    if piece is None:
                        break
                    parts.append(piece)
                    yield {"type": "token", "text": piece}
        except Exception as exc:  # noqa: BLE001
            logger.error("stream.failed", exc_info=True)
            yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}

        text = "".join(parts)
        latency = int((time.perf_counter() - t0) * 1000)
        cost = meter.cny
        self.store.add_message(sid, "assistant", text, latency_ms=latency, cost=cost)
        yield {
            "type": "done",
            "session_id": sid,
            "sources": sources,
            "latency_ms": latency,
            "cost_cny": cost,
            "session_cost_cny": self.store.session_cost(sid),
        }

    @staticmethod
    def _format_hit(hit: Retrieved) -> str:
        return f"{hit.ref}（相似度 {hit.vec_score:.2f}）\n{hit.chunk.text.strip()}"
