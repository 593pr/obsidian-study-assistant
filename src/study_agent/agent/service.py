"""业务层：把检索、记忆、工具、编排串起来。

CLI 和 HTTP 都调这里，保证两条入口的行为一致 —— 否则「命令行能用、接口报错」
这种问题会一直修不完。
"""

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

#定义一次问答的全部返回数据结构，方便 CLI 和 HTTP 统一返回。
@dataclass(slots=True)
class Answer:
    #只有 text 是必须的，其他都由默认值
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
        #先检查配置是否合法，再创建目录
        settings.validate_ready()
        settings.ensure_dirs()
        setup_logging(settings.log_path)

        self.store = MemoryStore(settings.database_url)
        self.index = VectorStore(Path(settings.index_dir))
        self.embedder = Embedder(settings.embed_model)
        self.retriever = HybridRetriever.build(settings, self.index, self.embedder)
        self.llm = LLMClient(settings)

        #索引里真实存在的文件名，用来过滤「正文里写着 [[示例]] 」这种假引用
        #但这个集合在服务启动后就不再更新了。 如果用户在服务运行期间新增了笔记并重建索引（在另一个进程跑 study-agent index），
        #新笔记的引用会因为“不在 stems 里”而被当成假引用过滤掉。用户看到的现象是：答案里提到了新笔记，但来源列表里没有它。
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
    #一个便携构造器（不穿配置就默认）
    def build(
        cls, settings: Settings | None = None, *, reference_day: date | None = None
    ) -> StudyAgentService:
        return cls(settings or Settings(), reference_day=reference_day)

    @property
    #作为“服务是否真的准备好了”的指标
    def index_size(self) -> int:
        return self.index.size


    def _time_hint(self) -> str:
        """把「今天」告诉模型。作为一条额外系统消息注入每轮的对话中

        没有这一行，模型算「上周」只能靠自己的猜测 —— 而它并不知道今天是哪天，
        于是会传 `days=7` 这种「差不多」的参数。相对时间必须由系统提供基准日，
        换算成绝对区间这一步才可能做对。
        """
        today = self._reference_day or date.today()
        weekday = "一二三四五六日"[today.weekday()]
        return (
            f"今天是 {today.isoformat()}（星期{weekday}）。"
            "涉及「上周」「这周」「最近」等相对时间时，先按今天换算出 YYYY-MM-DD 的绝对区间，"
            "再用 list_progress 的 start_date / end_date 查询。"
            "「上周」指上一个自然周的周一到周日。"
        )

    #校验问题非空。
    #开一个新的 trace id。
    #开始计时。
    #取/建会话，先把用户问题写进库。
    #创建一个成本计量器，用 capture() 把它挂到 ContextVar 上。
    #在计量范围内：构建上下文 → 跑 agent → 取出结果。
    async def ask(self, question: str, session_id: str | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")

        new_trace()
        t0 = time.perf_counter()
        sid = self.store.get_or_create_session(session_id)
        #用户问题的落库在LLM调用之前，不管调用成没成功都已经存进历史了
        self.store.add_message(sid, "user", question)

        meter = RequestCost()
        limit_hit = False
        tools_used: list[str] = []
        with meter.capture():
            #context.build里面也可能会调用llm进行压缩，所以要capture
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
                # 用户需要知道模型没查完，而不是收到 500。
                logger.warning("agent.max_turns", extra={"fields": {"session": sid}})
                text = (
                    f"我在 {exc.max_turns} 轮内没有查完这个问题。"
                    "可以试着把问题拆小一点，或者直接问某个具体概念。"
                )
                #来源直接判空，避免误导，但是前面几轮检索的成果就丢失了
                sources = []
                turns = exc.max_turns
                limit_hit = True

        #只持久化用户问题和最终回答

        latency = int((time.perf_counter() - t0) * 1000)
        cost = meter.cny
        #把这些数据写进库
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
        """流式问答：单步检索 + 流式生成。

        为什么不像 `/ask` 一样走完整 agent：
        流式的全部价值在首字时间（TTFT），而每一轮工具调用都会把首字再往后推一次 ——
        agent 路径要等 2 轮 LLM 才出第一个字，单步检索只要一轮。
        所以这个接口**故意不做工具调用**：需要记进度、查档案的问题，走 `/ask`。

        事件顺序：sources → token… → done。先把引用推过去，前端可以立刻渲染来源，
        再等正文逐字到达。
        """
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")

        new_trace()
        t0 = time.perf_counter()
        sid = self.store.get_or_create_session(session_id)
        self.store.add_message(sid, "user", question)

        # --- 检索（同步，几十毫秒；失败也不调 LLM）---
        #零成本拒答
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
        #yield sources在上下文构建之前，这样可以提前把信息返回给前端进行渲染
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
                    # yield 前恢复上下文，避免调用方在两次迭代间继承本请求的计量。
                    with meter.capture():
                        piece = await anext(stream, None)
                    if piece is None:
                        break
                    parts.append(piece)
                    yield {"type": "token", "text": piece}
        except Exception as exc:  # noqa: BLE001 - 已经开始吐字，只能告知前端
            logger.error("stream.failed", exc_info=True)
            yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}

        #把已收到的token拼成完整文字，即使中途出错也照样落库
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

    #把一个检索结果格式化成：“引用+相似度+正文”
    @staticmethod
    def _format_hit(hit: Retrieved) -> str:
        return f"{hit.ref}（相似度 {hit.vec_score:.2f}）\n{hit.chunk.text.strip()}"
