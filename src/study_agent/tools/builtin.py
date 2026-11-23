"""内置工具。

description 是模型选工具的唯一依据，所以每个 description 都要写清「什么时候用」，
尤其要写清「什么时候**不该**用」—— 比如时间类问题必须走 list_progress（SQL），
不能用 search_notes（向量）代替。这个区分是整个项目「长期记忆不用向量」的落地点。

log_progress 是唯一有副作用的工具。它只写自己的数据表，**不碰用户手写的笔记文件**：
直接往 `学习进度.md` 那个复杂表格里追加，格式一错就毁了用户几个月的手写记录。
需要 markdown 时由 list_progress 生成，让用户自己决定要不要粘贴。
"""

from __future__ import annotations

from datetime import date, timedelta

from ..errors import EmptyRetrievalError, ToolRejectedError
from ..memory.store import MemoryStore
from ..obs import get_logger
from .base import ToolRegistry

logger = get_logger("tools.builtin")

MAX_MINUTES = 720
MIN_CONFIDENCE, MAX_CONFIDENCE = 1, 5


def _parse_day(value: str, field: str, today: date) -> date:
    """解析 ISO 日期，失败时回一句能让模型自纠的话。

    模型很爱传「上周」「11月16日」这种相对或本地化写法。这类参数不能猜：
    猜错会静默查一个错区间，用户看到的是「上周没学东西」。
    错误信息里带上今天日期，模型才能把相对时间自己换算成绝对日期。
    """
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ToolRejectedError(
            f"{field} 需要 YYYY-MM-DD 的绝对日期，收到「{value}」。"
            f"今天是 {today.isoformat()}，请先换算成具体日期再调用。",
            tool="list_progress",
        ) from exc



def build_registry(retriever, store: MemoryStore, *, reference_day: date | None = None) -> ToolRegistry:
    reg = ToolRegistry()

    # --- 1. 查笔记 ---
    async def search_notes(query: str, top_k: int = 5) -> str:
        if not query.strip():
            raise ToolRejectedError("query 不能为空", tool="search_notes")
        k = max(1, min(int(top_k), 8))  # 上限 8：再多只是浪费上下文
        try:
            hits = retriever.search(query, top_k=k)
        except EmptyRetrievalError as exc:
            # 关键：明确告诉模型「没有依据」，否则它会用常识补一个看起来很对的答案
            return (
                f"笔记里没有检索到相关内容（{exc}）。\n"
                "请直接告诉用户「你的笔记里没有这块内容」，不要用自己的知识补充。"
            )
        blocks = []
        for hit in hits:
            text = hit.chunk.text.strip()
            blocks.append(f"{hit.ref}（相似度 {hit.vec_score:.2f}）\n{text}")
        return "\n\n---\n\n".join(blocks)

    reg.register(
        name="search_notes",
        description=(
            "在用户自己的 Obsidian 学习笔记里做语义 + 关键词混合检索。"
            "适用于：问某个概念怎么理解、某个坑是怎么踩的、某段实验的具体数字。"
            "不适用于：问「我最近/上周学了什么」这类时间范围的问题，那要用 list_progress。"
            "返回内容带 [[文件名#标题]] 引用，回答时保留引用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索问题，用自然语言，一句话"},
                "top_k": {
                    "type": "integer",
                    "description": "返回条数，默认 5，范围 1-8",
                    "minimum": 1,
                    "maximum": 8,
                },
            },
            "required": ["query"],
        },
        handler=search_notes,
    )

    # --- 2. 记录进度（有副作用）---
    async def log_progress(
        topic: str,
        detail: str = "",
        minutes: int | None = None,
        confidence: int | None = None,
    ) -> str:
        topic = (topic or "").strip()
        if not topic:
            raise ToolRejectedError("topic 不能为空", tool="log_progress")
        if len(topic) > 60:
            raise ToolRejectedError("topic 太长（上限 60 字），写一句主题就够了", tool="log_progress")
        if minutes is not None:
            if not isinstance(minutes, int) or not 0 < minutes <= MAX_MINUTES:
                raise ToolRejectedError(f"minutes 必须是 1-{MAX_MINUTES} 的整数", tool="log_progress")
        if confidence is not None:
            if not isinstance(confidence, int) or not MIN_CONFIDENCE <= confidence <= MAX_CONFIDENCE:
                raise ToolRejectedError(
                    f"confidence 必须是 {MIN_CONFIDENCE}-{MAX_CONFIDENCE} 的整数", tool="log_progress"
                )

        outcome = store.log_study(
            topic, detail=detail or "", minutes=minutes, confidence=confidence,
            day=reference_day.isoformat() if reference_day else None,
        )
        if not outcome.created:
            return (
                f"今天已经记过「{outcome.existing_topic}」了，没有重复写入。"
                "要补时长或自评的话直接说。"
            )
        bits = [f"已记录：{topic}"]
        if minutes:
            bits.append(f"{minutes} 分钟")
        if confidence:
            bits.append(f"自评 {confidence}/5")
        return "，".join(bits) + "。"

    reg.register(
        name="log_progress",
        description=(
            "记录用户今天的学习进度。只在用户明确表达「今天学了 X」「帮我记一下」时调用。"
            "同一天同一主题只记一次，重复调用不会写第二条。"
            "不要因为用户随口提到某个概念就自动记录。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "学习主题，一句话，不超过 60 字"},
                "detail": {"type": "string", "description": "具体做了什么，可选"},
                "minutes": {
                    "type": "integer",
                    "description": "学习时长（分钟），不确定就不传",
                    "minimum": 1,
                    "maximum": MAX_MINUTES,
                },
                "confidence": {
                    "type": "integer",
                    "description": "对这块内容的理解程度自评，1-5，不确定就不传",
                    "minimum": MIN_CONFIDENCE,
                    "maximum": MAX_CONFIDENCE,
                },
            },
            "required": ["topic"],
        },
        handler=log_progress,
    )

    # --- 3. 查学习记录（SQL，精确）---
    async def list_progress(days: int = 7, start_date: str = "", end_date: str = "") -> str:
        """按时间范围查记录。

        两种用法，语义完全不同，不能混：

        - `days=N`：**含今天**的滚动窗口（今天往前 N 天，首尾都算）。
          用户问「最近 7 天」时用它。
        - `start_date` / `end_date`：绝对日期区间，首尾都含。
          用户说「上周」「11 月 16 号到 22 号」「九月份」时必须用这个。

        为什么非要分开：以 2026-11-23 为今天，「最近 7 天」= 11-17~11-23，
        而「上周」= 11-16~11-22。同一个 `days=7` 会把上周一（11-16）漏掉，
        又把今天（本周日）算进去 —— 差的不是一天，是「周」这个单位的边界。
        """
        today = reference_day or date.today()

        if start_date or end_date:
            start = _parse_day(start_date, "start_date", today) if start_date else None
            end = _parse_day(end_date, "end_date", today) if end_date else None
            # 只给结束日期 = 就问那一天；只给开始日期 = 从那天到今天
            if start is None:
                start = end or today
            if end is None:
                end = today
            if start > end:
                raise ToolRejectedError(
                    f"start_date({start.isoformat()}) 晚于 end_date({end.isoformat()})，"
                    "区间反了",
                    tool="list_progress",
                )
        else:
            if not isinstance(days, int) or not 1 <= days <= 90:
                raise ToolRejectedError("days 必须是 1-90 的整数", tool="list_progress")
            end = today
            start = end - timedelta(days=days - 1)

        entries = store.study_between(start.isoformat(), end.isoformat())
        span = start.isoformat() if start == end else f"{start.isoformat()} ~ {end.isoformat()}"
        if not entries:
            return f"{span} 没有学习记录。"
        lines = [f"{span} 的学习记录（共 {len(entries)} 条）："]
        lines.extend(f"- {e.line()}" for e in entries)
        return "\n".join(lines)

    reg.register(
        name="list_progress",
        description=(
            "按时间范围查询用户的学习记录，走数据库精确过滤。"
            "适用于：「我上周学了什么」「最近在学什么」「哪几天没学」「某一天学了什么」。"
            "这类问题不要用 search_notes —— 向量检索对时间不敏感。\n"
            "参数怎么选：说「最近 N 天」用 days（含今天的滚动窗口）；"
            "说「上周 / 某月 / 某天 / 从 A 到 B」必须用 start_date + end_date（YYYY-MM-DD 绝对日期）。"
            "「上周」= 上一个自然周的周一到周日，不是 days=7 —— days=7 会漏掉上周一、多算今天。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "含今天的滚动窗口天数，默认 7。仅在没传起止日期时生效",
                    "minimum": 1,
                    "maximum": 90,
                },
                "start_date": {
                    "type": "string",
                    "description": "区间开始日期，YYYY-MM-DD（含当天）",
                },
                "end_date": {
                    "type": "string",
                    "description": "区间结束日期，YYYY-MM-DD（含当天）",
                },
            },
            "required": [],
        },
        handler=list_progress,
    )

    # --- 4. 记薄弱点 ---
    async def record_weak_point(topic: str, question: str) -> str:
        topic = (topic or "").strip()
        question = (question or "").strip()
        if not topic or not question:
            raise ToolRejectedError("topic 和 question 都不能为空", tool="record_weak_point")
        created = store.add_weak_point(topic, question)
        if not created:
            return f"「{topic}」的这个薄弱点之前已经记过了。"
        return f"已记下薄弱点：{topic} —— {question}"

    reg.register(
        name="record_weak_point",
        description=(
            "记录用户答错或没理解透的点，供后续针对性复习。"
            "当用户说「这个我没懂」「又错了」「记一下这个薄弱点」时调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "概念或主题，如 BM25、rerank"},
                "question": {"type": "string", "description": "具体卡在哪里，一句话"},
            },
            "required": ["topic", "question"],
        },
        handler=record_weak_point,
    )

    return reg
