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

    async def search_notes(query: str, top_k: int = 5) -> str:
        if not query.strip():
            raise ToolRejectedError("query 不能为空", tool="search_notes")
        k = max(1, min(int(top_k), 8))
        try:
            hits = retriever.search(query, top_k=k)
        except EmptyRetrievalError as exc:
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

        day = (reference_day or date.today()).isoformat()
        outcome = store.log_study(
            topic, detail=detail or "", minutes=minutes, confidence=confidence, day=day,
        )
        if not outcome.created:
            changed = store.update_study(
                day, outcome.existing_topic, minutes=minutes, confidence=confidence
            )
            if changed:
                parts = []
                if "minutes" in changed and minutes is not None:
                    parts.append(f"{minutes} 分钟")
                if "confidence" in changed and confidence is not None:
                    parts.append(f"自评 {confidence}/5")
                return (
                    f"今天已经记过「{outcome.existing_topic}」，已补充："
                    + "、".join(parts) + "。"
                )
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
            "同一天同一主题只记一次，重复调用不会写第二条；再次调用时可以补充或修正时长、自评。"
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

    async def list_progress(days: int = 7, start_date: str = "", end_date: str = "") -> str:
        today = reference_day or date.today()

        if start_date or end_date:
            start = _parse_day(start_date, "start_date", today) if start_date else None
            end = _parse_day(end_date, "end_date", today) if end_date else None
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

    async def list_weak_points(limit: int = 5) -> str:
        n = max(1, min(int(limit or 5), 20))
        points = store.weak_points(n)
        if not points:
            return "还没有记录薄弱点。可以先问用户想练哪个主题，或从 list_progress 最近的主题里选。"
        lines = [f"未解决的薄弱点（{len(points)} 条，最近的在前）："]
        lines.extend(f"{i}. {p.topic} —— {p.question}" for i, p in enumerate(points, 1))
        return "\n".join(lines)

    reg.register(
        name="list_weak_points",
        description=(
            "查询用户还没解决的薄弱点，用于针对性复习或出题。"
            "用户说「根据我的薄弱点出题」「我哪里还不行」「复习一下我错过的」时先调用它。"
            "返回主题和用户当时卡住的具体问题；出题前再用 search_notes 检索该主题的笔记原文，"
            "题目和答案都以笔记为准，不要凭印象出题。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "最多返回几条，默认 5",
                    "minimum": 1,
                    "maximum": 20,
                }
            },
            "required": [],
        },
        handler=list_weak_points,
    )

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
            "用户说「这个我没懂」「又错了」「记一下这个薄弱点」，"
            "或出题判分后发现答错时调用。"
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
