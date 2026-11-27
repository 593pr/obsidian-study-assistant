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

#单次学习时长最高12小时，超过就不合理了。自评分数 1-5。
MAX_MINUTES = 720
MIN_CONFIDENCE, MAX_CONFIDENCE = 1, 5

#拒绝相对时间，必须是绝对日期，YYYY-MM-DD。否则模型会猜错，导致查不到数据。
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
            #让模型自己换算相对时间，别让它猜
            f"今天是 {today.isoformat()}，请先换算成具体日期再调用。",
            tool="list_progress",
        ) from exc


#每次调用 build_registry() 都会新建一个工具注册表，绑定当前的 retriever 和 store，这样不同实例就不会互相干扰。
def build_registry(retriever, store: MemoryStore, *, reference_day: date | None = None) -> ToolRegistry:
    reg = ToolRegistry()

    # --- 1. 查笔记 ---
    #校验 query 非空 → 把 top_k 夹到 1–8 → 调检索器 → 把结果拼成带引用和相似度的文本块。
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
            #这里只显示语义相似度vec_score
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
    #四道校验——topic 非空、topic ≤ 60 字、minutes 在 1–720、confidence 在 1–5。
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

        # 统一算出实际写入的日期，补充记录时要用同一个 day 定位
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

        #只给其中一个都可以进入查询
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
            
        #days 在日期路径下完全不校验，也不使用。
        else:
            if not isinstance(days, int) or not 1 <= days <= 90:
                raise ToolRejectedError("days 必须是 1-90 的整数", tool="list_progress")
            end = today
            start = end - timedelta(days=days - 1)

        #查数据库，返回 Markdown 列表。没有记录就告诉模型「没学东西」。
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

    # --- 4. 查薄弱点 ---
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

    # --- 5. 记薄弱点 ---
    #两行非空校验，然后写 weak_points 表。去重靠数据库的 UNIQUE 约束。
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
