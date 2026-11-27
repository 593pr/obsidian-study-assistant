"""上下文组装：短期窗口 + 中期摘要。

只保留最近 N 轮完整对话；更早的部分压缩成一段摘要，摘要本身也进上下文。
触发压缩用「未压缩消息数」而不是 token 数 —— token 要额外算一遍，
而消息条数已经能稳定地把上下文压在预算内。

摘要覆盖到哪里必须落库（`summary_upto`），否则重启之后会把已经压过的对话
再压一遍，摘要越滚越糊。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..llm import LLMClient
from ..obs import get_logger, timed
from .store import MemoryStore, Message

logger = get_logger("context")

SUMMARY_PROMPT = """把下面的学习对话压缩成一段摘要，供后续对话参考。

要求：
- 不超过 300 字
- 保留：讨论了什么主题、用户的疑问点、得出的结论
- 丢弃：客套、重复表述、具体的工具调用过程
- 用第三人称陈述，不要写成对话记录

{previous}

新增对话：
{transcript}
"""


@dataclass(slots=True)
class BuiltContext:
    messages: list[dict]
    #当前摘要
    summary: str
    #最近保留的对话轮数，超过 trigger_turns 时会触发压缩
    recent_turns: int
    #是否已压缩
    compressed: bool


class ContextBuilder:
    def __init__(
        self,
        store: MemoryStore,
        llm: LLMClient | None = None,
        *,
        system_prompt: str = "",
        max_turns: int = 8,
        trigger_turns: int = 6,
    ) -> None:
        self.store = store
        self.llm = llm
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.trigger_turns = max(trigger_turns, max_turns + 1)

    #组装上下文，先尝试压缩，再拉取最近的对话，然后把[系统提示 + 摘要 + 最近对话]组装成 messages
    async def build(self, session_id: str, extra_system: str = "") -> BuiltContext:
        compressed = await self.maybe_compress(session_id)
        summary, upto = self.store.get_summary(session_id)
        history = self.store.get_messages(session_id, after_id=upto)

        messages: list[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        if summary:
            # 摘要作为独立的 system 消息，和「规则」分开，模型更容易区分常量和历史
            messages.append({"role": "system", "content": f"## 更早的对话摘要\n{summary}"})
        if extra_system:
            messages.append({"role": "system", "content": extra_system})
        messages.extend(m.to_llm() for m in history if m.role in {"user", "assistant", "tool"})

        return BuiltContext(
            messages=messages,
            summary=summary,
            recent_turns=len(history),
            compressed=compressed,
        )

    #判断是否需要压缩的函数
    async def maybe_compress(self, session_id: str) -> bool:
        """未压缩消息超过 trigger_turns 时，把最老的部分压成摘要。"""
        if self.llm is None:
            return False
        summary, upto = self.store.get_summary(session_id)
        #取出还没被压缩的消息
        pending = self.store.get_messages(session_id, after_id=upto)
        if len(pending) <= self.trigger_turns:
            return False

        head = pending[: -self.max_turns] if self.max_turns else pending
        if not head:
            return False

        new_summary = await self._summarize(summary, head)
        self.store.set_summary(session_id, new_summary, head[-1].id)
        logger.info(
            "context.compressed",
            extra={"fields": {
                "session": session_id, "folded": len(head), "upto": head[-1].id,
                "summary_chars": len(new_summary),
            }},
        )
        return True

    #真正的摘要：把待压缩的消息整理成一段[对话记录]，再用 LLM 压缩成摘要
    async def _summarize(self, previous: str, messages: list[Message]) -> str:
        lines = []
        for m in messages:
            #只保留用户和助手的消息，丢掉工具调用、系统提示等
            if m.role not in {"user", "assistant"}:
                continue
            #每条消息把换行替换成空格，截断到 300 字以内
            text = (m.content or "").strip().replace("\n", " ")
            if not text:
                continue
            speaker = "用户" if m.role == "user" else "助手"
            lines.append(f"{speaker}：{text[:300]}")
        transcript = "\n".join(lines) or "(无有效内容)"

        prompt = SUMMARY_PROMPT.format(
            previous=f"已有摘要：{previous}" if previous else "",
            transcript=transcript,
        )
        assert self.llm is not None
        with timed(logger, "context.summarize", chars=len(transcript)):
            result = await self.llm.chat([{"role": "user", "content": prompt}], temperature=0.1)
        return result.content.strip()
