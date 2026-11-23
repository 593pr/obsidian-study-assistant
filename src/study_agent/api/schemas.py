"""HTTP 接口的数据契约。

用 pydantic 而不是裸 dict：请求参数不合法时在入口就 422，
而不是让一个空字符串一路穿到检索层再报一个看不懂的错。
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="问题原文")
    session_id: str | None = Field(default=None, description="继续某个会话，不传则新建")


class AskResponse(BaseModel):
    text: str
    sources: list[str] = Field(default_factory=list)
    session_id: str
    turns: int = 0
    latency_ms: int = 0
    cost_cny: float = 0.0
    session_cost_cny: float = 0.0
    hit_turn_limit: bool = False
    compressed: bool = False


class MessageOut(BaseModel):
    role: str
    content: str
    created_at: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[MessageOut]
    cost_cny: float = 0.0


class HealthResponse(BaseModel):
    status: str
    chunks: int
    model: str
    env: str
