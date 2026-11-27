"""HTTP 接口的数据契约。

用 pydantic 而不是裸 dict：请求参数不合法时在入口就 422，
而不是让一个空字符串一路穿到检索层再报一个看不懂的错。
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="问题原文")
    #None表示没传，和传了空串区分开
    session_id: str | None = Field(default=None, description="继续某个会话，不传则新建")

#这里没有tool_used，但是不会报错，一位内pydantic v2默认extra=‘True’，会丢弃多出来的字段
#代表CLI用户能看到，但是HTTP用户看不到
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

#会话历史
class MessageOut(BaseModel):
    role: str
    content: str
    created_at: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[MessageOut]
    cost_cny: float = 0.0

#
class HealthResponse(BaseModel):
    status: str
    chunks: int
    model: str
    env: str
