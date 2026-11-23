"""FastAPI 服务。

两个问答接口，行为不同，理由写在各自 docstring 里：
- `POST /ask`         完整 agent（可调工具、多轮）
- `POST /ask/stream`  单步检索 + 流式生成（首字快，不调工具）

索引和模型在 `lifespan` 里只加载一次。每请求加载的话，首字要加 6 秒 ——
这和他 RAG-learning 里 `lifespan` 的教训是同一条。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from ..agent.service import StudyAgentService
from ..errors import StudyAgentError
from ..obs import get_logger
from .schemas import AskRequest, AskResponse, HealthResponse, HistoryResponse, MessageOut

logger = get_logger("api")


def create_app(service: StudyAgentService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            # 测试注入：不加载模型，也不碰真实索引
            app.state.svc = service
        else:
            logger.info("api.startup 加载索引与模型……")
            app.state.svc = StudyAgentService.build()
        logger.info("api.ready", extra={"fields": {"chunks": app.state.svc.index_size}})
        yield

    app = FastAPI(
        title="study-agent",
        version="0.1.0",
        description="Obsidian 学习助手 Agent：检索 + 记忆 + 工具调用",
        lifespan=lifespan,
    )

    def svc() -> StudyAgentService:
        return app.state.svc

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        s = svc()
        return HealthResponse(
            status="ok", chunks=s.index_size, model=s.settings.llm_model, env=s.settings.env
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        """完整 agent 路径：可能调多个工具、多轮对话。

        适合「帮我记一下今天学了什么」「我上周学了什么」这类需要写操作或 SQL 的问题。
        """
        try:
            answer = await svc().ask(req.question, req.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StudyAgentError as exc:
            # 502/503 而不是 500：这些是我们自己定义的「上游不可用」，不是代码 bug
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return AskResponse(**asdict(answer))

    @app.post("/ask/stream")
    async def ask_stream(req: AskRequest) -> StreamingResponse:
        """流式路径：单步检索 + 流式生成，不调工具。

        事件序列：`sources` → `token`（多次）→ `done`。
        前端拿到 sources 就能先渲染引用，正文再逐字到达。
        """
        if not req.question.strip():
            raise HTTPException(status_code=422, detail="问题不能为空")

        async def event_gen() -> AsyncIterator[bytes]:
            try:
                async for event in svc().ask_stream(req.question, req.session_id):
                    payload = json.dumps(event, ensure_ascii=False)
                    yield f"event: {event['type']}\ndata: {payload}\n\n".encode()
            except ValueError as exc:
                body = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
                yield f"event: error\ndata: {body}\n\n".encode()

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                # nginx 默认会缓冲整个响应，把这个头透传下去才看得见逐字效果
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/sessions/{session_id}", response_model=HistoryResponse)
    async def history(session_id: str) -> HistoryResponse:
        s = svc()
        messages = s.store.get_messages(session_id)
        if not messages:
            raise HTTPException(status_code=404, detail="会话不存在或没有消息")
        return HistoryResponse(
            session_id=session_id,
            messages=[
                MessageOut(role=m.role, content=m.content, created_at=m.created_at) for m in messages
            ],
            cost_cny=s.store.session_cost(session_id),
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("study_agent.api.app:app", host="127.0.0.1", port=8000)
