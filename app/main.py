from contextlib import asynccontextmanager

import httpx
import redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from openai import OpenAIError
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlmodel import Session

from app.config import settings
from app.db import engine, init_db
from app.llm.client import stream_chat_sse
from app.sales.api import router as sales_router
from app.sales.contracts import SalesError


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="After-Sales Agent System", lifespan=lifespan)


app.include_router(sales_router)


@app.exception_handler(SalesError)
async def sales_error(_request: Request, error: SalesError):
    return JSONResponse(
        {"detail": str(error), "request_id": getattr(error, "request_id", None)}, status_code=error.code
    )


@app.get("/health")
def health_check():
    status = {}
    try:
        with Session(engine) as session:
            session.exec(text("SELECT 1"))
        status["mysql"] = "ok"

        r = redis.from_url(settings.redis_url, socket_connect_timeout=2)
        if not r.ping():
            raise RuntimeError("redis ping failed")
        status["redis"] = "ok"

        if settings.sales_offline:
            return {"status": "ok", **status, "qdrant": "offline", "model": "offline"}
        resp = httpx.get(f"{settings.qdrant_url}/readyz", timeout=2.0)
        resp.raise_for_status()
        status["qdrant"] = "ok"
    except Exception as exc:
        raise HTTPException(status_code=503, detail="dependency unhealthy") from exc

    return {"status": "ok", **status}


class ChatQury(BaseModel):
    query: str = Field(min_length=1, max_length=1024)


@app.post("/policies/ask")
def policy_answer(q: ChatQury):
    """只查询公开规则，不接受 user_id，不读取或写入用户订单。"""
    from app.rag.service import answer_policy_query

    try:
        return answer_policy_query(q.query)
    except (OpenAIError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail="规则检索或生成服务暂不可用") from exc


@app.post("/chat/stream")
async def chat_llm(q: ChatQury, request: Request):
    if settings.sales_offline:
        raise HTTPException(status_code=503, detail="演示环境请使用 /sales/chat/stream")
    msg = [{"role": "user", "content": q.query}]
    return StreamingResponse(stream_chat_sse(msg, request), media_type="text/event-stream")
