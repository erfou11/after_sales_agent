from contextlib import asynccontextmanager

import httpx
import redis
from fastapi import FastAPI, HTTPException,Request
from pydantic import BaseModel
from sqlalchemy import text
from sqlmodel import Session

from app.config import settings
from app.db import engine, init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="After-Sales Agent System", lifespan=lifespan)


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

        resp = httpx.get(f"{settings.qdrant_url}/readyz", timeout=2.0)
        resp.raise_for_status()
        status["qdrant"] = "ok"
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"dependency unhealthy: {exc}") from exc

    return {"status": "ok", **status}
from app.llm.client import stream_chat_sse
from fastapi.responses import StreamingResponse

class ChatQury (BaseModel):
    query:str
@app.post("/chat/stream")
async def chat_llm(q:ChatQury,request:Request):    
    msg=[{"role":"user","content":q.query}]
    return StreamingResponse(stream_chat_sse(msg,request),media_type="text/event-stream")



