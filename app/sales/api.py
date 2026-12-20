"""有身份的售后接口。SSE 只展示节点和工具事件，不发送内部提示词。"""

import json
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, Path
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.sales import memory, service, tickets
from app.sales.access import buyer, reviewer
from app.sales.contracts import (
    Chat,
    ForgetMemory,
    RequestKey,
    Review,
    SalesError,
    Submit,
)

router = APIRouter(prefix="/sales", tags=["售后"])
Buyer = Annotated[int, Depends(buyer)]
Staff = Annotated[str, Depends(reviewer)]
Key = Annotated[RequestKey, Header(alias="Idempotency-Key")]
TicketNo = Annotated[str, Path(pattern=r"^AS-[a-f0-9]{32}$")]


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream(events):
    async def send():
        try:
            async for event, payload in events:
                yield sse(event, payload)
        except SalesError as exc:
            yield sse("error", {"detail": str(exc), "status": exc.code})

    return StreamingResponse(
        send(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/chat")
async def chat(form: Chat, uid: Buyer):
    async for event, data in service.chat_events(uid, form):
        if event == "final":
            return data
    raise SalesError("没有收到最终回答", 503)


@router.post("/chat/stream")
async def chat_stream(form: Chat, uid: Buyer):
    return stream(service.chat_events(uid, form))


@router.get("/memory")
def memory_status(uid: Buyer):
    """仅返回本人可用的记忆范围与有效条数。"""
    return memory.status(uid)


@router.delete("/memory")
def forget_memory(form: ForgetMemory, uid: Buyer):
    """本人明确确认后，清空对话、摘要、待追问及跨会话索引。保留业务与审计。"""
    return memory.forget(uid)


@router.post("/tickets")
def submit(form: Submit, key: Key, uid: Buyer):
    return service.receive(uid, form, key, uuid4().hex)


async def ticket_events(action, *args):
    request_id = uuid4().hex
    if action is service.receive:
        yield "start", {"request_id": request_id}
        result = await run_in_threadpool(action, *args, request_id)
        yield "tool", {"name": "submit_confirmed_ticket", "ok": True}
    else:
        result = await run_in_threadpool(action, *args)
        yield "start", {"request_id": result["request_id"]}
        yield "tool", {"name": "get_ticket_status", "ok": True}
    if result["status"] == "PENDING_APPROVAL":
        yield "approval", {"ticket_no": result["ticket_no"], "reason": result["review_reason"]}
    yield "final", result


@router.post("/tickets/stream")
async def submit_stream(form: Submit, key: Key, uid: Buyer):
    return stream(ticket_events(service.receive, uid, form, key))


@router.get("/tickets")
def mine(uid: Buyer):
    return tickets.recent(uid)


@router.get("/tickets/{number}")
def lookup(number: TicketNo, uid: Buyer):
    return service.lookup(uid, number)


@router.get("/tickets/{number}/events")
async def lookup_stream(number: TicketNo, uid: Buyer):
    return stream(ticket_events(service.lookup, uid, number))


@router.get("/review/pending")
def pending(staff: Staff):
    return tickets.pending()


@router.post("/review/{number}")
def review(number: TicketNo, decision: Review, staff: Staff):
    return service.review(number, decision, staff)
