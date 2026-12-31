"""把对话、确认申请和客服审批分成三个动作。只有确认入口可以创建工单。"""

import logging

from httpx import HTTPError
from openai import OpenAIError
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, select
from starlette.concurrency import run_in_threadpool

from app.agent.graph import conversation_graph
from app.db import engine
from app.mcp_tools.after_sales_server import buyer_context, get_ticket_status
from app.models import AfterSaleTicket as Ticket
from app.sales import memory, tickets
from app.sales.approval import pause_review
from app.sales.contracts import Chat, Review, SalesError, Submit
from app.sales.recall import Resolution
from app.sales.tools import call, submit_once
from app.sales.trace import Trace, active_trace

logger = logging.getLogger(__name__)
LABELS = {
    "PENDING_APPROVAL": "待人工审批",
    "APPROVED": "审批通过，尚未结算",
    "REJECTED": "审批未通过",
    "COMPLETED": "已记录结算",
    "ESCALATED_HUMAN": "待人工核实",
}


def log(trace: Trace, answer: str, status: str):
    try:
        trace.persist(answer, status)
    except SQLAlchemyError:
        # 业务事务已经独立提交。日志写入故障不能让用户再提交一笔。
        logger.error("追踪写入失败，request_id=%s", trace.request)


def remember(
    trace: Trace,
    answer: str,
    epoch: int,
    *,
    pending=None,
    decision: Resolution | None = None,
) -> dict:
    try:
        turn = memory.make_turn(
            trace.query, answer, trace.calls, sequential=trace.route == "AGENT_LOOP"
        )
        stats = memory.save(
            trace.user_id,
            trace.session,
            turn,
            expected_generation=epoch,
            pending=pending,
            question=decision.question if decision else None,
            remember_ticket=trace.route == "SUBMIT" or bool(decision and decision.source == "explicit"),
        )
    except (SQLAlchemyError, ValueError, TimeoutError):
        logger.warning("会话保存失败，request_id=%s", trace.request)
        stats = {"degraded": True}
    trace.extra["memory"] = stats
    return stats


def state_for(uid: int, form: Chat, past: dict, decision: Resolution) -> dict:
    return {
        "user_id": uid,
        "query": decision.query,
        "order_no": form.order_no,
        "target_sku_name": form.target_sku_name or "",
        "steps": 0,
        "preview_only": True,
        "history": memory.policy_history(past),
        "ticket_no": decision.ticket,
        "ticket_prompt": decision.prompt,
        "pending": past.get("pending"),
    }


async def chat_events(uid: int, form: Chat):
    trace = Trace(uid, form.session_id, form.query, "CHAT")
    yield "start", {"request_id": trace.request}
    token = active_trace.set(trace)
    try:
        past, epoch, decision = await run_in_threadpool(memory.context, uid, form)
        trace.extra["recall"] = {"source": decision.source}
        state = state_for(uid, form, past, decision)
        trace.extra["nodes"] = []
        # 只保存本轮明确发出的追问。固定节点也可能要求确认商品。
        next_pending = None
        async for part in conversation_graph.astream(state, stream_mode="updates"):
            for node, update in part.items():
                state.update(update)
                if "pending" in update:
                    next_pending = update["pending"]
                trace.extra["nodes"].append(node)
                trace.route = state.get("intent", "CHAT")
                yield "node", {"name": node}
                for c in update.get("tool_calls", []):
                    trace.calls.append(c)
                    yield (
                        "tool",
                        {"name": c["name"], "id": c["id"], "ok": "error" not in c["result"]},
                    )
        answer = state["final_answer"]
        policy = state.get("policy", {})
        if state.get("agent") and state["agent"]["stop"] in {"answered", "not_delivered"}:
            rules = list(state["consult"].rules.values())
            if rules:
                policy = {
                    "source": rules[0]["retrieval_source"],
                    "degraded": any(r["rerank_degraded"] for r in rules),
                    "method": "verified_clause",
                    "citations": list(dict.fromkeys(r["doc_id"] for r in rules)),
                    "evidence": "\n".join(r["evidence"] for r in rules),
                    "clauses": rules,
                    "refused": False,
                }
        if policy:
            trace.extra["retrieval"] = {
                k: policy[k]
                for k in [
                    "source",
                    "degraded",
                    "method",
                    "below_threshold",
                    "top_score",
                    "citations",
                    "hit_ids",
                    "rrf_ids",
                ]
                if k in policy
            }
        agent = state.get("agent")
        if agent:
            agent["model_calls"] = len(trace.extra.get("decisions", []))
            trace.extra["agent"] = agent
        stats = await run_in_threadpool(
            remember,
            trace,
            answer,
            epoch,
            pending=next_pending,
            decision=decision,
        )
        status = (
            (agent or {}).get("status")
            or state.get("approval_status")
            or (
                "DENIED"
                if any("error" in c["result"] for c in trace.calls)
                else "REFUSED"
                if policy.get("refused")
                else "SUCCESS"
            )
        )
        await run_in_threadpool(log, trace, answer, status)
        result = {
            "request_id": trace.request,
            "answer": answer,
            "intent": trace.route,
            "status": status,
            "steps": state["steps"],
            "memory": stats,
            "recall": decision.source,
            "quote": state.get("quote"),
            "policy": policy or None,
        }
        if agent:
            result["agent"] = agent
            result["quotes"] = state["consult"].quotes if agent["stop"] == "answered" else []
    except (TimeoutError, OpenAIError, HTTPError, ValueError, SQLAlchemyError) as exc:
        await run_in_threadpool(log, trace, "会话处理失败", "FAILED")
        raise SalesError("暂时无法完成咨询，请稍后重试", 503) from exc
    finally:
        active_trace.reset(token)
    for i in range(0, len(answer), 24):
        yield "text", {"delta": answer[i : i + 24]}
    yield "final", result


def ticket_response(trace: Trace, result: dict, epoch: int | None = None) -> dict:
    number = result["ticket_no"]
    status = result["status"]
    text = f"工单 {number}，{LABELS[status]}。"
    trace.extra.update(
        ticket=number, created_trace=result["created_trace"], replayed=result.get("replayed", False)
    )
    for field in ("guard", "restored", "recovered"):
        if field in result:
            trace.extra[field] = result[field]
    if epoch is not None and not result.get("replayed"):
        remember(trace, text, epoch)
    log(trace, text, status)
    return {"request_id": trace.request, "answer": text, **result}


def receive(uid: int, form: Submit, key: str, request_id: str) -> dict:
    trace = Trace(uid, form.session_id, "买家确认提交售后申请", "SUBMIT", request=request_id)
    try:
        epoch = memory.generation(uid)
    except SQLAlchemyError:
        # 记忆不可用时仍允许原有建单事务，禁止事后猜测记忆版本。
        epoch = None
        trace.extra["memory"] = {"degraded": True}
    try:
        result = submit_once(uid, form, key, trace.request, trace.calls)
        if result["status"] == "PENDING_APPROVAL":
            pause_review(result)
            trace.extra["interrupt"] = True
        return ticket_response(trace, result, epoch=epoch)
    except SalesError as exc:
        exc.request_id = trace.request
        log(trace, str(exc), "FAILED")
        raise


def lookup(uid: int, number: str) -> dict:
    trace = Trace(uid, number, "查询售后工单", "LOOKUP")
    try:
        with buyer_context(uid):
            result = call(trace.calls, get_ticket_status, ticket_no=number)
        return ticket_response(trace, result)
    except SalesError as exc:
        exc.request_id = trace.request
        log(trace, str(exc), "DENIED")
        raise


def review(number: str, decision: Review, staff: str) -> dict:
    with Session(engine) as db:
        owner = db.exec(select(Ticket.user_id).where(Ticket.ticket_no == number)).first()
    if not owner:
        raise SalesError("工单不存在", 404)
    trace = Trace(owner, number, "客服审批", "REVIEW")
    trace.extra["reviewer"] = staff
    try:
        result = tickets.decide(number, staff, decision, trace.request)
        trace.extra["resume"] = not result["replayed"]
        return ticket_response(trace, result)
    except SalesError as exc:
        exc.request_id = trace.request
        log(trace, str(exc), "FAILED")
        raise
