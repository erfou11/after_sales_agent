"""LangGraph 分诊和只读试算。确认建单、审批写库在 app/sales 中完成。"""

import asyncio
from decimal import Decimal
from typing import TypedDict

from httpx import HTTPError
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt
from openai import OpenAIError

from app.agent import consult, items, loop, understanding
from app.agent.planner import Action
from app.agent.understanding import Request
from app.config import settings
from app.llm.structured import route_user_intent
from app.mcp_tools.after_sales_server import (
    buyer_context,
    get_order_detail,
    get_shipment_status,
    get_ticket_status,
    preview_item_refund,
)
from app.rag.service import answer_policy_query
from app.sales.contracts import SalesError
from app.sales.tools import call
from app.sales.trace import active_trace

MAX_GRAPH_STEPS = loop.MAX_GRAPH_STEPS
APPROVAL_THRESHOLD = Decimal("200.00")


class AfterSaleState(TypedDict, total=False):
    """整条售后流程共享的状态白板。"""

    user_id: int
    query: str
    target_sku_name: str
    intent: str
    order_no: str | None
    steps: int
    refund_amount: str
    rule_applied: str
    approval_status: str
    final_answer: str
    preview_only: bool
    ticket_no: str
    ticket_prompt: str
    review_reason: str
    history: list[dict]
    tool_calls: list[dict]
    policy: dict
    quote: dict
    consult: consult.Task
    action: Action | None
    request: Request
    pending: dict | None
    agent: dict


# ================= 已为你备好的基础节点（避免重复敲样板） =================
FIXED = {
    "policy": "POLICY_QA",
    "order": "ORDER_QUERY",
    "shipment": "ORDER_QUERY",
    "ticket": "ORDER_QUERY",
    "quote": "APPLY_AFTER_SALE",
    "chat": "CHITCHAT",
}


async def read_request(state: AfterSaleState) -> Request:
    if settings.sales_offline:
        from app.sales.offline import read_request as offline

        return offline(state)
    return await asyncio.wait_for(understanding.from_model(state), loop.MODEL_TIMEOUT)


async def triage_node(state: AfterSaleState) -> dict:
    """课堂审批图沿用原路由。聊天图先读要求，再决定固定节点或循环。"""
    steps = state.get("steps", 0) + 1
    if not state.get("preview_only"):
        decision = await route_user_intent(state["query"])
        return {
            "intent": decision.intent.value,
            "steps": steps,
            "order_no": state.get("order_no") or decision.order_no,
        }

    state = consult.current_turn(state)
    task = consult.resume(state)
    source = "context"
    if task:
        request = task.request
    else:
        source = "offline" if settings.sales_offline else "model"
        try:
            request = await read_request(state)
            state, request = consult.reconcile(state, request)
        except (TimeoutError, HTTPError, OpenAIError, ValueError, TypeError, RecursionError):
            # 不能把没读懂的条件降级成无条件的单件试算。
            source = "unavailable"
            request = Request(goal="clarify")
        task = consult.prepare(state, request)
    trace = active_trace.get()
    if trace:
        trace.extra["requirements"] = {"source": source, **request.model_dump()}
    if task:
        return {"intent": "AGENT_LOOP", "steps": steps, "request": request, "consult": task}
    return {
        "intent": FIXED[request.goal],
        "steps": steps,
        "request": request,
        "order_no": next(iter(consult.order_numbers(state)), None),
    }


def rag_node(state: AfterSaleState) -> dict:
    """2A. 左脑规则问答节点：复用 P-D6 的 RAG V3。"""
    if state.get("history"):
        res = answer_policy_query(state["query"], history=state["history"])
    else:
        res = answer_policy_query(state["query"])
    return {"final_answer": res.get("answer", ""), "policy": res, "steps": state["steps"] + 1}


def order_query_node(state: AfterSaleState) -> dict:
    calls = []
    number = state.get("order_no")
    with buyer_context(state["user_id"]):
        try:
            if state.get("ticket_no"):
                data = call(calls, get_ticket_status, ticket_no=state["ticket_no"])
                label = consult.STATUS.get(data["status"], "状态待核实")
                answer = f"工单 {data['ticket_no']}，{data['target_sku_name']}，{label}。"
            elif not number:
                answer = "请提供要查询的订单号或工单号。"
            elif (
                state["request"].goal == "shipment"
                if state.get("request")
                else any(word in state["query"] for word in ("物流", "签收", "发货"))
            ):
                data = call(calls, get_shipment_status, order_no=number)
                answer = f"订单 {number} 的状态为 {data['status']}，签收时间为 {data['delivered_at'] or '暂无记录'}。"
            else:
                data = call(calls, get_order_detail, order_no=number)
                order = data["order"]
                names = "、".join(i["sku_name"] for i in data["items"])
                answer = f"订单 {number} 当前状态为 {order['status']}，实付 {order['paid_amount']} 元。商品有{names}。"
        except SalesError as exc:
            answer = str(exc)
    return {"final_answer": answer, "tool_calls": calls, "steps": state["steps"] + 1}


def auto_approve_node(state: AfterSaleState) -> dict:
    """3A. 小额自动放行节点（<= 200 元）。"""
    return {
        "approval_status": "AUTO_APPROVED",
        "final_answer": f"已按规则 {state['rule_applied']} 自动通过退款申请，应退 {state['refund_amount']} 元。",
        "steps": state.get("steps", 0) + 1,
    }


def chitchat_node(state: AfterSaleState) -> dict:
    """闲聊兜底节点。"""
    return {
        "final_answer": "您好！请问有什么售后问题（退换货规则、订单查询或退款申请）需要帮您？",
        "steps": state.get("steps", 0) + 1,
    }


def human_escalate_node(state: AfterSaleState) -> dict:
    """4. 超步数强停转人工兜底节点。"""
    return {
        "approval_status": "ESCALATED_HUMAN",
        "final_answer": "当前请求处理步骤已达上限，已为您转接人工客服专员处理。",
    }


# ================= 以下 4 块核心路由与审批恢复由你亲手实现 =================
def route_after_triage(state: AfterSaleState) -> str:
    # 1. 若 state["steps"] >= MAX_GRAPH_STEPS：返回 "human_escalate"
    # 2. 按 state["intent"] 分流返回对应节点名：
    #    "POLICY_QA" -> "rag_node"
    #    "ORDER_QUERY" -> "order_query_node"
    #    "APPLY_AFTER_SALE" -> "refund_calc_node"
    #    其他 -> "chitchat_node"
    if state["steps"] >= MAX_GRAPH_STEPS:
        return "human_escalate"
    if state["intent"] == "AGENT_LOOP" and state.get("preview_only") and state.get("consult"):
        task = state["consult"]
        if task.goal == "plan" and not task.blocked:
            return "agent_plan"
        return "agent_decide"
    if state["intent"] == "POLICY_QA":
        return "rag_node"
    elif state["intent"] == "ORDER_QUERY":
        return "order_query_node"
    elif state["intent"] == "APPLY_AFTER_SALE":
        return "refund_calc_node"
    else:
        return "chitchat_node"


def matching_items(query: str, names: list[str]) -> list[str]:
    return items.matching_items(query, names)


def refund_calc_node(state: AfterSaleState) -> dict:
    calls = []
    step = {"steps": state["steps"] + 1, "tool_calls": calls, "refund_amount": ""}
    number, sku = state.get("order_no"), state.get("target_sku_name")
    if state.get("preview_only") and not (state.get("request") and state["request"].simple_quote):
        return {**step, "final_answer": "试算条件尚未确认，未执行试算。"}

    if not number:
        return {**step, "final_answer": "请提供订单号和要退的商品名称。"}
    with buyer_context(state["user_id"]):
        try:
            if not sku or (state.get("preview_only") and not items.can_use_form(state["query"], sku)):
                details = call(calls, get_order_detail, order_no=number)
                names = [
                    i["sku_name"]
                    for i in details["items"]
                    if not state.get("preview_only") or i["item_status"] == "NORMAL"
                ]
                if not names:
                    return {**step, "final_answer": "这笔订单没有剩余可试算的商品。"}
                found = items.resolve(state["query"], names, sku or "")
                if len(found) != 1:
                    if state.get("preview_only"):
                        step["pending"] = consult.item_question(
                            state["request"], state["query"], number, names
                        )
                    reason = "表单选择与商品描述不一致。" if sku else ""
                    return {**step, "final_answer": reason + "请确认要退哪件商品。" + "、".join(names)}
                sku = found[0]
            data = call(calls, preview_item_refund, order_no=number, target_sku_name=sku)
        except SalesError as exc:
            return {**step, "final_answer": str(exc)}
    return {
        **step,
        "refund_amount": data["refund_amount"],
        "rule_applied": data["rule_applied"],
        "target_sku_name": sku,
        "quote": data,
        "final_answer": data["formula_note"] + "试算不会提交申请。",
    }


def route_after_refund_calc(state: AfterSaleState) -> str:
    # 1. 若 state["steps"] >= MAX_GRAPH_STEPS：返回 "human_escalate"
    # 2. 若 not state.get("refund_amount")（查单或越权报错已结束）：返回 END
    # 3. 若 Decimal(state["refund_amount"]) > APPROVAL_THRESHOLD：返回 "human_approval"
    # 4. 否则返回 "auto_approve"
    if state["steps"] >= MAX_GRAPH_STEPS:
        return "human_escalate"
    if state.get("preview_only") or not state.get("refund_amount"):
        return END
    if Decimal(state["refund_amount"]) > APPROVAL_THRESHOLD:
        return "human_approval"
    return "auto_approve"


def human_approval_node(state: AfterSaleState) -> dict:
    # 节点恢复时会从头执行。interrupt 之前只读取状态，避免重复写库。
    decision = interrupt(
        {
            "ticket_no": state.get("ticket_no"),
            "order_no": state["order_no"],
            "refund_amount": state["refund_amount"],
            "reason": state.get("review_reason", "超过 200 元需人工审批"),
        }
    )
    approved = decision.get("approved") is True
    answer = f"人工审批通过，核准金额 {state['refund_amount']} 元" if approved else "人工审批未通过"
    return {
        "approval_status": "HUMAN_APPROVED" if approved else "HUMAN_REJECTED",
        "final_answer": f"{answer}（备注：{decision.get('note', '')}）",
        "steps": state["steps"] + 1,
    }


def build_after_sales_graph(*, checkpoint=True):
    # 1. 创建 workflow = StateGraph(AfterSaleState)
    # 2. 注册原有业务节点，另挂两个只读咨询节点：
    #    "triage", "rag_node", "order_query_node", "refund_calc_node",
    #    "auto_approve", "human_approval", "chitchat_node", "human_escalate"
    # 3. workflow.set_entry_point("triage")
    # 4. 添加条件边：
    #    workflow.add_conditional_edges("triage", route_after_triage)
    #    workflow.add_conditional_edges("refund_calc_node", route_after_refund_calc)
    # 5. 添加固定终点边（add_edge(..., END)）：
    #    "rag_node", "order_query_node", "auto_approve", "human_approval", "chitchat_node", "human_escalate" -> END
    # 6. 练习图用 MemorySaver，HTTP 只读对话不创建待审检查点。
    workflow = StateGraph(AfterSaleState)
    workflow.add_node("triage", triage_node)
    workflow.add_node("rag_node", rag_node)
    workflow.add_node("order_query_node", order_query_node)
    workflow.add_node("refund_calc_node", refund_calc_node)
    workflow.add_node("auto_approve", auto_approve_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("chitchat_node", chitchat_node)
    workflow.add_node("human_escalate", human_escalate_node)
    workflow.add_node("agent_plan", loop.plan_consultation)
    workflow.add_node("agent_decide", loop.decide)
    workflow.add_node("agent_tool", loop.observe_tool)

    workflow.set_entry_point("triage")
    workflow.add_conditional_edges("triage", route_after_triage)
    workflow.add_conditional_edges("agent_plan", lambda s: END if s.get("agent") else "agent_decide")
    # 每次选一步。查询结果回到决策节点，失败或已回答时立即停止。
    workflow.add_conditional_edges("agent_decide", lambda s: "agent_tool" if s.get("action") else END)
    workflow.add_conditional_edges("agent_tool", lambda s: END if s.get("agent") else "agent_decide")
    workflow.add_conditional_edges("refund_calc_node", route_after_refund_calc)
    workflow.add_edge("rag_node", END)
    workflow.add_edge("order_query_node", END)
    workflow.add_edge("auto_approve", END)
    workflow.add_edge("human_approval", END)
    workflow.add_edge("chitchat_node", END)
    workflow.add_edge("human_escalate", END)
    return workflow.compile(checkpointer=MemorySaver() if checkpoint else None)


# 保留最初的练习图。HTTP 对话只读，提交与审批各有独立的授权入口。
after_sales_graph = build_after_sales_graph()
conversation_graph = build_after_sales_graph(checkpoint=False)
