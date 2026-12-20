"""进程内用 MemorySaver。进程更换时，只从 MySQL 重建等待审批的节点。"""

from collections import OrderedDict
from threading import RLock

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from app.agent.graph import AfterSaleState, human_approval_node
from app.sales.contracts import Review, SalesError


def build_review_graph():
    workflow = StateGraph(AfterSaleState)
    workflow.add_node("human_approval", human_approval_node)
    workflow.set_entry_point("human_approval")
    workflow.add_edge("human_approval", END)
    return workflow.compile(checkpointer=MemorySaver())


graph = build_review_graph()
# 限制内存中的等待数，淘汰不改变数据库中的待审状态。
_waiting: OrderedDict[str, None] = OrderedDict()
_lock = RLock()


def _forget(number: str) -> None:
    graph.checkpointer.delete_thread(number)
    _waiting.pop(number, None)


def _ensure_paused(ticket: dict) -> tuple[dict, bool]:
    number = ticket["ticket_no"]
    cfg = {"configurable": {"thread_id": number}}
    if ticket["status"] != "PENDING_APPROVAL":
        raise SalesError("当前工单没有待审批任务")
    if number in _waiting:
        _waiting.move_to_end(number)
        return cfg, False
    # 不重跑分诊、建单或试算。这一节点在 interrupt 之前没有副作用。
    snapshot = {
        "ticket_no": number,
        "order_no": ticket["order_no"],
        "refund_amount": ticket["requested_amount"],
        "review_reason": ticket["review_reason"],
        "steps": 0,
    }
    paused = graph.invoke(snapshot, config=cfg)
    if not paused.get("__interrupt__"):
        _forget(number)
        raise SalesError("未到达审批等待点")
    _waiting[number] = None
    while len(_waiting) > 256:
        _forget(next(iter(_waiting)))
    return cfg, True


def pause_review(ticket: dict) -> None:
    with _lock:
        _ensure_paused(ticket)


def continue_review(ticket: dict, decision: Review) -> dict:
    # 跨进程审批权由 tickets.decide 的数据库事务决定。这里只保护本进程缓存。
    with _lock:
        cfg, restored = _ensure_paused(ticket)
        try:
            result = graph.invoke(Command(resume=decision.model_dump()), config=cfg)
            return {"approval_status": result["approval_status"], "restored": restored}
        finally:
            _forget(ticket["ticket_no"])
