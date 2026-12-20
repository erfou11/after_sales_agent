"""验证 P-D10/D12 LangGraph 主控状态机：意图路由、<=200 自动放行、>200 interrupt() 暂停恢复、max_steps=6 熔断。"""
from types import SimpleNamespace
import pytest
from langgraph.types import Command

from tests.conftest import run_async
from app.agent import graph as graph_mod
from app.llm.structured import RouteIntent


def _base_state(user_id: int, query: str, order_no: str | None = None, sku: str = "", steps: int = 0) -> dict:
    return {
        "user_id": user_id,
        "query": query,
        "target_sku_name": sku,
        "intent": "",
        "order_no": order_no,
        "steps": steps,
        "refund_amount": "",
        "rule_applied": "",
        "approval_status": "",
        "final_answer": "",
    }


def test_route_policy_goes_to_rag(monkeypatch: pytest.MonkeyPatch) -> None:
    """咨询售后规则应分流进左脑 RAG 节点并带出规则回复。"""
    async def fake_route(_q: str):
        return SimpleNamespace(intent=RouteIntent.POLICY_QA, order_no=None)

    monkeypatch.setattr(graph_mod, "route_user_intent", fake_route)
    monkeypatch.setattr(
        graph_mod,
        "answer_policy_query",
        lambda _q: {"answer": "VR头显激活后不支持7天无理由退货（POL-3C-01）。"},
    )

    res = run_async(
        graph_mod.after_sales_graph.ainvoke(
            _base_state(1, "VR头显激活送游戏还能退吗？"),
            config={"configurable": {"thread_id": "t-rag-1"}},
        )
    )
    assert res["intent"] == "POLICY_QA"
    assert "POL-3C-01" in res["final_answer"]


def test_small_refund_auto_approved_without_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    """ORD-1001 退羽绒服算出 190.00 <= 200.00，应自动放行且不触发人工中断。"""
    async def fake_route(_q: str):
        return SimpleNamespace(intent=RouteIntent.APPLY_AFTER_SALE, order_no="ORD-1001")

    monkeypatch.setattr(graph_mod, "route_user_intent", fake_route)

    res = run_async(
        graph_mod.after_sales_graph.ainvoke(
            _base_state(1, "我要退 ORD-1001 的羽绒服", sku="波司登短款羽绒服-黑色-XL"),
            config={"configurable": {"thread_id": "t-auto-1"}},
        )
    )
    assert "__interrupt__" not in res
    assert res["approval_status"] == "AUTO_APPROVED"
    assert res["refund_amount"] == "190.00"
    assert "190.00" in res["final_answer"]


def test_large_refund_interrupts_and_resumes(monkeypatch: pytest.MonkeyPatch) -> None:
    """ORD-1003 退笔记本算出 5799.00 > 200.00，应触发 interrupt() 暂停，人工批准后原地恢复。"""
    async def fake_route(_q: str):
        return SimpleNamespace(intent=RouteIntent.APPLY_AFTER_SALE, order_no="ORD-1003")

    monkeypatch.setattr(graph_mod, "route_user_intent", fake_route)
    cfg = {"configurable": {"thread_id": "t-human-1003"}}

    paused = run_async(
        graph_mod.after_sales_graph.ainvoke(
            _base_state(2, "我要退 ORD-1003 的电脑", sku="旗舰降噪笔记本电脑-16G"),
            config=cfg,
        )
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["refund_amount"] == "5799.00"

    resumed = run_async(
        graph_mod.after_sales_graph.ainvoke(
            Command(resume={"approved": True, "note": "主管同意退货"}),
            config=cfg,
        )
    )
    assert resumed["approval_status"] == "HUMAN_APPROVED"
    assert "5799.00" in resumed["final_answer"]
    assert "主管同意退货" in resumed["final_answer"]


def test_max_steps_escalates_to_human(monkeypatch: pytest.MonkeyPatch) -> None:
    """达到 max_steps=6 上限时，必须强制刹车进入 human_escalate。"""
    async def fake_route(_q: str):
        return SimpleNamespace(intent=RouteIntent.POLICY_QA, order_no=None)

    monkeypatch.setattr(graph_mod, "route_user_intent", fake_route)

    res = run_async(
        graph_mod.after_sales_graph.ainvoke(
            _base_state(1, "一直循环测试", steps=5),
            config={"configurable": {"thread_id": "t-max-steps"}},
        )
    )
    assert res["approval_status"] == "ESCALATED_HUMAN"
