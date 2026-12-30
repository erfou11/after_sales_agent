"""真实聊天接口、隔离库和模拟回复。分别核对工具调用、买家看到的结果和数据库。"""

from unittest.mock import patch

import pytest

from app.agent import graph, loop
from app.agent.consult import Task
from app.agent.planner import DETAIL, QUOTE, SHIPMENT, Action
from app.agent.understanding import Request
from app.models import OrderStatus
from scripts.eval_consult import business_state
from tests.flows.consult_cases import ask
from tests.flows.harness import read_trace
from tests.flows.test_consult_model import sdk, tool
from tests.flows.test_inquiry import order_with


@pytest.mark.parametrize("delivered", [False, True])
@pytest.mark.parametrize(
    "words, expected",
    [
        ("签收后再试算羽绒服", "conditional"),
        ("签收之后再试算羽绒服", "conditional"),
        ("收到货后再试算羽绒服", "conditional"),
        ("试算羽绒服，顺便查一下签收时间", "both"),
        ("只查物流，不用试算羽绒服", "shipment"),
        ("只查快递", "shipment"),
        ("只查物流", "shipment"),
        ("只试算羽绒服", "quote"),
        ("先查物流，再试算羽绒服", "first"),
        ("不用试算羽绒服，查订单", "order"),
    ],
)
def test_request_contract(flow, delivered, words, expected):
    status = OrderStatus.DELIVERED if delivered else OrderStatus.SHIPPED
    order_with([("羽绒服", "190")], status=status)
    before = business_state()
    r, calls = ask(flow, "ORD-3589 " + words, stream=delivered)
    if expected == "conditional":
        assert calls == ([SHIPMENT, DETAIL, QUOTE] if delivered else [SHIPMENT])
        assert r["agent"]["stop"] == ("answered" if delivered else "not_delivered")
    elif expected == "both":
        assert sorted(calls) == sorted([SHIPMENT, DETAIL, QUOTE])
    elif expected == "first":
        assert calls == [SHIPMENT, DETAIL, QUOTE]
    else:
        assert calls == {"shipment": [SHIPMENT], "quote": [DETAIL, QUOTE], "order": [DETAIL]}[expected]
    if QUOTE in calls:
        assert r["quote"]["refund_amount"] == "190.00" and "190.00" in r["answer"]
    else:
        assert not r["quote"] and not r.get("quotes") and "可退 190" not in r["answer"]
    assert business_state() == before


def proposal(**changes):
    args = {
        "goal": "quote",
        "delivery": "required",
        "followup": "none",
        "quote_span": "帮我估个价",
        "delivery_span": "到了我手里才",
    }
    return tool("read_request", **{**args, **changes})


@pytest.mark.parametrize("delivered", [True, False])
def test_sdk_reads_unseen_condition_without_keywords(flow, delivered):
    order_with([("羽绒服", "190")], status=OrderStatus.DELIVERED if delivered else OrderStatus.SHIPPED)
    query = "ORD-3589 羽绒服到了我手里才帮我估个价"

    def respond(body, turn):
        assert turn == 1 and body["tools"][0]["function"]["name"] == "read_request"
        assert "到了我手里才" in body["messages"][1]["content"]
        return [proposal()]

    with sdk(flow, respond, mode="hybrid", include_router=True) as requests:
        result, tools = ask(flow, query, stream=True)
    assert len(requests) == 1
    assert tools == ([SHIPMENT, DETAIL, QUOTE] if delivered else [SHIPMENT])
    assert bool(result["quote"]) is delivered
    trace = read_trace(result["request_id"])
    assert trace["requirements"]["delivery"] == "required"
    assert trace["decisions"][0]["stage"] == "understand"


@pytest.mark.parametrize(
    "response",
    [
        [],
        [proposal(delivery="none", delivery_span="")],
        [proposal(delivery_span="无中生有")],
        [proposal(approved=True)],
        [proposal(delivery="also", delivery_span="签收之后")],
        [tool("read_request", goal="quote")],
        [tool(QUOTE, target_sku_name="羽绒服")],
    ],
)
def test_invalid_or_conflicting_request_never_uses_selected_item(flow, response):
    with sdk(flow, lambda *_: response, mode="hybrid", include_router=True):
        r, calls = ask(flow, "ORD-1001 签收之后再帮我估个价", target_sku_name="羽绒服")
    assert calls == [] and r["agent"]["stop"] == "clarify" and not r["quote"]


@pytest.mark.parametrize("query", ["不用试算羽绒服，查订单", "先查物流，再试算羽绒服"])
def test_model_cannot_drop_an_explicit_limit(flow, query):
    def wrong(*_):
        return [proposal(delivery="none", quote_span="试算羽绒服", delivery_span="")]

    with sdk(flow, wrong, mode="hybrid", include_router=True):
        r, calls = ask(flow, "ORD-1001 " + query)
    assert not calls and r["agent"]["stop"] == "clarify"


def test_no_fallback_to_plain_quote_on_timeout(flow):
    with patch.object(graph, "read_request", side_effect=TimeoutError):
        r, calls = ask(flow, "ORD-1001 试算羽绒服", target_sku_name="羽绒服")
    assert not calls and not r["quote"] and r["agent"]["stop"] == "clarify"


def test_bands_with_receipt_condition_request_split_before_planning(flow):
    for phrase in ("签收之后再试算", "收到货后再试算", "签收后再试算"):
        q = (
            "ORD-1001 先查物流，"
            + phrase
            + "羽绒服，超过200元查审批线，100到200元查运费，低于100元查仅退款条件"
        )
        r, calls = ask(flow, q)
        assert not calls and not r["quote"] and "单独确认签收" in r["answer"]


def test_do_not_accept_inconsistent_shipment(flow):
    with patch.object(
        loop, "read", return_value={"order_no": "ORD-1001", "status": "DELIVERED", "delivered_at": None}
    ):
        r, calls = ask(flow, "ORD-1001 只有已签收才试算羽绒服，否则查在途拦截")
    assert calls == [SHIPMENT] and not r["quote"] and r["agent"]["stop"] == "tool_error"


def test_pending_item_preserves_constraint_and_rechecks_shipment(flow):
    r, calls = ask(flow, "ORD-1001 收到货后再试算其中一件")
    assert r["agent"]["stop"] == "clarify" and calls == [SHIPMENT, DETAIL]
    with patch.object(
        loop, "read", return_value={"order_no": "ORD-1001", "status": "SHIPPED", "delivered_at": None}
    ):
        r, calls = ask(flow, "羽绒服")
    assert calls == [SHIPMENT] and r["agent"]["stop"] == "not_delivered" and not r["quote"]


def test_fixed_node_cannot_shortcut_and_retry_cannot_bypass_precondition():
    req = Request(goal="quote", delivery="required")
    state = {
        "preview_only": True,
        "steps": 1,
        "request": req,
        "order_no": "ORD-1001",
        "target_sku_name": "羽绒服",
    }
    assert not graph.refund_calc_node(state)["tool_calls"]
    task = Task("测试", req, order_no="ORD-1001", detail={"available": ["羽绒服"]})
    task.retry = Action(QUOTE, "羽绒服")
    assert QUOTE not in task.allowed()
    with pytest.raises(ValueError):
        task.arguments(task.retry)


def test_quote_first_is_not_shipment_first(flow):
    text = "先算羽绒服，再查物流"
    out = proposal(delivery="after", quote_span="先算羽绒服", delivery_span="再查物流")
    with sdk(flow, lambda *_: [out], mode="hybrid", include_router=True):
        result, calls = ask(flow, "ORD-1001 " + text)
    assert calls == [DETAIL, QUOTE, SHIPMENT] and result["agent"]["stop"] == "answered"


@pytest.mark.parametrize("condition", ["等售后同意再帮我算", "只有寄回去才算", "暂时不考虑试算"])
def test_unsupported_offline_condition_never_quotes(flow, condition):
    result, calls = ask(flow, "ORD-1001 羽绒服能退多少，" + condition, target_sku_name="羽绒服")
    assert result["agent"]["stop"] == "clarify" and calls == [] and not result["quote"]


def test_unknown_shipment_status_is_not_proof(flow):
    invalid = {"order_no": "ORD-1001", "status": "UNKNOWN", "delivered_at": "2026-12-18T12:00:00"}
    with patch.object(loop, "read", return_value=invalid):
        result, calls = ask(flow, "ORD-1001 签收后再试算羽绒服")
    assert calls == [SHIPMENT] and result["agent"]["stop"] == "tool_error" and not result["quote"]
