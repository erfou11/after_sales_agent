"""同一条咨询换状态、同一状态换目标。通过实际聊天接口核准工具和业务表。"""

import json
from unittest.mock import patch

import pytest
from sqlmodel import Session

from app.agent.planner import DETAIL, QUOTE, SHIPMENT, TICKET
from app.db import engine
from app.mcp_tools import after_sales_server as mcp
from app.sales.memory import check_pairs, flatten
from scripts.prepare_lab import COAT, SOCKS, add_order
from tests.flows.consult_cases import OTHER, ask, settled
from tests.flows.harness import conversation, order, tickets


def test_approved_is_not_settled(flow):
    flow.submit()
    response, calls = ask(flow)
    assert calls == [TICKET]
    assert "尚未结算" in response["answer"] and response["quote"] is None
    assert len(tickets()) == 1 and order().version == 2


def test_follow_up_after_settlement(flow):
    settled(flow)
    r, calls = ask(flow, stream=True)
    assert calls == [TICKET, DETAIL, QUOTE]
    assert r["quote"]["target_sku_name"] == SOCKS
    assert r["quote"]["refund_amount"] == "60.00"
    assert "已结算" in r["answer"] and "60.00" in r["answer"]
    assert len(tickets()) == 1 and order().version == 3


def test_clarify_then_recheck(flow):
    settled(flow, three=True)
    r, calls = ask(flow, OTHER)
    assert calls == [TICKET, DETAIL] and "围巾" in r["answer"] and "手套" in r["answer"]
    assert not r["quote"] and "哪件" in r["answer"]
    r, calls = ask(flow, "围巾")
    assert calls == [TICKET, DETAIL, QUOTE] and r["quote"]["refund_amount"] == "40.00"
    assert len(tickets()) == 1


def test_cancel_pending_quote(flow):
    settled(flow, three=True)
    ask(flow, OTHER)
    r, calls = ask(flow, "不算了，取消试算")
    assert not calls and not r["quote"] and "取消" in r["answer"]
    assert not conversation().get("pending")
    assert len(tickets()) == 1


def test_timeout_does_not_become_unsettled(flow):
    settled(flow)
    with (
        patch.object(mcp, "get_ticket_status", autospec=True, side_effect=TimeoutError) as failed,
        patch("app.agent.graph.get_ticket_status", failed),
    ):
        r, calls = ask(flow)
    assert failed.call_count == 2 and calls == [TICKET, TICKET]
    assert "暂时" in r["answer"] and "尚未结算" not in r["answer"] and not r["quote"]


def test_foreign_ticket_stops_before_items(flow):
    other = flow.laptop()["ticket_no"]
    r, calls = ask(flow, other + " 结算后再试算同一单的袜子")
    assert calls == [TICKET] and r["status"] == "DENIED"
    assert "无权" in r["answer"] and "5799" not in r["answer"] and "ORD-1003" not in r["answer"]
    assert len(tickets()) == 1


def test_retry_uses_one_of_the_four_tool_slots(flow):
    settled(flow)
    original = mcp.get_ticket_status
    attempted = []

    def flaky(**kw):
        attempted.append(kw)
        if len(attempted) == 1:
            raise TimeoutError
        return original(**kw)

    with patch.object(mcp, "get_ticket_status", flaky):
        r, calls = ask(flow)
    assert calls == [TICKET, TICKET, DETAIL, QUOTE] and attempted[0] == attempted[1]
    assert r["quote"]["refund_amount"] == "60.00"
    assert r["steps"] == 6 and r["agent"]["tool_count"] == 4
    check_pairs(flatten(conversation()))


def test_limit_never_displays_an_incomplete_comparison(flow):
    with Session(engine) as db, db.begin():
        add_order(db, "ORD-3210", 1, [("围巾", "40"), ("手套", "35"), ("帽子", "25")])
    r, calls = ask(flow, "ORD-3210 对比围巾和手套还有帽子分别退多少，顺便查签收时间")
    assert calls == [SHIPMENT, DETAIL, QUOTE, QUOTE]
    assert r["agent"]["stop"] == "limit" and r["steps"] == 6
    assert not r["quotes"] and not r["quote"] and "可退" not in r["answer"]
    assert not tickets()


def test_stale_comparison_is_discarded(flow):
    original = mcp.preview_item_refund

    def changed(**kw):
        result = json.loads(original(**kw))
        if kw["target_sku_name"] == SOCKS:
            result["version"] += 1
        return json.dumps(result)

    with patch.object(mcp, "preview_item_refund", changed):
        r, calls = ask(flow, "ORD-1001 退羽绒服和袜子分别退多少？")
    assert calls == [DETAIL, QUOTE, QUOTE]
    assert "订单已变化" in r["answer"] and "190.00" not in r["answer"] and not r["quotes"]
    assert not tickets()


def test_pending_item_rechecks_after_another_session_submits(flow):
    settled(flow, three=True)
    ask(flow, OTHER)
    flow.submit("ORD-3100", "围巾", session="elsewhere")
    r, calls = ask(flow, "围巾")
    assert calls == [TICKET, DETAIL, QUOTE] and not r["quotes"]
    assert "已有工单" in r["answer"] and len(tickets()) == 2


@pytest.mark.parametrize("query", ["你好", "谢谢", "我想查退货规则", "查一下 ORD-1001 的物流"])
def test_new_topic_does_not_consume_previous_item(flow, query):
    settled(flow, three=True)
    ask(flow, OTHER)
    r, calls = ask(flow, query)
    assert "agent" not in r and TICKET not in calls and QUOTE not in calls
    assert not conversation().get("pending")


def test_pending_never_crosses_sessions_or_buyers(flow):
    settled(flow, three=True)
    ask(flow, OTHER)
    for fields in ({"session": "unrelated"}, {"uid": 2}):
        r, calls = ask(flow, "围巾", **fields)
        assert not calls and "agent" not in r
    assert conversation().get("pending")


def test_unknown_reference_never_invents_a_ticket(flow):
    r, calls = ask(flow)
    assert not calls and r["agent"]["stop"] == "missing_reference"
    assert "工单号" in r["answer"]
    r, calls = ask(flow, "ORD-1001 和 ORD-1003 对比分别能退多少")
    assert not calls and r["agent"]["stop"] == "missing_reference"


def test_no_tacit_replacement_when_order_and_ticket_conflict(flow):
    number = settled(flow)
    r, calls = ask(flow, f"{number} 结算后试算 ORD-1003 另一件")
    assert calls == [TICKET] and not r["quote"] and "不一致" in r["answer"]


def test_explicit_no_quote_only_reads_progress(flow):
    settled(flow)
    r, calls = ask(flow, "上次申请只查进度，不用试算袜子。")
    assert calls == [TICKET] and "已结算" in r["answer"]
    assert not r["quote"] and "agent" not in r


def test_short_question_uses_verified_session_reference(flow):
    settled(flow)
    r, calls = ask(flow, "羽绒服结算了没？结算了再算袜子。")
    assert calls == [TICKET, DETAIL, QUOTE] and r["quote"]["refund_amount"] == "60.00"
    assert conversation()["facts"]["last_action"] == "已查询售后申请"
    r, calls = ask(flow, "上次申请结算后再算袜子", order_no="ORD-1001")
    assert calls == [TICKET, DETAIL, QUOTE] and r["quote"]["refund_amount"] == "60.00"


def test_simple_status_cannot_be_mistaken_for_payment(flow):
    flow.submit()
    r, calls = ask(flow, "上次申请结算了吗？")
    assert calls == [TICKET] and "尚未结算" in r["answer"]
    assert "agent" not in r


@pytest.mark.parametrize("bad_result", ["[]", "null", "bad JSON", "{}", '{"status":"COMPLETED"}'])
def test_broken_tool_response_cannot_advance(flow, bad_result):
    settled(flow)
    with patch.object(mcp, "get_ticket_status", return_value=bad_result):
        r, calls = ask(flow)
    assert calls == [TICKET] and r["agent"]["stop"] == "tool_error"
    assert not r["quote"] and "已结算" not in r["answer"]


def test_negated_quote_stops_when_user_changes_mind(flow):
    settled(flow, three=True)
    ask(flow, OTHER)
    r, calls = ask(flow, "算了")
    assert not calls and r["agent"]["stop"] == "cancelled"


def test_delivery_requirement_survives_clarification(flow):
    r, calls = ask(flow, "ORD-1001 如果已经签收再试算另一件")
    assert calls == [SHIPMENT, DETAIL] and r["agent"]["stop"] == "clarify"
    r, calls = ask(flow, "羽绒服")
    assert calls == [SHIPMENT, DETAIL, QUOTE] and r["quote"]["target_sku_name"] == COAT


def test_similar_products_require_clarification_even_if_selected_in_chat(flow):
    with Session(engine) as db, db.begin():
        add_order(db, "ORD-3210", 1, [("保暖手套-黑", "40"), ("保暖围巾-红", "35")])
    r, calls = ask(flow, "ORD-3210 签收后试算保暖用品能退多少")
    assert calls == [SHIPMENT, DETAIL] and r["agent"]["stop"] == "clarify"
    r, calls = ask(flow, "保暖围巾-红")
    assert calls == [SHIPMENT, DETAIL, QUOTE] and r["quote"]["refund_amount"] == "35.00"
