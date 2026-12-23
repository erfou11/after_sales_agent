"""条件试算的开发回归。使用隔离订单和内存 SDK，不改动原始留测集。"""

import json
from decimal import Decimal

import pytest
from sqlmodel import Session, select

from app.agent import consult, loop
from app.agent.planner import DETAIL, DONE, PLAN_NAME, POLICY, QUOTE, SHIPMENT
from app.db import engine
from app.models import Order, OrderItem
from tests.flows.consult_cases import ask
from tests.flows.harness import conversation, read_trace, tickets
from tests.flows.test_consult_model import sdk, tool
from tests.flows.test_inquiry import order_with


def question(left, right):
    return f"ORD-3589 先试算降噪耳机。能退的钱比 200 元多就查{left}，没超过则只查{right}。"


REVIEW = "仅退款的人工审批线"
INFORMAL = "质量问题退货，寄回去的钱谁出"
VALID = {
    "operator": "gt",
    "threshold": "200",
    "when_true": "refund_review",
    "when_false": "shipping",
}


@pytest.mark.parametrize("fee", ["邮资", "运费", "邮费", "寄回去的钱"])
@pytest.mark.parametrize("price", ["200.00", "200.01"])
@pytest.mark.parametrize("reverse", [False, True])
def test_branch_is_not_lost_when_wording_changes(flow, fee, price, reverse):
    order_with([("降噪耳机", price)])
    shipping = f"质量问题退货，{fee}谁出"
    left, right = (shipping, REVIEW) if reverse else (REVIEW, shipping)
    target = left if price == "200.01" else right
    result, tools = ask(flow, question(left, right))
    if target == shipping and fee == "寄回去的钱":
        assert tools == [DETAIL, QUOTE]
        assert result["agent"]["stop"] == "clarify"
        assert not result["quote"] and not result["policy"]
    else:
        expected = "refund_review" if target == REVIEW else "shipping"
        assert tools == [DETAIL, QUOTE, POLICY]
        assert result["agent"]["stop"] == "answered"
        assert [r["topic"] for r in result["policy"]["clauses"]] == [expected]
    assert not tickets()


@pytest.mark.parametrize("reverse", [False, True])
def test_only_an_unresolved_active_arm_gets_one_sanitized_parse(flow, reverse):
    order_with([("降噪耳机", "200.01" if reverse else "200.00")])
    left, right = (INFORMAL, REVIEW) if reverse else (REVIEW, INFORMAL)

    def parse(body, turn):
        assert turn == 1 and len(body["tools"]) == 1
        schema = body["tools"][0]["function"]
        assert schema["name"] == PLAN_NAME
        assert schema["parameters"]["additionalProperties"] is False
        assert set(schema["parameters"]["required"]) == set(VALID)
        assert [item["role"] for item in body["messages"]] == ["system", "user"]
        assert "13900000000" not in str(body) and "refund_amount" not in str(body)
        fields = dict(VALID)
        if reverse:
            fields.update(when_true="shipping", when_false="refund_review")
        return [tool(PLAN_NAME, **fields)]

    with sdk(flow, parse, mode="hybrid"):
        result, tools = ask(flow, question(left, right) + "联系电话 13900000000。", stream=True)
    assert tools == [DETAIL, QUOTE, POLICY]
    assert result["agent"]["stop"] == "answered" and result["agent"]["model_calls"] == 1
    assert result["policy"]["citations"] == ["POL-SHIP-01"]
    trace = read_trace(result["request_id"])
    assert trace["decisions"][0]["stage"] == "parse_plan"
    assert trace["tokens"] == 10 and trace["plan"]["source"] == "model"
    assert trace["plan"]["matched"] is reverse and trace["plan"]["status"] == "complete"
    assert "9999" not in result["answer"] and not tickets()


@pytest.mark.parametrize(
    "change",
    [
        {"operator": "ge"},
        {"threshold": "199"},
        {"threshold": 200},
        {"when_true": "intercept"},
        {"when_false": "shipment"},
        {"when_false": "stop"},
        {"when_false": "unknown"},
        {"when_false": "submit_confirmed_ticket"},
        {"user_id": 2},
        {"secret": "untrusted-output"},
    ],
)
def test_proposal_cannot_change_condition_or_grant_new_authority(flow, change):
    order_with([("降噪耳机", "200.00")])
    with sdk(flow, lambda *_: [tool(PLAN_NAME, **(VALID | change))], mode="hybrid") as prompts:
        result, tools = ask(flow, question(REVIEW, INFORMAL))
    assert len(prompts) == 1 and tools == [DETAIL, QUOTE]
    assert result["agent"]["stop"] == "clarify" and result["status"] == "INCOMPLETE"
    assert not result["quote"] and not result["policy"] and not tickets()
    trace = read_trace(result["request_id"])
    assert trace["plan"]["status"] == "unknown_target"
    assert "untrusted-output" not in str(trace)


@pytest.mark.parametrize(
    "kind", ["timeout", "missing", "duplicate", "wrong_function", "truncated", "parallel"]
)
def test_bad_plan_reply_never_falls_back_to_the_other_arm(flow, kind):
    order_with([("降噪耳机", "200.00")])

    def parse(body, turn):
        assert turn == 1
        if kind == "timeout":
            raise TimeoutError
        if kind == "missing":
            return []
        if kind == "wrong_function":
            return [tool(POLICY, topic="shipping")]
        call = tool(PLAN_NAME, **VALID)
        if kind == "duplicate":
            call["function"]["arguments"] = '{"threshold":"199",' + json.dumps(VALID)[1:]
        return [call, call] if kind == "parallel" else [call]

    reason = "length" if kind == "truncated" else None
    with sdk(flow, parse, mode="hybrid", finish_reason=reason):
        result, tools = ask(flow, question(REVIEW, INFORMAL))
    assert tools == [DETAIL, QUOTE] and result["agent"]["stop"] == "clarify"
    assert result["agent"]["model_calls"] == 1 and "不满足" in result["answer"]
    assert not result["quote"] and not result["policy"] and not tickets()


@pytest.mark.parametrize("uid", [1, 2])
def test_no_planning_call_for_inactive_unknown_arm_or_denied_order(flow, uid):
    order_with([("降噪耳机", "200.01")])
    with sdk(flow, lambda *_: pytest.fail("不应调用模型"), mode="hybrid"):
        result, tools = ask(flow, question(REVIEW, INFORMAL), uid=uid)
    if uid == 1:
        assert tools == [DETAIL, QUOTE, POLICY] and result["agent"]["stop"] == "answered"
        assert result["policy"]["citations"] == ["POL-RISK-01"]
    else:
        assert tools == [DETAIL] and result["agent"]["stop"] == "denied"
        assert not result["quote"] and not result["policy"]


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("不超过 190 元", POLICY),
        ("低于 190 元", SHIPMENT),
        ("至少 190 元", POLICY),
        ("超过 190.00 元", SHIPMENT),
        ("等于 190 元", POLICY),
    ],
)
def test_equality_boundary(flow, condition, expected):
    result, tools = ask(
        flow, f"ORD-1001 试算羽绒服，若{condition}就查质量问题运费，否则查签收时间。"
    )
    assert tools == [DETAIL, QUOTE, expected] and result["agent"]["stop"] == "answered"


@pytest.mark.parametrize(
    "condition", ["差不多够", "超过 100 元但不足 200 元且低于 180 元", "超过 1.234 元"]
)
def test_unknown_condition_never_means_false(flow, condition):
    result, tools = ask(flow, f"ORD-1001 试算羽绒服，若{condition}查质量问题运费，否则查签收时间。")
    assert tools == [DETAIL, QUOTE] and result["agent"]["stop"] == "clarify"
    assert not result["quote"] and not result["policy"]


def test_explicit_stop_and_unspecified_target_are_different(flow):
    question = "ORD-1001 试算羽绒服，超过 190 元查质量问题运费，否则"
    answered, calls = ask(flow, question + "不用再查。")
    assert calls == [DETAIL, QUOTE] and answered["agent"]["stop"] == "answered"
    assert answered["quote"]["refund_amount"] == "190.00"
    unknown, calls = ask(flow, question + "查一下保价的事。")
    assert calls == [DETAIL, QUOTE] and unknown["agent"]["stop"] == "clarify"
    assert not unknown["quote"] and not unknown["policy"]


def test_one_side_can_require_more_than_one_piece_of_evidence(flow):
    query = "ORD-1001 试算羽绒服，超过 180 元查质量问题运费和签收时间，否则查仅退款人工门槛。"
    result, tools = ask(flow, query)
    assert tools == [DETAIL, QUOTE, POLICY, SHIPMENT]
    assert result["agent"]["stop"] == "answered"
    assert result["policy"]["citations"] == ["POL-SHIP-01"]

    with sdk(
        flow,
        lambda _, n: [tool(POLICY, topic="shipping")] if n == 1 else [tool(DONE)],
        mode="hybrid",
    ):
        partial, tools = ask(flow, query)
    assert tools == [DETAIL, QUOTE, POLICY] and partial["agent"]["stop"] == "incomplete"
    assert not partial["quotes"] and not partial["policy"]
    assert read_trace(partial["request_id"])["plan"]["missing"] == ["shipment"]


def test_wrong_evidence_cannot_pass_even_if_dispatch_guard_is_bypassed():
    task = consult.prepare({"query": question(REVIEW, "质量问题退货运费")})
    task.detail = {"available": ["降噪耳机"]}
    task.quotes = [{"target_sku_name": "降噪耳机", "refund_amount": "200.00"}]
    task.rules = {"refund_review": {"topic": "refund_review"}}
    assert task.inquiry.plan.check(task).status == "conflict"
    assert not task.inquiry.answered(task)
    result = loop.conclude({"consult": task, "steps": 4})
    assert result["agent"]["stop"] == "incomplete" and not result["quote"]


@pytest.mark.parametrize("changed", [False, True])
def test_reply_fills_a_goal_but_the_current_quote_selects_the_branch(flow, changed):
    order_with([("降噪耳机", "200.00")])
    first, _ = ask(flow, question(REVIEW, INFORMAL))
    assert first["agent"]["stop"] == "clarify"
    saved = conversation()["pending"]
    assert "refund_amount" not in str(saved) and "200.00" not in str(saved)
    if changed:
        with Session(engine) as db, db.begin():
            order = db.exec(select(Order).where(Order.order_no == "ORD-3589")).one()
            item = db.exec(select(OrderItem).where(OrderItem.order_id == order.id)).one()
            order.paid_amount = order.total_amount = item.unit_price = Decimal("200.01")
            order.version += 1
    result, calls = ask(flow, "运费", stream=True)
    assert calls == [DETAIL, QUOTE, POLICY]
    assert result["agent"]["stop"] == "answered"
    assert result["quote"]["refund_amount"] == ("200.01" if changed else "200.00")
    assert result["policy"]["citations"] == (["POL-RISK-01"] if changed else ["POL-SHIP-01"])
    assert not conversation().get("pending") and not tickets()


def test_asking_about_a_branch_does_not_bind_an_unrelated_message(flow):
    order_with([("降噪耳机", "200.00")])
    ask(flow, question(REVIEW, INFORMAL))
    _, calls = ask(flow, "运费", session="elsewhere")
    assert not calls
    _, calls = ask(flow, "运费", uid=2)
    assert not calls
    result, calls = ask(flow, "换个话题，查一下 ORD-1001 的签收时间。")
    assert calls == [SHIPMENT] and "签收时间" in result["answer"]
    assert not conversation().get("pending")


def test_prefix_goal_is_required_in_both_branches(flow):
    query = "ORD-1001 先查签收时间，再试算羽绒服。如果超过 200 元查满减规则，否则查质量问题运费。"
    result, calls = ask(flow, query)
    assert calls == [SHIPMENT, DETAIL, QUOTE, POLICY]
    assert result["agent"]["stop"] == "answered"
    assert "签收时间" in result["answer"] and result["policy"]["citations"] == ["POL-SHIP-01"]


@pytest.mark.parametrize(("opposite", "expected"), [("190", "answered"), ("191", "clarify")])
def test_repeated_comparison_cannot_silently_change_threshold(flow, opposite, expected):
    query = f"ORD-1001 试算羽绒服，超过190元就查签收时间，不超过{opposite}元则查质量问题运费。"
    result, calls = ask(flow, query)
    assert result["agent"]["stop"] == expected
    assert calls == ([DETAIL, QUOTE, POLICY] if expected == "answered" else [DETAIL, QUOTE])


@pytest.mark.parametrize(
    "condition", ["高于 150 元且低于 220 元", "超过 100 元又超过 180 元", "高于 50%"]
)
def test_unsupported_condition_cannot_collapse_to_a_single_query(flow, condition):
    question = f"ORD-1001 试算羽绒服，若{condition}就查满减规则，否则查签收时间。"
    result, calls = ask(flow, question)
    assert result["agent"]["stop"] == "clarify" and calls == [DETAIL, QUOTE]
    assert not result["quote"] and not result["policy"]


def test_negative_condition_has_no_hidden_second_goal(flow):
    result, calls = ask(flow, "ORD-1001 试算羽绒服，若没有超过190元就查签收时间，否则查满减规则。")
    assert calls == [DETAIL, QUOTE, SHIPMENT] and result["agent"]["stop"] == "answered"


@pytest.mark.parametrize("value", [None, "NaN", "Infinity", "-1.00", "0", "10.0001"])
def test_corrupt_quote_cannot_trigger_a_followup(flow, monkeypatch, value):
    read = loop.read

    def damaged(uid, name, args):
        data = read(uid, name, args)
        if name == QUOTE:
            data["refund_amount"] = value
        return data

    monkeypatch.setattr(loop, "read", damaged)
    result, calls = ask(flow, "ORD-1001 试算羽绒服，若超过 180 元查质量问题运费，否则查签收时间。")
    assert calls == [DETAIL, QUOTE] and result["agent"]["stop"] == "tool_error"
    assert not result["quote"] and not result["policy"]


def test_an_explicit_stop_is_terminal_in_hybrid_mode(flow):
    with sdk(flow, lambda *_: pytest.fail("明确要求停止时无需请求模型"), mode="hybrid"):
        result, calls = ask(flow, "ORD-1001 试算羽绒服，超过190元就查签收时间，否则不用再查。")
    assert calls == [DETAIL, QUOTE] and result["agent"]["stop"] == "answered"
    assert result["quote"]["refund_amount"] == "190.00"
