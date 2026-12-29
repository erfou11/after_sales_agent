"""真实业务工具配合本地规划或内存模拟的 SDK 响应，不调用外部模型。"""

from unittest.mock import patch

import pytest

from app.agent import loop, planner
from app.agent.planner import DETAIL, EXECUTION_NAME, POLICY, QUOTE, SHIPMENT
from app.config import settings
from app.models import OrderStatus
from tests.flows.consult_cases import ask
from tests.flows.harness import read_trace, tickets
from tests.flows.test_consult_model import sdk, tool
from tests.flows.test_inquiry import order_with

REQUEST = (
    "ORD-3589 帮我看看耳机能退多少钱。如果超过200元，就查人工审批门槛；"
    "如果在100到200元之间，就查退货运费；如果低于100元，就看看能不能仅退款。"
    "另外，帮我查一下物流，看看什么时候签收的。"
)
STEPS = [
    {"when": 0, "action": "detail"},
    {"when": 0, "action": "quote"},
    {"when": 1, "action": "review_limits"},
    {"when": 2, "action": "shipping_terms"},
    {"when": 3, "action": "refund_only"},
    {"when": 0, "action": "shipment"},
]


@pytest.fixture(autouse=True)
def legacy_planning(monkeypatch):
    """保留规则先拆分、模型后排序的原始对照组。"""
    monkeypatch.setattr(settings, "sales_plan_mode", "legacy")


@pytest.mark.parametrize(
    "price,selected,topic",
    [
        ("99.99", 3, "refund_only"),
        ("100.00", 2, "shipping_terms"),
        ("100.01", 2, "shipping_terms"),
        ("199.99", 2, "shipping_terms"),
        ("200.00", 2, "shipping_terms"),
        ("200.01", 1, "review_limits"),
    ],
)
def test_only_active_band_and_independent_shipment(flow, price, selected, topic):
    order_with([("降噪耳机", price)])
    result, tools = ask(flow, REQUEST)
    trace = read_trace(result["request_id"])
    assert tools == [DETAIL, QUOTE, SHIPMENT, POLICY], result
    assert trace["plan"]["selected"] == selected
    assert trace["calls"][-1]["result"]["topic"] == topic
    assert not tickets()
    if selected == 3:
        assert result["agent"]["stop"] == "clarify"
        assert trace["plan"]["status"] == "unknown_condition"
        assert "无法判断" in trace["answer"] and "99.99" in trace["answer"]
        assert "签收时间" in trace["answer"]
    else:
        assert result["agent"]["stop"] == "answered"
        assert trace["plan"]["missing"] == []
        assert result["quote"]["refund_amount"] == price
        if selected == 1:
            assert "200 元" in trace["answer"] and "500 元" in trace["answer"]
        else:
            assert "个人原因" in trace["answer"] and "运费险" in trace["answer"]


@pytest.mark.parametrize("stream", [True, False])
def test_sdk_plans_once_and_executor_obeys_schedule(flow, stream):
    order_with([("降噪耳机", "190.00")])
    with sdk(flow, lambda body, turn: [tool(EXECUTION_NAME, steps=STEPS)], mode="hybrid") as calls:
        result, tools = ask(flow, REQUEST, stream=stream)
    assert len(calls) == 1
    assert [t["function"]["name"] for t in calls[0]["tools"]] == [EXECUTION_NAME]
    assert "100到200元" in calls[0]["messages"][0]["content"]
    assert tools == [DETAIL, QUOTE, POLICY, SHIPMENT]
    trace = read_trace(result["request_id"])
    assert trace["plan"]["source"] == "model" and trace["plan"]["selected"] == 2
    assert trace["decisions"][0]["stage"] == "plan"
    assert "9999" not in trace["answer"]
    assert result["agent"]["stop"] == "answered" and not tickets()


@pytest.mark.parametrize(
    "steps",
    [
        STEPS[:-1],
        STEPS[:4] + STEPS[5:],
        [STEPS[1], STEPS[0], *STEPS[2:]],
        [STEPS[0], STEPS[2], STEPS[1], *STEPS[3:]],
        [*STEPS, STEPS[-1]],
        [*STEPS[:2], {"when": 1, "action": "shipping_terms"}, *STEPS[3:]],
        [*STEPS[:-1], {"when": 4, "action": "shipment"}],
        [*STEPS[:-1], {"when": 0, "action": "submit_confirmed_ticket"}],
        [*STEPS[:-1], {"when": 0, "action": "shipment", "order_no": "other"}],
    ],
)
def test_bad_plan_does_not_start_business_tools(flow, steps):
    with sdk(flow, lambda body, turn: [tool(EXECUTION_NAME, steps=steps)], mode="hybrid"):
        result, tools = ask(flow, REQUEST)
    assert result["agent"]["stop"] == "clarify" and not tools and not tickets()


@pytest.mark.parametrize(
    "query",
    [
        REQUEST.replace("低于100元", "低于101元"),
        REQUEST.replace("超过200元", "超过201元"),
        REQUEST.replace("查退货运费", "查退货运费和满减规则"),
        REQUEST.replace("查退货运费", "查保修期限"),
        REQUEST + "此外，帮我查保修期限。",
        REQUEST.replace("100到200元", "200到100元"),
        REQUEST.replace("100到200元", "100到200%"),
        REQUEST.replace("ORD-3589", "ORD-1001 和 ORD-3589"),
        REQUEST.replace("ORD-3589", ""),
    ],
)
def test_unsupported_or_conflicting_user_scope(flow, query):
    result, tools = ask(flow, query)
    assert result["agent"]["stop"] in ("clarify", "missing_reference")
    assert not tools and not tickets()


def test_plan_timeout_never_falls_back_to_guessing(flow):
    with (
        sdk(flow, lambda body, turn: [], mode="hybrid"),
        patch.object(planner, "make_plan", side_effect=TimeoutError),
    ):
        result, tools = ask(flow, REQUEST)
    assert result["agent"]["stop"] == "model_error" and tools == []


def test_order_ownership_is_checked_at_execution(flow):
    order_with([("降噪耳机", "210.00")])
    result, tools = ask(flow, REQUEST, uid=2)
    assert result["agent"]["stop"] == "denied" and tools == [DETAIL]


def test_resume_after_asking_which_item(flow):
    order_with([("降噪耳机", "200.00"), ("耳机套", "30.00")])
    result, tools = ask(flow, REQUEST)
    assert result["agent"]["stop"] == "clarify" and tools == [DETAIL]
    result, tools = ask(flow, "降噪耳机")
    assert result["agent"]["stop"] == "answered"
    assert tools == [DETAIL, QUOTE, SHIPMENT, POLICY]
    assert read_trace(result["request_id"])["plan"]["selected"] == 2


def test_four_amount_ranges_and_else(flow):
    query = (
        "ORD-1001 请试算羽绒服，超过500元查退货退款门槛，201至500元查物流，"
        "100到200.99元查质量问题运费，否则不用再查。"
    )
    result, tools = ask(flow, query)
    assert result["agent"]["stop"] == "answered"
    assert tools == [DETAIL, QUOTE, POLICY]
    assert read_trace(result["request_id"])["plan"]["selected"] == 3


def test_paid_order_gets_terms_without_creating_a_refund(flow):
    order_with([("降噪耳机", "99.99")], status=OrderStatus.PAID)
    result, tools = ask(flow, REQUEST)
    assert tools == [DETAIL, QUOTE, SHIPMENT, POLICY]
    assert result["agent"]["stop"] == "answered"
    assert "POL-LOG-02" in result["answer"] and not tickets()


@pytest.mark.parametrize("choice", ["shipping", "shipment", "discount"])
def test_model_interprets_colloquial_branch_within_scope(flow, choice):
    order_with([("降噪耳机", "188.00")])
    query = REQUEST.replace("查退货运费", "看看货坏了寄回去要自己掏钱吗")
    steps = [*STEPS[:3], {"when": 2, "action": choice}, *STEPS[4:]]
    with sdk(flow, lambda body, turn: [tool(EXECUTION_NAME, steps=steps)], mode="hybrid"):
        result, tools = ask(flow, query)
    if choice == "shipping":
        assert tools == [DETAIL, QUOTE, POLICY, SHIPMENT]
        assert "商品质量问题" in result["answer"]
    else:
        assert not tools and result["agent"]["stop"] == "clarify"


def test_independent_requirement_is_not_lost_on_early_stop(flow):
    order_with([("降噪耳机", "90.00")])
    question = REQUEST.replace("看看能不能仅退款。", "不用再查。")
    result, tools = ask(flow, question)
    assert result["agent"]["stop"] == "answered"
    assert tools == [DETAIL, QUOTE, SHIPMENT]


def test_retry_spends_budget_without_replanning_or_claiming_success(flow):
    order_with([("降噪耳机", "190.00")])
    read = loop.read

    def timeout_once(uid, name, args):
        if name == DETAIL and mock.call_count == 1:
            raise TimeoutError
        return read(uid, name, args)

    with (
        sdk(flow, lambda body, turn: [tool(EXECUTION_NAME, steps=STEPS)], mode="hybrid") as calls,
        patch.object(loop, "read", side_effect=timeout_once) as mock,
    ):
        result, tools = ask(flow, REQUEST)
    assert len(calls) == 1 and tools == [DETAIL, DETAIL, QUOTE, POLICY]
    assert result["agent"]["stop"] == "limit" and not result["quote"]
    assert read_trace(result["request_id"])["plan"]["missing"] == ["shipment"]


def test_simple_condition_bypasses_new_planner(flow):
    result, tools = ask(flow, "ORD-1001 试算羽绒服，超过190元查签收时间，否则查满减规则。")
    trace = read_trace(result["request_id"])
    assert tools == [DETAIL, QUOTE, POLICY]
    assert "agent_plan" not in trace["nodes"]


def test_long_message_keeps_an_independent_request_before_the_conditions(flow):
    text = (
        "你好，我想先查一下这笔订单的签收日期，我记不清具体时间了。\n"
        "订单是 ORD-1001，先不着急办理退货，帮我试算一下羽绒服能拿回多少钱。"
        "我想根据结果了解不同的条款，麻烦按照下面三个金额范围处理。\n"
        "如果超过 190 元就查人工审批门槛。\n"
        "如果在 80 到 190 元之间，查一下退货运费谁出。\n"
        "如果低于 80 元就查一下满减规则。谢谢。"
    )
    result, tools = ask(flow, text)
    assert tools == [SHIPMENT, DETAIL, QUOTE, POLICY]
    assert result["agent"]["stop"] == "answered"
    assert result["policy"]["clauses"][0]["topic"] == "shipping_terms"
