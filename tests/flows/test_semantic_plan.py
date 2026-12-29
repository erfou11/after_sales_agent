"""隔离库跑真实工具，模型经 SDK 内存替身返回指定计划。只测执行机制。"""

from unittest.mock import patch

import pytest

from app.agent import execution, loop, semantic
from app.agent.planner import DETAIL, POLICY, QUOTE, SHIPMENT
from app.config import settings
from tests.flows.consult_cases import ask
from tests.flows.harness import read_trace, tickets
from tests.flows.test_consult_model import sdk, tool
from tests.flows.test_execution_plan import REQUEST, STEPS
from tests.flows.test_inquiry import order_with

LABELS = ["超过200元", "100到200元之间", "低于100元"]
MIDDLE = [STEPS[3], STEPS[-1]]
PARAPHRASE = REQUEST.replace("查退货运费", "看看往回寄的开销要我承担吗")


def responses(steps=STEPS, goals=MIDDLE, repair=STEPS, labels=LABELS):
    def respond(body, turn):
        name = body["tools"][0]["function"]["name"]
        assert name == [semantic.PLAN, semantic.REVIEW, semantic.REPLAN][turn - 1]
        if turn == 2:
            return [tool(name, goals=goals)] if goals else []
        return [tool(name, conditions=labels, steps=steps if turn == 1 else repair)]

    return respond


@pytest.mark.parametrize("stream", [False, True])
def test_new_planner_does_not_receive_rule_derived_goals(flow, stream):
    order_with([("降噪耳机", "190.00")])
    baseline, tools = ask(flow, PARAPHRASE, session="rules")
    assert baseline["agent"]["stop"] == "clarify" and not tools
    with (
        patch.object(execution, "read_scope", side_effect=AssertionError),
        patch.object(execution, "targets", side_effect=AssertionError),
        sdk(flow, responses(), mode="hybrid") as calls,
    ):
        result, tools = ask(flow, PARAPHRASE, stream=stream)
    assert len(calls) == 2
    assert "往回寄的开销" in calls[0]["messages"][1]["content"]
    assert "第 2 档" in calls[1]["messages"][0]["content"]
    assert all("190.00" not in str(c) and "降噪耳机" not in str(c) for c in calls)
    assert tools == [DETAIL, QUOTE, POLICY, SHIPMENT]
    trace = read_trace(result["request_id"])
    assert trace["plan"]["source"] == "semantic" and trace["plan"]["review"] == "matched"
    assert trace["plan"]["missing"] == [] and result["agent"]["stop"] == "answered"
    assert "运费险" in result["answer"] and "签收时间" in result["answer"] and not tickets()


@pytest.mark.parametrize("price,index", [("99.99", 3), ("100.00", 2), ("200.00", 2), ("200.01", 1)])
def test_actual_amount_selects_review_and_only_one_branch(flow, price, index):
    order_with([("降噪耳机", price)])
    goals = [STEPS[index + 1], STEPS[-1]]
    with sdk(flow, responses(goals=goals)) as calls:
        result, tools = ask(flow, REQUEST)
    assert len(calls) == 2 and f"第 {index} 档" in calls[1]["messages"][0]["content"]
    trace = read_trace(result["request_id"])
    assert trace["plan"]["selected"] == index
    assert tools == [DETAIL, QUOTE, POLICY, SHIPMENT]
    assert trace["calls"][2]["result"]["topic"] == goals[0]["action"]
    assert result["agent"]["stop"] == ("clarify" if index == 3 else "answered")


@pytest.mark.parametrize(
    "draft",
    [
        STEPS[:-1],
        [*STEPS[:3], {"when": 2, "action": "discount"}, *STEPS[4:]],
    ],
)
def test_replan_before_acting_on_incorrect_goals(flow, draft):
    order_with([("降噪耳机", "190.00")])
    with sdk(flow, responses(steps=draft)) as calls:
        result, tools = ask(flow, REQUEST)
    trace = read_trace(result["request_id"])
    assert len(calls) == 3 and [d["stage"] for d in trace["decisions"]] == [
        "plan",
        "review",
        "replan",
    ]
    assert tools == [DETAIL, QUOTE, POLICY, SHIPMENT]
    assert trace["calls"][2]["result"]["topic"] == "shipping_terms"
    assert trace["plan"]["review"] == "repaired" and result["agent"]["stop"] == "answered"


@pytest.mark.parametrize(
    "repair",
    [
        STEPS[:-1],
        [*STEPS[:2], {"when": 1, "action": "discount"}, *STEPS[3:]],
        [*STEPS[:-1], {"when": 0, "action": "submit_confirmed_ticket"}],
    ],
)
def test_only_one_repair_and_freeze_unselected_branches(flow, repair):
    order_with([("降噪耳机", "190.00")])
    with sdk(flow, responses(steps=STEPS[:-1], repair=repair)) as calls:
        result, tools = ask(flow, REQUEST)
    assert len(calls) == 3 and tools == [DETAIL, QUOTE]
    assert result["agent"]["stop"] == "clarify" and not result["quote"] and not tickets()
    assert read_trace(result["request_id"])["plan"]["status"] == "waiting"


@pytest.mark.parametrize(
    "goals", [[], [STEPS[2]], [STEPS[1]], MIDDLE * 2, [{"when": 0, "action": "stop"}]]
)
def test_uncertain_or_invalid_review_cannot_claim_success(flow, goals):
    order_with([("降噪耳机", "190.00")])
    with sdk(flow, responses(goals=goals)) as calls:
        result, tools = ask(flow, REQUEST)
    assert len(calls) == 2 and tools == [DETAIL, QUOTE]
    assert result["agent"]["stop"] == "clarify" and not result["quote"]


@pytest.mark.parametrize(
    "steps,labels",
    [
        (STEPS, ["超过201元", *LABELS[1:]]),
        (STEPS, LABELS[1:]),
        (STEPS[:3] + STEPS[4:], LABELS),
        ([STEPS[1], STEPS[0], *STEPS[2:]], LABELS),
        ([*STEPS, STEPS[2]], LABELS),
        ([*STEPS, {"when": 1, "action": "discount"}], LABELS),
        ([*STEPS[:2], {"when": 1, "action": "quote"}, *STEPS[3:]], LABELS),
        ([*STEPS[:3], {"when": 2, "action": "stop"}, *STEPS[3:]], LABELS),
        ([*STEPS[:-1], {"when": 0, "action": "shipment", "order_no": "other"}], LABELS),
        ([*STEPS[:-1], {"when": 0, "action": "submit_confirmed_ticket"}], LABELS),
    ],
)
def test_structurally_invalid_plan_runs_no_tools(flow, steps, labels):
    with sdk(flow, responses(steps=steps, labels=labels)) as calls:
        result, tools = ask(flow, REQUEST)
    assert len(calls) == 1 and result["agent"]["stop"] == "clarify"
    assert not tools and not tickets()


def test_unrequested_logistics_blocked(flow):
    with sdk(flow, responses()):
        result, tools = ask(flow, REQUEST.split("另外")[0])
    assert not tools and result["agent"]["stop"] == "clarify"


def test_wrong_buyer_stops_before_review(flow):
    order_with([("降噪耳机", "190.00")])
    with sdk(flow, responses()) as calls:
        result, tools = ask(flow, REQUEST, uid=2)
    assert len(calls) == 1 and tools == [DETAIL] and result["agent"]["stop"] == "denied"


def test_review_timeout_cannot_use_unverified_plan(flow):
    order_with([("降噪耳机", "190.00")])
    with sdk(flow, responses()), patch.object(semantic, "review", side_effect=TimeoutError):
        result, tools = ask(flow, REQUEST)
    assert tools == [DETAIL, QUOTE] and result["agent"]["stop"] == "model_error"
    assert not result["quote"] and not tickets()


def test_no_more_budget_for_repaired_goals_after_retry(flow):
    order_with([("降噪耳机", "190.00")])
    read = loop.read

    def timeout_once(*args):
        if mock.call_count == 1:
            raise TimeoutError
        return read(*args)

    with (
        sdk(flow, responses(steps=STEPS[:-1])),
        patch.object(loop, "read", side_effect=timeout_once) as mock,
    ):
        result, tools = ask(flow, REQUEST)
    assert tools == [DETAIL, DETAIL, QUOTE] and result["agent"]["stop"] == "limit"
    assert not result["quote"] and not tickets()


def test_explicit_rules_switch_uses_no_model(flow, monkeypatch):
    order_with([("降噪耳机", "190.00")])
    monkeypatch.setattr(settings, "sales_plan_mode", "rules")
    with sdk(flow, responses()) as calls:
        result, tools = ask(flow, REQUEST)
    assert not calls and tools == [DETAIL, QUOTE, SHIPMENT, POLICY]
    assert result["agent"]["stop"] == "answered"


def test_mandatory_shipment_first_is_not_repeated_after_review(flow):
    order_with([("降噪耳机", "190.00")])
    query = REQUEST.split("另外")[0].replace("帮我看看", "先查签收时间，再帮我看看")
    with sdk(flow, responses(steps=[STEPS[-1], *STEPS[:-1]])) as calls:
        result, tools = ask(flow, query)
    assert tools == [SHIPMENT, DETAIL, QUOTE, POLICY] and len(calls) == 2
    assert result["agent"]["stop"] == "answered"


def test_stop_in_else_still_reviews_independent_request(flow):
    order_with([("降噪耳机", "95.00")])
    query = REQUEST.replace("如果低于100元，就看看能不能仅退款", "否则不用再查")
    stop = {"when": 3, "action": "stop"}
    with sdk(
        flow,
        responses(
            steps=[*STEPS[:4], stop, STEPS[-1]],
            goals=[stop, STEPS[-1]],
            labels=[*LABELS[:2], "否则"],
        ),
    ) as calls:
        result, tools = ask(flow, query)
    assert len(calls) == 2 and tools == [DETAIL, QUOTE, SHIPMENT]
    assert result["agent"]["stop"] == "answered"


@pytest.mark.parametrize("lower", ["低于101元", "低于99元"])
def test_even_verbatim_conditions_cannot_overlap_or_leave_a_gap(flow, lower):
    with sdk(flow, responses(labels=[*LABELS[:2], lower])):
        result, tools = ask(flow, REQUEST.replace("低于100元", lower))
    assert not tools and result["agent"]["stop"] == "clarify"


def test_binary_choice_keeps_one_action_call_without_new_planning(flow):
    def choose_discount(body, turn):
        assert {t["function"]["name"] for t in body["tools"]} == {SHIPMENT, POLICY, "finish"}
        return [tool(POLICY, topic="discount")]

    with sdk(flow, choose_discount, mode="hybrid") as calls:
        result, tools = ask(flow, "ORD-1001 试算羽绒服，超过190元查签收时间，否则查满减规则。")
    assert len(calls) == 1 and tools == [DETAIL, QUOTE, POLICY]
    assert "agent_plan" not in read_trace(result["request_id"])["nodes"]
    assert result["agent"]["stop"] == "answered"
