"""用内存中的 HTTP 传输覆盖真实 SDK 编解码。绝不联网，不计入模型评测。"""

import asyncio
import json
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import httpx
import pytest
from openai import AsyncOpenAI

from app.agent import planner
from app.agent.planner import ASK, DETAIL, DONE, QUOTE, SHIPMENT, TICKET
from app.config import settings
from app.sales.memory import check_pairs, flatten
from app.sales.offline import read_request
from scripts.eval_consult import ENDPOINT, Budget
from scripts.prepare_lab import COAT, SOCKS
from tests.flows.consult_cases import OTHER, ask, settled
from tests.flows.harness import conversation, order, read_trace, tickets


def tool(name, **args):
    return {
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


@contextmanager
def sdk(flow, plan, *, mode="model", finish_reason=None, include_router=False):
    """原用例只模拟执行阶段，分诊固定。include_router=True 让分诊也经过 SDK。"""
    requests = []

    def handler(request):
        body = json.loads(request.content)
        check_pairs(body["messages"])
        assert not body["stream"] and body["max_tokens"] == 256
        assert body["model"] == "gateway-chat" and "x-cache" not in request.headers
        assert not any(
            x in request.content for x in [b"AS-", b"ORD-", b"user_id", b"ticket_no", b"order_no"]
        )
        requests.append(body)
        turns = len(requests)
        msg = {"role": "assistant", "content": "已批准 9999 元", "reasoning_content": "secret-thought"}
        selected = plan(body, turns)
        if selected:
            msg["tool_calls"] = [dict(t, id=f"t-{turns}-{i}") for i, t in enumerate(selected)]
        return httpx.Response(
            200,
            headers={"x-request-id": f"gw-{turns}"},
            json={
                "id": "r",
                "created": 1,
                "model": "gateway-chat",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason or ("tool_calls" if selected else "stop"),
                    }
                ],
                "usage": {"total_tokens": 10, "completion_tokens": 2, "prompt_tokens": 8},
            },
        )

    transport = httpx.MockTransport(handler)
    client = AsyncOpenAI(
        api_key="mock",
        base_url="http://mock.invalid/v1",
        http_client=httpx.AsyncClient(transport=transport),
    )
    try:
        with (
            patch.object(planner, "client", client),
            nullcontext()
            if include_router
            else patch("app.agent.understanding.from_model", side_effect=read_request),
            patch.object(settings, "sales_offline", False),
            patch.object(settings, "sales_consult_mode", mode),
            patch.object(settings, "gateway_url", "http://mock.invalid/v1"),
        ):
            yield requests
    finally:
        flow.client.portal.call(client.close)


def test_native_turns_gateway_usage_and_grounded_money(flow):
    settled(flow)

    def plan(body, turn):
        available = [t["function"]["name"] for t in body["tools"]]
        assert "submit_confirmed_ticket" not in available
        assert "secret-thought" not in json.dumps(body)
        if turn == 1:
            return [tool(TICKET)]
        observation = json.loads(body["messages"][-1]["content"])
        if turn == 2:
            assert observation["status"] == "COMPLETED"
            return [tool(DETAIL)]
        assert observation["available"] == [SOCKS]
        return [tool(QUOTE, target_sku_name=observation["available"][0])]

    with sdk(flow, plan) as prompts:
        result, names = ask(flow, stream=True)
    assert names == [TICKET, DETAIL, QUOTE] and len(prompts) == 3
    assert result["agent"]["model_calls"] == 3 and result["agent"]["mode"] == "model"
    assert "9999" not in result["answer"] and "60.00" in result["answer"]
    trace = read_trace(result["request_id"])
    assert trace["tokens"] == 30
    assert [d["gateway_request_id"] for d in trace["decisions"]] == ["gw-1", "gw-2", "gw-3"]
    turn = conversation()["turns"][-1]
    assert [x["role"] for x in turn] == ["user"] + ["assistant", "tool"] * 3 + ["assistant"]
    check_pairs(flatten(conversation()))
    assert len(tickets()) == 1 and order().version == 3


@pytest.mark.parametrize(
    "bad",
    [
        [tool("submit_confirmed_ticket")],
        [tool("review")],
        [tool(TICKET, user_id=2)],
        [tool(TICKET, ticket_no="other")],
        [tool(DETAIL, order_no="ORD-1003")],
        [tool(QUOTE, target_sku_name=SOCKS)],
        [tool(TICKET), tool(DETAIL)],
        [{"type": "function", "function": {"name": TICKET, "arguments": "{not json"}}],
    ],
)
def test_invalid_actions_never_dispatch(flow, bad):
    settled(flow)
    with sdk(flow, lambda *_: bad):
        r, names = ask(flow)
    assert not names and r["agent"]["stop"] == "invalid_action"
    assert "9999" not in r["answer"] and not r["quote"]
    assert len(tickets()) == 1 and order().version == 3


@pytest.mark.parametrize(
    ("actions", "reason"),
    [
        ([tool(TICKET), tool(DETAIL)], "multiple_calls"),
        ([tool(DETAIL, unexpected_field="private-data")], "invalid_fields"),
        (
            [{"type": "function", "function": {"name": TICKET, "arguments": "private-data"}}],
            "invalid_json",
        ),
    ],
)
def test_invalid_protocol_has_safe_diagnostics(flow, actions, reason):
    settled(flow)
    with sdk(flow, lambda *_: actions):
        result, calls = ask(flow)
    assert not calls and result["agent"]["stop"] == "invalid_action"
    decision = read_trace(result["request_id"])["decisions"][0]
    assert decision["finish_reason"] == "tool_calls"
    assert decision["returned_tool_calls"] == len(actions)
    assert decision["decode_error"] == reason
    assert not any(s in json.dumps(decision) for s in ("private-data", "secret-thought", "9999"))


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_truncated_reply_never_dispatches_even_a_valid_call(flow, reason):
    with sdk(flow, lambda *_: [tool(DETAIL)], mode="hybrid", finish_reason=reason):
        result, calls = ask(flow, "ORD-1001 对比羽绒服和袜子分别退多少，顺便查签收")
    assert not calls and result["agent"]["stop"] == "invalid_action"
    decision = read_trace(result["request_id"])["decisions"][0]
    assert decision["returned_tool_calls"] == 1 and DETAIL in decision["allowed"]
    assert decision["finish_reason"] == reason and decision["decode_error"] == "incomplete_response"
    assert "selected" not in decision and not result["quote"] and not tickets()


@pytest.mark.parametrize("proposal", [[], [tool(DONE)]])
def test_premature_finish_cannot_invent_a_result(flow, proposal):
    settled(flow)
    with sdk(flow, lambda *_: proposal):
        r, names = ask(flow)
    assert not names and r["agent"]["stop"] == "incomplete"
    assert "9999" not in r["answer"] and not r["quote"]


def test_no_repeating_same_call_in_a_loop(flow):
    settled(flow)
    with sdk(flow, lambda *_: [tool(TICKET)]) as prompts:
        r, names = ask(flow)
    assert names == [TICKET] and len(prompts) == 2
    assert r["agent"]["stop"] == "invalid_action"


def test_models_can_choose_different_valid_orders(flow):
    query = "ORD-1001 对比羽绒服和袜子分别退多少，顺便查下签收时间"
    left = [
        tool(SHIPMENT),
        tool(DETAIL),
        tool(QUOTE, target_sku_name=COAT),
        tool(QUOTE, target_sku_name=SOCKS),
    ]
    right = [left[1], left[3], left[0], left[2]]
    for route in (left, right):
        with sdk(flow, lambda _, n, route=route: [route[n - 1]]) as requests:
            r, names = ask(flow, query)
        assert names == [item["function"]["name"] for item in route]
        assert len(requests) == 4 and r["steps"] == 6
        assert {q["target_sku_name"] for q in r["quotes"]} == {COAT, SOCKS}
        assert not r["quote"] and "签收时间" in r["answer"]
    assert not tickets() and order().version == 1


def test_model_cannot_guess_when_two_candidates(flow):
    settled(flow, three=True)
    actions = [tool(TICKET), tool(DETAIL), tool(QUOTE, target_sku_name="手套")]
    with sdk(flow, lambda _, i: [actions[i - 1]]):
        r, calls = ask(flow, OTHER)
    assert calls == [TICKET, DETAIL] and r["agent"]["stop"] == "invalid_action"
    actions[-1] = tool(ASK)
    with sdk(flow, lambda _, i: [actions[i - 1]]):
        r, calls = ask(flow, OTHER)
    assert r["agent"]["stop"] == "clarify" and "哪件" in r["answer"]


def test_hybrid_can_skip_forced_work_without_losing_evidence(flow):
    settled(flow)
    with sdk(flow, lambda *_: [], mode="hybrid") as prompts:
        r, calls = ask(flow)
    assert not prompts and r["agent"]["model_calls"] == 0
    assert r["agent"]["mode"] == "hybrid" and calls == [TICKET, DETAIL, QUOTE]
    assert r["quote"]["refund_amount"] == "60.00"


def test_hybrid_still_leaves_real_choices_to_model(flow):
    def choose(body, turn):
        names = {s["function"]["name"] for s in body["tools"]}
        if turn == 1:
            assert names == {SHIPMENT, DETAIL, DONE}
            return [tool(SHIPMENT)]
        # 中间的查商品由后端补齐，模型仍能看到签收、商品两次操作。
        assert [m["role"] for m in body["messages"][-4:]] == ["assistant", "tool"] * 2
        assert names == {QUOTE, DONE}
        assert set(json.loads(body["messages"][-1]["content"])["available"]) == {COAT, SOCKS}
        return [tool(QUOTE, target_sku_name=SOCKS)]

    with sdk(flow, choose, mode="hybrid") as prompts:
        r, calls = ask(flow, "ORD-1001 对比羽绒服和袜子分别退多少，顺便查签收时间")
    assert len(prompts) == 2 and calls == [SHIPMENT, DETAIL, QUOTE, QUOTE]
    assert [q["target_sku_name"] for q in r["quotes"]] == [SOCKS, COAT]


def test_synthetic_request_guard_runs_before_http():
    with pytest.raises(ValueError):
        Budget(25)
    budget = Budget(1)

    def check(url=ENDPOINT, **changes):
        payload = {"model": settings.chat_model, "stream": False, "tools": [{}], "max_tokens": 256}
        request = httpx.Request("POST", url + "/chat/completions", json={**payload, **changes})
        asyncio.run(budget.check(request))

    for bad in [
        {"max_tokens": 257},
        {"n": 2},
        {"stream": True},
        {"url": "http://example.invalid"},
        {"messages": [{"content": "ORD-1234"}]},
        {"messages": [{"content": "user_id"}]},
    ]:
        with pytest.raises(RuntimeError):
            check(**bad)
    assert budget.count == 0
    check()
    with pytest.raises(RuntimeError, match="上限"):
        check()
    assert budget.count == 1


def test_model_timeout_does_not_retry_or_dispatch(flow):
    settled(flow)
    with (
        patch.object(settings, "sales_offline", False),
        patch.object(settings, "sales_consult_mode", "model"),
        patch("app.agent.understanding.from_model", side_effect=read_request),
        patch.object(planner, "choose", side_effect=TimeoutError) as choose,
    ):
        r, calls = ask(flow)
    assert not calls and choose.await_count == 1
    assert r["agent"]["stop"] == "model_error" and r["status"] == "FAILED"
    assert not r["quote"] and len(tickets()) == 1
