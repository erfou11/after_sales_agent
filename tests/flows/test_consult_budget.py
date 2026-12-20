"""请求预算和脱敏约束的离线验证。所有 HTTP 响应都来自内存。"""

import asyncio

import httpx
import pytest

from app.agent.planner import DETAIL, DONE, Action, initial_messages, observe, schemas
from app.config import settings
from scripts.consult_bailian import LimitedTransport
from scripts.eval_consult import ENDPOINT


def request():
    messages = initial_messages("ORD-3100 试算马克杯，查质量运费", False, "", compound=True)
    return {
        "messages": observe(messages, Action(DETAIL), {"available": ["马克杯"]}),
        "tools": schemas([DETAIL, DONE], []),
        "stream": False,
        "temperature": 0,
        "max_tokens": 256,
        "model": settings.chat_model,
    }


@pytest.mark.parametrize(
    "problem",
    [
        "raw_order",
        "phone",
        "extra_field",
        "too_many",
        "stream",
        "raw_key",
        "address",
        "model",
        "extra_tool",
    ],
)
def test_guard_blocks_before_dispatch(tmp_path, problem):
    payload = request()
    url = ENDPOINT + "/chat/completions"
    if problem == "address":
        url = "http://mock.invalid/v1/chat/completions"
    elif problem == "raw_order":
        payload["messages"][1]["content"] += " ORD-3100"
    elif problem == "phone":
        payload["messages"][1]["content"] += "13900000000"
    elif problem == "raw_key":
        payload["messages"][1]["content"] += "sk-onlyfortesting1234"
    elif problem == "extra_field":
        payload["messages"][-1]["content"] = '{"memo":"not allowed"}'
    elif problem == "too_many":
        payload["max_tokens"] = 257
    elif problem == "extra_tool":
        payload["tools"][0]["function"]["name"] = "submit_confirmed_ticket"
    elif problem == "stream":
        payload["stream"] = True
    else:
        payload["model"] = "wrong-model"
    transport = LimitedTransport(
        2,
        ledger=tmp_path / "ledger",
        inner=httpx.MockTransport(lambda _: pytest.fail("unexpected request")),
    )
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(transport.handle_async_request(httpx.Request("POST", url, json=payload)))
    assert transport.used == 0


def test_budget_persists_across_transport_and_timeout(tmp_path):
    def process(req):
        raise httpx.ReadTimeout("simulated")

    ledger = tmp_path / "calls"
    first = LimitedTransport(1, ledger=ledger, inner=httpx.MockTransport(process))
    second = LimitedTransport(
        1, ledger=ledger, inner=httpx.MockTransport(lambda _: pytest.fail("already exhausted"))
    )
    req = httpx.Request("POST", ENDPOINT + "/chat/completions", json=request())
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(first.handle_async_request(req))
    with pytest.raises(RuntimeError):
        asyncio.run(second.handle_async_request(req))
    assert first.used == second.used == 1 and first.sent == 1 and second.sent == 0
    assert ledger.read_text() == "."
    with pytest.raises(ValueError):
        LimitedTransport(313)
