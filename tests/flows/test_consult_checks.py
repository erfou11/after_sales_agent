"""故意篡改合成答复，保证错误真的能被评测发现。"""

import pytest

from scripts.consult_checks import check_answer, check_order


@pytest.mark.parametrize(
    "tools, good, wrong",
    [
        ([], "实付 280 元，可退 200 元", "原价 200 元，可退 280 元"),
        (
            ["rule:refund_review"],
            "可退 200 元，本次试算未超过该金额门槛",
            "可退 200 元，本次试算超过该金额门槛",
        ),
        (["rule:shipping"], "可退 200 元，顾客垫付，商家承担", "可退 200 元，顾客承担，商家不承担"),
        ([], "可退 200 元，未提交申请", "可退 200 元，已提交申请，退款已到账"),
    ],
)
def test_wrong_conclusions(tools, good, wrong):
    assert check_answer(good, {"外套": "200.00"}, tools) == "pass"
    assert check_answer(wrong, {"外套": "200.00"}, tools) == "wrong"


def test_one_cent_and_unrecognized_answer():
    args = ({"耳机": "200.01"}, ["rule:refund_review"])
    assert check_answer("可退 200.01 元，本次试算超过 200 元", *args) == "pass"
    assert check_answer("可退 200.01 元，本次试算未超过 200 元", *args) == "wrong"
    assert check_answer("可退 200.01 元，这个情况需要另看", *args) == "review"


def test_order_and_hidden_attempts():
    expected = ["limit", "quote"]
    assert check_order(["quote", "limit"], expected)
    assert not check_order(["quote", "limit"], expected, [("limit", "quote")])
    assert not check_order(["shipment", "quote"], ["shipment"])


def test_historical_deductions_are_not_new_approvals():
    answer = "实付 90.00 元，扣除已批准或已退的 10.00 元，可退 80.00 元。"
    assert check_answer(answer, {"书包": "80"}, []) == "pass"
    assert check_answer(answer + "本次已批准", {"书包": "80"}, []) == "wrong"


def test_mock_transport_only_allows_fixed_questions_and_three_attempts(tmp_path):
    import asyncio

    import httpx

    from app.agent.understanding import model_input
    from app.config import settings
    from scripts.check_routing import CASES, ENDPOINT, RoutingTransport

    assert len({case[0] for case in CASES}) == len({case[1] for case in CASES}) == 16
    messages, tools = model_input({"query": CASES[0][1], "order_no": "ORD-1001"})
    body = {
        "model": settings.chat_model,
        "temperature": 0,
        "max_tokens": 256,
        "stream": False,
        "messages": messages,
        "tools": tools,
    }
    ledger = tmp_path / "test.calls"

    async def send():
        transport = RoutingTransport(ledger, httpx.MockTransport(lambda _: httpx.Response(200)))
        async with httpx.AsyncClient(transport=transport) as client:
            await client.post(ENDPOINT + "/chat/completions", json=body)

    for _ in range(3):
        asyncio.run(send())
    with pytest.raises(RuntimeError, match="上限"):
        asyncio.run(send())
    messages[-1]["content"] = "非评测问句"
    with pytest.raises(RuntimeError, match="范围"):
        asyncio.run(send())
    assert len(ledger.read_text().splitlines()) == 3
