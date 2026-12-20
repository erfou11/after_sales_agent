"""额外的故障与边界回归。不计入 50 个用户场景。"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from redis import ConnectionError as RedisUnavailable

from app.agent.graph import route_after_refund_calc
from app.llm import tool_loop
from app.mcp_tools import after_sales_server as mcp
from app.models import OrderStatus
from app.rag.exact import exact_clause
from app.sales import memory
from app.sales.contracts import SalesError
from app.sales.idempotency import redis_client, redis_key, submit_guard
from app.sales.offline import catalogue
from app.sales.settlement import record_settlement
from scripts.prepare_lab import COAT, LAPTOP, SOCKS
from tests.flows.harness import (
    auth,
    order,
    tickets,
)


def test_registration_and_context_scope(client):
    tools = asyncio.run(mcp.mcp.list_tools())
    assert {t.name for t in tools} == {
        "get_order_detail",
        "get_ticket_status",
        "get_shipment_status",
        "preview_item_refund",
        "submit_confirmed_ticket",
    }
    for tool in tools:
        assert not {"approved", "user_id", "confirmed", "amount"}.intersection(
            tool.inputSchema["properties"]
        )
    with mcp.buyer_context(1):
        assert "无权" in mcp.get_shipment_status("ORD-1003")
        with mcp.buyer_context(2):
            assert json.loads(mcp.get_shipment_status("ORD-1003"))["delivered_at"]
            assert json.loads(mcp.submit_confirmed_ticket("ORD-1003", LAPTOP))["code"] == 403
        assert mcp.get_current_user_id() == 1
    assert not tickets()


def test_denied_without_auth_and_strict_inputs(client):
    assert client.get("/sales/tickets").status_code == 401
    assert client.get("/sales/review/pending", headers=auth(1)).status_code == 403
    assert client.get("/sales/tickets", headers=auth("reviewer")).status_code == 403
    base = dict(
        order_no="ORD-1001",
        target_sku_name=COAT,
        ticket_type="REFUND_ONLY",
        session_id="auth",
        reason="尺码不符",
        confirmed=True,
    )
    assert client.post("/sales/tickets", headers=auth(1), json=base).status_code == 422
    for field, value in [
        ("confirmed", False),
        ("confirmed", 1),
        ("user_id", 2),
        ("approved", True),
        ("requested_amount", "250"),
        ("ticket_type", "PRICE_PROTECT"),
        ("reason", " "),
    ]:
        r = client.post(
            "/sales/tickets",
            headers={**auth(1), "Idempotency-Key": "strict-check"},
            json={**base, field: value},
        )
        assert r.status_code == 422
    assert not tickets() and order().version == 1


def test_replay_fingerprint_and_scope(flow):
    a = flow.submit(key="buyer-scoped")
    b = flow.laptop(key="buyer-scoped")
    flow.submit(sku=SOCKS, key="buyer-scoped", status=409)
    assert a["ticket_no"] != b["ticket_no"] and len(tickets()) == 2
    for uid, mine in ((1, a), (2, b)):
        results = flow.client.get("/sales/tickets", headers=auth(uid)).json()
        assert [r["ticket_no"] for r in results] == [mine["ticket_no"]]


def test_redis_outage_same_key(flow):
    with patch.object(redis_client, "set", side_effect=RedisUnavailable()):
        first, second = (flow.submit(key="no-cache-1") for _ in range(2))
    assert first["guard"] == second["guard"] == "db_only"
    assert first["ticket_no"] == second["ticket_no"] and order().version == 2


def test_expired_owner_cannot_delete_new_lock(client):
    name = redis_key("ownership")
    with submit_guard("ownership") as guard:
        assert guard == "lock"
        redis_client.set(name, "other-request", ex=3)
    assert redis_client.get(name) == "other-request"


def test_two_keys_race_for_same_order(flow):
    from app.sales import tickets as service

    original = service.update_order
    barrier = Barrier(2)

    def competing(*args):
        barrier.wait(timeout=5)
        original(*args)

    form = dict(
        order_no="ORD-1001",
        target_sku_name=COAT,
        ticket_type="REFUND_ONLY",
        session_id="race",
        reason="模拟",
        confirmed=True,
    )

    def send(index):
        return flow.client.post(
            "/sales/tickets", headers={**auth(1), "Idempotency-Key": "attempt-" + str(index)}, json=form
        ).status_code

    with patch.object(service, "update_order", competing), ThreadPoolExecutor(2) as pool:
        statuses = sorted(pool.map(send, range(2)))
    assert statuses == [200, 409] and len(tickets()) == 1 and order().version == 2


def test_ticket_failure_rolls_back_order(flow):
    with patch("app.sales.tickets.present", side_effect=SalesError("模拟工单写入失败")):
        flow.submit(status=409, key="rolled-back")
    assert not tickets() and order().version == 1 and order().status == OrderStatus.DELIVERED
    assert not flow.submit(key="rolled-back")["replayed"]


def test_concurrent_opposite_reviews(flow):
    number = flow.laptop()["ticket_no"]
    barrier = Barrier(2)

    def send(value):
        barrier.wait(timeout=4)
        return flow.client.post(
            "/sales/review/" + number,
            headers=auth("reviewer"),
            json={"approved": value, "note": "人工确认"},
        ).status_code

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(send, [True, False])) == [200, 409]
    assert len(tickets()) == 1 and order("ORD-1003").version == 3


def test_receipt_bound_to_approved_amount(flow):
    n = flow.submit()["ticket_no"]
    with pytest.raises(SalesError):
        record_settlement(n, Decimal("250"), "payment-1")
    assert record_settlement(n, Decimal("190"), "payment-1")["status"] == "COMPLETED"
    assert record_settlement(n, Decimal("190"), "payment-1")["replayed"]
    assert order().version == 3


def test_read_only_chat_sse(flow):
    r = flow.chat("查 ORD-1001", stream=True, expect=[("get_order_detail", {"order_no": "ORD-1001"})])
    assert "250.00" in r["answer"]
    assert flow.log[-1]["events"][:4] == ["start", "node", "node", "tool"]
    assert "text" in flow.log[-1]["events"] and not tickets()


def test_summary_fallback_and_orphan_rejected(client):
    turn = memory.make_turn("买了VR头显", "解答" * 400, [])
    with patch("app.sales.memory.summarize", side_effect=TimeoutError):
        new, stats = memory.append_turn({}, turn, 90)
    assert stats["after"] <= 90 and stats["degraded"] and not new["turns"]
    with pytest.raises(ValueError):
        memory.check_pairs([{"role": "tool", "tool_call_id": "alone"}])
    with pytest.raises(ValueError):
        memory.check_pairs([{"role": "assistant", "tool_calls": [{"id": "missing"}]}])


def test_two_actual_tool_responses_correct_invalid_args(client):
    def request(identifier, raw):
        return SimpleNamespace(
            id=identifier, function=SimpleNamespace(name="get_order_by_no", arguments=raw)
        )

    turns = [
        [request("a", "{}"), request("b", '{"order_no":"ORD-1003"}')],
        [request("c", '{"order_no":"ORD-1001"}')],
        [],
    ]
    captured = []

    async def model(**kwargs):
        captured.append(list(kwargs["messages"]))
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(tool_calls=turns[len(captured) - 1], content="已核实")
                )
            ]
        )

    with mcp.buyer_context(1), patch.object(tool_loop.client.chat.completions, "create", model):
        assert asyncio.run(tool_loop.run_agent("查单")) == "已核实"
        assert "无权" in tool_loop.execute_tool_call("get_order_items", '{"order_id":9999999}')
    memory.check_pairs(captured[-1])
    assert "order_no" in captured[1][-2]["content"] and "无权" in captured[1][-1]["content"]
    assert json.loads(captured[2][-1]["content"])["paid_amount"] == "250.00"


def test_step_limit_is_first_condition():
    assert route_after_refund_calc({"steps": 6, "refund_amount": "1.00"}) == "human_escalate"


@pytest.mark.parametrize(
    "question,expected",
    [
        ("智能手机签收第8天出现性能故障可以换新吗？", "换新或保修"),
        ("折叠屏手机签收第15天有性能故障可以退吗？", "换新或保修"),
        ("冷冻食品第二天降价能申请价保吗？", "不支持价保"),
        ("仅退款金额201元可自动审批吗？", "人工复核"),
        ("智能手机签收第7天出现性能故障可以换新吗？", None),
        ("折叠屏手机签收第16天有性能故障可以退吗？", None),
        ("手机壳签收第12天有性能故障可以退吗？", None),
        ("生鲜水果和手机同时降价都支持价保吗？", None),
        ("手机第二天降价支持价保吗？", None),
        ("仅退款200元可以自动审批吗？", None),
        ("仅退款不足230元可自动审批吗？", None),
        ("原价280元可以申请仅退款并自动审批吗？", None),
        ("VR头显没激活也没领游戏，可以无理由退吗？", None),
        ("普通会员的车厘子坏果率未超过40%能赔多少？", None),
    ],
)
def test_low_score_heldout(question, expected):
    corpus, recorded = catalogue()
    assert question not in recorded
    result = exact_clause(question, list(corpus.values()))
    if expected is None:
        assert result is None
    else:
        assert expected in result["answer"] and result["evidence"]


def test_deprecated_evidence_never_answers():
    source = [dict(c, status="DEPRECATED") for c in catalogue()[0].values()]
    assert exact_clause("仅退款210元可自动审批吗？", source) is None


def test_missing_confirmation_does_not_call_tools(flow):
    data = flow.chat("已经激活并领了游戏，能无理由退吗？")
    assert data["policy"]["method"] == "clarify" and "请补充" in data["answer"]
    assert not tickets()


def test_partial_sku_question_uses_exact_order_item(flow):
    from tests.flows.harness import lookup, preview

    result = flow.chat("ORD-1001 那件羽绒服能退多少？", expect=lookup() + preview())
    assert result["quote"]["target_sku_name"] == COAT
    assert result["quote"]["refund_amount"] == "190.00" and not tickets()


def test_ambiguous_product_name_asks_instead_of_selecting():
    from app.agent.graph import matching_items

    assert len(matching_items("退羽绒服", ["短款羽绒服-红", "加厚羽绒服-黑"])) == 2


def test_valid_old_summary_survives_a_new_topic():
    first = memory.make_turn("我的VR头显" + "这个问题不太明白" * 55, "规则说明（POL-3C-01）", [])
    next_turn = memory.make_turn("后来我还买了羽绒服", "需要核对订单。", [])
    data, stats = memory.append_turn({"turns": [first]}, next_turn, 200)
    assert stats["removed_turns"] == 1 and data["turns"] == [next_turn]
    assert "VR头显" in data["summary"] and "POL-3C-01" in data["summary"]
    assert "羽绒服" not in data["summary"]


def test_no_signal_requires_manual_review(flow):
    from sqlmodel import Session

    from app.db import engine
    from app.sales.models import OrderSignal

    with Session(engine) as db, db.begin():
        db.delete(db.get(OrderSignal, order().id))
    saved = flow.submit()
    assert "风控" in saved["review_reason"] and saved["status"] == "PENDING_APPROVAL"


def test_invalid_rerank_index_never_selects_wrong_clause():
    from unittest.mock import Mock

    from app.rag.reranker import rerank_chunks

    response = Mock()
    response.json.return_value = {"output": {"results": [{"index": -1, "relevance_score": 0.99}]}}
    candidates = [{"id": 1, "text": "甲"}, {"id": 2, "text": "乙"}]
    with patch("app.rag.reranker.httpx.post", return_value=response):
        result = rerank_chunks("模拟", candidates, 1)
    assert result[0]["id"] == 1 and result[0]["rerank_degraded"]


def test_input_redaction_keeps_non_secret_business_identifiers():
    from app.sales.trace import redact_fields

    data = redact_fields({"calls": [{"sku": "test@example.com", "order_no": "ORD-1001"}]})
    assert data["calls"][0] == {"sku": "[已隐藏]", "order_no": "ORD-1001"}


def test_refusal_before_generation_and_offline_clause_path():
    from app.rag import service

    hit = dict(
        next(
            c
            for c in catalogue()[0].values()
            if c["doc_id"] == "POL-RISK-01" and "申请金额超过 200 元" in c["text"]
        ),
        rerank_degraded=False,
        rerank_score=0.18,
    )
    q = "仅退款220元需要人工审批吗？"
    with (
        patch.object(service, "search_rag_v3", return_value={"hits": [hit], "rewritten_query": q}),
        patch.object(service.client.chat.completions.with_raw_response, "create") as generate,
    ):
        output = service.answer_policy_query(q)
        assert output["below_threshold"] and output["method"] == "exact_clause"
        assert "人工复核" in output["answer"]
        generate.assert_not_called()


def test_rerank_uses_returned_indices_without_mutating_inputs():
    from unittest.mock import Mock

    from app.rag.reranker import rerank_chunks

    response = Mock()
    response.json.return_value = {
        "output": {
            "results": [{"index": 2, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.59}]
        }
    }
    candidates = [{"id": i, "text": t} for i, t in enumerate(["甲", "乙", "丙"])]
    with patch("app.rag.reranker.httpx.post", return_value=response) as send:
        result = rerank_chunks("测试", candidates, 2)
    assert [hit["id"] for hit in result] == [2, 0]
    assert not any(hit["rerank_degraded"] for hit in result)
    assert send.call_args.kwargs["json"]["input"]["documents"] == ["甲", "乙", "丙"]
    assert all("rerank_score" not in item for item in candidates)


def test_saved_off_topic_questions_have_no_exact_answer():
    from pathlib import Path

    from app.rag.service import answer_policy_query

    questions = [
        row["query"]
        for row in json.loads(Path("data/rag_eval_set.json").read_text())
        if row.get("is_ood")
    ]
    assert len(questions) == 8
    for question in questions:
        result = answer_policy_query(question)
        assert result["refused"] and not result["citations"]


def test_review_cannot_override_a_changed_order(flow):
    from sqlmodel import Session

    from app.db import engine
    from app.repositories.order_repo import update_order_status_optimistic

    number = flow.laptop()["ticket_no"]
    current = order("ORD-1003")
    with Session(engine) as db:
        assert update_order_status_optimistic(db, current.id, current.version, OrderStatus.CLOSED)
    flow.review(number, status=409)
    assert order("ORD-1003").status == OrderStatus.CLOSED
    assert tickets()[0].status == "PENDING_APPROVAL" and not tickets()[0].approved_note
