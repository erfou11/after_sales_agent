"""跨会话只存本人核实过的工单引用。与 50 个历史场景及两套评分题分开。"""

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Event
from unittest.mock import patch
from uuid import UUID

import pytest
from sqlmodel import Session

from app.agent.planner import DETAIL, QUOTE, TICKET
from app.config import settings
from app.db import engine
from app.sales import memory
from app.sales.models import BuyerMemory
from app.sales.settlement import record_settlement
from scripts.eval_consult import business_state
from scripts.prepare_lab import SOCKS, add_order
from tests.flows.consult_cases import QUESTION, ask, settled
from tests.flows.harness import auth, conversation, read_trace, tickets
from tests.flows.test_consult_model import sdk, tool
from tests.flows.test_journey import FreshWorker

STATUS = "上次申请的审批结果呢？"


def profile(uid=1):
    with Session(engine) as db:
        return db.get(BuyerMemory, uid)


def seed_session_only_buyer():
    with Session(engine) as db, db.begin():
        db.add(BuyerMemory(user_id=1, cross_session=False))


def forget(flow, uid=1):
    r = flow.client.request("DELETE", "/sales/memory", headers=auth(uid), json={"confirmed": True})
    assert r.status_code == 200 and r.json()["active_tickets"] == 0


def test_offline_default_and_read_only_scope(flow):
    assert memory.status(1)["cross_session"]
    with patch.object(settings, "sales_offline", False):
        assert not memory.status(1)["cross_session"]
    assert flow.client.get("/sales/memory").status_code == 401
    assert flow.client.get("/sales/memory", headers=auth(1)).json()["cross_session"]
    assert flow.client.put("/sales/memory", headers=auth(1), json={"cross_session": False}).status_code == 405
    for verb, body in [
        ("GET", None),
        ("DELETE", {"confirmed": True}),
    ]:
        r = flow.client.request(verb, "/sales/memory", headers=auth("reviewer"), json=body)
        assert r.status_code == 403
    for verb, body in [
        ("DELETE", {"confirmed": False}),
        ("DELETE", {"confirmed": 1}),
        ("DELETE", {"user_id": 2, "confirmed": True}),
    ]:
        r = flow.client.request(verb, "/sales/memory", headers=auth(1), json=body)
        assert r.status_code == 422


def test_existing_session_only_buyer_stays_session_only(flow):
    seed_session_only_buyer()
    n = flow.submit()["ticket_no"]
    assert n in ask(flow, STATUS)[0]["answer"]
    assert not ask(flow, STATUS, session="new")[1]
    assert not profile().tickets
    forget(flow)
    assert not memory.status(1)["cross_session"]
    assert ask(flow, n + " 查进度", session="explicit")[1] == [TICKET]
    assert not ask(flow, STATUS, session="another")[1]


def test_provenance_and_no_backfill(flow):
    submitted = flow.submit(reason="仅在工单中保留的说明")
    n = submitted["ticket_no"]
    raw = profile().tickets
    assert list(raw) == [n] and isinstance(raw[n], float)
    assert set(memory.status(1)) == {"active_tickets", "cross_session", "limit", "retention_days"}
    forget(flow)
    assert not ask(flow, STATUS, session="new")[1]
    # 显式表明工单号并核实后，才会再次建立引用。
    assert ask(flow, n + " 查进度", session="explicit")[1] == [TICKET]
    assert ask(flow, STATUS, session="another")[0]["recall"] == "account"


def test_real_process_boundary_and_fresh_status(flow):
    n = flow.laptop()["ticket_no"]
    flow.review(n)
    r = flow.chat(
        STATUS,
        uid=2,
        session="new-worker",
        client=FreshWorker(),
        expect=[(TICKET, {"ticket_no": n})],
    )
    assert r["recall"] == "account" and "审批通过，尚未结算" in r["answer"]
    assert len(tickets()) == 1


def test_forget_erases_context_not_order_or_audit(flow):
    mine = flow.submit(key="never-relearn")
    n = mine["ticket_no"]
    other = flow.laptop()["ticket_no"]
    assert n in ask(flow, STATUS, session="copy")[0]["answer"]
    initial = business_state()
    forget(flow)
    forget(flow)
    assert business_state() == initial and read_trace(mine["request_id"])["user"] == 1
    assert not conversation() and not conversation(session="copy")
    for sess in ("case", "copy", "new"):
        r, calls = ask(flow, STATUS, session=sess)
        assert not calls and n not in r["answer"] and not conversation(session=sess)["facts"]
    assert flow.submit(key="never-relearn")["replayed"]
    assert memory.status(1)["active_tickets"] == 0
    assert other in ask(flow, STATUS, session="other", uid=2)[0]["answer"]
    assert flow.lookup(n)["ticket_no"] == n
    assert memory.status(1)["active_tickets"] == 0


def test_clarification_cannot_return_after_forget(flow):
    settled(flow, three=True)
    ask(flow, "上次申请结算了吗？结算了再试算另一件。")
    assert conversation()["pending"]
    forget(flow)
    assert not ask(flow, "围巾")[1] and not conversation().get("pending")


def test_late_write_after_forget_is_discarded(flow):
    flow.submit()
    saving, proceed = Event(), Event()
    save = memory.save

    def slow(*args, **kwargs):
        saving.set()
        assert proceed.wait(10)
        return save(*args, **kwargs)

    with ThreadPoolExecutor(max_workers=1) as pool, patch.object(memory, "save", slow):
        in_flight = pool.submit(ask, flow, STATUS, session="delayed")
        try:
            assert saving.wait(10)
            forget(flow)
        finally:
            proceed.set()
        data, _ = in_flight.result(timeout=10)
    assert data["memory"] == {"skipped": "memory_changed"}
    assert not conversation(session="delayed") and not profile().tickets
    assert not ask(flow, STATUS, session="fresh")[1]


def test_expires_without_passive_refresh(flow):
    start = 1_800_000_000.0
    with patch.object(memory, "time", return_value=start):
        number = flow.submit()["ticket_no"]
    with patch.object(memory, "time", return_value=start + memory.LIFETIME - 1):
        assert ask(flow, STATUS, session="yesterday")[1] == [TICKET]
        assert profile().tickets[number] == start
    with patch.object(memory, "time", return_value=start + memory.LIFETIME):
        assert memory.status(1)["active_tickets"] == 0
        data, calls = ask(flow, STATUS, session="today")
        assert not calls and "工单号" in data["answer"]
        assert not profile().tickets


def test_bound_and_oldest_eviction(flow):
    ids = []
    for i in range(memory.MAX_TICKETS + 1):
        no, sku = f"ORD-68{i}", f"商品{i}"
        with Session(engine) as db, db.begin():
            add_order(db, no, 1, [(sku, "10")])
        ids.append(flow.submit(no, sku, session=f"submit-{i}")["ticket_no"])
    assert set(profile().tickets) == set(ids[1:])
    assert not ask(flow, "商品0审批结果呢？", session="fresh")[1]
    assert (
        ids[-1] in ask(flow, f"商品{memory.MAX_TICKETS}审批结果呢？", session="next")[0]["answer"]
    )


def test_foreign_and_injected_memory_never_grants_access(flow):
    foreign = flow.laptop()["ticket_no"]
    denied, _ = ask(flow, "查 " + foreign + " 的审批结果")
    assert "无权" in denied["answer"] and memory.status(1)["active_tickets"] == 0
    assert not conversation()["facts"].get("ticket_no")
    with Session(engine) as db, db.begin():
        db.add(BuyerMemory(user_id=1, cross_session=True, tickets={foreign: memory.time()}))
    data, calls = ask(flow, STATUS, session="forged")
    assert not calls and foreign not in json.dumps(data) and data["recall"] == "missing"


@pytest.mark.parametrize("query", ["清空我的会话记忆", "忘记我所有的售后记忆", "关闭跨会话记忆", "开启跨会话记忆"])
def test_non_authorizing_text(flow, query):
    n = flow.submit()["ticket_no"]
    data, calls = ask(flow, query)
    assert not calls and n in profile().tickets
    assert data["recall"] == "settings"
    assert ("不支持手动切换" if "跨会话" in query else "设置") in data["answer"]


def test_no_prior_user_messages_or_numbers_in_planner(flow):
    flow.chat("只留在上一会话的文字")
    settled(flow)
    plan = [[tool(TICKET)], [tool(DETAIL)], [tool(QUOTE, target_sku_name=SOCKS)]]
    with sdk(flow, lambda body, turn: plan[turn - 1]) as prompts:
        data, calls = ask(flow, QUESTION, session="next", stream=True)
    assert calls == [TICKET, DETAIL, QUOTE] and data["recall"] == "account"
    assert data["quote"]["refund_amount"] == "60.00"
    assert "只留在上一会话" not in json.dumps(prompts, ensure_ascii=False)
    assert memory.status(1)["active_tickets"] == 1


def test_recalled_ticket_is_not_sent_to_rule_rewriter(flow):
    n = flow.submit()["ticket_no"]
    r, calls = ask(flow, STATUS, session="another")
    assert calls == [TICKET] and r["recall"] == "account"
    with patch("app.agent.graph.answer_policy_query", return_value={"answer": "规则"}) as answer:
        ask(flow, "网购的食品一般能退吗？", session="another")
    sent = str(answer.call_args)
    assert "工单" not in sent and n not in sent and "ORD-1001" not in sent
    assert "190.00" not in sent and "审批通过" not in sent


@pytest.mark.parametrize("settle_during_question", [True, False])
def test_buyer_only_clarifies_when_asked_and_status_may_change(flow, settle_during_question):
    n = flow.submit()["ticket_no"]
    with Session(engine) as db, db.begin():
        add_order(db, "ORD-7744", 1, [("轻便羽绒服", "320")])
    flow.submit("ORD-7744", "轻便羽绒服", session="another")
    before = business_state()
    first, calls = ask(flow, QUESTION, session="third")
    assert not calls and first["recall"] == "ambiguous" and "订单号" in first["answer"]
    assert business_state() == before and not first["quote"]
    # 没有追问就不能继续。追问期间后台可能刚收到回执。
    if settle_during_question:
        record_settlement(n, Decimal("190.00"), "new-state-while-asking")
    snapshot = business_state()
    second, calls = ask(flow, "是 ORD-1001 那单", session="third", stream=True)
    assert read_trace(second["request_id"])["calls"][0]["arguments"] == {"ticket_no": n}
    if settle_during_question:
        assert calls == [TICKET, DETAIL, QUOTE] and second["quote"]["refund_amount"] == "60.00"
    else:
        assert calls == [TICKET] and "尚未结算" in second["answer"] and not second["quote"]
    assert business_state() == snapshot
    assert not conversation(session="third").get("ticket_question")


def test_missing_correction_never_falls_back_to_the_rejected_item(flow):
    seed_session_only_buyer()
    coat = flow.submit()["ticket_no"]
    for query in ("不是羽绒服，是耳机那笔申请", "审批结果呢？", "ORD-1001 那单"):
        data, calls = ask(flow, query)
        assert not calls and coat not in data["answer"] and "工单号" in data["answer"]
    data, calls = ask(flow, "改查羽绒服")
    assert calls == [TICKET] and coat in data["answer"]


def test_verified_ticket_with_eleven_digits_survives_trace_redaction(flow):
    # UUID 的最后一段偶然含有类似手机号码的数字，模拟一次评测日志误遮挡。
    uid = UUID("abcdefab-cdef-4abc-8abc-12345678901e")
    with patch("app.sales.tickets.uuid4", return_value=uid):
        ticket = flow.submit()["ticket_no"]
    data, calls = ask(flow, STATUS, session="new")
    assert calls == [TICKET] and ticket in data["answer"]
    logged = read_trace(data["request_id"])
    assert logged["calls"][0]["arguments"]["ticket_no"] == ticket
    assert logged["calls"][0]["result"]["ticket_no"] == ticket
    # 自由文本和未经核验的输入仍脱敏，不能只看格式就放过。
    assert "[已隐藏]" in logged["answer"]
    denied, _ = ask(flow, ticket, uid=2)
    other = read_trace(denied["request_id"])
    assert "无权" in denied["answer"] and "[已隐藏]" in other["query"]
    assert "[已隐藏]" in other["calls"][0]["arguments"]["ticket_no"]


@pytest.mark.parametrize("reply", ["ORD-7745 那单", "{other}", "无线耳机", "ORD-7745 审批结果呢？"])
def test_clarification_must_not_switch_to_an_unrelated_ticket(flow, reply):
    coat = flow.submit()["ticket_no"]
    with Session(engine) as db, db.begin():
        add_order(db, "ORD-7744", 1, [("轻便羽绒服", "320")])
        add_order(db, "ORD-7745", 1, [("无线耳机", "320")])
    flow.submit("ORD-7744", "轻便羽绒服", session="two")
    other = flow.submit("ORD-7745", "无线耳机", session="three")["ticket_no"]
    first, calls = ask(flow, QUESTION, session="next")
    assert not calls and first["recall"] == "ambiguous"
    # 原任务只涉及两笔羽绒服。单号属于同一个人，也不能沿用任务去查询耳机。
    second, calls = ask(flow, reply.format(other=other), session="next")
    assert not calls and second["recall"] == "conflict" and "耳机" not in second["answer"]
    third, calls = ask(flow, "是 ORD-1001 那单", session="next")
    assert calls == [TICKET] and "未继续试算" in third["answer"]
    assert read_trace(third["request_id"])["calls"][0]["arguments"] == {"ticket_no": coat}
    assert not conversation(session="next").get("ticket_question")


def test_explicit_change_discards_the_previous_conditional_task(flow):
    flow.submit()
    with Session(engine) as db, db.begin():
        add_order(db, "ORD-7744", 1, [("轻便羽绒服", "320")])
        add_order(db, "ORD-7745", 1, [("无线耳机", "320")])
    flow.submit("ORD-7744", "轻便羽绒服", session="two")
    other = flow.submit("ORD-7745", "无线耳机", session="three")["ticket_no"]
    assert ask(flow, QUESTION, session="next")[0]["recall"] == "ambiguous"
    data, calls = ask(flow, "改查无线耳机", session="next")
    assert calls == [TICKET] and other in data["answer"] and "试算" not in data["answer"]
    assert not conversation(session="next").get("ticket_question")


@pytest.mark.parametrize("query", ["算了", "你好", "帮我查 ORD-1001 的物流"])
def test_leave_clarification_without_resuming_a_stale_task(flow, query):
    flow.submit()
    with Session(engine) as db, db.begin():
        add_order(db, "ORD-7510", 1, [("背包", "40")])
    flow.submit("ORD-7510", "背包", session="two")
    assert ask(flow, STATUS, session="three")[0]["recall"] == "ambiguous"
    assert not ask(flow, "背包", session="different")[1]
    assert TICKET not in ask(flow, query, session="three")[1]
    assert not conversation(session="three").get("ticket_question")
    assert TICKET not in ask(flow, "背包", session="three")[1]


@pytest.mark.parametrize("problem", ["AS-bad", "ORD-", "ORD-1001 和 ORD-1008", "不是羽绒服"])
def test_invalid_reference_never_uses_last_ticket(flow, problem):
    flow.submit()
    result, calls = ask(flow, problem + " 的审批结果呢？")
    assert not calls and not result.get("quote") and "审批通过" not in result["answer"]


def test_inactive_and_out_of_scope_references_are_not_learned(flow):
    flow.submit()
    r, calls = ask(flow, "仅退款一般超过多少需要人工审批？", session="policy")
    assert not calls and r.get("policy") and r["recall"] == "none"
    assert not conversation(session="policy").get("ticket_question")
    denied = flow.laptop()["ticket_no"]
    r, _ = ask(flow, denied, session="policy")
    assert "无权" in r["answer"] and denied not in profile().tickets
    assert memory.status(1)["active_tickets"] == 1
