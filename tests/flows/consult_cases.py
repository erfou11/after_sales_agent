"""合成售后咨询用例。仅在独立练习库准备工单，结算使用模拟回执。"""

from decimal import Decimal

from sqlmodel import Session

from app.db import engine
from app.sales.settlement import record_settlement
from scripts.prepare_lab import COAT, add_order
from tests.flows.harness import auth, parse_events, read_trace

QUESTION = "上次申请的羽绒服退款结算了吗？结算了再算算同一单的袜子能退多少，先别提交。"
OTHER = "上次申请结算了吗？结算了再试算另一件。"


def settled(flow, *, three=False):
    number = "ORD-1001"
    if three:
        number = "ORD-3100"
        with Session(engine) as db, db.begin():
            add_order(db, number, 1, [(COAT, "100"), ("围巾", "40"), ("手套", "35")])
    first = flow.submit(number)
    record_settlement(first["ticket_no"], Decimal(first["approved_amount"]), "consult-1")
    return first["ticket_no"]


def ask(flow, query=QUESTION, *, uid=1, session="case", stream=False, **fields):
    r = flow.client.post(
        "/sales/chat" + ("/stream" if stream else ""),
        headers=auth(uid),
        json=dict(session_id=session, query=query, **fields),
    )
    assert r.status_code == 200
    if stream:
        events = parse_events(r.text)
        assert events[-1][0] == "final"
        data = events[-1][1]
    else:
        data = r.json()
    trace = read_trace(data["request_id"])
    calls = [c["name"] for c in trace["calls"]]
    if stream:
        assert [d["name"] for kind, d in events if kind == "tool"] == calls
    assert "submit_confirmed_ticket" not in calls
    return data, calls
