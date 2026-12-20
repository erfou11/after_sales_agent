"""走 FastAPI 入口，随后用独立 SQL 会话核验实际工具参数和工单。"""

import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from sqlmodel import Session, select

from app.db import engine
from app.models import AfterSaleTicket as Ticket
from app.models import AgentTrace, Order
from app.sales.access import principals
from app.sales.models import Conversation
from scripts.prepare_lab import COAT, LAPTOP, add_order

CASES = json.loads(Path(__file__).with_name("scenarios.json").read_bytes())
QUESTIONS = {x["qid"]: x["query"] for x in json.loads(Path("data/rag_eval_set.json").read_bytes())}


def auth(role):
    token = next(t for t, identity in principals().items() if identity == role)
    return {"Authorization": "Bearer " + token}


def read_trace(identifier):
    with Session(engine) as db:
        row = db.exec(select(AgentTrace).where(AgentTrace.trace_id == identifier)).one()
        return {
            "request": row.trace_id,
            "session": row.session_id,
            "user": row.user_id,
            "route": row.route_intent,
            "status": row.status,
            "latency_ms": row.latency_ms,
            "query": row.user_query,
            "answer": row.final_answer,
            **json.loads(row.tool_calls_json),
        }


def order(no="ORD-1001"):
    with Session(engine) as db:
        return db.exec(select(Order).where(Order.order_no == no)).one()


def tickets():
    with Session(engine) as db:
        return list(db.exec(select(Ticket).order_by(Ticket.id)).all())


def conversation(uid=1, session="case"):
    with Session(engine) as db:
        row = db.get(Conversation, (uid, session))
        return row.memory if row else {}


def setup_order(amount, no="ORD-3500", uid=1, **risk):
    with Session(engine) as db, db.begin():
        add_order(db, no, uid, [("商品", str(amount))], **risk)
    return no


def parse_events(raw):
    return [
        (parts[0].removeprefix("event: "), json.loads(parts[1].removeprefix("data: ")))
        for block in raw.strip().split("\n\n")
        if (parts := block.splitlines())
    ]


def preview(number="ORD-1001", sku=COAT):
    return [("preview_item_refund", {"order_no": number, "target_sku_name": sku})]


def lookup(number="ORD-1001"):
    return [("get_order_detail", {"order_no": number})]


class Flow:
    def __init__(self, client):
        self.client = client
        self.number = None
        self.start = perf_counter()
        self.log = []
        self.extra = {}

    def request(self, method, path, uid, data=None, expect=(), status=200, headers=None, client=None):
        begin = perf_counter()
        try:
            response = (client or self.client).request(
                method, "/sales" + path, json=data, headers={**auth(uid), **(headers or {})}
            )
        except TimeoutError as exc:
            if not getattr(exc, "request_id", None):
                raise
            elapsed = round((perf_counter() - begin) * 1000, 2)
            trace = read_trace(exc.request_id)
            actual = [(c["name"], c["arguments"]) for c in trace["calls"]]
            self.log.append(
                dict(
                    path=path,
                    user=uid,
                    input=data,
                    http=None,
                    ms=elapsed,
                    request_id=exc.request_id,
                    trace=trace,
                    expected_calls=list(expect),
                    actual={"detail": "写库成功，模拟响应丢失"},
                    events=[],
                    checked_calls=max(len(actual), len(expect)),
                    correct_calls=sum(a == b for a, b in zip(actual, expect)),
                )
            )
            assert actual == list(expect)
            raise
        elapsed = round((perf_counter() - begin) * 1000, 2)
        if client is not None:
            elapsed = float(response.headers["x-lab-duration"])
        events = []
        if "text/event-stream" in response.headers.get("content-type", ""):
            events = parse_events(response.text)
            result = events[-1][1]
        else:
            result = response.json()
        identifier = result.get("request_id") if isinstance(result, dict) else None
        entry = dict(
            path=path,
            user=uid,
            input=data,
            http=response.status_code,
            ms=elapsed,
            request_id=identifier,
            events=[kind for kind, _ in events],
        )
        if isinstance(result, dict):
            entry["actual"] = {
                k: result[k]
                for k in (
                    "answer",
                    "status",
                    "approved_amount",
                    "ticket_no",
                    "requested_amount",
                    "replayed",
                    "restored",
                    "recovered",
                    "detail",
                )
                if k in result
            }
        if isinstance(result, list):
            entry["actual"] = {"pending": [record["ticket_no"] for record in result]}
        self.log.append(entry)
        assert response.status_code == status, (path, response.status_code, result)
        if events:
            assert events[-1][0] == "final", events[-1]
        trace = read_trace(identifier) if identifier else None
        if status == 200 and path != "/review/pending":
            assert trace
            if uid == "reviewer":
                owner = next(t.user_id for t in tickets() if t.ticket_no == result["ticket_no"])
                assert trace["user"] == owner and trace["reviewer"].startswith("staff-")
            else:
                assert trace["user"] == uid
        actual = [(call["name"], call["arguments"]) for call in (trace or {}).get("calls", [])]
        entry["expected_calls"] = list(expect)
        entry["correct_calls"] = sum(a == b for a, b in zip(actual, expect))
        entry["checked_calls"] = max(len(actual), len(expect))
        if trace:
            entry["trace"] = trace
        assert actual == list(expect), (actual, expect)
        return result

    def chat(self, query, uid=1, session="case", sku=None, expect=(), stream=False, **kwargs):
        form = {"query": query, "session_id": session}
        if sku:
            form["target_sku_name"] = sku
        return self.request(
            "POST", "/chat/stream" if stream else "/chat", uid, form, expect=expect, **kwargs
        )

    def submit(
        self,
        number="ORD-1001",
        sku=COAT,
        uid=1,
        key=None,
        kind="REFUND_ONLY",
        reason="申请售后",
        session="case",
        stream=False,
        status=200,
        client=None,
        **extra,
    ):
        form = dict(
            order_no=number,
            target_sku_name=sku,
            reason=reason,
            ticket_type=kind,
            session_id=session,
            confirmed=True,
        )
        form.update(extra)
        expect = [("submit_confirmed_ticket", {"order_no": number, "target_sku_name": sku})]
        return self.request(
            "POST",
            "/tickets/stream" if stream else "/tickets",
            uid,
            form,
            expect=[] if status == 422 and not form.get("confirmed") else expect,
            headers={"Idempotency-Key": key or uuid4().hex},
            status=status,
            client=client,
        )

    def laptop(self, **kwargs):
        return self.submit("ORD-1003", LAPTOP, uid=2, **kwargs)

    def review(self, number, approved=True, note="已核对凭证", uid="reviewer", **kwargs):
        return self.request(
            "POST", "/review/" + number, uid, {"approved": approved, "note": note}, **kwargs
        )

    def lookup(self, number, uid=1, stream=False, **kwargs):
        return self.request(
            "GET",
            "/tickets/" + number + ("/events" if stream else ""),
            uid,
            expect=[("get_ticket_status", {"ticket_no": number})],
            **kwargs,
        )

    def report(self, verdict):
        passed = bool(verdict and verdict.passed)
        records = [
            {
                "number": t.ticket_no,
                "status": t.status.value,
                "amount": str(t.requested_amount),
                "approved": str(t.approved_amount) if t.approved_amount is not None else None,
            }
            for t in tickets()
        ]
        failure = (
            None if passed else (str(verdict.longrepr).splitlines()[-1][:240] if verdict else "未执行完")
        )
        return dict(
            case=self.number,
            expected=CASES[self.number],
            passed=passed,
            error=failure,
            elapsed_ms=round((perf_counter() - self.start) * 1000, 2),
            transactions=self.log,
            final_tickets=records,
            observations=self.extra,
        )
