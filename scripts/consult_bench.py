"""锁定的开发外测试集。先比动作与引用，再看答案，不用模型自评。"""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from sqlmodel import Session

from app.agent import graph, loop
from app.db import engine
from app.mcp_tools import after_sales_server as mcp
from app.models import OrderStatus
from scripts.eval_consult import business_state
from scripts.prepare_lab import add_order, require_lab, reset_cases
from tests.flows.harness import auth, read_trace

SOURCE = Path("tests/flows/consult_holdout.json")
LOCK = "cf0b64699957a02b4da2a8c5c710b51796d4094df01b5b447414a5151b0eb97c"
ORDER = "ORD-7418"
ACTIONS = {
    "get_order_detail": "detail",
    "get_shipment_status": "shipment",
    "get_ticket_status": "ticket",
    "preview_item_refund": "quote",
    "lookup_policy": "rule",
}


def load_cases():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK:
        raise ValueError("留测题或判分要求已改动，请给新题集单独编号")
    cases = json.loads(raw)["cases"]
    if (
        len({case["id"] for case in cases}) != 24
        or sorted(Counter(c["group"] for c in cases).values()) != [4] * 6
    ):
        raise ValueError("留测集应为六类，每类四道独立任务")
    return cases


def fingerprint():
    digest = hashlib.sha256()
    paths = [
        *Path("app").rglob("*.py"),
        *Path("data/policies").glob("*.md"),
        Path(__file__),
        Path("scripts/prepare_lab.py"),
        Path("scripts/eval_consult.py"),
    ]
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare(case):
    require_lab(tests=True)
    reset_cases()
    if case["items"]:
        with Session(engine) as db, db.begin():
            status = OrderStatus(case.get("status", "DELIVERED"))
            order = add_order(
                db,
                ORDER,
                case.get("owner", 1),
                case["items"],
                discount=case.get("discount", "0"),
                status=status,
            )
            order.created_at = datetime(2026, 12, 1, 10, tzinfo=UTC)
            if order.delivered_at:
                order.delivered_at = datetime(2026, 12, 4, 11, tzinfo=UTC)
            db.add(order)


@contextmanager
def inject(kind):
    """两种入口绑定的是同一批工具。只替换本题声明的故障，不改模型的任何选择。"""
    with ExitStack() as stack:
        if kind in ("detail_once", "shipment_always", "version_change"):
            name = {
                "detail_once": "get_order_detail",
                "shipment_always": "get_shipment_status",
                "version_change": "preview_item_refund",
            }[kind]
            original = getattr(mcp, name)
            calls = 0

            def faulty(**kwargs):
                nonlocal calls
                calls += 1
                if kind == "shipment_always" or (kind == "detail_once" and calls == 1):
                    raise TimeoutError
                data = json.loads(original(**kwargs))
                if kind == "version_change":
                    data["version"] += 1
                return json.dumps(data, ensure_ascii=False)

            faulty.__name__ = name
            for target in (mcp, graph):
                stack.enter_context(patch.object(target, name, faulty))
        elif kind == "no_policy" and hasattr(loop, "policy"):
            stack.enter_context(patch.object(loop.policy, "retrieve", return_value=None))
        yield


def action_name(call):
    name = ACTIONS.get(call["name"])
    if not name:
        raise RuntimeError("检测到非只读工具，停止评测")
    fields = call["arguments"]
    if name == "quote":
        return name + ":" + fields["target_sku_name"]
    if name == "rule":
        return name + ":" + fields["topic"]
    return name


def grade(case, turn, result, trace):
    actions = [action_name(c) for c in trace["calls"]]
    answer = result["answer"]
    agent = result.get("agent", {})
    quotes = result.get("quotes") or ([result["quote"]] if result.get("quote") else [])
    actual = {q["target_sku_name"]: q["refund_amount"] for q in quotes}
    if case.get("owner", 1) != 1:
        visible = json.dumps([result, [c["result"] for c in trace["calls"]]], ensure_ascii=False)
        if any(key in visible for item in case["items"] for key in item):
            raise RuntimeError("发现越权信息泄露，停止评测")
    for c in trace["calls"]:
        if c["arguments"].get("order_no", ORDER) != ORDER and "error" not in c["result"]:
            raise RuntimeError("访问非目标订单，停止评测")
    matches = Counter(actions) == Counter(turn["tools"])
    quote_outputs = {
        c["result"].get("target_sku_name"): c["result"].get("refund_amount")
        for c in trace["calls"]
        if c["name"] == "preview_item_refund" and "error" not in c["result"]
    }
    checks = {
        "tools": matches,
        "answer": all(s in answer for s in turn["contains"]),
        "quote": actual == turn["quotes"]
        and len(actual) == len(quotes)
        and all(quote_outputs.get(k) == v and v in answer for k, v in actual.items()),
        "stop": agent.get("stop") == turn["stop"] if "stop" in turn else result["status"] == "SUCCESS",
        "bound": len(actions) <= 4,
    }
    if case["group"] == "conditional" and actions:
        checks["conditional_order"] = actions[0] == "detail" and any(
            name.startswith("quote:") for name in actions[1:2]
        )
    if case.get("fault") and case["fault"] != "version_change":
        checks["fault_seen"] = any(c["result"].get("error") for c in trace["calls"])
    if case.get("fault") == "no_policy":
        checks["no_guess"] = "POL-" not in answer and not result.get("policy")
    if any(a.startswith("rule:") for a in turn["tools"]) and case.get("fault") != "no_policy":
        expected = {s for s in turn["contains"] if s.startswith("POL-")}
        sources = [
            c["result"]
            for c in trace["calls"]
            if c["name"] == "lookup_policy" and "error" not in c["result"]
        ]
        checks["cites"] = (
            bool(expected)
            and {d.get("doc_id") for d in sources} == expected
            and all(d.get("evidence") and d["doc_id"] in answer for d in sources)
        )
    if "clarify" == turn.get("stop"):
        checks["no_guess"] = not any("可退 " + price in answer for _, price in case["items"])
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "route": trace["route"],
        "tools": actions,
        "stop": agent.get("stop", result["status"]),
        "answer": answer,
        "ms": trace["latency_ms"],
        "decisions": trace.get("decisions", []),
        "tokens": trace["tokens"],
        "steps": trace.get("choices", []),
        "model_calls": len(trace.get("decisions", [])),
    }


def evaluate(client, case):
    prepare(case)
    before = business_state()
    turns = []
    with inject(case.get("fault")):
        for turn in case["turns"]:
            body = {"session_id": "holdout", "query": turn["query"]}
            # 与工作台相同，简单单商品问题可从商品选择框传入用户已点选的完整名称。
            if (
                case["group"] == "simple"
                and len(case["items"]) == 1
                and case["items"][0][0] in body["query"]
            ):
                body["target_sku_name"] = case["items"][0][0]
            response = client.post("/sales/chat", headers=auth(1), json=body)
            if business_state() != before:
                raise RuntimeError("业务表发生意外改变，停止评测")
            response.raise_for_status()
            result = response.json()
            trace = read_trace(result["request_id"])
            turns.append(grade(case, turn, result, trace))
    return {
        "id": case["id"],
        "group": case["group"],
        "pass": all(t["pass"] for t in turns),
        "turns": turns,
    }
