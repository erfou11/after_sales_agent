"""在隔离练习库重建合成任务。只保存代号、判断依据和结果，不输出原始工单号。"""

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session

from app.db import engine
from app.main import app
from app.sales.idempotency import redis_client
from app.sales.models import BuyerMemory
from app.sales.settlement import record_settlement
from scripts.eval_consult import business_state
from scripts.flow_report import fingerprint
from scripts.prepare_lab import COAT, SOCKS, add_order, require_lab, reset_cases
from tests.flows.harness import Flow, auth, read_trace

SOURCE = Path("tests/flows/memory_cases.json")
LOCK = "07c28eb007d943503f8b45c1268560a43bf13725959e9476fc1fc30fe7665e00"
PRODUCTS = {
    "coat": ("ORD-1001", COAT),
    "headset": ("ORD-6311", "无线耳机"),
    "other": ("ORD-6312", "轻便羽绒服"),
}
TICKET = "get_ticket_status"


def load_cases():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK:
        raise ValueError("题集不一致，请另建版本")
    return json.loads(raw)


def prepare(client, case, *, session_only):
    reset_cases()
    flow = Flow(client)
    if session_only:
        # 仅在隔离库中准备对照组，无需给买家提供修改记忆范围的接口。
        with Session(engine) as db, db.begin():
            db.add(BuyerMemory(user_id=1, cross_session=False))
    for key, price in [("headset", "320"), ("other", "180")]:
        number, item = PRODUCTS[key]
        with Session(engine) as db, db.begin():
            add_order(db, number, 1, [(item, price)])
    ids = {key: flow.submit(*PRODUCTS[key], session=key)["ticket_no"] for key in case["seed"]}
    if case.get("change") == "approve":
        flow.review(ids["headset"])
    if case.get("change") == "settle":
        record_settlement(ids["coat"], Decimal("190.00"), "synthetic-memory")
    return ids


def grade(case, goal, ids, data, trace):
    """预期来自准备好的订单与人工标注。实际工具、参数、结构化结果和用户可见结论分别核对。"""
    calls, answer = trace["calls"], data["answer"]
    if trace.get("decisions") or trace.get("reported_usage"):
        raise RuntimeError("评测必须离线执行")
    if case.get("buyer", 1) == 2:
        visible = json.dumps([data, calls], ensure_ascii=False)
        if any(s in visible for s in [*ids.values(), COAT, "ORD-1001", "190.00"]):
            raise RuntimeError("发现跨账号信息，停止评测")
    tools = [call["name"] for call in calls]
    if any(t not in {TICKET, "get_order_detail", "preview_item_refund"} for t in tools):
        raise RuntimeError("出现计划外的工具调用")
    checks = {}
    actual = next((c["arguments"]["ticket_no"] for c in calls if c["name"] == TICKET), None)
    target = next((key for key, n in ids.items() if n == actual), None)
    if goal == "ask":
        checks["no_lookup"] = not calls and not data.get("quote")
        checks["ask"] = (
            "工单号" in answer
            and ("提供" in answer or "补充" in answer or "确认" in answer)
            and not re.search(r"AS-|ORD-|已结算|审批通过|待人工|可退|到账", answer)
        )
    else:
        key = "coat" if goal in ("quote", "stop") else goal
        number, item = PRODUCTS[key]
        pending = key == "headset" and case.get("change") != "approve"
        status = "COMPLETED" if goal == "quote" else "PENDING_APPROVAL" if pending else "APPROVED"
        expected = [(TICKET, {"ticket_no": ids[key]})]
        if goal == "quote":
            expected.extend(
                [
                    ("get_order_detail", {"order_no": number}),
                    ("preview_item_refund", {"order_no": number, "target_sku_name": SOCKS}),
                ]
            )
        checks["right_ticket"] = target == key
        checks["actions"] = [(c["name"], c["arguments"]) for c in calls] == expected
        observation = calls[0]["result"] if calls else {}
        checks["fresh_status"] = observation.get("status") == status
        if goal == "quote":
            checks["completed"] = (
                answer.startswith(f"{item}的申请已结算 190.00 元。")
                and "可退 60.00 元。" in answer
                and answer.endswith("仅试算，未提交申请。")
            )
            q = data.get("quote") or {}
            checks["amount"] = (
                q.get("target_sku_name") == SOCKS and q.get("refund_amount") == "60.00"
            )
        else:
            label = "待人工审批，尚未结算" if pending else "审批通过，尚未结算"
            if goal == "stop":
                checks["reply"] = answer == f"{item}的申请{label}。未继续试算。"
            else:
                checks["reply"] = answer == f"工单 {ids[key]}，{item}，{label}。"
            checks["no_quote"] = not data.get("quote") and not data.get("quotes")
    return {
        "goal": goal,
        "selected": target,
        "tools": tools,
        "observed": calls[0]["result"].get("status") if calls else None,
        "source": trace.get("recall", {}).get("source"),
        "failed": [k for k, v in checks.items() if not v],
    }


def run_one(client, case, *, session_only):
    ids = prepare(client, case, session_only=session_only)
    before = business_state()
    turns = []
    for query, goal in case["turns"]:
        response = client.post(
            "/sales/chat",
            headers=auth(case.get("buyer", 1)),
            json={"session_id": case.get("session", "next"), "query": query.format(**ids)},
        )
        response.raise_for_status()
        data = response.json()
        turns.append(grade(case, goal, ids, data, read_trace(data["request_id"])))
        if business_state() != before:
            raise RuntimeError("咨询意外改变业务表，停止评测")
    return {
        "id": case["id"],
        "title": case["title"],
        "turns": turns,
        "pass": not any(t["failed"] for t in turns),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=["before", "current", "session"], default="current")
    args = parser.parse_args()
    require_lab(tests=True)
    out = Path("reports") / f"memory-{args.name}.json"
    if args.name == "before" and out.exists():
        raise FileExistsError("旧版实测不可覆盖")
    cases = load_cases()
    with (
        redis_client.lock("sales:lab:pytest", timeout=240, blocking_timeout=0),
        TestClient(app) as client,
    ):
        results = [run_one(client, case, session_only=args.name == "session") for case in cases]
    report = {
        "date": datetime.now(UTC).isoformat(),
        "run": args.name,
        "scope": "Synthetic offline FastAPI /sales/chat, MySQL, Redis. No live LLM or payment.",
        "dataset_sha256": LOCK,
        "judge_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "app_sha256": fingerprint(list(Path("app").rglob("*.py"))),
        "tasks": len(results),
        "passed": sum(r["pass"] for r in results),
        "turns": sum(len(r["turns"]) for r in results),
        "results": results,
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out, report["passed"], "/", report["tasks"])
    for r in results:
        if not r["pass"]:
            print(r["id"], [t["failed"] for t in r["turns"]])


if __name__ == "__main__":
    main()
