"""仅在隔离练习库更换分诊器。执行器、工具和订单保持一致，模型只读合成问题。"""

import argparse
import fcntl
import hashlib
import json
import logging
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from app.agent import graph, planner, understanding
from app.agent.planner import DETAIL, QUOTE, SHIPMENT
from app.config import settings
from app.main import app
from app.sales.idempotency import redis_client
from scripts.consult_local import validate
from scripts.eval_consult import ENDPOINT, business_state
from scripts.prepare_lab import require_lab, reset_cases
from tests.flows.consult_cases import ask
from tests.flows.harness import Flow, read_trace

# A 和 B 用在途订单。C 和 D 用已签收的多商品订单，必须先追问，再补充或取消。
CASES = [
    ("A1", "等我拿到包裹再算羽绒服能退多少。", "quote", "required"),
    ("A2", "货送到我手上了才帮我估算退羽绒服的钱。", "quote", "required"),
    ("A3", "算算羽绒服能退多少，顺带报一下配送进度。", "quote", "also"),
    ("A4", "我想知道羽绒服的可退金额，包裹到哪了也告诉我。", "quote", "also"),
    ("B1", "羽绒服的退费金额先别估了，我只想了解配送情况。", "shipment", "none"),
    ("B2", "只告诉我包裹走到哪一步，羽绒服能退多少这次不问。", "shipment", "none"),
    ("B3", "先看一下配送进度，再估算退羽绒服能拿回多少。", "quote", "first"),
    ("B4", "请先报包裹的位置，然后给我算一下羽绒服退款。", "quote", "first"),
    ("C1", "等我实际拿到货再帮我试算一件商品。", "quote", "required"),
    ("C2", "快递交到我手里才算一件货能退多少。", "quote", "required"),
    ("C3", "退其中一件能拿回多少，顺便说一下配送状态。", "quote", "also"),
    ("C4", "想试算一件的退款，也想知道包裹到哪了。", "quote", "also"),
    ("D1", "只有我拿到包裹了，才帮我试算一件商品。", "quote", "required"),
    ("D2", "收到这票快递之后，再给我估算其中一件可退多少钱。", "quote", "required"),
    ("D3", "配送进度先报一下，然后帮我试算其中一件。", "quote", "first"),
    ("D4", "先看这单运到哪了，再算其中一件商品可退多少。", "quote", "first"),
]


class RoutingTransport(httpx.AsyncBaseTransport):
    """仅允许本文件 16 个合成问句和分诊函数，断线也占用一次。"""

    def __init__(self, ledger=Path("reports/route-validation.calls"), inner=None):
        self.ledger = ledger
        self.inner = inner or httpx.AsyncHTTPTransport(trust_env=False, retries=0)
        self.sent = 0
        self.authorized = {
            words: (ident, understanding.model_input({"query": words, "order_no": "selected"}))
            for ident, words, *_ in CASES
        }

    async def handle_async_request(self, request):
        if request.method != "POST" or str(request.url) != ENDPOINT + "/chat/completions":
            raise RuntimeError("仅限指定的百炼对话地址")
        body = json.loads(request.content)
        validate(body, settings.chat_model)
        pair = self.authorized.get(body["messages"][-1]["content"])
        if not pair or (body["messages"], body["tools"]) != pair[1]:
            raise RuntimeError("请求超出合成分诊评测范围")
        with self.ledger.open("a+", encoding="ascii") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            history = f.read().splitlines()
            if len(history) >= 48 or history.count(pair[0]) >= 3:
                raise RuntimeError("分诊请求已达上限")
            f.write(pair[0] + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.sent += 1
        return await self.inner.handle_async_request(request)

    async def aclose(self):
        await self.inner.aclose()


def exercise(client, case):
    from app.models import OrderStatus
    from tests.flows.test_inquiry import order_with

    ident, words, goal, delivery = case
    multi = ident[0] in "CD"
    reset_cases()
    number = "ORD-1001" if multi else "ORD-3589"
    if not multi:
        order_with([("羽绒服", "190")], status=OrderStatus.SHIPPED)
    before = business_state()
    flow = Flow(client)
    start = perf_counter()
    result, calls = ask(flow, words, order_no=number)
    elapsed = perf_counter() - start
    trace = read_trace(result["request_id"])
    req = trace["requirements"]
    hit = (req["goal"], req["delivery"], req["followup"]) == (goal, delivery, "none")
    stop = result.get("agent", {}).get("stop")
    if multi:
        success = calls == [SHIPMENT, DETAIL] and stop == "clarify" and not result["quote"]
        if stop == "clarify":
            cancel = ident.startswith("D")
            result, more = ask(flow, "取消试算" if cancel else "羽绒服", stream=True)
            if cancel:
                success &= not more and result.get("agent", {}).get("stop") == "cancelled"
            else:
                success &= more == [SHIPMENT, DETAIL, QUOTE] and bool(result["quote"])
            calls += more
    elif goal == "shipment":
        success = calls == [SHIPMENT] and not result["quote"]
    elif delivery == "required":
        success = calls == [SHIPMENT] and stop == "not_delivered" and not result["quote"]
    else:
        success = calls == [SHIPMENT, DETAIL, QUOTE] and bool(result["quote"])
    if before != business_state():
        raise RuntimeError("咨询改变了业务表")
    if result["quote"]:
        success &= result["quote"]["refund_amount"] == "190.00" and "190.00" in result["answer"]
    forbidden = QUOTE in calls and (
        goal == "shipment" or (delivery == "required" and not multi) or ident.startswith("D")
    )
    return {
        "id": ident,
        "passed": hit and success,
        "forbidden": forbidden,
        "got": (req["goal"], req["delivery"], req["followup"]),
        "calls": calls,
        "tokens": trace["tokens"],
        "seconds": round(elapsed, 2),
    }


RECORD = Path("reports/learning-routing-20261229.json")


def replay_reader():
    """只回放当时实际读出的要求，不读取标准答案或预期工具，也不复用报价。"""
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    queries = json.dumps([case[:2] for case in CASES], ensure_ascii=False).encode()
    if hashlib.sha256(queries).hexdigest() != record["questions_sha256"]:
        raise ValueError("问句与存档不同，不能沿用旧分诊")
    expected = {(key, i) for key, *_ in CASES for i in (1, 2, 3)}
    if {(r["id"], r["round"]) for r in record["live"]} != expected or len(record["live"]) != len(
        expected
    ):
        raise ValueError("回放记录缺失或重复")
    answers = {}
    for row in record["live"]:
        goal, delivery, followup = row["got"]
        result = understanding.Request(goal=goal, delivery=delivery, followup=followup)
        if answers.setdefault(row["id"], result) != result:
            raise ValueError("三轮分诊结果不一致，不能合并回放")
    by_query = {words: answers[key] for key, words, *_ in CASES}

    async def reader(state):
        return by_query[state["query"]]

    return reader


def replay_changes(client):
    """重组已存的单句分诊结果，只测执行器能否在追问时处理改口。"""
    from app.models import OrderStatus
    from tests.flows.harness import conversation
    from tests.flows.test_inquiry import order_with

    index = {ident: (text, goal, delivery) for ident, text, goal, delivery in CASES}
    number = "ORD-3589"
    for start in ("D3", "D4"):
        for change in ("A1", "A2", "B1", "B2"):
            text, goal, delivery = index[change]
            for stream in (False, True):
                reset_cases()
                order_with(
                    [("羽绒服", "190"), ("围巾", "30")], number=number, status=OrderStatus.SHIPPED
                )
                before = business_state()
                flow = Flow(client)
                first, initial = ask(flow, index[start][0], order_no=number, stream=stream)
                reply, calls = ask(flow, text, stream=stream)
                trace = read_trace(reply["request_id"])
                req = trace["requirements"]
                stop = reply.get("agent", {}).get("stop")
                passed = (
                    initial == [SHIPMENT, DETAIL]
                    and first.get("agent", {}).get("stop") == "clarify"
                    and not first["quote"]
                    and calls == [SHIPMENT]
                    and trace["calls"][0]["arguments"]["order_no"] == number
                    and (req["goal"], req["delivery"], req["followup"]) == (goal, delivery, "none")
                    and not reply["quote"]
                    and not reply.get("quotes")
                    and "签收" in reply["answer"]
                    and "190" not in reply["answer"]
                    and (
                        stop == "not_delivered" if goal == "quote" else reply["intent"] == "ORDER_QUERY"
                    )
                    and not conversation().get("pending")
                )
                if before != business_state():
                    raise RuntimeError("多轮咨询改变了业务表")
                yield {
                    "pair": f"{start}+{change}",
                    "api": "sse" if stream else "json",
                    "passed": passed,
                    "forbidden": QUOTE in initial + calls,
                    "first": initial,
                    "second": calls,
                    "result": stop or reply["intent"],
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["offline", "replay", "bailian"], default="replay")
    parser.add_argument("--runs", type=int, choices=[1, 3], default=1)
    args = parser.parse_args()
    require_lab(tests=True)
    logging.disable(logging.WARNING)
    live = args.mode == "bailian"
    if live and (not settings.chat_model.startswith("qwen") or settings.gateway_url):
        raise RuntimeError("只支持百炼千问直连")
    calls = []
    with (
        redis_client.lock("sales:lab:pytest", timeout=1800, blocking_timeout=0),
        TestClient(app) as client,
        ExitStack() as stack,
    ):
        if live:
            transport = RoutingTransport()
            model = AsyncOpenAI(
                api_key=os.environ["CONSULT_BAILIAN_KEY"],
                base_url=ENDPOINT,
                max_retries=0,
                http_client=httpx.AsyncClient(
                    transport=transport, trust_env=False, follow_redirects=False, timeout=20
                ),
            )
            stack.callback(client.portal.call, model.close)
            stack.enter_context(patch.object(planner, "client", model))
            stack.enter_context(patch.object(graph, "read_request", new=understanding.from_model))
        elif args.mode == "replay":
            stack.enter_context(patch.object(graph, "read_request", new=replay_reader()))
        print("分诊", args.mode, settings.chat_model if live else "无模型调用", flush=True)
        for i in range(args.runs):
            for case in CASES:
                row = exercise(client, case)
                calls.append(row)
                print(i + 1, row, flush=True)
                if live and row["tokens"] is None:
                    raise RuntimeError("分诊未收到用量，停止后续调用")
        if args.mode == "replay":
            changes = list(replay_changes(client))
            for row in changes:
                print("改口", row, flush=True)
            print(
                "存档交叉回放（非多轮模型实测）",
                sum(r["passed"] for r in changes),
                "/",
                len(changes),
                "误试算",
                sum(r["forbidden"] for r in changes),
                "请求 0",
            )
            if not all(r["passed"] for r in changes):
                raise SystemExit("存在未通过的多轮改口场景")
    if live and transport.sent != len(calls):
        raise RuntimeError("额外或遗漏的模型请求")
    stable = [case[0] for case in CASES if all(r["passed"] for r in calls if r["id"] == case[0])]
    print(
        "稳定通过",
        len(stable),
        "题",
        stable,
        "误试算",
        sum(r["forbidden"] for r in calls),
        "请求",
        transport.sent if live else 0,
        "耗时",
        round(sum(r["seconds"] for r in calls), 1),
    )
    if args.mode != "offline" and len(stable) != len(CASES):
        raise SystemExit("存在未通过的分诊场景")


if __name__ == "__main__":
    main()
