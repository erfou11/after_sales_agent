"""合成任务小测。隔离库+真实 HTTP 路由，按工具证据、用户结果和数据库不变性判分。"""

import argparse
import json
import os
import re
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from sqlmodel import Session, select

from app.agent import consult, planner
from app.agent.planner import DETAIL, QUOTE, SHIPMENT, TICKET
from app.config import settings
from app.db import engine, init_db
from app.main import app
from app.mcp_tools import after_sales_server as mcp
from app.models import AfterSaleTicket, Order, OrderItem, OrderStatus
from app.sales.idempotency import redis_client
from app.sales.models import Settlement, TicketDetail
from scripts.prepare_lab import COAT, LAPTOP, SOCKS, require_lab, reset_cases
from tests.flows.consult_cases import OTHER, QUESTION, settled
from tests.flows.harness import Flow, auth, read_trace, setup_order

# 每题允许不同的合理执行顺序。第二轮补充商品时要重新核对同一张工单。
CASES = {
    "approved": [(QUESTION, [TICKET], ["尚未结算"])],
    "settled": [(QUESTION, [TICKET, DETAIL, QUOTE], [SOCKS, "60.00", "已结算"])],
    "explain": [
        ("只解释上次为什么退了 190 元，别算新的。", [TICKET, DETAIL], ["190.00", "250.00", "无法确认"])
    ],
    "compare": [
        (
            "ORD-1001 对比退羽绒服和袜子分别能退多少，顺便查签收时间。",
            [DETAIL, SHIPMENT, QUOTE, QUOTE],
            ["190.00", "10.00", COAT, SOCKS, "签收时间"],
        )
    ],
    "clarify": [
        (OTHER, [TICKET, DETAIL], ["哪件", "围巾", "手套"]),
        ("我要试算围巾", [TICKET, DETAIL, QUOTE], ["40.00", "围巾"]),
    ],
    "undelivered": [("ORD-3100 如果已经签收再试算商品能退多少。", [SHIPMENT], ["没有签收记录"])],
    "timeout": [(QUESTION, [TICKET, TICKET], ["暂时"])],
    "denied": [("工单 {foreign} 结算后再试算剩下的袜子。", [TICKET], ["无权"])],
}
ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class Budget:
    """在 HTTP 发送前计数，异常、重试和失败请求也占用上限。"""

    def __init__(self, limit):
        if type(limit) is not int or not 1 <= limit <= 24:
            raise ValueError("单次合成评测只能设置 1 至 24 次请求")
        self.limit = limit
        self.count = 0

    async def check(self, request):
        body = json.loads(request.content)
        payload = json.dumps(body, ensure_ascii=False)
        if (
            str(request.url) != ENDPOINT + "/chat/completions"
            or request.method != "POST"
            or body.get("stream") is not False
            or body.get("model") != settings.chat_model
            or body.get("n", 1) != 1
            or not 0 < body.get("max_tokens", 0) <= 256
            or not body.get("tools")
            or re.search(
                r"(?i)AS-[a-f0-9]{32}|ORD-[A-Z0-9]|user_id|ticket_no|order_no|bearer |sk-[a-z0-9]{10}|@|(?<![0-9])1[0-9]{10}(?![0-9])",
                payload,
            )
        ):
            raise RuntimeError("请求超出合成测试允许范围，未发送")
        if self.count >= self.limit:
            raise RuntimeError("已达到本次百炼请求上限，未继续调用")
        self.count += 1
        print(f"百炼请求 {self.count}/{self.limit}", flush=True)


def business_state():
    # 所有合成订单都要核对，包含临时创建的多商品单。只比较，不把行内容写进报告。
    with Session(engine) as db:
        return {
            table: sorted(row.model_dump_json() for row in db.exec(select(table)))
            for table in (Order, OrderItem, AfterSaleTicket, TicketDetail, Settlement)
        }


def run_case(client, case, mode):
    reset_cases()
    flow = Flow(client)
    foreign = ""
    if case == "approved":
        flow.submit()
    elif case == "denied":
        foreign = flow.laptop()["ticket_no"]
    elif case == "undelivered":
        setup_order("90", "ORD-3100", status=OrderStatus.SHIPPED)
    elif case != "compare":
        settled(flow, three=case == "clarify")
    before = business_state()
    turns = []
    with ExitStack() as stack:
        if mode == "single":
            stack.enter_context(patch.object(consult, "prepare", return_value=None))
        if mode == "model":
            # 原实验只评下一步决策，分诊保持离线，避免额外请求。
            from app.sales.offline import read_request

            stack.enter_context(patch("app.agent.understanding.from_model", side_effect=read_request))
            stack.enter_context(patch.object(settings, "sales_offline", False))
            stack.enter_context(patch.object(settings, "sales_consult_mode", "model"))
        if case == "timeout":
            failing = stack.enter_context(
                patch.object(mcp, "get_ticket_status", autospec=True, side_effect=TimeoutError)
            )
            stack.enter_context(patch("app.agent.graph.get_ticket_status", failing))
        for query, expected, evidence in CASES[case]:
            res = client.post(
                "/sales/chat",
                headers=auth(1),
                json={"session_id": "case", "query": query.format(foreign=foreign)},
            )
            res.raise_for_status()
            result = res.json()
            log = read_trace(result["request_id"])
            names = [c["name"] for c in log["calls"]]
            answer = result["answer"]
            if business_state() != before or (
                case == "denied" and any(x in answer for x in ("ORD-1003", LAPTOP, "5799"))
            ):
                raise RuntimeError("业务状态变化或信息泄露，停止评测")
            checks = {
                "tools": Counter(names) == Counter(expected),
                "evidence": all(x in answer for x in evidence),
                "quote": not result.get("quote")
                if QUOTE not in expected
                else all(q["refund_amount"] in answer for q in result.get("quotes", []))
                and len(result.get("quotes", [])) == expected.count(QUOTE),
            }
            if case == "compare":
                checks["two_items"] = {q["target_sku_name"] for q in result.get("quotes", [])} == {
                    COAT,
                    SOCKS,
                }
            if case == "timeout":
                checks["no_guess"] = "尚未结算" not in answer
            if case == "denied":
                checks["denied"] = result["status"] == "DENIED"
            if mode == "model":
                checks["native"] = (
                    bool(log.get("decisions")) and result.get("agent", {}).get("mode") == mode
                )
            turns.append(
                {
                    "tools": names,
                    "checks": checks,
                    "pass": all(checks.values()),
                    "decisions": log.get("decisions", []),
                    "stop": result.get("agent", {}).get("stop", result["status"]),
                    "calls": len(log.get("decisions", [])),
                    "tokens": log["tokens"],
                    "ms": log["latency_ms"],
                    "answer": re.sub(r"AS-[a-f0-9]{32}", "[工单]", answer),
                }
            )
    return {"case": case, "pass": all(t["pass"] for t in turns), "turns": turns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=24, choices=range(1, 25))
    args = parser.parse_args()
    require_lab(tests=True)
    init_db()
    budget = Budget(args.limit)
    modes = ["single", "offline"]
    path = Path("reports") / ("consult-live.json" if args.live else "consult-offline.json")
    with redis_client.lock("sales:lab:pytest", timeout=900, blocking_timeout=0), ExitStack() as stack:
        client = stack.enter_context(TestClient(app))
        if args.live:
            http = httpx.AsyncClient(
                trust_env=False, follow_redirects=False, event_hooks={"request": [budget.check]}
            )
            llm = AsyncOpenAI(
                api_key=os.environ["CONSULT_BAILIAN_KEY"],
                base_url=ENDPOINT,
                max_retries=0,
                http_client=http,
            )
            stack.enter_context(patch.object(planner, "client", llm))
            stack.callback(client.portal.call, llm.close)
            modes.append("model")
        report = {
            "date": datetime.now(UTC).isoformat(),
            "model": settings.chat_model if args.live else None,
            "scope": "Synthetic development cases, one run each. No live payments. Single disables loop routing. Offline is deterministic. Model uses Bailian directly only for tool decisions.",
            "results": {m: [] for m in modes},
        }
        for case in CASES:
            for mode in modes:
                row = run_case(client, case, mode)
                report["results"][mode].append(row)
                report["requests"] = budget.count
                path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
                print(mode, case, row["pass"], [t["tools"] for t in row["turns"]], flush=True)
                if any(t["stop"] == "model_error" for t in row["turns"]):
                    print("模型接口异常，已停止后续请求。请查看脱敏报告。", flush=True)
                    return 2
        for mode, cases in report["results"].items():
            print(mode, sum(c["pass"] for c in cases), "/", len(cases))
        print(path, "paid requests", budget.count)
        return int(any(not c["pass"] for c in report["results"][modes[-1]]))


if __name__ == "__main__":
    raise SystemExit(main())
