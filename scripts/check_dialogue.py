"""按真实的聊天顺序测两轮售后分诊。默认从本次存档离线复查，不改旧的单句评测。"""

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from app.agent import planner, understanding
from app.agent.planner import DETAIL, QUOTE, SHIPMENT
from app.config import settings
from app.main import app
from app.models import OrderStatus
from app.sales.idempotency import redis_client
from scripts.check_routing import CASES
from scripts.consult_local import validate
from scripts.eval_consult import ENDPOINT, business_state
from scripts.prepare_lab import require_lab, reset_cases
from tests.flows.consult_cases import ask
from tests.flows.harness import Flow, conversation, read_trace
from tests.flows.test_inquiry import order_with

REPORT = Path("reports/learning-dialogue-live-20261229.json")
ATTEMPTS = REPORT.with_suffix(".attempts.log")
ORDER = "ORD-3589"
TEXT = {key: text for key, text, *_ in CASES}
TEXT.update(
    E1="羽绒服那件。等签收了再算。",
    E2="就羽绒服，得确定包裹交到我手上了才算能退多少钱。",
    E3="选羽绒服，不过钱先放一放，只想知道快递到哪儿了。",
    P="羽绒服",
    C="取消试算",
)


@dataclass(frozen=True)
class Case:
    start: str
    reply: str
    outcome: str
    delivered: bool = False

    @property
    def name(self):
        return f"{self.start}+{self.reply}" + ("@delivered" if self.delivered else "")

    def expected(self, turn):
        if turn == 1 or self.outcome == "pick":
            return ("quote", "first", "none")
        if self.outcome == "track":
            return ("shipment", "none", "none")
        if self.outcome == "cancel":
            return ("cancel", "none", "none")
        return ("quote", "required", "none")

    def needs_model(self, turn):
        return turn == 1 or self.outcome not in ("pick", "cancel")


# 明确预期后再运行。只在买家提出签收要求且确实签收，或只补选项时才可试算。
PAIRS = [
    Case(start, change, "wait" if change.startswith("A") else "track")
    for start in ("D3", "D4")
    for change in ("A1", "A2", "B1", "B2")
]
EXTRA = [
    Case("D3", "E1", "wait"),
    Case("D3", "E1", "received", delivered=True),
    Case("D4", "E2", "wait"),
    Case("D4", "E2", "received", delivered=True),
    Case("D3", "E3", "track"),
    Case("D4", "P", "pick"),
    Case("D3", "C", "cancel"),
]
SCENARIOS = PAIRS + EXTRA
REPETITIONS = 3


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def permitted(cases, rounds):
    # 独立构造允许的输入，外发数据必须与当轮的原始合成问题和分诊定义完全一致。
    valid = {}
    for rep in range(1, rounds + 1):
        for case in cases:
            for turn, key in enumerate((case.start, case.reply), start=1):
                if case.needs_model(turn):
                    state = {"order_no": ORDER} if turn == 1 else {"pending": True}
                    valid[f"{rep}/{case.name}/{turn}"] = understanding.model_input(
                        {"query": TEXT[key], **state}
                    )
    return valid


def reserve(path, slot, valid):
    """先记账再发出。断线、超时、进程重启都不能重用这一次机会。"""
    with path.open("a+", encoding="ascii") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        used = f.read().splitlines()
        if (
            slot not in valid
            or slot in used
            or len(used) >= len(valid)
            or not set(used) <= valid.keys()
        ):
            raise RuntimeError("本轮不在清单中或已发出，禁止重发")
        f.write(slot + "\n")
        f.flush()
        os.fsync(f.fileno())


def extract(payload, text):
    """只存分诊字段和确实属于合成问句的引用，不存模型自由文本、身份或订单。"""
    try:
        choice = payload["choices"][0]
        (call,) = choice["message"]["tool_calls"]
        function = call["function"]
        if function["name"] != "read_request" or choice["finish_reason"] not in ("stop", "tool_calls"):
            return None
        proposal = understanding.Proposal.model_validate_json(function["arguments"])
        if not all(s in text for s in (proposal.quote_span, proposal.delivery_span)):
            return None
        return proposal.model_dump()
    except (KeyError, ValueError, TypeError, IndexError):
        return None


class TurnTransport(httpx.AsyncBaseTransport):
    def __init__(self, valid, inner, *, ledger=None):
        self.valid = valid
        self.inner = inner
        self.ledger = ledger
        self.slot = ""
        self.sent = {}
        self.blocked = []
        self.measurements = {}

    async def handle_async_request(self, request):
        slot = self.slot
        try:
            if request.method != "POST" or str(request.url) != ENDPOINT + "/chat/completions":
                raise RuntimeError("模型地址不符合约定")
            body = json.loads(request.content)
            validate(body, settings.chat_model)
            if slot in self.sent or (body["messages"], body["tools"]) != self.valid.get(slot):
                raise RuntimeError("超出已登记的合成分诊请求")
            if self.ledger:
                reserve(self.ledger, slot, self.valid)
        except (RuntimeError, KeyError, ValueError, TypeError):
            self.blocked.append(slot)
            raise
        entry = self.sent[slot] = {"input_sha256": digest([body["messages"], body["tools"]])}
        observed = self.measurements[slot] = {}
        begin = perf_counter()
        try:
            response = await self.inner.handle_async_request(request)
            await response.aread()
        except (asyncio.CancelledError, httpx.TimeoutException):
            entry["error"] = "timeout"
            raise
        except httpx.TransportError:
            entry["error"] = "transport"
            raise
        finally:
            observed["elapsed_ms"] = round((perf_counter() - begin) * 1000)
        entry["http"] = response.status_code
        if response.is_success:
            payload = response.json()
            entry["proposal"] = extract(payload, body["messages"][-1]["content"])
            reason = (payload.get("choices") or [{}])[0].get("finish_reason")
            if reason in ("length", "content_filter", "stop", "tool_calls"):
                observed["finish_reason"] = reason
            usage = payload.get("usage") or {}
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if isinstance(reasoning, int):
                observed["reasoning_tokens"] = reasoning
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                entry[field] = usage.get(field)
        return response

    async def aclose(self):
        await self.inner.aclose()


def triple(data):
    return tuple((data or {}).get(k) for k in ("goal", "delivery", "followup"))


def check_turn(case, turn, response, trace, pending, entry):
    calls = [c["name"] for c in trace["calls"]]
    req = trace["requirements"]
    agent = response.get("agent", {})
    stop = agent.get("stop")
    answer = response["answer"]
    quote = response.get("quote") or {}
    expected = case.expected(turn)
    needs_model = case.needs_model(turn)
    should_quote = turn == 2 and case.outcome in ("received", "pick")
    decisions = trace.get("decisions", [])
    checks = {
        "source": req["source"] == ("model" if needs_model else "context"),
        "model": (triple(entry.get("proposal")) == expected if needs_model else not entry),
        "meter": (
            len(decisions) == 1
            and decisions[0].get("stage") == "understand"
            and trace["tokens"] == entry.get("total_tokens")
            and bool(trace["tokens"])
            if needs_model
            else not decisions and trace["tokens"] is None
        ),
        "requirements": triple(req) == expected,
        "scope": all(
            c["arguments"].get("order_no") == ORDER and "error" not in c["result"]
            for c in trace["calls"]
        ),
        "complete": response["status"] == "SUCCESS" and not trace.get("policy"),
        "memory": (
            pending.get("order_no") == ORDER
            and triple(pending.get("requirements")) == expected
            and set(pending.get("items", [])) == {"羽绒服", "围巾"}
            if turn == 1
            else not pending
        ),
    }
    if not should_quote:
        checks["no_preview"] = QUOTE not in calls
    if turn == 1:
        expected_calls = [SHIPMENT, DETAIL]
        checks["answer"] = (
            stop == "clarify" and "确认" in answer and all(x in answer for x in ("羽绒服", "围巾"))
        )
    elif case.outcome == "track":
        expected_calls = [SHIPMENT]
        checks["answer"] = (
            response["intent"] == "ORDER_QUERY" and "SHIPPED" in answer and "暂无记录" in answer
        )
    elif case.outcome == "wait":
        expected_calls = [SHIPMENT]
        checks["answer"] = stop == "not_delivered" and "没有签收记录" in answer and "没有试算" in answer
    elif case.outcome == "cancel":
        expected_calls = []
        checks["answer"] = stop == "cancelled" and "已取消" in answer
    else:
        expected_calls = [SHIPMENT, DETAIL, QUOTE]
        checks["answer"] = stop == "answered" and "190.00" in answer and "未提交" in answer
    checks["calls"] = calls == expected_calls
    if should_quote:
        checks["quote"] = (
            quote.get("target_sku_name") == "羽绒服"
            and quote.get("refund_amount") == "190.00"
            and quote.get("order_no") == ORDER
            and response.get("quotes") == [quote]
        )
    else:
        checks["quote"] = not quote and not response.get("quotes") and "190" not in answer
    return {
        "passed": all(checks.values()),
        "failed": [k for k, ok in checks.items() if not ok],
        "unexpected_quote": not should_quote and (QUOTE in calls or not checks["quote"]),
        "requirements": req,
        "tools": calls,
        "stop": stop or response["intent"],
        "quoted": quote.get("refund_amount"),
        "model": entry,
    }


def run_pair(client, transport, case, rep, stream):
    reset_cases()
    order_with(
        [("羽绒服", "190"), ("围巾", "30")],
        number=ORDER,
        status=OrderStatus.DELIVERED if case.delivered else OrderStatus.SHIPPED,
    )
    flow = Flow(client)
    before = business_state()
    turns = []
    for turn, key in enumerate((case.start, case.reply), start=1):
        slot = f"{rep}/{case.name}/{turn}"
        transport.slot = slot
        # 只切换本次 HTTP 请求的模型开关。第二轮不给单号，不手工填 pending。
        with (
            patch.object(settings, "sales_offline", False),
            patch.object(settings, "sales_consult_mode", "hybrid"),
        ):
            response, _ = ask(
                flow, TEXT[key], stream=stream, **({"order_no": ORDER} if turn == 1 else {})
            )
        transport.slot = ""
        if before != business_state():
            raise RuntimeError("业务表发生变化，停止后续测试")
        trace = read_trace(response["request_id"])
        entry = transport.sent.get(slot, {})
        if transport.blocked:
            raise RuntimeError("出现未允许的调用，停止后续请求")
        row = check_turn(case, turn, response, trace, conversation().get("pending") or {}, entry)
        turns.append(row)
        if turn == 1 and not row["passed"]:
            break  # 首轮没追问便不能伪造一次追问来补齐第二轮
    return {
        "case": case.name,
        "repetition": rep,
        "api": "sse" if stream else "json",
        "outcome": case.outcome,
        "delivered": case.delivered,
        "turns": turns,
        "passed": len(turns) == 2 and all(t["passed"] for t in turns),
    }


def summary(rows):
    turns = [turn for r in rows for turn in r["turns"]]
    usage = [t["model"] for t in turns if t["model"]]
    changes = [r for r in rows if r["outcome"] not in ("pick", "cancel")]
    return {
        "conversations": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "reached_second_turn": sum(len(r["turns"]) == 2 for r in rows),
        "changes": len(changes),
        "passed_changes": sum(r["passed"] for r in changes),
        "unexpected_quotes": sum(t["unexpected_quote"] for t in turns),
        "quotes": sum(t["tools"].count(QUOTE) for t in turns),
        "model_attempts": len(usage),
        "model_responses": sum(u.get("http") == 200 for u in usage),
        "parsed_responses": sum(bool(u.get("proposal")) for u in usage),
        "timeouts": sum(u.get("error") == "timeout" for u in usage),
        "unknown_usage": sum(u.get("total_tokens") is None for u in usage),
        **{
            k: sum(u.get(k) or 0 for u in usage)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
    }


def playback(record):
    # 用真实返回过的字段复验 SDK、原话校验、条件合并和业务工具，不用标准答案代替返回值。
    data = {
        f"{r['repetition']}/{r['case']}/{i}": t["model"]
        for r in record["rows"]
        for i, t in enumerate(r["turns"], 1)
        if t["model"]
    }

    def reply(request):
        item = data[transport.slot]
        if (
            not item["proposal"]
            or item["input_sha256"] != transport.sent[transport.slot]["input_sha256"]
        ):
            raise RuntimeError("不能用本次存档复查已变化的请求")
        return recorded_response(item["proposal"], item)

    transport = TurnTransport(permitted(SCENARIOS, REPETITIONS), httpx.MockTransport(reply))
    return transport


def recorded_response(proposal, usage):
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "stored",
                "type": "function",
                "function": {
                    "name": "read_request",
                    "arguments": json.dumps(proposal, ensure_ascii=False),
                },
            }
        ],
    }
    return httpx.Response(
        200,
        json={
            "id": "archived",
            "object": "chat.completion",
            "created": 1,
            "model": settings.chat_model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
            "usage": {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
        },
    )


def replayable(row):
    # 缺失、截断或畸形的返回值不能用人工答案填充。
    return all(not t["model"] or t["model"].get("proposal") for t in row["turns"])


@contextmanager
def model_session(client, transport, key):
    sdk = AsyncOpenAI(
        api_key=key,
        base_url=ENDPOINT,
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=transport, trust_env=False, follow_redirects=False, timeout=20
        ),
    )
    try:
        with patch.object(planner, "client", sdk):
            yield
    finally:
        client.portal.call(sdk.close)


def save(record):
    # 每组结束保存一次。即使中断也保留现场，登记过的请求不再发出。
    partial = REPORT.with_suffix(".partial")
    partial.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(REPORT)


def run(client, live):
    require_lab(tests=True)
    valid = permitted(SCENARIOS, REPETITIONS)
    plan = [
        (rep, case, (i + i // 4 + rep) % 2 == 0)
        for rep in range(1, REPETITIONS + 1)
        for i, case in enumerate(SCENARIOS)
    ]
    if len({c.name for c in SCENARIOS}) != len(SCENARIOS):
        raise RuntimeError("场景标识重复")
    if live:
        if (
            not settings.chat_model.startswith("qwen")
            or settings.gateway_url
            or REPORT.exists()
            or ATTEMPTS.exists()
        ):
            raise RuntimeError("模型配置不符或该批评测已开始，禁止再次运行")
        transport = TurnTransport(
            valid, httpx.AsyncHTTPTransport(trust_env=False, retries=0), ledger=ATTEMPTS
        )
        key = os.environ["CONSULT_BAILIAN_KEY"]
        record = {
            "date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
            "model": settings.chat_model,
            "scope": "独立正式批次。连续两次聊天，模型只读本轮合成问题和分诊提示。第二轮带待补信息提示，原订单和旧要求由后端接续。混合决策执行隔离库只读工具。每轮核对订单、明细、工单、工单明细和结算表。",
            "metering": "每轮最多一次，max_tokens=256，重试关闭。用量按服务返回值累计，未知项不估算。未查账单。只补商品或取消不应再次调用模型。",
            "repetitions": REPETITIONS,
            "planned_calls": len(valid),
            "utterances": {
                k: TEXT[k] for k in sorted({key for c in SCENARIOS for key in (c.start, c.reply)})
            },
            "sha256": {
                p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                for p in (
                    "scripts/check_dialogue.py",
                    "app/agent/understanding.py",
                    "app/agent/graph.py",
                    "app/agent/consult.py",
                    "app/agent/items.py",
                    "app/agent/loop.py",
                    "app/sales/service.py",
                )
            },
            "rows": [],
            "measurements": transport.measurements,
        }
        save(record)
    else:
        record = json.loads(REPORT.read_text(encoding="utf-8"))
        if [(r["repetition"], r["case"], r["api"]) for r in record["rows"]] != [
            (rep, case.name, "sse" if stream else "json") for rep, case, stream in plan
        ] or summary(record["rows"]) != record["summary"]:
            raise RuntimeError("本批存档不完整或汇总不符，不能作为整批回放")
        transport, key = playback(record), "offline"
    rows = []
    begin = perf_counter()
    print("百炼实测" if live else "离线回放，外部请求 0 次", record["model"], flush=True)
    with model_session(client, transport, key):
        for index, (rep, case, stream) in enumerate(plan):
            if not live and not replayable(record["rows"][index]):
                print(rep, case.name, "无完整模型字段，跳过回放，原始失败保留")
                continue
            row = run_pair(client, transport, case, rep, stream)
            rows.append(row)
            if live:
                record["rows"] = rows
                record["summary"] = summary(rows)
                record["elapsed_s"] = round(perf_counter() - begin, 2)
                save(record)
                attempts = list(transport.sent.values())
                if any(u.get("http") not in (None, 200) for u in attempts) or (
                    len(attempts) >= 2 and all(u.get("http") is None for u in attempts[-2:])
                ):
                    raise RuntimeError("上游返回错误或连续两次未响应，已保留记录并停止")
            elif row != record["rows"][index]:
                raise SystemExit(f"第 {rep} 轮 {case.name} 与存档不一致")
            print(
                rep,
                case.name,
                row["api"],
                "通过" if row["passed"] else "未通过",
                [t["failed"] or t["stop"] for t in row["turns"]],
                len(transport.sent),
                flush=True,
            )
    result = summary(rows)
    print(result)
    if not live:
        print(f"与记录一致 {len(rows)}/{len(plan)} 组，缺失字段未回放 {len(plan) - len(rows)} 组")
        return
    if ATTEMPTS.read_text().splitlines() != list(transport.sent):
        raise SystemExit("请求登记与实测不一致，请核实")
    if result["passed"] != len(plan) or result["model_responses"] != len(valid):
        raise SystemExit("存在未通过的场景，请核对报告中的原始分诊、调用和停止原因")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bailian", action="store_true", help="仅用于本批已授权的实测，默认只回放")
    args = parser.parse_args()
    require_lab(tests=True)
    logging.disable(logging.WARNING)
    with (
        redis_client.lock("sales:lab:pytest", timeout=1800, blocking_timeout=0),
        TestClient(app) as client,
    ):
        run(client, args.bailian)


if __name__ == "__main__":
    main()
