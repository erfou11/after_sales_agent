"""仅为已锁定的合成评测提供直连传输。总额度写入持久记账文件，不随容器重启归零。"""

import json
import os
import re
from pathlib import Path

import httpx

from app.agent.planner import DESCRIPTIONS, SYSTEM
from app.config import settings
from app.sales.memory import check_pairs
from scripts.consult_local import validate
from scripts.eval_consult import ENDPOINT

LEDGER = Path("reports/consult-comparison.calls")


def check_request(request):
    if str(request.url) != ENDPOINT + "/chat/completions" or request.method != "POST":
        raise ValueError("仅允许项目指定的百炼对话接口")
    body = json.loads(request.content)
    validate(body, settings.chat_model)
    history = body["messages"]
    if not (
        2 <= len(history) <= 10
        and history[0]["role"] == "system"
        and history[0]["content"].startswith(SYSTEM)
        and history[1]["role"] == "user"
        and re.match(r"有(?:订单|工单)线索", history[1]["content"])
        and all(t["function"]["name"] in DESCRIPTIONS for t in body["tools"])
    ):
        raise ValueError("请求不属于售后合成题")
    check_pairs(history)
    for i, m in enumerate(history[2:]):
        if i % 2 == 0:
            calls = m.get("tool_calls", [])
            if (
                m["role"] != "assistant"
                or m.get("content")
                or len(calls) != 1
                or calls[0]["function"]["name"] not in DESCRIPTIONS
            ):
                raise ValueError("只允许返回本地记录的单步调用")
        elif m["role"] != "tool" or not set(json.loads(m["content"])) <= {
            "status",
            "approved_amount",
            "target_sku_name",
            "available",
            "matched",
            "discount_amount",
            "unit_price",
            "delivered_at",
            "refund_amount",
            "rule_applied",
            "topic",
            "doc_id",
            "evidence",
            "threshold",
            "error",
        }:
            raise ValueError("工具返回含未批准字段")


class LimitedTransport(httpx.AsyncBaseTransport):
    """请求真正离开容器之前计数，断线、超时和被服务端拒绝均不返还次数。"""

    def __init__(self, limit, *, ledger=LEDGER, inner=None):
        if type(limit) is not int or not 1 <= limit <= 312:
            raise ValueError("总请求上限应在 1 至 312 之间")
        self.limit = limit
        self.ledger = ledger
        self.sent = self.received = 0
        self.error = None
        self.http = inner or httpx.AsyncHTTPTransport(trust_env=False, retries=0)

    @property
    def used(self):
        return self.ledger.stat().st_size if self.ledger.exists() else 0

    def reserve(self):
        # Linux 隔离容器和 macOS 均使用文件锁。日志仅含每次请求对应的一个点。
        import fcntl

        with self.ledger.open("ab", buffering=0) as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if os.fstat(f.fileno()).st_size >= self.limit:
                raise RuntimeError("已用完请求额度，未发出新请求")
            if f.write(b".") != 1:
                raise RuntimeError("额度记账未成功，未发出新请求")
            os.fsync(f.fileno())

    async def handle_async_request(self, request):
        try:
            check_request(request)
            self.reserve()
            self.sent += 1
            response = await self.http.handle_async_request(request)
            self.received += 1
            if response.status_code >= 400:
                self.error = f"HTTP {response.status_code}"
            return response
        except BaseException as exc:
            self.error = type(exc).__name__
            raise

    async def aclose(self):
        await self.http.aclose()
