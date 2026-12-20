"""服务端请求号串起工具、审批和恢复。原始鉴权头、工单理由、审批备注不进入追踪记录。"""

import json
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from sqlmodel import Session

from app.db import engine
from app.models import AgentTrace


@dataclass
class Trace:
    user_id: int
    session: str
    query: str
    route: str
    request: str = field(default_factory=lambda: uuid4().hex)
    start: float = field(default_factory=perf_counter)
    calls: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    usage: list[int | None] = field(default_factory=list)

    def persist(self, answer: str, status: str):
        known = [n for n in self.usage if n is not None]
        total = sum(known) if known and len(known) == len(self.usage) else None
        data = {"calls": self.calls, "tokens": total, "reported_usage": known, **self.extra}
        with Session(engine) as db, db.begin():
            db.add(
                AgentTrace(
                    trace_id=self.request,
                    session_id=self.session,
                    user_id=self.user_id,
                    user_query=redact(self.query)[:250],
                    route_intent=self.route,
                    status=status,
                    tool_calls_json=json.dumps(trace_fields(data), ensure_ascii=False),
                    final_answer=redact(answer)[:1024],
                    total_tokens=total if total is not None else -1,
                    latency_ms=round((perf_counter() - self.start) * 1000),
                )
            )


# 中文紧贴密钥前缀时也要隐藏。英文单词内的短片段（例如 RISK-01）
# 不构成密钥前缀，连续长凭据仍保守隐藏。
_SENSITIVE = re.compile(
    r"bearer\s+\S+|(?<![a-z0-9])sk-\S+|sk-[a-z0-9_-]{16,}\S+|[\w.+-]+@[\w.-]+|(?<!\d)1\d{10}(?!\d)",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    return _SENSITIVE.sub("[已隐藏]", text)


def redact_fields(value):
    if isinstance(value, dict):
        return {k: redact_fields(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_fields(v) for v in value]
    return redact(value) if isinstance(value, str) else value


_ISSUED_TICKET = re.compile(r"AS-[a-f0-9]{12}4[a-f0-9]{3}[89ab][a-f0-9]{15}")


def trace_fields(data: dict) -> dict:
    """只在成功的工单工具记录中保留服务端签发的编号。自由文本仍按原规则脱敏。"""
    masked = redact_fields(data)
    for call, logged in zip(data["calls"], masked["calls"], strict=True):
        if call.get("name") not in {"get_ticket_status", "submit_confirmed_ticket"}:
            continue
        result = call.get("result") or {}
        number = result.get("ticket_no")
        if "error" in result or not isinstance(number, str) or not _ISSUED_TICKET.fullmatch(number):
            continue
        # UUID 里偶尔会出现连续 11 位数字。不能因此让日志无法核对查的是哪笔。
        logged["result"]["ticket_no"] = number
        if call.get("arguments", {}).get("ticket_no") == number:
            logged["arguments"]["ticket_no"] = number
    return masked


active_trace: ContextVar[Trace | None] = ContextVar("sales_trace", default=None)


def record_usage(response):
    current = active_trace.get()
    if current:
        count = getattr(getattr(response, "usage", None), "total_tokens", None)
        current.usage.append(count if type(count) is int else None)
