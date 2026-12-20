"""记录工具名、业务参数和结果摘要。原始订单行和身份凭据不进入模型历史。"""

import json
from uuid import uuid4

from app.mcp_tools import after_sales_server as server
from app.sales.contracts import SalesError

EXCERPT = (
    "ticket_no",
    "status",
    "order_no",
    "target_sku_name",
    "refund_amount",
    "rule_applied",
    "requested_amount",
    "version",
    "delivered_at",
    "error",
)


def call(calls: list, tool, **args) -> dict:
    record = {"id": "call_" + uuid4().hex, "name": tool.__name__, "arguments": args}
    calls.append(record)
    try:
        data = json.loads(tool(**args))
    except TimeoutError:
        record["result"] = {"error": "工具超时"}
        raise SalesError("工具暂时不可用，请稍后查看进度", 503) from None
    values = data.get("order", data)
    record["result"] = {k: values[k] for k in EXCERPT if k in values}
    if data.get("error"):
        raise SalesError(data["error"], data.get("code", 409))
    return data


def submit_once(uid, form, key, trace, calls: list) -> dict:
    from sqlmodel import Session

    from app.db import engine
    from app.sales.idempotency import request_ids
    from app.sales.tickets import replay

    with server.buyer_context(uid, (form, key, trace)):
        try:
            return call(
                calls,
                server.submit_confirmed_ticket,
                order_no=form.order_no,
                target_sku_name=form.target_sku_name,
            )
        except SalesError as exc:
            if exc.code != 503:
                raise
            # 写后超时先查本次申请，不盲目再写一次。
            with Session(engine) as db:
                saved = replay(db, *request_ids(uid, key, form))
            if not saved:
                raise SalesError("提交结果暂未确认，请稍后使用同一请求标识重试", 503) from None
            return dict(saved, recovered=True)
