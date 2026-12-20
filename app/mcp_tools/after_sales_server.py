"""五个本地 FastMCP 工具。登录用户和已确认的表单只能由请求入口注入。"""

import json
from contextlib import contextmanager
from contextvars import ContextVar

from mcp.server.fastmcp import FastMCP
from sqlmodel import Session

from app.db import engine
from app.repositories.order_repo import get_order_items_by_order_id
from app.sales.contracts import SalesError, Submit
from app.sales.orders import owned_order, quote
from app.sales.tickets import get_ticket, submit

_current_user_id = ContextVar("current_user_id", default=0)
_confirmation: ContextVar[tuple[Submit, str, str] | None] = ContextVar("confirmation", default=None)
mcp = FastMCP("after-sales-mcp")


def set_current_user_id(user_id: int):
    return _current_user_id.set(user_id)


def get_current_user_id() -> int:
    return _current_user_id.get()


@contextmanager
def buyer_context(uid: int, confirmation: tuple[Submit, str, str] | None = None):
    identity = set_current_user_id(uid)
    confirmed = _confirmation.set(confirmation)
    try:
        yield
    finally:
        _confirmation.reset(confirmed)
        _current_user_id.reset(identity)


def encode(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


def failed(exc: SalesError) -> str:
    return encode({"error": str(exc), "code": exc.code})


@mcp.tool()
def get_order_detail(order_no: str) -> str:
    """查询本人订单和商品明细。"""
    with Session(engine) as db:
        try:
            order = owned_order(db, get_current_user_id(), order_no)
        except SalesError as exc:
            return failed(exc)
        items = get_order_items_by_order_id(db, order.id)
        return encode(
            {"order": order.model_dump(mode="json"), "items": [i.model_dump(mode="json") for i in items]}
        )


@mcp.tool()
def preview_item_refund(order_no: str, target_sku_name: str) -> str:
    """只试算本人商品退款金额，不创建申请。"""
    with Session(engine) as db:
        try:
            order = owned_order(db, get_current_user_id(), order_no)
            price = quote(db, order, target_sku_name)
            return encode({k: v for k, v in price.items() if k != "item_id"})
        except SalesError as exc:
            return failed(exc)


@mcp.tool()
def get_shipment_status(order_no: str) -> str:
    """从本人的订单读取发货状态和实际签收时间，不推断快递轨迹。"""
    with Session(engine) as db:
        try:
            order = owned_order(db, get_current_user_id(), order_no)
            return encode(
                {
                    "order_no": order.order_no,
                    "status": order.status.value,
                    "delivered_at": order.delivered_at.isoformat() if order.delivered_at else None,
                }
            )
        except SalesError as exc:
            return failed(exc)


@mcp.tool()
def get_ticket_status(ticket_no: str) -> str:
    """只查当前买家名下的申请。"""
    try:
        return encode(get_ticket(get_current_user_id(), ticket_no))
    except SalesError as exc:
        return failed(exc)


@mcp.tool()
def submit_confirmed_ticket(order_no: str, target_sku_name: str) -> str:
    """买家点击确认后受理指定商品。对话、模型或单独的工具调用都无法自行授权。"""
    confirmed = _confirmation.get()
    if not confirmed or not get_current_user_id():
        return failed(SalesError("请在申请页面确认提交", 403))
    form, key, trace = confirmed
    if (order_no, target_sku_name) != (form.order_no, form.target_sku_name):
        return failed(SalesError("商品与确认信息不符", 403))
    try:
        return encode(submit(get_current_user_id(), form, key, trace))
    except SalesError as exc:
        return failed(exc)


if __name__ == "__main__":
    mcp.run(transport="stdio")
