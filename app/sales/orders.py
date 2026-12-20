"""所有买家工具共用相同的订单归属校验与试算规则。"""

from datetime import datetime, timezone
from decimal import Decimal

from sqlmodel import Session, select

from app.agent.refund_calc import calculate_refund_amount
from app.models import AfterSaleTicket as Ticket
from app.models import Order, OrderStatus, TicketStatus, TicketType
from app.repositories.order_repo import get_order_by_no, get_order_items_by_order_id
from app.sales.contracts import SalesError
from app.sales.models import OrderSignal, TicketDetail


def owned_order(db: Session, uid: int, number: str) -> Order:
    order = get_order_by_no(db, number)
    if not uid or not order or order.user_id != uid:
        # 不向别的用户透露订单是否存在。
        raise SalesError("未找到订单或无权访问，请核对订单号", 404)
    return order


def quote(db: Session, order: Order, sku: str) -> dict:
    items = get_order_items_by_order_id(db, order.id)
    tickets = db.exec(select(Ticket).where(Ticket.order_id == order.id)).all()
    reserved = Decimal("0.00")
    reserved_ids = set()
    for ticket in tickets:
        if ticket.status in (
            TicketStatus.PENDING_APPROVAL,
            TicketStatus.APPROVED,
            TicketStatus.ESCALATED_HUMAN,
        ):
            raise SalesError(f"已有工单 {ticket.ticket_no}，状态 {ticket.status.value}，请先查进度")
    if order.status not in (OrderStatus.DELIVERED, OrderStatus.PAID, OrderStatus.SHIPPED):
        raise SalesError("订单已关闭、已退款或已有处理中申请，请先查进度")
    for ticket in tickets:
        if ticket.status == TicketStatus.COMPLETED:
            detail = db.get(TicketDetail, ticket.id)
            if not detail or ticket.approved_amount is None:
                raise SalesError("历史申请缺少明细，请联系人工核对")
            reserved_ids.add(detail.item_id)
            reserved += ticket.approved_amount
    rows = []
    for item in items:
        row = item.model_dump()
        if item.id in reserved_ids:
            row["item_status"] = "RESERVED"
        elif item.item_status != "NORMAL" and item.sku_name != sku:
            raise SalesError("历史退款金额不完整，请联系人工核对")
        rows.append(row)
    risk = db.get(OrderSignal, order.id)
    try:
        result = calculate_refund_amount(
            order.total_amount,
            order.discount_amount,
            order.paid_amount,
            rows,
            sku,
            already_committed=reserved,
            bundle_coupon=risk.bundle_coupon if risk else None,
        )
    except ValueError as exc:
        raise SalesError(str(exc), 422) from exc
    return {
        **result,
        "item_id": next(i.id for i in items if i.sku_name == sku),
        "order_no": order.order_no,
        "version": order.version,
    }


def review_reason(db: Session, order: Order, kind: TicketType, amount: Decimal) -> str:
    """空字符串表示允许自动审批。退货退款中间档政策不明，保守转人工。"""
    risk = db.get(OrderSignal, order.id)
    if not risk:
        return "缺少风控快照，需人工核实"
    if risk and (risk.account_flagged or risk.refund_only_rate > Decimal("0.40")):
        return "异常账号或近 30 天仅退款率超过 40%"
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    delivery = order.delivered_at.replace(tzinfo=None) if order.delivered_at else None
    if (risk and risk.abnormal_delivery) or (
        delivery and not order.created_at.replace(tzinfo=None) <= delivery <= now
    ):
        return "物流记录异常，需人工核实"
    if order.status == OrderStatus.DELIVERED and not delivery:
        return "签收时间缺失，需人工核实"
    if order.status == OrderStatus.SHIPPED:
        return "在途订单需人工核实"
    if delivery and (now - delivery).total_seconds() > (48 if order.category == "FRESH" else 168) * 3600:
        return "超出常规售后时限，需人工核实"
    if kind == TicketType.REFUND_ONLY and amount > 200:
        return "仅退款超过 200 元"
    if kind == TicketType.RETURN_REFUND:
        if amount > 500:
            return "退货退款超过 500 元"
        if amount > 200:
            return "退货退款超过 200 元且不超过 500 元，规则未明确，转人工核实"
    return ""
