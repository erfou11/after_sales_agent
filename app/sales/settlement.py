"""只处理内部确认的结算结果。无支付网关，无公开 HTTP 入口。"""

from decimal import Decimal

from sqlmodel import Session, select

from app.db import engine
from app.models import AfterSaleTicket as Ticket
from app.models import ItemStatus, Order, OrderItem, OrderStatus, TicketStatus, utc_now
from app.sales.contracts import SalesError
from app.sales.models import Settlement, TicketDetail
from app.sales.tickets import present, update_order


def record_settlement(number: str, amount: Decimal, reference: str) -> dict:
    if not reference.strip() or len(reference) > 80:
        raise SalesError("回执编号无效")
    with Session(engine) as db, db.begin():
        ticket = db.exec(select(Ticket).where(Ticket.ticket_no == number).with_for_update()).first()
        if not ticket:
            raise SalesError("工单不存在", 404)
        old = db.get(Settlement, ticket.id)
        if old:
            if old.reference != reference or old.amount != amount:
                raise SalesError("已有不同的结算回执")
            return dict(present(db, ticket), replayed=True)
        if ticket.status != TicketStatus.APPROVED or ticket.approved_amount != amount or amount <= 0:
            raise SalesError("结算回执与审批结果不符")
        detail = db.get(TicketDetail, ticket.id)
        order = db.get(Order, ticket.order_id)
        if not detail or order.status != OrderStatus.AFTER_SALE_PENDING:
            raise SalesError("订单状态异常")
        item = db.get(OrderItem, detail.item_id)
        if item.order_id != order.id or item.item_status != ItemStatus.NORMAL:
            raise SalesError("商品明细不一致")
        prior = db.exec(
            select(Ticket).where(Ticket.order_id == order.id, Ticket.status == TicketStatus.COMPLETED)
        ).all()
        total = sum(t.approved_amount for t in prior) + amount
        if total > order.paid_amount:
            raise SalesError("累计退款超过实付")
        target = OrderStatus.REFUNDED if total == order.paid_amount else detail.original_status
        update_order(db, order, order.version, target)
        db.add(Settlement(ticket_id=ticket.id, reference=reference, amount=amount))
        item.item_status = ItemStatus.REFUNDED
        ticket.status = TicketStatus.COMPLETED
        ticket.updated_at = utc_now()
        db.flush()
        return dict(present(db, ticket), replayed=False)
