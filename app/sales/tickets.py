"""一笔已确认申请的数据库事务。没有支付接口，只审批并预留金额。"""

from decimal import Decimal
from uuid import uuid4

from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from app.db import engine
from app.models import AfterSaleTicket as Ticket
from app.models import Order, OrderItem, OrderStatus, TicketStatus, utc_now
from app.repositories.order_repo import update_order_status_optimistic
from app.sales.contracts import Review, SalesError, Submit
from app.sales.idempotency import request_ids, submit_guard
from app.sales.models import TicketDetail
from app.sales.orders import owned_order, quote, review_reason


def present(db: Session, ticket: Ticket) -> dict:
    detail = db.get(TicketDetail, ticket.id)
    if not detail:
        raise SalesError("工单缺少商品明细，请人工核对")
    item = db.get(OrderItem, detail.item_id)
    order = db.get(Order, ticket.order_id)
    return dict(
        ticket_no=ticket.ticket_no,
        order_no=order.order_no,
        target_sku_name=item.sku_name,
        ticket_type=ticket.ticket_type.value,
        status=ticket.status.value,
        requested_amount=f"{ticket.requested_amount:.2f}",
        approved_amount=None if ticket.approved_amount is None else f"{ticket.approved_amount:.2f}",
        review_reason=detail.review_reason,
        note=ticket.approved_note,
        created_trace=detail.trace_id,
    )


def get_ticket(uid: int, number: str) -> dict:
    with Session(engine) as db:
        ticket = db.exec(select(Ticket).where(Ticket.ticket_no == number, Ticket.user_id == uid)).first()
        if not ticket:
            raise SalesError("工单不存在或无权访问", 404)
        return present(db, ticket)


def recent(uid: int) -> list[dict]:
    """按当前用户查最近申请，用于关掉浏览器后找回工单号。"""
    with Session(engine) as db:
        entries = db.exec(
            select(Ticket)
            .join(TicketDetail)
            .where(Ticket.user_id == uid)
            .order_by(Ticket.id.desc())
            .limit(20)
        ).all()
        return [present(db, t) for t in entries]


def pending(limit: int = 50) -> list[dict]:
    with Session(engine) as db:
        tickets = db.exec(
            select(Ticket)
            .join(TicketDetail)
            .where(Ticket.status == TicketStatus.PENDING_APPROVAL)
            .order_by(Ticket.id)
            .limit(limit)
        ).all()
        return [dict(present(db, t), reason=t.reason) for t in tickets]


def replay(db: Session, key: str, digest: str) -> dict | None:
    ticket = db.exec(select(Ticket).where(Ticket.idempotency_key == key)).first()
    if not ticket:
        return None
    detail = db.get(TicketDetail, ticket.id)
    if not detail or detail.request_digest != digest:
        raise SalesError("同一请求标识已用于不同的申请，请核对提交内容")
    return dict(present(db, ticket), replayed=True)


def update_order(db: Session, order: Order, expected: int, target: OrderStatus):
    if not update_order_status_optimistic(db, order.id, expected, target, commit=False):
        raise SalesError("订单已更新，请重新试算并确认")


def create_ticket(db: Session, uid: int, form: Submit, key: str, digest: str, trace: str) -> dict:
    order = owned_order(db, uid, form.order_no)
    price = quote(db, order, form.target_sku_name)
    amount = Decimal(price["refund_amount"])
    reason = review_reason(db, order, form.ticket_type, amount)
    original, version = order.status, order.version
    # 先用版本号争取写入权。任何一行失败，外层事务连同这个版本号一起回滚。
    target = OrderStatus.AFTER_SALE_PENDING
    if form.expected_version is not None and form.expected_version != version:
        raise SalesError("订单已更新，请重新试算并确认")
    update_order(db, order, version, target)
    ticket = Ticket(
        ticket_no="AS-" + uuid4().hex,
        order_id=order.id,
        user_id=uid,
        idempotency_key=key,
        ticket_type=form.ticket_type,
        reason=form.reason,
        requested_amount=amount,
        approved_amount=None if reason else amount,
        status=TicketStatus.PENDING_APPROVAL if reason else TicketStatus.APPROVED,
        approved_note=None if reason else "符合小额自动审批规则",
    )
    db.add(ticket)
    db.flush()  # 取得新增的 ticket.id，尚未提交。
    db.add(
        TicketDetail(
            ticket_id=ticket.id,
            item_id=price["item_id"],
            original_status=original,
            pending_version=version + 1,
            review_reason=reason,
            request_digest=digest,
            trace_id=trace,
        )
    )
    db.flush()
    return dict(present(db, ticket), replayed=False)


def submit(uid: int, form: Submit, request_key: str, trace: str) -> dict:
    key, digest = request_ids(uid, request_key, form)
    with submit_guard(key) as mode:
        try:
            with Session(engine) as db, db.begin():
                item = replay(db, key, digest)
                if not item:
                    item = create_ticket(db, uid, form, key, digest, trace)
        except (IntegrityError, SalesError):
            # 另一事务可能刚提交，开新事务读结果，避开 MySQL 的旧快照。
            with Session(engine) as fresh:
                item = replay(fresh, key, digest)
                if not item:
                    raise
        return dict(item, guard=mode)


def decide(number: str, staff: str, decision: Review, trace: str) -> dict:
    from app.sales.approval import continue_review

    with Session(engine) as db, db.begin():
        # 工单行锁串行化审批决定。订单版本检查防止审批时覆盖并行的订单修改。
        ticket = db.exec(select(Ticket).where(Ticket.ticket_no == number).with_for_update()).first()
        if not ticket:
            raise SalesError("未找到工单", 404)
        detail = db.get(TicketDetail, ticket.id)
        if not detail:
            raise SalesError("工单缺少审批上下文")
        target = TicketStatus.APPROVED if decision.approved else TicketStatus.REJECTED
        if ticket.status != TicketStatus.PENDING_APPROVAL:
            if (
                detail.reviewer == staff
                and ticket.status == target
                and ticket.approved_note == decision.note
            ):
                return dict(present(db, ticket), replayed=True)
            raise SalesError("工单已处理，不能覆盖原审批结果")

        snapshot = present(db, ticket)
        outcome = continue_review(snapshot, decision)
        if outcome["approval_status"] != ("HUMAN_APPROVED" if decision.approved else "HUMAN_REJECTED"):
            raise SalesError("审批决定与恢复结果不一致，请重新核对")
        order = db.get(Order, ticket.order_id)
        if order.status != OrderStatus.AFTER_SALE_PENDING:
            raise SalesError("订单状态已变化，请人工核对")
        status = OrderStatus.AFTER_SALE_PENDING if decision.approved else detail.original_status
        update_order(db, order, detail.pending_version, status)
        ticket.status = target
        ticket.approved_note = decision.note
        ticket.approved_amount = ticket.requested_amount if decision.approved else None
        ticket.updated_at = utc_now()
        detail.reviewer, detail.review_trace_id = staff, trace
        db.flush()
        return dict(present(db, ticket), replayed=False, restored=outcome["restored"])
