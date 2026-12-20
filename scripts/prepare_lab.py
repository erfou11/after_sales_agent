"""只给隔离的 Compose 练习库增加缺少的模拟记录，可重复执行。"""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlmodel import Session, select

from app.config import settings
from app.db import engine, init_db
from app.models import Order, OrderItem, OrderStatus, ProductCategory, User
from app.sales.models import OrderSignal

COAT = "波司登短款羽绒服-黑色-XL"
SOCKS = "纯棉中筒袜-白色-均码"
LAPTOP = "旗舰降噪笔记本电脑-16G"


def require_lab(tests=False):
    if not (
        settings.sales_offline
        and engine.url.host == "practice-db"
        and engine.url.database == "agent_lab"
        and engine.url.username == "practice"
        and settings.redis_url == "redis://practice-redis:6379/14"
        and (not tests or settings.sales_lab_tests)
    ):
        raise RuntimeError("本脚本只允许在独立的练习环境运行，请使用 bash scripts/lab.sh")


def add_order(
    db,
    no,
    uid,
    goods,
    discount="0",
    category=ProductCategory.ELECTRONICS,
    status=OrderStatus.DELIVERED,
    **signal,
):
    now = datetime.now(timezone.utc)
    total = sum(Decimal(v) for _, v in goods)
    order = Order(
        order_no=no,
        user_id=uid,
        total_amount=total,
        category=category,
        discount_amount=Decimal(discount),
        paid_amount=total - Decimal(discount),
        status=status,
        created_at=now - timedelta(days=4),
        delivered_at=now - timedelta(hours=24) if status == OrderStatus.DELIVERED else None,
    )
    db.add(order)
    db.flush()
    for name, price in goods:
        db.add(
            OrderItem(
                order_id=order.id, sku_name=name, category=category, unit_price=Decimal(price), quantity=1
            )
        )
    db.add(OrderSignal(order_id=order.id, **signal))
    db.flush()
    return order


def reset_cases():
    """仅清理本次练习的测试库。演示进程没有 SALES_LAB_TESTS，无法执行这里。"""
    from sqlalchemy import delete

    from app.models import AfterSaleTicket, AgentTrace
    from app.sales import approval
    from app.sales.idempotency import redis_client
    from app.sales.models import BuyerMemory, Conversation, Settlement, TicketDetail

    require_lab(tests=True)
    init_db()
    with Session(engine) as db, db.begin():
        for model in (
            Settlement,
            TicketDetail,
            AgentTrace,
            Conversation,
            BuyerMemory,
            OrderSignal,
            AfterSaleTicket,
            OrderItem,
            Order,
        ):
            db.exec(delete(model))
    for key in redis_client.scan_iter(match="sales:submit:*"):
        redis_client.delete(key)
    with approval._lock:
        for number in list(approval._waiting):
            approval._forget(number)
    seed()


def seed():
    require_lab()
    init_db()
    with Session(engine) as db, db.begin():
        for uid in (1, 2, 3):
            if not db.get(User, uid):
                db.add(User(id=uid, username=f"buyer-{uid}"))
        db.flush()
        for no, uid, goods, discount, category in [
            ("ORD-1001", 1, [(COAT, "240"), (SOCKS, "60")], "50", ProductCategory.APPAREL),
            ("ORD-1003", 2, [(LAPTOP, "5999")], "200", ProductCategory.ELECTRONICS),
            ("ORD-1008", 3, [("机械键盘", "100")], "0", ProductCategory.ELECTRONICS),
        ]:
            if not db.exec(select(Order).where(Order.order_no == no)).first():
                add_order(db, no, uid, goods, discount, category, account_flagged=uid == 3)


if __name__ == "__main__":
    seed()
