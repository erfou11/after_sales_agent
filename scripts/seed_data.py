"""生成 8 条黄金边界样本 + 10,000+ 行真实分布测试数据（幂等可重跑）。"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import func
from sqlmodel import Session, select
from app.db import engine, init_db
from app.models import (
    AfterSaleTicket, ItemStatus, Order, OrderItem, OrderStatus,
    ProductCategory, TicketStatus, TicketType, User, VipLevel,
)


def seed() -> None:
    init_db()
    random.seed(42)
    now = datetime.now(timezone.utc)

    with Session(engine) as session:
        existing = session.exec(select(func.count()).select_from(Order)).one()
        if existing > 0:
            print(f"数据库已有 {existing} 笔订单，跳过重复造数。")
            return

        # 1. 创建 200 名用户（前 3 名为固定演示用户）
        users = [
            User(username="alice_normal", vip_level=VipLevel.NORMAL),
            User(username="bob_plus", vip_level=VipLevel.PLUS),
            User(username="malice_black", vip_level=VipLevel.BLACK),
        ] + [
            User(
                username=f"user_{i:04d}",
                vip_level=random.choices([VipLevel.NORMAL, VipLevel.PLUS, VipLevel.BLACK], [75, 22, 3])[0],
            )
            for i in range(4, 201)
        ]
        session.add_all(users)
        session.commit()

        # 2. 8 类黄金售后边界订单（ORD-1001 ~ ORD-1008，后续全流程复用）
        golden_specs = [
            # (单号, 用户id, 品类, 原价, 优惠, 实付, 状态, 签收偏移小时, 明细列表)
            ("ORD-1001", 1, ProductCategory.APPAREL, "300.00", "50.00", "250.00", OrderStatus.DELIVERED, -48,
             [("波司登短款羽绒服-黑色-XL", "240.00", 1), ("纯棉中筒袜-白色-均码", "60.00", 1)]),  # 1.凑单满减退单件
            ("ORD-1002", 1, ProductCategory.FRESH, "89.00", "0.00", "89.00", OrderStatus.DELIVERED, -72,
             [("智利车厘子JJJ级-2.5kg", "89.00", 1)]),                                            # 2.生鲜超48h过期拦截
            ("ORD-1003", 2, ProductCategory.ELECTRONICS, "5999.00", "200.00", "5799.00", OrderStatus.DELIVERED, -24,
             [("旗舰降噪笔记本电脑-16G", "5999.00", 1)]),                                         # 3.大额仅退款触发人工审批
            ("ORD-1004", 2, ProductCategory.APPAREL, "199.00", "0.00", "199.00", OrderStatus.DELIVERED, -240,
             [("基础款纯棉卫衣-灰色-L", "199.00", 1)]),                                           # 4.服饰超7天无理由窗口
            ("ORD-1005", 1, ProductCategory.ELECTRONICS, "1299.00", "0.00", "1299.00", OrderStatus.DELIVERED, -120,
             [("无线降噪耳机Pro", "1299.00", 1)]),                                                # 5.3C数码15天价保核算
            ("ORD-1006", 1, ProductCategory.APPAREL, "159.00", "0.00", "159.00", OrderStatus.PAID, None,
             [("运动速干T恤-蓝色-M", "159.00", 1)]),                                              # 6.未发货直接秒退
            ("ORD-1007", 2, ProductCategory.APPAREL, "299.00", "0.00", "299.00", OrderStatus.AFTER_SALE_PENDING, -36,
             [("羊毛针织开衫-米色-M", "299.00", 1)]),                                             # 7.已有进行中工单防重复
            ("ORD-1008", 3, ProductCategory.ELECTRONICS, "899.00", "0.00", "899.00", OrderStatus.DELIVERED, -12,
             [("机械键盘RGB版", "899.00", 1)]),                                                   # 8.黑产高危账户风控拦截
        ]

        orders, items = [], []
        for no, uid, cat, tot, disc, paid, st, h_off, skus in golden_specs:
            o = Order(
                order_no=no, user_id=uid, category=cat,
                total_amount=Decimal(tot), discount_amount=Decimal(disc), paid_amount=Decimal(paid),
                status=st, delivered_at=(now + timedelta(hours=h_off)) if h_off is not None else None,
            )
            session.add(o)
            session.flush()
            for s_name, u_price, qty in skus:
                items.append(OrderItem(order_id=o.id, sku_name=s_name, category=cat, unit_price=Decimal(u_price), quantity=qty))

        # 3. 批量补充至约 3,200 笔订单 + ~6,400 条明细 + 600 张历史工单（总计 >10,000 行）
        cats = list(ProductCategory)
        statuses = list(OrderStatus)
        for idx in range(1009, 4201):
            cat = random.choice(cats)
            st = random.choice(statuses)
            p1, p2 = Decimal(random.randint(50, 800)), Decimal(random.randint(30, 300))
            tot = p1 + p2
            disc = Decimal("30.00") if tot >= 300 else Decimal("0.00")
            orders.append(Order(
                order_no=f"ORD-{idx}", user_id=random.randint(1, 200), category=cat,
                total_amount=tot, discount_amount=disc, paid_amount=tot - disc, status=st,
                delivered_at=(now - timedelta(hours=random.randint(5, 400))) if st != OrderStatus.PAID else None,
            ))
        session.add_all(orders)
        session.flush()

        for o in orders:
            items.append(OrderItem(order_id=o.id, sku_name=f"{o.category.value}-主商品-{o.id}", category=o.category, unit_price=o.total_amount - Decimal("30.00"), quantity=1))
            items.append(OrderItem(order_id=o.id, sku_name=f"{o.category.value}-凑单品-{o.id}", category=o.category, unit_price=Decimal("30.00"), quantity=1, item_status=ItemStatus.NORMAL))
        session.add_all(items)

        tickets = [
            AfterSaleTicket(
                ticket_no=f"TK-{9000 + i}", order_id=7 if i == 1 else random.randint(9, 3000),
                user_id=2 if i == 1 else random.randint(1, 200), idempotency_key=f"seed-idem-{i}",
                ticket_type=random.choice(list(TicketType)), reason="历史测试售后单",
                requested_amount=Decimal("99.00"), status=TicketStatus.PENDING_APPROVAL if i == 1 else random.choice(list(TicketStatus)),
            )
            for i in range(1, 601)
        ]
        session.add_all(tickets)
        session.commit()
        print(f"造数完成：用户 {len(users)} | 订单 {len(orders) + 8} | 明细 {len(items)} | 工单 {len(tickets)}（总计 {len(users)+len(orders)+8+len(items)+len(tickets)} 行）")


if __name__ == "__main__":
    seed()
