# TODO（红线项：必须你亲手敲通 MySQL 订单 version 乐观锁更新逻辑）
# 面试必追问：并发修改同一笔订单售后状态时，怎么靠乐观锁防止状态覆盖？
#
# 核心 SQL 思想（千万别查出来在 Python 里改完直接覆盖，必须带 version 条件原子更新！）：
#   UPDATE orders
#   SET status = :new_status, version = version + 1, updated_at = NOW()
#   WHERE id = :order_id AND version = :expected_version
#
# 需要实现函数：
# def update_order_status_optimistic(
#     session: Session,
#     order_id: int,
#     expected_version: int,
#     new_status: OrderStatus,
# ) -> bool:
#     """
#     执行带 WHERE id=... AND version=... 的原子 UPDATE：
#     - 如果 result.rowcount == 1：说明没有被别人抢先改过，更新成功返回 True；
#     - 如果 result.rowcount == 0：说明发生并发冲突（version 已被别人 +1），返回 False 由上层拒绝或重试。
#     ""
from sqlalchemy import update
from sqlmodel import Session
from app.models import OrderStatus,Order
from datetime import datetime,timezone


def update_order_status_optimistic(
        session:Session,
        order_id:int,
        expected_version:int,
        new_status:OrderStatus
)->bool:
    stmt=update(Order).where(order_id==Order.id,expected_version==Order.version).values(status=new_status,version=Order.version+1,updated_at=datetime.now(timezone.utc))
    result=session.exec(stmt)
    session.commit()
    return result.rowcount==1