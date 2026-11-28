"""并发抢锁实测：5 个线程同时拿旧 version=1 修改同一笔订单，验证仅 1 个成功、4 个返回 False。"""
from concurrent.futures import ThreadPoolExecutor
from sqlmodel import Session, select
from app.db import engine
from app.models import Order, OrderStatus
from app.repositories.order_repo import update_order_status_optimistic


def test_concurrent_optimistic_lock() -> None:
    with Session(engine) as s:
        order = s.exec(select(Order).where(Order.order_no == "ORD-1001")).one()
        order_id, start_version, orig_status = order.id, order.version, order.status

    def worker(_i: int) -> bool:
        with Session(engine) as thread_session:
            return update_order_status_optimistic(
                session=thread_session,
                order_id=order_id,
                expected_version=start_version,
                new_status=OrderStatus.AFTER_SALE_PENDING,
            )

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(worker, range(5)))

    assert results.count(True) == 1, f"期望仅 1 个线程抢锁成功，实际: {results}"
    assert results.count(False) == 4, f"期望 4 个冲突线程被拦截，实际: {results}"

    # 验证版本号精确 +1，并恢复初始状态以便重复测试
    with Session(engine) as s:
        updated = s.get(Order, order_id)
        assert updated.version == start_version + 1
        update_order_status_optimistic(s, order_id, updated.version, orig_status)
