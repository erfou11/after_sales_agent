"""验证 P-D9 右脑确定性满减算账 + FastMCP 工具注册与防水平越权（IDOR）。"""
from decimal import Decimal
import json
import pytest

from tests.conftest import run_async
from app.agent.refund_calc import calculate_refund_amount
from app.mcp_tools.after_sales_server import (
    get_order_detail,
    mcp,
    preview_item_refund,
    set_current_user_id,
)


def test_refund_calc_breaks_threshold_reclaims_coupon() -> None:
    """ORD-1001 退大留小：300-50 实付 250，退 240 羽绒服后留 60 棉袜低于 300 门槛，应退 190.00。"""
    items = [
        {"sku_name": "波司登短款羽绒服-黑色-XL", "unit_price": Decimal("240.00"), "quantity": 1, "item_status": "NORMAL"},
        {"sku_name": "纯棉中筒袜-白色-均码", "unit_price": Decimal("60.00"), "quantity": 1, "item_status": "NORMAL"},
    ]
    res = calculate_refund_amount(
        total_amount=Decimal("300.00"),
        discount_amount=Decimal("50.00"),
        paid_amount=Decimal("250.00"),
        items=items,
        target_sku_name="波司登短款羽绒服-黑色-XL",
    )
    assert res["refund_amount"] == "190.00"
    assert res["rule_applied"] == "CALC-BUNDLE-300-50"


def test_refund_calc_keeps_threshold_proportional_share() -> None:
    """未破门槛：400+60=460 用满 300 减 50 实付 410，退 60 棉袜后仍剩 400>=300，等比分摊优惠 6.52，应退 53.48。"""
    items = [
        {"sku_name": "羊毛大衣", "unit_price": Decimal("400.00"), "quantity": 1, "item_status": "NORMAL"},
        {"sku_name": "纯棉中筒袜", "unit_price": Decimal("60.00"), "quantity": 1, "item_status": "NORMAL"},
    ]
    res = calculate_refund_amount(
        total_amount=Decimal("460.00"),
        discount_amount=Decimal("50.00"),
        paid_amount=Decimal("410.00"),
        items=items,
        target_sku_name="纯棉中筒袜",
    )
    assert res["refund_amount"] == "53.48"
    assert res["rule_applied"] == "PROPORTIONAL_SHARE"


def test_refund_calc_full_refund_and_missing_sku() -> None:
    """整单全退直退 paid_amount；输入不存在的商品应抛 ValueError。"""
    items = [{"sku_name": "运动速干T恤-蓝色-M", "unit_price": Decimal("159.00"), "quantity": 1, "item_status": "NORMAL"}]
    res = calculate_refund_amount(
        total_amount=Decimal("159.00"),
        discount_amount=Decimal("0.00"),
        paid_amount=Decimal("159.00"),
        items=items,
        target_sku_name="运动速干T恤-蓝色-M",
    )
    assert res["refund_amount"] == "159.00"
    assert res["rule_applied"] == "FULL_REFUND"

    with pytest.raises(ValueError):
        calculate_refund_amount(
            total_amount=Decimal("159.00"),
            discount_amount=Decimal("0.00"),
            paid_amount=Decimal("159.00"),
            items=items,
            target_sku_name="不存在的商品",
        )


def test_mcp_idor_blocked_and_schema_hides_user_id() -> None:
    """验证 1) FastMCP 成功注册两工具且入参隐藏 user_id；2) user_id=1 可查 ORD-1001 算账，偷查 user_id=2 的 ORD-1003 被硬拦截。"""
    tools = run_async(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert {"get_order_detail", "preview_item_refund"}.issubset(tool_names)
    for t in tools:
        assert "user_id" not in t.inputSchema.get("properties", {})

    set_current_user_id(1)

    ok_order = json.loads(get_order_detail("ORD-1001"))
    assert ok_order["order"]["order_no"] == "ORD-1001"
    assert len(ok_order["items"]) == 2

    blocked_order = json.loads(get_order_detail("ORD-1003"))
    assert "error" in blocked_order
    assert "无权" in blocked_order["error"]

    blocked_refund = json.loads(preview_item_refund("ORD-1003", "旗舰降噪笔记本电脑-16G"))
    assert "error" in blocked_refund
    assert "无权" in blocked_refund["error"]

    ok_refund = json.loads(preview_item_refund("ORD-1001", "波司登短款羽绒服-黑色-XL"))
    assert ok_refund["order_no"] == "ORD-1001"
    assert ok_refund["refund_amount"] == "190.00"
    assert ok_refund["rule_applied"] == "CALC-BUNDLE-300-50"
