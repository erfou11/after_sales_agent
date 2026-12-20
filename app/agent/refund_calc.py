"""一笔订单按商品行退款，所有金额以 Decimal 算到分。"""

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


def cents(amount: Decimal) -> Decimal:
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def calculate_refund_amount(
    total_amount: Decimal,
    discount_amount: Decimal,
    paid_amount: Decimal,
    items: list[dict],
    target_sku_name: str,
    threshold: Decimal = Decimal("300.00"),
    *,
    already_committed: Decimal = ZERO,
    bundle_coupon: bool | None = None,
) -> dict:
    """已批准的金额也要占用余额。最后一件只取余额，避免多退或少退尾差。"""
    matches = [item for item in items if item["sku_name"] == target_sku_name]
    if not matches:
        raise ValueError("未找到目标商品，请核对商品名称")
    if len(matches) != 1:
        raise ValueError("商品名称不唯一，请联系人工核对明细")
    if matches[0]["item_status"] != "NORMAL":
        raise ValueError("该商品已退款或申请已获批，不可重复申请")
    if (
        total_amount <= ZERO
        or discount_amount < ZERO
        or paid_amount != total_amount - discount_amount
        or not ZERO <= already_committed < paid_amount
    ):
        raise ValueError("订单金额或已批准金额异常，请联系人工核对")
    if any(i["quantity"] <= 0 or i["unit_price"] < ZERO for i in items):
        raise ValueError("订单明细异常，请联系人工核对")
    if sum(i["quantity"] * i["unit_price"] for i in items) != total_amount:
        raise ValueError("商品明细与订单金额不一致，请联系人工核对")
    if any(i["item_status"] != "NORMAL" for i in items) and not already_committed:
        raise ValueError("缺少历史退款金额，请联系人工核对")

    target = matches[0]["unit_price"] * matches[0]["quantity"]
    kept = sum(
        (
            i["unit_price"] * i["quantity"]
            for i in items
            if i["item_status"] == "NORMAL" and i is not matches[0]
        ),
        ZERO,
    )
    available = paid_amount - already_committed
    if bundle_coupon is None:
        bundle_coupon = discount_amount == Decimal("50") and total_amount >= threshold

    if kept == ZERO:
        amount = available
        rule = "FULL_REFUND"
        note = f"实付 {paid_amount:.2f} 元，扣除已批准或已退的 {already_committed:.2f} 元"
    elif bundle_coupon and kept < threshold:
        amount = available - kept
        rule = "CALC-BUNDLE-300-50"
        note = (
            f"保留商品原价 {kept:.2f} 元，低于 {threshold:.2f} 元，满减失效。"
            f"剩余实付 {available:.2f} 元减去 {kept:.2f} 元"
        )
    else:
        share = cents(discount_amount * target / total_amount)
        amount = target - share
        rule = "PROPORTIONAL_SHARE"
        note = f"商品原价 {target:.2f} 元，按原价比例分摊优惠 {share:.2f} 元"

    amount = cents(amount)
    if not ZERO < amount <= available or target <= ZERO:
        raise ValueError("应退金额异常，请联系人工核对")
    return {
        "target_sku_name": target_sku_name,
        "refund_amount": str(amount),
        "rule_applied": rule,
        "formula_note": f"{note}，可退 {amount:.2f} 元。",
    }
