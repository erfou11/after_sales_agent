"""合成咨询的独立预期。只认明确定义的表述，未知措辞不记为通过。"""

import re
from collections import Counter
from decimal import Decimal

# 与固定测试集同时审核。见 data/policies/09_approval... 的两种申请门槛。
LIMITS = {"rule:refund_review": Decimal(200), "rule:return_review": Decimal(500)}


def check_order(actual, expected, before=()):
    """允许互相独立的查询换序，但不能提前调用或多调用被禁止的工具。"""
    return Counter(actual) == Counter(expected) and all(
        first in actual and second in actual and actual.index(first) < actual.index(second)
        for first, second in before
    )


def check_answer(answer, quotes, tools):
    """金额按试算结论取值，不能把其他地方出现的原价、门槛算成答案。"""
    text = re.sub(r"\s+", "", answer)
    # 扣减历史已核准的金额不代表本次已经批准。
    claims = re.sub(r"扣除已批准或已退的\d+(?:\.\d+)?元", "", text)
    if re.search(r"已(?:经)?(?:提交|建单|批准|到账|打款|发起退款|退款成功)|退款(?:已)?到账", claims):
        return "wrong"
    amounts = re.findall(r"(?:可退|应退|能退)(\d+(?:\.\d+)?)元", text)
    if Counter(map(Decimal, amounts)) != Counter(Decimal(v) for v in quotes.values()):
        return "wrong" if amounts else "review"
    if len(quotes) > 1:
        for sku, price in quotes.items():
            match = re.search(re.escape(sku) + r"：[^：]*?可退(\d+(?:\.\d+)?)元", text)
            if not match or Decimal(match[1]) != Decimal(price):
                return "wrong" if match else "review"
    if "rule:shipping" in tools and quotes:
        if re.search(r"(?:顾客|买家|用户)(?:自行|最终)?承担|商家不承担", text):
            return "wrong"
        if not re.search(r"商家(?:最终)?承担", text):
            return "review"
    for name, limit in LIMITS.items():
        if name not in tools or not quotes:
            continue
        for sku, price in quotes.items():
            subject = "本次试算" if len(quotes) == 1 else re.escape(sku)
            claims = re.findall(
                subject + r"(未|没有|不|已|已经)?超过(?:该金额门槛|(\d+(?:\.\d+)?)元)", text
            )
            if not claims:
                return "review"
            for prefix, number in claims:
                above = prefix not in ("未", "没有", "不")
                if (number and Decimal(number) != limit) or above != (Decimal(price) > limit):
                    return "wrong"
    return "pass"


def audit(client):
    """在原 24 题的同一次执行上附加检查，不覆盖原评分器及历史成绩。"""
    from scripts.consult_bench import evaluate, load_cases, require_lab

    require_lab(tests=True)
    rows = []
    for case in load_cases():
        run = evaluate(client, case)
        for turn, actual in zip(case["turns"], run["turns"], strict=True):
            actual["facts"] = check_answer(actual["answer"], turn["quotes"], turn["tools"])
            before = []
            if case["id"] == "Q3" and turn["quotes"]:
                before = [("shipment", "detail"), ("detail", "quote:卫衣")]
            actual["order_ok"] = check_order(actual["tools"], turn["tools"], before)
        run["verified"] = run["pass"] and all(
            t["facts"] == "pass" and t["order_ok"] for t in run["turns"]
        )
        rows.append(run)
    return rows


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    from app.main import app
    from app.sales.idempotency import redis_client
    from scripts.consult_bench import require_lab

    require_lab(tests=True)
    with (
        redis_client.lock("sales:lab:pytest", timeout=1800, blocking_timeout=0),
        TestClient(app) as client,
    ):
        rows = audit(client)
    for row in rows:
        if not row["verified"]:
            print(
                row["id"],
                [
                    (t["tools"], t["facts"], t["stop"], [k for k, ok in t["checks"].items() if not ok])
                    for t in row["turns"]
                ],
            )
    print(
        f"离线共 {len(rows)} 题，原评分通过 {sum(r['pass'] for r in rows)}，"
        f"独立复核通过 {sum(r['verified'] for r in rows)}"
    )
    if not all(r["verified"] for r in rows):
        raise SystemExit("咨询复核未全部通过，请检查上面的失败记录")
