"""组合咨询中的本地条款工具。模型只选主题，不能传正文、阈值或规则编号。"""

import re
from datetime import date
from decimal import Decimal

from app.rag.hybrid import rank_bm25
from app.rag.store import POLICY_DIR, parse_policy_file

# 每项由检索词、生效文档、可精确核对的段落锚点组成。金额只从原文提取。
SOURCES = {
    "refund_review": ("仅退款申请金额超过 人工复核", "POL-RISK-01", r"仅退款.*申请金额超过"),
    "return_review": ("退货退款申请金额超过 人工复核", "POL-RISK-01", r"退货退款申请金额.*超过"),
    "discount": ("部分退货 不满足满减门槛 保留商品原价", "POL-FIN-01", r"CALC-BUNDLE-300-50"),
    "shipping": ("商品质量问题 退货 运费商家承担", "POL-SHIP-01", r"商品质量问题.*运费.*商家"),
    "intercept": ("已发货在途拦截 拒收", "POL-LOG-01", r"在途态.*拦截"),
    "review_limits": (
        "仅退款 退货退款 申请金额超过", "POL-RISK-01", r"(?:仅退款|退货退款).*申请金额.*超过"
    ),
    "shipping_terms": (
        "商品质量问题 个人原因退货 赠送运费险订单 无运费险包邮订单 PLUS 会员",
        "POL-SHIP-01",
        r"商品质量问题.*运费.*商家|个人原因退货|赠送运费险订单|无运费险包邮订单|PLUS 会员",
    ),
    "refund_only": ("已付款未出库 仅退款", "POL-LOG-02", r"PAID.*仅退款"),
}


def retrieve(topic: str) -> dict | None:
    """受限主题查表，不用聊天模型生成条款，不把用户问题或订单交给检索服务。"""
    query, doc, anchor = SOURCES[topic]
    rows = []
    active_sources = set()
    for path in sorted(POLICY_DIR.glob("*.md")):
        meta, body = parse_policy_file(path)
        if meta.get("status") != "ACTIVE" or meta.get("doc_id") != doc:
            continue
        try:
            effective = date.fromisoformat(meta["effective_date"])
        except (KeyError, ValueError):
            return None
        if effective > date.today():
            continue
        active_sources.add(path.name)
        for line in body.splitlines():
            if line.strip() and not line.startswith("#"):
                rows.append({"text": line.strip(), "source": path.name, "date": effective.isoformat()})
    if len(active_sources) != 1:
        return None
    hits = [r for r in rank_bm25(rows, query, limit=len(rows)) if re.search(anchor, r["text"])]
    # 拦截规范分普通商品与冷链两条。不能只引其中一句就承诺拦截成功。
    expected = {"intercept": 2, "review_limits": 2, "shipping_terms": 5}.get(topic, 1)
    if len(hits) != expected or len({r["source"] for r in hits}) != 1:
        return None
    if topic == "shipping_terms":
        # 保持条款原始顺序，避免把个人退货的子项排在标题前面。
        order = {row["text"]: i for i, row in enumerate(rows)}
        hits.sort(key=lambda hit: order[hit["text"]])
    source = hits[0]
    evidence = "\n".join(h["text"] for h in hits)
    result = {
        "topic": topic,
        "doc_id": doc,
        "evidence": evidence,
        "source": source["source"],
        "date": source["date"],
    }
    if topic == "review_limits":
        limits = re.findall(r"(仅退款|退货退款).*?申请金额.*?超过\s*(\d+(?:\.\d+)?)\s*元", evidence)
        if {kind for kind, _ in limits} != {"仅退款", "退货退款"} or len(limits) != 2:
            return None
        result["limits"] = dict(limits)
    if topic.endswith("_review"):
        match = re.findall(r"超过\s*(\d+(?:\.\d+)?)\s*元", evidence)
        if len(match) != 1 or Decimal(match[0]) <= 0:
            return None
        result["threshold"] = match[0]
    return result


def describe(rule: dict, quotes: list[dict]) -> str:
    """只说明金额与门槛的关系，审批仍由原业务入口判断。"""
    topic = rule["topic"]
    if topic.endswith("_review"):
        limit = Decimal(rule["threshold"])
        kind = "仅退款" if topic == "refund_review" else "退货退款"
        text = f"{kind}金额超过 {limit:f} 元须人工复核。"
        for q in quotes:
            relation = "超过" if Decimal(q["refund_amount"]) > limit else "未超过"
            product = q["target_sku_name"] if len(quotes) > 1 else "本次试算"
            text += f"{product}{relation}该金额门槛。"
        text += "没有超过金额门槛也不代表自动通过，实际审批还需核对订单状态和风险信息。"
    elif topic == "review_limits":
        limits = rule["limits"]
        text = f"仅退款超过 {limits['仅退款']} 元、退货退款超过 {limits['退货退款']} 元须人工复核。"
    else:
        lines = rule["evidence"].replace("**", "").replace(chr(96), "").splitlines()
        separator = "\n" if topic == "shipping_terms" else ""
        text = separator.join(re.sub(r"^\s*\d+\.\s*", "", line) for line in lines)
    return f"{text}（{rule['doc_id']}）"
