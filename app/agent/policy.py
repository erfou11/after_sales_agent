"""组合咨询的只读条款工具。主题限制查什么，共用的 RAG 检索层负责找原文。"""

import logging
import re
from decimal import Decimal
from typing import NamedTuple

from httpx import HTTPError
from openai import OpenAIError
from qdrant_client.http.exceptions import ApiException

from app.rag import service
from app.rag.store import POLICY_DIR, PolicyScope, active_policy_scope

logger = logging.getLogger(__name__)


class RuleSpec(NamedTuple):
    query: str
    doc_id: str
    anchors: tuple[str, ...]  # 每个条件都必须在返回的证据中唯一命中。


REFUND_AMOUNT = r"仅退款.*申请金额"
RETURN_AMOUNT = r"退货退款.*申请金额"
QUALITY_SHIPPING = r"商品质量问题.*运费"

# 工具只接收主题，检索词中没有用户原话、订单、预期金额或费用承担方。
SOURCES = {
    "refund_review": RuleSpec("仅退款申请金额 人工复核门槛", "POL-RISK-01", (REFUND_AMOUNT,)),
    "return_review": RuleSpec("退货退款申请金额 人工复核门槛", "POL-RISK-01", (RETURN_AMOUNT,)),
    "discount": RuleSpec("部分退货 满减门槛 退款金额", "POL-FIN-01", (r"CALC-BUNDLE-",)),
    "shipping": RuleSpec("商品质量问题退货 运费谁承担", "POL-SHIP-01", (QUALITY_SHIPPING,)),
    "intercept": RuleSpec(
        "普通百货和生鲜冷链 已发货在途拦截 拒收",
        "POL-LOG-01",
        (r"生鲜冷链.*在途态.*拦截", r"普通百货.*在途态.*拦截"),
    ),
    "review_limits": RuleSpec(
        "仅退款和退货退款 申请金额 人工复核", "POL-RISK-01", (REFUND_AMOUNT, RETURN_AMOUNT)
    ),
    "shipping_terms": RuleSpec(
        "商品质量问题 个人原因退货 运费险 包邮订单 PLUS 会员",
        "POL-SHIP-01",
        (QUALITY_SHIPPING, r"个人原因退货", r"赠送运费险订单", r"无运费险包邮订单", r"PLUS 会员"),
    ),
    "refund_only": RuleSpec("已付款未出库 仅退款", "POL-LOG-02", (r"PAID.*仅退款",)),
}


def _verified_lines(scope: PolicyScope, hits: list[dict], anchors: tuple[str, ...]) -> list[str] | None:
    """只从检索命中里取证。用完整版本查重，防止另一条冲突条款刚好没进前五。"""
    if not hits or any(not scope.matches(hit) for hit in hits):
        return None
    lines = [
        line.strip() for hit in hits for line in hit["text"].splitlines() if not line.startswith("#")
    ]
    selected = []
    for anchor in anchors:
        found = [line for line in lines if re.search(anchor, line)]
        if len(found) != 1 or sum(len(re.findall(anchor, chunk)) for chunk in scope.chunks) != 1:
            return None
        selected.append(found[0])
    if len(set(selected)) != len(anchors):
        return None
    return selected


def _threshold(line: str) -> str | None:
    """仅接受原文明确写出的单个正数门槛，保留小数精度和‘超过’的方向。"""
    text = line.replace("**", "")
    match = re.search(r"申请金额\s*超过\s*([0-9]+(?:\.[0-9]{1,2})?)\s*元", text)
    if not match or Decimal(match[1]) <= 0 or len(re.findall(r"\d+\s*元", text)) != 1:
        return None
    return match[1]


def retrieve(topic: str) -> dict | None:
    spec = SOURCES.get(topic)
    if spec is None:
        return None
    try:
        scope = active_policy_scope(spec.doc_id, POLICY_DIR)
        if not scope or not scope.chunks:
            return None
        result = service.search_rag_v3(service.POLICY_COLLECTION, spec.query, scope=scope)
    except (OSError, ValueError, HTTPError, OpenAIError, ApiException) as exc:
        logger.warning("条款检索不可用 (%s)", type(exc).__name__)
        return None

    lines = _verified_lines(scope, result["hits"], spec.anchors)
    if not lines:
        return None
    rule = {
        "topic": topic,
        "doc_id": scope.doc_id,
        "evidence": "\n".join(lines),
        "source": scope.source_file,
        "date": scope.effective_date,
        # source 留给原文文件名，检索方式单独记录，不进入发给模型的工具消息。
        "retrieval_source": result.get("source", "live"),
        "rerank_degraded": not result.get("offline")
        and any(hit.get("rerank_degraded") for hit in result["hits"]),
    }
    if topic == "review_limits":
        limits = [_threshold(line) for line in lines]
        if None in limits:
            return None
        rule["limits"] = dict(zip(("仅退款", "退货退款"), limits))
    elif topic.endswith("_review"):
        amount = _threshold(lines[0])
        if amount is None:
            return None
        rule["threshold"] = amount
    return rule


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
