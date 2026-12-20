"""隔离环境的模型替身。已留档问题回放向量名次与重排结果，其他问题只查本地文本。"""

import hashlib
import json
import re
from dataclasses import replace
from functools import lru_cache

from app.llm.structured import IntentDecision, RouteIntent
from app.rag.chunker import chunk_mark_down_v1
from app.rag.hybrid import rank_bm25, rrf_fuse
from app.rag.reranker import rrf_fallback
from app.rag.store import POLICY_DIR, parse_policy_file


def choose_inquiry(task):
    """额外规则和模型共用五个工具，单独实现如何选动作，不读取答案或用例。"""
    from app.agent.inquiry import DELIVERY, EITHER, condition_met, requested_topics
    from app.agent.planner import ASK, DETAIL, DONE, POLICY, QUOTE, SHIPMENT, Action

    allowed = task.allowed()
    if ASK in allowed:
        return Action(ASK)
    if POLICY in allowed and task.inquiry.needs_limit(task):
        return Action(POLICY, topic=task.inquiry.threshold_topic)
    if DETAIL in allowed:
        return Action(DETAIL)
    if QUOTE in allowed:
        return Action(QUOTE, task.quote_targets()[0])
    if task.quotes and (task.inquiry.alternative or task.inquiry.optional):
        matched = condition_met(task)
        if matched is None or (not matched and task.inquiry.optional):
            return Action(DONE)
        sections = EITHER.split(task.query, maxsplit=1)
        selected = sections[0] if matched else sections[-1]
        if SHIPMENT in allowed and DELIVERY.search(selected):
            return Action(SHIPMENT)
        for topic in requested_topics(selected):
            if POLICY in allowed and topic in task.topics():
                return Action(POLICY, topic=topic)
        return Action(DONE)
    if SHIPMENT in allowed:
        return Action(SHIPMENT)
    if POLICY in allowed:
        return Action(POLICY, topic=task.topics()[0])
    return Action(DONE)


def choose_action(task):
    """练习环境的确定性替身。只验证调度、工具和权限，不能当作模型结果。"""
    from app.agent.planner import ASK, DETAIL, DONE, QUOTE, SHIPMENT, TICKET, Action

    if task.retry:
        return replace(task.retry, call_id="")
    if task.ticket_no and not task.ticket:
        return Action(TICKET)
    if task.ticket and task.ticket["status"] != "COMPLETED":
        return Action(DONE)
    if task.inquiry:
        return choose_inquiry(task)
    if task.needs_delivery():
        return Action(SHIPMENT)
    if not task.detail:
        return Action(DETAIL)
    if task.goal == "explain" or not task.detail["available"]:
        return Action(DONE)
    if not task.candidates():
        return Action(ASK)
    if task.remaining():
        return Action(QUOTE, task.remaining()[0])
    return Action(DONE)


def route(query: str) -> IntentDecision:
    number = re.search(r"ORD-[A-Z0-9-]+", query.upper())
    if number or "这单" in query or "查订单" in query:
        kind = (
            RouteIntent.APPLY_AFTER_SALE
            if re.search("退款|申请|退货|能退|退一件|试算|退多少|想退|我要退|退[一-龥]+能拿回", query)
            else RouteIntent.ORDER_QUERY
        )
    elif re.fullmatch(r"(?:你好|在吗|谢谢|嗯|好的|您好|好)[。！!？?]*", query):
        kind = RouteIntent.CHITCHAT
    else:
        kind = RouteIntent.POLICY_QA
    return IntentDecision(
        intent=kind,
        order_no=number.group() if number else None,
        confidence=1,
        reason="隔离演示使用规则分诊",
    )


def rewrite(query: str, history: list[dict]) -> str:
    if "头显" not in query and re.search("激活|游戏|它|这款", query):
        for message in reversed(history):
            topic = re.search(
                "VR\\s*头显|折叠屏|洗地机|车厘子|牛油果|手机|生鲜水果", message.get("content") or ""
            )
            if topic:
                return topic.group() + "，" + query
    return query


def digest(data: bytes):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def catalogue():
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        meta, body = parse_policy_file(path)
        for text in chunk_mark_down_v1(body):
            chunks.append({**meta, "id": len(chunks) + 1, "text": text})
    active = {x["id"]: x for x in chunks if x["status"] == "ACTIVE"}
    frozen = POLICY_DIR.parent / "evals" / "2026-12-14-bm25"
    if not (frozen / "comparison.json").exists():
        return active, {}
    source = json.loads((frozen / "comparison.json").read_bytes())["source"]
    corpus = json.dumps(chunks, ensure_ascii=False, sort_keys=True).encode()
    raw = (POLICY_DIR.parent / "rag_eval_set.json").read_bytes()
    candidates = (frozen / "candidates.json").read_bytes()
    report = (frozen / "after.json").read_bytes()
    if any(
        digest(data) != source[field]
        for data, field in [
            (corpus, "policies_v1_sha256"),
            (raw, "eval_set_sha256"),
            (candidates, "frozen_candidates_sha256"),
            (report, "current_report_sha256"),
        ]
    ):
        return active, {}
    saved = json.loads(candidates)
    scores = json.loads(report)["v3_positive_gate"]
    # 不读取标准答案或命中标注，只按原始问句取历史模型输出。
    return active, {
        q["query"]: (saved[q["qid"]], scores[q["qid"]]["top_score"])
        for q in json.loads(raw)
        if q["qid"] in saved
    }


def replay_rerank(fused: list[dict], saved: dict, score: float, limit: int):
    available = {c["id"]: c for c in fused}
    if set(available) != set(saved["rerank_in"]):
        raise ValueError("本次候选集与存档不同")
    return [
        dict(available[i], rerank_score=score if rank == 0 else None, rerank_degraded=False)
        for rank, i in enumerate(saved["rerank_out"][:limit])
    ]


def search(query: str, recall: int, final: int) -> dict:
    active, cache = catalogue()
    keyword = rank_bm25(list(active.values()), query, limit=recall)
    entry = cache.get(query)
    dense = [active[i] for i in entry[0]["dense"]] if entry else []
    fused = rrf_fuse(dense, keyword, top_n=recall)
    source = "lexical"
    if entry:
        try:
            hits = replay_rerank(fused, entry[0], entry[1], final)
            source = "recorded_ranks"
        except (TimeoutError, ValueError):
            hits = rrf_fallback(fused, final)
            source = "rrf_fallback"
    else:
        hits = rrf_fallback(fused, final)
    return {
        "hits": hits,
        "rewritten_query": query,
        "offline": True,
        "source": source,
        "rrf_ids": [i["id"] for i in fused[:final]],
    }
