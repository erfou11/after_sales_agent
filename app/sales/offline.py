"""隔离环境的模型替身。已留档问题回放向量名次与重排结果，其他问题只查本地文本。"""

import hashlib
import json
import re
from dataclasses import replace
from functools import lru_cache

from app.agent import execution, inquiry
from app.agent.understanding import (
    CANCEL,
    FIRST,
    NO_QUOTE,
    NO_SHIPMENT,
    ORDER_ID,
    PREVIOUS,
    REQUIRED,
    Request,
)
from app.rag.chunker import chunk_mark_down_v1
from app.rag.hybrid import rank_bm25, rrf_fuse
from app.rag.reranker import rrf_fallback
from app.rag.store import POLICY_DIR, PolicyScope, parse_policy_file


def choose_inquiry(task):
    """额外规则和模型共用五个工具，单独实现如何选动作，不读取答案或用例。"""
    from app.agent.planner import ASK, DETAIL, DONE, POLICY, QUOTE, SHIPMENT, Action

    allowed = task.allowed()
    if ASK in allowed:
        return Action(ASK)
    if task.inquiry.plan and not task.quotes:
        if SHIPMENT in allowed:
            return Action(SHIPMENT)
        if POLICY in allowed:
            return Action(POLICY, topic=task.topics()[0])
    if POLICY in allowed and task.inquiry.needs_limit(task):
        return Action(POLICY, topic=task.inquiry.threshold_topic)
    if DETAIL in allowed:
        return Action(DETAIL)
    if QUOTE in allowed:
        return Action(QUOTE, task.quote_targets()[0])
    if task.inquiry.plan:
        check = task.inquiry.plan.check(task)
        if not check.missing:
            return Action(DONE)
        target = check.missing[0]
        if target == "shipment":
            return Action(SHIPMENT)
        return Action(POLICY, topic=target)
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
    if task.needs_delivery() and SHIPMENT in task.allowed():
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


def read_request(state: dict) -> Request:
    """断网演示用有限规则填同一份请求。线上由结构化模型读取原话。"""
    query = state["query"]
    previous = bool(state.get("ticket_no") or PREVIOUS.search(query))
    order = bool(
        state.get("order_no") or ORDER_ID.search(query) or "这单" in query or "查订单" in query
    )
    shipping = bool(re.search(r"物流|签收|快递(?!费)|发货|妥投|收到货|收货|收到包裹", query))
    shipping = shipping and not NO_SHIPMENT.search(query)
    explain = re.search(r"为什么|怎么算的|怎么退的|怎么算出|解释|明细依据", query)
    compare = re.search(r"对比|比较|分别(?:退|算|试算)|各退|各能退|哪个退|哪件退", query)
    negative = NO_QUOTE.search(query) or CANCEL.search(query)
    trial = inquiry.TRIAL.search(query) or re.search(
        "算算|再算|退一件|想退|我要退|退[一-龥]+能拿回", query
    )
    if state.get("pending") and (shipping or trial or compare):
        order = True
    if previous and explain:
        return Request(goal="explain")
    if negative:
        if previous:
            return Request(goal="ticket")
        if order and shipping:
            return Request(goal="shipment")
        if order and re.search(r"(?:查|看|核对).{0,5}(?:订单|明细|买了什么)", query):
            return Request(goal="order")
        return Request(goal="cancel")
    if previous and not (
        trial or compare or re.search("另一件|另外一件|剩下的|剩余的|其他商品", query)
    ):
        return Request(goal="ticket")
    bands = execution.needs_plan(query)
    if not (order or previous or (compare and trial) or bands):
        if re.fullmatch(r"(?:你好|在吗|谢谢|嗯|好的|您好|好)[。！!？?]*", query):
            return Request(goal="chat")
        return Request(goal="policy")
    if not (trial or compare or previous or re.search("退款|申请|退货", query)):
        return Request(goal="shipment" if shipping else "order")
    # 演示规则无法读懂任意前提。遇到未解析的限制时追问，不猜测可以直接报价。
    if not (previous or bands or REQUIRED.search(query) or inquiry.AMOUNT.search(query)) and re.search(
        r"(?:等|待|只有|要是).{1,24}(?:才|再)|才.{0,5}(?:估|算)|(?:不|别)(?:问|估|考虑)", query
    ):
        return Request(goal="clarify")
    delivery = "none"
    if REQUIRED.search(query):
        if NO_SHIPMENT.search(query) or re.search("未签收才|没签收才|无论是否签收", query):
            return Request(goal="clarify")
        delivery = "required"
    elif FIRST.search(query):
        delivery = "first"
    elif (
        shipping and not bands and not inquiry.AMOUNT.search(query) and not inquiry.EITHER.search(query)
    ):
        delivery = "after" if re.search("算完.{0,8}再查|先算.{0,24}再查", query) else "also"
    return Request(
        goal="compare" if compare else "quote", delivery=delivery, followup="bands" if bands else "none"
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


def search(query: str, recall: int, final: int, *, scope: PolicyScope | None = None) -> dict:
    if scope is None:
        active, cache = catalogue()
        entry = cache.get(query)
    else:
        # 全库录制的排名不适用于限定版本。用同一套 V1 切块和 BM25 重新计算。
        active = {
            i: {**scope.metadata(), "id": i, "text": text}
            for i, text in enumerate(scope.chunks, start=1)
        }
        entry = None
    keyword = rank_bm25(list(active.values()), query, limit=recall)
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
