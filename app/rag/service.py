"""P-D6（升级 V3 · 第 2 关收官）：多轮指代改写 + Rerank 阈值拒答 + 售后规则有据问答服务。"""

import logging
import re

from openai import OpenAI

from app.config import settings
from app.rag.exact import exact_clause
from app.rag.hybrid import search_hybrid_v2
from app.rag.reranker import rerank_chunks
from app.rag.store import PolicyScope
from app.sales.trace import record_usage

logger = logging.getLogger(__name__)

client = OpenAI(**settings.chat_options())

REWRITE_SYSTEM_PROMPT = (
    "你是电商售后检索改写助手。请结合对话历史，将用户的最新追问改写为一条主语完整、可独立检索售后规则的简短问句。"
    "只输出改写后的问句本身，不要回答问题，也不要输出任何标点以外的解释。"
)

POLICY_SYSTEM_PROMPT = (
    "你是严谨的电商售后规则客服助手。请严格且仅依据下方提供的【售后规则片段】回答用户问题，并在回答中注明参考的规则编号（如 POL-3C-01）。"
    "若提供的规则片段与用户问题无关或未提及相关规定，请直接回复：'抱歉，当前售后规则库未查到相关规定，建议转接人工客服核实。' 严禁自行猜测或编造规则。"
)

REFUSAL_MSG = "抱歉，当前售后规则库未查到相关规定，建议转接人工客服核实。"
POLICY_COLLECTION = "policies_v1"


def rewrite_query(query: str, history: list[dict] | None = None, timeout: float = 1.5) -> str:
    """多轮指代消解：返回补全主语后的独立检索问句。"""
    # 1. 无历史记录（单轮提问）时，直接原样返回 query
    # 2. 截取最近几条 history 拼接成对话上下文文本
    # 3. try 调用大模型（配 REWRITE_SYSTEM_PROMPT, temperature=0.0, timeout）获取改写结果；若结果为空退回原 query
    # 4. except 捕获网络/超时异常，记录 warning 日志并兜底返回原 query
    if not history:
        return query
    if settings.sales_offline:
        from app.sales.offline import rewrite

        try:
            return rewrite(query, history)
        except TimeoutError:
            return query
    lines = []

    text_history = [m for m in history if m.get("content") and m["role"] in ("assistant", "user")]
    summary = [m for m in text_history[:-4] if m["content"].startswith("早前会话摘要")]
    for msg in summary[:1] + text_history[-4:]:
        lines.append(f"{msg['role']}:{msg['content']}")
    history_text = "\n".join(lines)
    messages = [
        {
            "role": "system",
            "content": REWRITE_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": f"对话历史:\n{history_text}\n\n最新追问:{query}",
        },
    ]
    try:
        resp = client.chat.completions.create(
            messages=messages, timeout=timeout, temperature=0.0, model=settings.chat_model
        )
        record_usage(resp)
        ans = (resp.choices[0].message.content or "").strip()
        if ans:
            return ans
        return query
    except Exception as exc:
        logger.warning("检索改写失败，使用原问句 (%s)", type(exc).__name__)
        return query


def search_rag_v3(
    collection_name: str,
    query: str,
    history: list[dict] | None = None,
    recall_top_n: int = 15,
    final_top_n: int = 5,
    *,
    scope: PolicyScope | None = None,
) -> dict:
    """只返回候选证据。普通问答可改写追问，工具按指定版本检索固定主题。"""
    rewritten = query if scope is not None else rewrite_query(query, history)
    # 隔离实验会单独开启分诊模型，条款工具仍须离线，不能额外请求向量和重排服务。
    if settings.sales_offline or (scope is not None and settings.sales_lab_tests):
        from app.sales.offline import search

        return search(rewritten, recall_top_n, final_top_n, scope=scope)
    candidates = search_hybrid_v2(
        collection_name, rewritten, top_n=recall_top_n, recall_k=recall_top_n, scope=scope
    )
    if scope is not None and any(not scope.matches(hit) for hit in candidates):
        # 元数据相同也可能有旧的正文。不要把冲突内容交给重排服务。
        logger.warning("条款索引与生效原文不一致，停止检索 (%s)", scope.doc_id)
        candidates = []
    count = min(final_top_n, len(candidates))
    hits = rerank_chunks(rewritten, candidates, top_n=count) if count > 0 else []
    return {"original_query": query, "rewritten_query": rewritten, "hits": hits}


def policy_request(query: str, hits: list[dict], *, history=None) -> tuple[list[dict], bool]:
    """构造真实请求，压测复用此函数。只允许单轮、未降级的公开规则问答复用结果。"""
    evidence = "\n\n".join(f"规则编号{hit['doc_id']}:\n{hit['text']}" for hit in hits)
    messages = [
        {"role": "system", "content": POLICY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"请严格依据以下参考资料回答用户问题:\n{evidence}\n\n用户问题:{query}",
        },
    ]
    sensitive = re.search(r"(?i)ord[ _-]?\d|\d{7,}|@|订单号|手机号|收货地址|\n", query)
    public = bool(
        hits
        and not history
        and not sensitive
        and all(not h.get("rerank_degraded") and h.get("status") == "ACTIVE" for h in hits)
    )
    return messages, public


def answer_policy_query(
    query: str,
    history: list[dict] | None = None,
    collection_name: str = POLICY_COLLECTION,
    min_score: float = 0.25,
) -> dict:
    """低分时禁止模型生成。若能直接定位受支持的条款字段，仅按原文回答。"""
    ans = search_rag_v3(collection_name, query, history)
    rewritten_query = ans["rewritten_query"]
    hits = ans["hits"]
    top = hits[0] if hits else {}
    score = top.get("rerank_score")
    degraded = bool(top.get("rerank_degraded"))
    low = bool(hits) and not degraded and (score is None or score < min_score)
    diagnostics = {
        "rewritten_query": rewritten_query,
        "top_score": score,
        "below_threshold": low,
        "degraded": degraded,
        "source": ans.get("source", "live"),
        "hit_ids": [h.get("id") for h in hits],
        "rrf_ids": ans.get("rrf_ids", []),
    }
    if (
        rewritten_query == query
        and re.match(r"^(它|这款|已经激活)", query)
        and not re.search("头显|手机|洗地机|车厘子|牛油果|生鲜|羽绒服|笔记本", query)
    ):
        return {
            **diagnostics,
            "answer": "请补充商品名称，无法确定时可联系人工核实。",
            "refused": True,
            "citations": [],
            "method": "clarify",
        }
    if low or ans.get("offline"):
        # 低分仍然禁止模型生成。能逐字核对的规则由确定性表格/阈值解析器回答。
        exact = exact_clause(rewritten_query, hits)
        if exact:
            return {**diagnostics, **exact, "refused": False, "method": "exact_clause"}
    if low or not hits or ans.get("offline"):
        return {
            **diagnostics,
            "answer": REFUSAL_MSG,
            "refused": True,
            "citations": [],
            "method": "refused",
        }

    citations = list(dict.fromkeys(hit["doc_id"] for hit in hits))
    messages, public = policy_request(rewritten_query, hits, history=history)
    headers = {"X-Cache": "policy"} if settings.gateway_url and public else {}
    raw = client.chat.completions.with_raw_response.create(
        model=settings.chat_model,
        temperature=0.0,
        messages=messages,
        max_tokens=1024,
        extra_headers=headers,
    )
    answer = raw.parse()
    record_usage(answer)
    result = {
        **diagnostics,
        "method": "generation",
        "answer": (answer.choices[0].message.content or "").strip(),
        "refused": False,
        "citations": citations,
        "rewritten_query": rewritten_query,
        "top_score": hits[0]["rerank_score"],
    }
    if settings.gateway_url:
        result["gateway"] = {
            "request_id": raw.headers.get("x-request-id"),
            "route": raw.headers.get("x-route"),
            "cache": raw.headers.get("x-cache"),
            "tokens": answer.usage.total_tokens if answer.usage else None,
        }
    return result
