"""P-D6（升级 V3 · 第 1 关）：百炼云端 Reranker 精排与超时自动降级。"""

import logging
import math

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


# API 只返回原始下标和得分。按下标找回条款，发生超时或响应异常时回退到 RRF。
def rerank_chunks(query: str, candidate: list[dict], top_n: int = 5, timeout: float = 5.0) -> list[dict]:
    if not candidate:
        return []
    doc = []
    for cur in candidate:
        doc.append(cur["text"])
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.rerank_model,
        "input": {"query": query, "documents": doc},
        "parameters": {"top_n": top_n, "return_documents": False},
    }
    try:
        resp = httpx.post(url=settings.rerank_url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        reranked = []
        used = set()
        for dic in data["output"]["results"]:
            idx = dic["index"]
            score = float(dic["relevance_score"])
            if (
                type(idx) is not int
                or not 0 <= idx < len(candidate)
                or idx in used
                or not math.isfinite(score)
            ):
                raise ValueError("重排接口返回无效索引或分数")
            used.add(idx)
            item = candidate[idx].copy()
            item["rerank_score"] = round(float(score), 4)
            item["rerank_degraded"] = False
            reranked.append(item)
        if len(reranked) != min(top_n, len(candidate)):
            raise ValueError("重排返回条数不符")
        return reranked
    except Exception as exc:
        logger.warning("Rerank unavailable, using RRF (%s)", type(exc).__name__)
        return rrf_fallback(candidate, top_n)


def rrf_fallback(candidates: list[dict], top_n: int) -> list[dict]:
    return [dict(item, rerank_score=None, rerank_degraded=True) for item in candidates[:top_n]]
