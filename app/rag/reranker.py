"""P-D6（升级 V3 · 第 1 关）：百炼云端 Reranker 精排与超时自动降级（请亲手实现）。"""
import logging
import httpx

from app.config import settings

logger = logging.getLogger(__name__)


# TODO: 亲手实现 rerank_chunks(query: str, candidates: list[dict], top_n: int = 5, timeout: float = 5.0) -> list[dict]
# 步骤提示：
# 1) 空列表保护：如果 candidates 为空，直接 return []
# 2) 用普通 for 循环从 candidates 中依次取出 c["text"]，放进列表 docs: list[str]
# 3) 组装 headers 与 payload（百炼官方 Rerank 协议）：
#    headers = {
#        "Authorization": f"Bearer {settings.llm_api_key}",
#        "Content-Type": "application/json",
#    }
#    payload = {
#        "model": settings.rerank_model,
#        "input": {"query": query, "documents": docs},
#        "parameters": {"top_n": top_n, "return_documents": False},
#    }
# 4) 在 try 块中发送同步 POST 请求：
#    resp = httpx.post(settings.rerank_url, headers=headers, json=payload, timeout=timeout)
#    resp.raise_for_status()
#    data = resp.json()
#    遍历 data["output"]["results"]（百炼已按分数从高到低排好序）：
#      - 取出原始下标 idx = row["index"] 和得分 score = row["relevance_score"]
#      - 复制对应候选块 item = candidates[idx].copy()
#      - 写入 item["rerank_score"] = round(float(score), 4) 与 item["rerank_degraded"] = False
#      - 追加进结果列表 reranked，最后 return reranked
# 5) 在 except Exception as exc: 降级分支中（网络超时/限流兜底，绝不让主链路崩溃）：
#    logger.warning("Rerank degraded to RRF order: %s", exc)
#    复制 candidates[:top_n] 中的每一条，写入 item["rerank_score"] = None 与 item["rerank_degraded"] = True 后返回

def rerank_chunks(query:str,candidate:list[dict],top_n:int=5,timeout:float=5.0)->list[dict]:
    if not candidate:
        return[]
    doc=[]
    for cur in  candidate:
        doc.append(cur["text"])
    headers={
        "Authorization":f"Bearer {settings.llm_api_key}",
        "Content-Type":"application/json",
    }
    payload={
        "model":settings.rerank_model,
        "input":{"query":query,"documents":doc},
        "parameters":{"top_n":top_n,"return_documents":False}
    }
    try:
        resp=httpx.post(url=settings.rerank_url,headers=headers,json=payload,timeout=timeout)
        resp.raise_for_status()
        data=resp.json()
        reranked=[]
        for dic in data["output"]["results"]:
            idx=dic["index"]
            score=dic["relevance_score"]
            item=candidate[idx].copy()
            item["rerank_score"]=round(float(score),4)
            item["rerank_degraded"]=False
            reranked.append(item)
        return reranked
    except Exception as exc:
        logger.warning("Rerank Disgarded to RRF:%s",exc)
        fallback=[]
        for cur in candidate[:top_n]:
            item=cur.copy()
            item["rerank_score"]=None
            item["rerank_degraded"]=True
            fallback.append(item)
        
        return fallback     



