"""P-D6（升级 V3 · 第 2 关收官）：多轮指代改写 + Rerank 阈值拒答 + 售后规则有据问答服务。"""
import logging
from openai import OpenAI

from app.config import settings
from app.rag.hybrid import search_hybrid_v2
from app.rag.reranker import rerank_chunks

logger = logging.getLogger(__name__)

client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

REWRITE_SYSTEM_PROMPT = (
    "你是电商售后检索改写助手。请结合对话历史，将用户的最新追问改写为一条主语完整、可独立检索售后规则的简短问句。"
    "只输出改写后的问句本身，不要回答问题，也不要输出任何标点以外的解释。"
)

POLICY_SYSTEM_PROMPT = (
    "你是严谨的电商售后规则客服助手。请严格且仅依据下方提供的【售后规则片段】回答用户问题，并在回答中注明参考的规则编号（如 POL-3C-01）。"
    "若提供的规则片段与用户问题无关或未提及相关规定，请直接回复：'抱歉，当前售后规则库未查到相关规定，建议转接人工客服核实。' 严禁自行猜测或编造规则。"
)

REFUSAL_MSG = "抱歉，当前售后规则库未查到相关规定，建议转接人工客服核实。"



def rewrite_query(query: str, history: list[dict] | None = None, timeout: float = 1.5) -> str:
    """多轮指代消解：返回补全主语后的独立检索问句。"""
    # 1. 无历史记录（单轮提问）时，直接原样返回 query
    # 2. 截取最近几条 history 拼接成对话上下文文本
    # 3. try 调用大模型（配 REWRITE_SYSTEM_PROMPT, temperature=0.0, timeout）获取改写结果；若结果为空退回原 query
    # 4. except 捕获网络/超时异常，记录 warning 日志并兜底返回原 query
    if not history:
        return query
    lines=[]

    for msg in history[-4:]:
        lines.append(f"{msg['role']}:{msg['content']}")
    history_text="\n".join(lines)
    messages=[        {
            "role":"system",
            "content":REWRITE_SYSTEM_PROMPT,
        }
        ,
        {
            "role":"user",
            "content":f"对话历史:\n{history_text}\n\n最新追问:{query}",
        }
    ]
    try:
       
        resp=client.chat.completions.create(messages=messages,timeout=timeout,temperature=0.0,model=settings.llm_model)
        ans=(resp.choices[0].message.content or "").strip()
        if ans:
            return ans
        return query
    except Exception as exc:
        logger.warning(f"network error or timeout detail:{exc}")
        return query

def search_rag_v3(
    collection_name: str,
    query: str,
    history: list[dict] | None = None,
    recall_top_n: int = 15,
    final_top_n: int = 5,
) -> dict:
    """串联 V3 三级检索流水线。"""
    # 1. 调用 rewrite_query 得到改写后的检索词
    # 2. 用改写后的检索词调 search_hybrid_v2 粗排召回 recall_top_n 条候选
    # 3. 用改写后的检索词调 rerank_chunks 精排重排保留 final_top_n 条
    # 4. 返回 {"original_query": ..., "rewritten_query": ..., "hits": ...}
    rewritten=rewrite_query(query,history)
    ruf_sort=search_hybrid_v2(collection_name,rewritten,top_n=recall_top_n,recall_k=recall_top_n)
    auc_sort=rerank_chunks(rewritten,ruf_sort,top_n=final_top_n)
    return {"original_query":query,"rewritten_query":rewritten,"hits":auc_sort}

def answer_policy_query(
    query: str,
    history: list[dict] | None = None,
    collection_name: str = "policies_v1",
    min_score: float = 0.25,
) -> dict:
    """对外售后规则问答入口（含前置阈值硬拒答 + 有据问答生成）。"""
    # 1. 调用 search_rag_v3 获取改写词 rewritten 与精排列表 hits
    # 2. 前置硬拒答检查：若 hits 为空，或第 1 名未降级(rerank_degraded 为 False)且 rerank_score < min_score，
    #    直接返回拒答字典（answer=REFUSAL_MSG, refused=True, citations=[], rewritten_query, top_score）
    # 3. 遍历 hits：收集去重后的 doc_id 列表 citations，并把每条的 doc_id 与 text 拼成参考资料文本
    # 4. 调用大模型（配 POLICY_SYSTEM_PROMPT, temperature=0.0）生成回答，返回完整结果字典（refused=False）
    ans=search_rag_v3(collection_name,query,history)
    rewritten_query=ans["rewritten_query"]
    hits=ans["hits"]
    if hits:
         if hits[0]["rerank_degraded"]==False and hits[0]["rerank_score"]<min_score  :
            return {"answer":REFUSAL_MSG,"refused":True,"citations":[],"rewritten_query":rewritten_query,"top_score":hits[0]["rerank_score"]}
    
    

    if not hits:
        
        return {"answer":REFUSAL_MSG,"refused":True,"citations":[],"rewritten_query":rewritten_query}
   
    citations=[]
    context=[]
    for i in hits:
        if i["doc_id"] not in citations:
            citations.append(i["doc_id"])
        context.append(f"规则编号{i['doc_id']}:\n{i['text']}")
    line="\n\n".join(context)

    message=[{"role":"system","content":POLICY_SYSTEM_PROMPT},
              {"role":"user","content":f"请严格依据以下参考资料回答用户问题:\n{line}\n\n用户问题:{rewritten_query}"}]

    try:
        resp=client.chat.completions.create(model=settings.llm_model,temperature=0.0,messages=message)
        answer_text=(resp.choices[0].message.content or "").strip()
        return {"answer":answer_text,"refused":False,"citations":citations,"rewritten_query":rewritten_query,"top_score":hits[0]["rerank_score"]}
    except Exception as exc:
        logger.warning(f"network error {exc}")
        return []