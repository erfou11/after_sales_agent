"""中英文 BM25 关键词检索与 RRF 排名融合。"""
import math
import re
from collections import Counter

from app.rag.store import PolicyScope, fetch_all_chunks, search_dense

BM25_K1 = 1.5
BM25_B = 0.75


# TODO: 第 2 步 —— 实现 tokenize(text: str) -> list[str] 与 search_bm25(collection_name: str, query: str, limit: int = 15, only_active: bool = True) -> list[dict]
def tokenize(text:str)->list[str]:
    tokens=[]
    text=text.lower()
    en_num=re.findall(r"[a-z0-9]+",text)
    tokens.extend(en_num)
    cn=re.findall(r"[\u4e00-\u9fff]+",text)
    for seg in  cn:
        if(len(seg)==1):tokens.append(seg)
        else:
            for i in range(len(seg)-1):
                tmp=seg[i:i+2]
                tokens.append(tmp)
    return tokens

def search_bm25(
    collection_name: str, query: str, limit: int = 15, only_active: bool = True,
    *, scope: PolicyScope | None = None,
) -> list[dict]:
    chunks = fetch_all_chunks(collection_name, only_active=only_active, scope=scope)
    return rank_bm25(chunks, query, limit)


def rank_bm25(chunks: list[dict], query: str, limit: int = 15) -> list[dict]:
    """对过滤后的片段计算 Okapi BM25。在线检索与网关离线回放共用此函数。"""
    query_terms = Counter(tokenize(query))
    if not chunks or not query_terms or limit <= 0:
        return []

    term_counts = []
    lengths = []
    df = Counter()
    for chunk in chunks:
        terms = tokenize(chunk["text"])
        counts = Counter(terms)
        term_counts.append(counts)
        lengths.append(len(terms))
        df.update(counts.keys())  # 同一个词在一段里出现多次，文档频率仍只加 1。

    n = len(chunks)
    avg_len = sum(lengths) / n
    if not avg_len:
        return []

    # 平滑 IDF，保留查询中重复词的权重。即使所有片段都含该词，也有正分。
    weights = {
        term: repetitions * math.log1p((n - df[term] + 0.5) / (df[term] + 0.5))
        for term, repetitions in query_terms.items()
    }
    scored = []
    for chunk, counts, length in zip(chunks, term_counts, lengths):
        length_norm = BM25_K1 * (1 - BM25_B + BM25_B * length / avg_len)
        score = 0.0
        for term, weight in weights.items():
            tf = counts[term]
            if tf:
                # 分母中的 tf 让重复出现的词每次加分更少。
                score += weight * tf * (BM25_K1 + 1) / (tf + length_norm)
        if score > 0:
            scored.append((score, chunk))

    # RRF 使用名次。先用原始分数排序，再对外展示四位小数。
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {**chunk, "bm25_score": round(score, 4)}
        for score, chunk in scored[:limit]
    ]


# TODO: 第 3 步 —— 实现 rrf_fuse(dense_hits: list[dict], bm25_hits: list[dict], k: int = 60, top_n: int = 5) -> list[dict] 与 search_hybrid_v2(...)
def rrf_fuse(dense_hits:list[dict],bm25_hits:list[dict],k:int=60,top_n:int=5)->list[dict]:
    rrf_scores=Counter()
    chunk_map={}
    for i in range(len(dense_hits)):
        rank=i+1
        item=dense_hits[i]
        cid=item["id"]
        rrf_scores[cid]+=1.0/(k+rank)
        if cid not in chunk_map:
            chunk_map[cid]=item.copy()
    for i in range(len(bm25_hits)):
        rank=i+1
        item=bm25_hits[i]
        cid=item["id"]
        rrf_scores[cid]+=1.0/(k+rank)
        if cid not in chunk_map:
            chunk_map[cid]=item.copy()
    fused=[]
    for cid,s in rrf_scores.items():
        doc=chunk_map[cid]
        doc["rrf_score"]=round(s,6)
        fused.append(doc)
    fused.sort(key=lambda x:x["rrf_score"],reverse=True)
    return fused[:top_n]


def search_hybrid_v2(
    collection_name: str, query: str, top_n: int = 5, recall_k: int = 15, only_active: bool = True,
    *, scope: PolicyScope | None = None,
) -> list[dict]:
    dense_hits = search_dense(collection_name, query, limit=recall_k, only_active=only_active, scope=scope)
    bm25_hits = search_bm25(collection_name, query, limit=recall_k, only_active=only_active, scope=scope)
    return rrf_fuse(dense_hits, bm25_hits, top_n=top_n)
