"""P-D5（升级 V2）：轻量中英文 BM25 稀疏检索 + RRF 倒数秩双路融合（全部亲手实现）。"""
import math
import re
from collections import Counter

from app.rag.store import fetch_all_chunks, search_dense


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

def search_bm25(collection_name:str,query:str,limit:int=15,only_active:bool=True)->list[dict]:
    chunks=fetch_all_chunks(collection_name=collection_name,only_active=only_active)
    q=tokenize(query)
    doc_counters=[]
    doc_lens=[]
    df=Counter()
    for ch in chunks:
        words=tokenize(ch["text"])
        cnt=Counter(words)
        doc_counters.append(cnt)
        doc_lens.append(len(words))
        for w in cnt.keys():
            df[w]+=1
    n_docs=len(chunks)
    avg_len=sum(doc_lens)/n_docs
    scored=[]
    for i in range(n_docs):
        score=0.0
        for  w in q:
            tf=doc_counters[i].get(w,0)
            if not tf:
                continue;
            else:
                idf=math.log((n_docs-df[w])/(df[w]+0.5)+1)
                tf_norm=(tf*2.5)/(0.25+0.75*(doc_lens[i]/avg_len))
                score+=idf*tf_norm
        if score>0:
            item=chunks[i].copy() 
            item["bm25_score"]=round(score,4)
            scored.append(item)
    def get_score(x:dict)->float:
        return x["bm25_score"]
    scored.sort(key=get_score,reverse=True)
    return scored[:limit]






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


def search_hybrid_v2(collection_name:str,query:str,top_n:int=5,recall_k:int=15,only_active:bool=True)->list[dict]:
    dense_hits=search_dense(collection_name,query,limit=recall_k,only_active=only_active)
    bm25_hits=search_bm25(collection_name,query,limit=recall_k,only_active=only_active)
    return rrf_fuse(dense_hits,bm25_hits,top_n=top_n)