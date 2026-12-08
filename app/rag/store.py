"""第 1 站（文档解析 + V0 傻瓜切块靶子） & 第 4 站（Qdrant 建库写入与检索底座，请亲手实现）。"""
from pathlib import Path
from typing import Callable
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams,Filter,MatchValue,FieldCondition

from app.config import settings
from app.rag.embedder import embed_texts

POLICY_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "policies"


def parse_policy_file(md_path: Path) -> tuple[dict[str, str], str]:
    """【已备好杂活】读取单篇 .md 规则文件，拆出顶部 --- 元数据字典 meta 与正文字符串 body。"""
    raw = md_path.read_text(encoding="utf-8")
    meta: dict[str, str] = {"source_file": md_path.name}
    body = raw
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---\n", 4)
        if end_idx != -1:
            for line in raw[4:end_idx].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = raw[end_idx + 5 :].strip()
    return meta, body


def naive_fixed_chunk(text: str, max_chars: int = 260, overlap: int = 30) -> list[str]:
    """【已备好 V0 对照靶子】完全不管标题和表格表头，凑够字数就直接一刀切。"""
    chunks: list[str] = []
    curr = ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(curr) + 1 + len(line) <= max_chars:
            curr = f"{curr}\n{line}" if curr else line
        else:
            if curr:
                chunks.append(curr)
                tail = curr[-overlap:]
                curr = f"{tail}\n{line}"
            else:
                chunks.append(line[:max_chars])
                curr = line[max_chars:]
    if curr:
        chunks.append(curr)
    return chunks


# TODO: 1. 实现 get_qdrant() -> QdrantClient
def get_qdrant()->QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


# TODO: 2. 实现 ingest_policies(collection_name: str, chunk_fn: Callable[[str], list[str]]) -> int
def ingest_policies(collection_name:str,chunk_fn)->int:
    qdrant=get_qdrant()
    if qdrant.collection_exists(collection_name):
        qdrant.delete_collection(collection_name)
    qdrant.create_collection(collection_name=collection_name,
                             vectors_config=VectorParams(size=settings.embedding_dim,
                                                         distance=Distance.COSINE))
    texts=[]
    payloads=[]
    for md_path in  sorted(POLICY_DIR.glob("*.md")):
        meta,body=parse_policy_file(md_path)
        for ch in chunk_fn(body):
            texts.append(ch)
            info=meta.copy()
            info["text"]=ch
            payloads.append(info)
    vectors=embed_texts(texts)
    points=[]
    for v in range(len(texts)):
        tmp=PointStruct(id=v+1,vector=vectors[v],payload=payloads[v])
        points.append(tmp)
    qdrant.upsert(collection_name=collection_name,points=points)
    return len(points)
            
    

# TODO: 3. 实现 search_dense(collection_name: str, query: str, limit: int = 5) -> list[dict]
def search_dense(collection_name:str,query:str,limit:int=5,only_active:bool=False)->list[dict]:
    q_filter=None
    if only_active:
        q_filter=Filter(must=[FieldCondition(key="status",match=MatchValue(value="ACTIVE"))])
    q_emb=embed_texts([query])[0]
    qdrant=get_qdrant()
    resp=qdrant.query_points(collection_name=collection_name,query=q_emb,limit=limit,query_filter=q_filter)
    result=[]
    for pt in resp.points:
        item=pt.payload.copy()
        item["score"]=round(pt.score,4)
        item["id"]=pt.id
        result.append(item)
    return result

#读取qdrant中切好chunks给BM25计算
def fetch_all_chunks(collection_name:str,only_active:bool=True)->list[dict]:
    q_filter=None
    items=[]
    if only_active:
        q_filter=Filter(must=[FieldCondition(key="status",match=MatchValue(value="ACTIVE"))])
    records,_=get_qdrant().scroll(collection_name=collection_name,scroll_filter=q_filter,limit=500)
    for pt in records:
        item=pt.payload.copy()
        
        item["id"]=pt.id
        items.append(item)
        
    return items
        
