"""第 1 站（文档解析 + V0 傻瓜切块靶子） & 第 4 站（Qdrant 建库写入与检索底座，请亲手实现）。"""
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import settings
from app.rag.chunker import chunk_mark_down_v1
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


@dataclass(frozen=True)
class PolicyScope:
    """一次检索允许使用的生效版本。保留原文切块，核对同名同日但内容过期的索引。"""

    doc_id: str
    source_file: str
    effective_date: str
    chunks: tuple[str, ...]

    def metadata(self) -> dict[str, str]:
        return {
            "status": "ACTIVE",
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "effective_date": self.effective_date,
        }

    def matches(self, hit: dict) -> bool:
        return hit.get("text") in self.chunks and all(
            hit.get(key) == value for key, value in self.metadata().items()
        )


def active_policy_scope(doc_id: str, directory: Path = POLICY_DIR) -> PolicyScope | None:
    """在召回前确定唯一生效版本，避免 Top K 隐藏冲突或缺失的版本。"""
    scope = None
    today = date.today()
    for path in sorted(directory.glob("*.md")):
        meta, body = parse_policy_file(path)
        if meta.get("status") != "ACTIVE" or meta.get("doc_id") != doc_id:
            continue
        try:
            effective = date.fromisoformat(meta["effective_date"])
        except (KeyError, ValueError):
            return None
        if effective > today:
            continue
        if scope is not None or meta["source_file"] != path.name:
            return None
        scope = PolicyScope(doc_id, path.name, meta["effective_date"], tuple(chunk_mark_down_v1(body)))
    return scope


def _policy_filter(only_active: bool, scope: PolicyScope | None) -> Filter | None:
    """向量查询和 BM25 读取使用相同的过滤条件，在各自排名之前生效。"""
    fields = {"status": "ACTIVE"} if only_active else {}
    if scope is not None:
        fields = scope.metadata()
    if not fields:
        return None
    return Filter(must=[
        FieldCondition(key=key, match=MatchValue(value=value)) for key, value in fields.items()
    ])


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
def get_qdrant(*, timeout: int | None = None) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, timeout=timeout)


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
def search_dense(
    collection_name: str, query: str, limit: int = 5, only_active: bool = False,
    *, scope: PolicyScope | None = None,
) -> list[dict]:
    q_filter = _policy_filter(only_active, scope)
    timeout = 3 if scope else None
    q_emb = embed_texts([query], timeout=timeout)[0]
    qdrant = get_qdrant(timeout=timeout)
    resp = qdrant.query_points(
        collection_name=collection_name, query=q_emb, limit=limit, query_filter=q_filter
    )
    result=[]
    for pt in resp.points:
        item=pt.payload.copy()
        item["score"]=round(pt.score,4)
        item["id"]=pt.id
        result.append(item)
    return result

# 读取 Qdrant 中切好的片段给 BM25 计算。
def fetch_all_chunks(
    collection_name: str, only_active: bool = True, *, scope: PolicyScope | None = None
) -> list[dict]:
    q_filter = _policy_filter(only_active, scope)
    qdrant = get_qdrant(timeout=3 if scope else None)
    items = []
    offset = None
    while True:
        records, offset = qdrant.scroll(
            collection_name=collection_name, scroll_filter=q_filter, limit=500, offset=offset
        )
        items.extend({**pt.payload, "id": pt.id} for pt in records)
        if offset is None:
            break
    return items
        
