"""离线对照旧关键词榜与当前 BM25。固定向量榜，不请求百炼或 Qdrant，不重跑重排。"""
import hashlib
import json

from app.rag.chunker import chunk_mark_down_v1
from app.rag.eval_metrics import score_single_query
from app.rag.hybrid import rank_bm25, rrf_fuse
from app.rag.store import POLICY_DIR, parse_policy_file

SNAPSHOT = POLICY_DIR.parent / "evals" / "2026-12-14-bm25"


def verify(data: bytes, digest: str, label: str) -> None:
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{label}已改变，不能继续用旧的片段编号对照。")


def replay() -> dict:
    comparison = json.loads((SNAPSHOT / "comparison.json").read_bytes())
    source = comparison["source"]
    raw = (POLICY_DIR.parent / "rag_eval_set.json").read_bytes()
    verify(raw, source["eval_set_sha256"], "题集")
    candidates = (SNAPSHOT / source["frozen_candidates"]).read_bytes()
    verify(candidates, source["frozen_candidates_sha256"], "候选列表")
    frozen = json.loads(candidates)

    # 与入库时的编号一致，先给所有片段编号，再过滤失效条款。
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        meta, body = parse_policy_file(path)
        for text in chunk_mark_down_v1(body):
            chunks.append({**meta, "text": text, "id": len(chunks) + 1})
    encoded = json.dumps(chunks, sort_keys=True, ensure_ascii=False).encode()
    verify(encoded, source["policies_v1_sha256"], "语料或切块结果")
    active = {c["id"]: c for c in chunks if c["status"] == "ACTIVE"}

    rows = {}
    for case in json.loads(raw):
        if case.get("is_ood"):
            continue
        qid = case["qid"]
        saved = frozen[qid]
        dense = [active[i] for i in saved["dense"]]
        old = [active[i] for i in saved["legacy_keyword"]]
        new = rank_bm25(list(active.values()), case["query"], limit=source["keyword_candidates"])
        rows[qid] = {}
        for label, hits in (("before", old), ("current", new)):
            fused = rrf_fuse(dense, hits, k=source["rrf_k"], top_n=source["rank_limit"])
            rows[qid][label] = {
                stage: score_single_query(
                    results, case["expected_doc_id"], case["must_contain"], k=source["rank_limit"]
                )["first_hit_rank"]
                for stage, results in (("keyword", hits), ("v2", fused))
            }
    return rows


if __name__ == "__main__":
    rows = replay()
    for stage, name in (("keyword", "关键词"), ("v2", "固定向量结果 + RRF")):
        print(name)
        for label in ("before", "current"):
            ranks = [row[label][stage] for row in rows.values()]
            mrr = sum(1 / rank for rank in ranks if rank) / len(ranks)
            print(f"  {label}: Top1={ranks.count(1)}/{len(ranks)}, MRR@5={mrr:.4f}")
        for qid, row in rows.items():
            a, b = row["before"][stage], row["current"][stage]
            if a != b:
                print(f"  {qid}: {a} -> {b}")
