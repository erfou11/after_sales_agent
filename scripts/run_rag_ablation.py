"""在固定题集上测 V0–V3 检索。向量化和重排会请求模型服务，不生成问答。"""
import hashlib
import json
import time
from pathlib import Path

from app.config import settings
from app.rag.eval_metrics import score_single_query, summarize_metrics
from app.rag.hybrid import BM25_B, BM25_K1, search_hybrid_v2
from app.rag.service import search_rag_v3
from app.rag.store import search_dense

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_SET_PATH = ROOT_DIR / "data" / "rag_eval_set.json"
REPORT_OUT_PATH = ROOT_DIR / "data" / "rag_ablation_report.json"
REFUSAL_THRESHOLD = 0.25


def check_refusal(hits: list[dict]) -> dict:
    """只判定生成前是否会被拦截。重排降级时，不能把 RRF 分数拿来比较。"""
    if not hits:
        return {"top_score": None, "refused": True}
    score = hits[0].get("rerank_score")
    degraded = hits[0].get("rerank_degraded", False)
    refused = not degraded and (score is None or score < REFUSAL_THRESHOLD)
    return {"top_score": score, "refused": refused}


def run_ablation() -> None:
    raw_dataset = EVAL_SET_PATH.read_bytes()
    dataset = json.loads(raw_dataset)
    pos_cases = [c for c in dataset if not c.get("is_ood")]
    ood_cases = [c for c in dataset if c.get("is_ood")]

    print(f"Loaded Golden Eval Set: {len(dataset)} total ({len(pos_cases)} positive, {len(ood_cases)} OOD negative)\n")

    v3_key = "V3 (V2粗排Top15 + Rerank精排Top5)"
    versions = {
        "V0 (定长切块 + 单路Dense)": lambda q: search_dense("policies_v0", q, limit=5, only_active=False),
        "V1 (保表头切块 + 单路Dense)": lambda q: search_dense("policies_v1", q, limit=5, only_active=False),
        "V2 (ACTIVE过滤 + BM25 + RRF)": lambda q: search_hybrid_v2("policies_v1", q, top_n=5, recall_k=15, only_active=True),
        v3_key: lambda q: search_rag_v3("policies_v1", q, recall_top_n=15, final_top_n=5)["hits"],
    }

    all_summaries: dict[str, dict] = {}
    per_query_ranks: dict[str, dict[str, int | None]] = {c["qid"]: {} for c in pos_cases}
    degraded_qids = []
    positive_gate = {}

    for ver_name, search_fn in versions.items():
        records = []
        latencies = []
        for case in pos_cases:
            t0 = time.perf_counter()
            hits = search_fn(case["query"])
            cost_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(cost_ms)
            if ver_name == v3_key:
                positive_gate[case["qid"]] = check_refusal(hits)
                if hits and hits[0].get("rerank_degraded"):
                    degraded_qids.append(case["qid"])

            sc = score_single_query(
                hits=hits,
                expected_doc_id=case["expected_doc_id"],
                must_contain=case["must_contain"],
                k=5,
            )
            records.append(sc)
            per_query_ranks[case["qid"]][ver_name] = sc["first_hit_rank"]

        summary = summarize_metrics(records, latencies)
        summary["top1_hits"] = sum(r["first_hit_rank"] == 1 for r in records)
        all_summaries[ver_name] = summary
        print(
            f"[DONE] {ver_name}: Top1={summary['top1_hits']}/{len(records)}, "
            f"Recall@5={summary['recall_at_5']:.4f}, "
            f"MRR={summary['mrr']:.4f}, Avg={summary['avg_ms']}ms, P95={summary['p95_ms']}ms"
        )

    # 只评估 V3 的无关问题拦截，其他三版未运行这组题。
    ood_details = []
    for case in ood_cases:
        hits = search_rag_v3("policies_v1", case["query"], recall_top_n=15, final_top_n=5)["hits"]
        if hits and hits[0].get("rerank_degraded"):
            degraded_qids.append(case["qid"])
        ood_details.append({"qid": case["qid"], "query": case["query"], **check_refusal(hits)})

    v3_refused = sum(row["refused"] for row in ood_details)
    ood_rate = round(v3_refused / len(ood_cases), 4) if ood_cases else 0.0
    false_refusals = [qid for qid, row in positive_gate.items() if row["refused"]]
    print(f"V3 生成前误拦 {len(false_refusals)}/{len(pos_cases)} 道规则题: {false_refusals}")

    print("\n================ Markdown 消融实验总表 ================\n")
    print("| 版本 | 核心改动 | 首位命中 | Recall@5 | MRR@5 | 无关题拦截率 | 平均 / P95 检索延迟 |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    ver_keys = list(versions.keys())
    notes = [
        "`naive_fixed_chunk(260)` + Qdrant 余弦 Top-5",
        "`chunk_mark_down_v1(380)` 跨块自动继承标题与表头",
        f"生效过滤 + BM25(k1={BM25_K1}, b={BM25_B}) + RRF(k=60)",
        f"{settings.rerank_model} 重排 Top-15→5，生成前分数阈值 {REFUSAL_THRESHOLD}",
    ]
    for idx, vk in enumerate(ver_keys):
        s = all_summaries[vk]
        ood_str = "未测"
        if vk == v3_key and ood_cases:
            ood_str = f"{ood_rate * 100:.1f}% ({v3_refused}/{len(ood_cases)})"
        print(
            f"| **{vk.split()[0]}** | {notes[idx]} | {s['top1_hits']}/{s['count']} | "
            f"**{s['recall_at_5'] * 100:.1f}%** | "
            f"**{s['mrr']:.4f}** | {ood_str} | {s['avg_ms']}ms / {s['p95_ms']}ms |"
        )

    # 同一道题可能先升后降。逐阶段比较，不从名次推断是哪个改动起了作用。
    print("\n================ 正确条款在前五名中的位置变化 ================\n")
    for previous, current in zip(ver_keys, ver_keys[1:]):
        for case in pos_cases:
            ranks = per_query_ranks[case["qid"]]
            a, b = ranks[previous], ranks[current]
            if a == b:
                continue
            trend = "上升" if a is None or (b is not None and b < a) else "下降"
            print(
                f"[{previous.split()[0]} → {current.split()[0]} {trend}] "
                f"{case['qid']} {a or '未命中'} → {b or '未命中'}  {case['query']}"
            )

    if degraded_qids:
        print(f"[WARN] 重排降级，使用了 RRF 顺序的题目: {degraded_qids}")
    report_payload = {
        "config": {
            "eval_set_sha256": hashlib.sha256(raw_dataset).hexdigest(),
            "embedding_model": settings.embedding_model,
            "rerank_model": settings.rerank_model,
            "bm25": {"k1": BM25_K1, "b": BM25_B},
            "refusal_threshold": REFUSAL_THRESHOLD,
        },
        "rerank_degraded_qids": degraded_qids,
        "v3_positive_gate": positive_gate,
        "eval_count": {"total": len(dataset), "positive": len(pos_cases), "ood_negative": len(ood_cases)},
        "summaries": all_summaries,
        "v3_ood_refusal_rate": ood_rate,
        "ood_details": ood_details,
        "per_query_ranks": per_query_ranks,
    }
    REPORT_OUT_PATH.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full trace to: {REPORT_OUT_PATH}")


if __name__ == "__main__":
    run_ablation()
