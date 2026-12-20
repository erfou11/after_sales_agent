"""P-D7/D8 核心算分器单元测试（纯内存零网络调用，0.1 秒秒验）。"""
from app.rag.eval_metrics import is_chunk_hit, score_single_query, summarize_metrics


def test_is_chunk_hit_checks_doc_id_and_all_keywords():
    chunk = {
        "doc_id": "POL-FRESH-01",
        "text": "| PLUS会员赔付比例 |\n| 20% - 40% | 退实付金额的 60% |",
    }
    assert is_chunk_hit(chunk, "POL-FRESH-01", ["PLUS会员赔付比例", "60%"]) is True
    assert is_chunk_hit(chunk, "POL-FRESH-OLD", ["60%"]) is False
    assert is_chunk_hit(chunk, "POL-FRESH-01", ["黑卡BLACK会员政策"]) is False


def test_score_single_query_and_summarize_metrics():
    q1_hits = [
        {"doc_id": "POL-3C-01", "text": "智能手机规则"},
        {"doc_id": "POL-3C-01", "text": "家用NAS规则"},
        {"doc_id": "POL-3C-01", "text": "VR头显 已激活 不支持无理由"},
    ]
    r1 = score_single_query(q1_hits, "POL-3C-01", ["VR头显", "不支持无理由"], k=5)
    assert r1 == {"hit": 1, "rr": 1.0 / 3, "first_hit_rank": 3}

    q2_hits = [{"doc_id": "POL-FRESH-01", "text": "车厘子 20% - 40% 60%"}]
    r2 = score_single_query(q2_hits, "POL-FRESH-01", ["20% - 40%", "60%"], k=5)
    assert r2 == {"hit": 1, "rr": 1.0, "first_hit_rank": 1}

    q3_hits = [{"doc_id": "POL-FRESH-OLD", "text": "榴莲 48 小时"}]
    r3 = score_single_query(q3_hits, "POL-FRESH-01", ["榴莲"], k=5)
    assert r3 == {"hit": 0, "rr": 0.0, "first_hit_rank": None}

    summary = summarize_metrics([r1, r2, r3], [120.0, 95.0, 260.0])
    assert summary["count"] == 3
    assert summary["recall_at_5"] == 0.6667
    assert summary["mrr"] == 0.4444
    assert summary["avg_ms"] == 158.3
    assert summary["p95_ms"] == 260.0
