"""P-D5 单测：验证 V2 混合检索（ACTIVE 元数据过滤 + BM25 稀疏检索 + RRF 倒数秩融合）。"""
from app.rag.hybrid import rrf_fuse, search_hybrid_v2


def test_rrf_fuse_promotes_dual_ranked_candidate():
    """离线验证：两路均靠前的双优块（#2 + #1）RRF 得分高于单科偏科块（#1 + 未上榜）。"""
    dense = [
        {"id": 101, "text": "游戏本激活规则"},
        {"id": 102, "text": "VR头显激活规则"},
    ]
    bm25 = [
        {"id": 102, "text": "VR头显激活规则"},
        {"id": 103, "text": "耳机拆封规则"},
    ]
    fused = rrf_fuse(dense, bm25, k=60, top_n=3)
    assert fused[0]["id"] == 102
    expected = round(1.0 / 62 + 1.0 / 61, 6)
    assert fused[0]["rrf_score"] == expected


def test_hybrid_v2_filters_deprecated_and_hits_exact_terms():
    """在线验证：V2 同时拦截 2024 废止旧规、精准命中 VR头显专有名词与生鲜 20%-40% 阶梯表。"""
    r1 = search_hybrid_v2("policies_v1", "退款满多少元需要人工审批？", top_n=1)[0]
    assert r1["status"] == "ACTIVE"
    assert "200 元" in r1["text"]

    r2 = search_hybrid_v2("policies_v1", "VR头显激活送的游戏还能7天无理由退吗？", top_n=1)[0]
    assert "VR头显" in r2["text"]
    assert "ERR-3C-VR14" in r2["text"]

    r3 = search_hybrid_v2("policies_v1", "车厘子坏果率35%怎么赔付？", top_n=1)[0]
    assert "20% - 40%" in r3["text"]
    assert "PLUS会员赔付比例" in r3["text"]
