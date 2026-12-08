"""P-D4 单测：验证 V1 结构化切块保留章节标题与跨块表头，并与 V0 基线对比。"""
from app.rag.chunker import chunk_mark_down_v1
from app.rag.store import POLICY_DIR, naive_fixed_chunk, parse_policy_file, search_dense


def test_chunk_v1_preserves_headers_and_table_columns():
    """离线验证：生鲜长表切分后，末尾『榴莲死包』所在块在 V0 丢表头，在 V1 完整保留标题与表头。"""
    _, body = parse_policy_file(POLICY_DIR / "01_fresh_damage_tier_2026.md")

    v0_chunks = naive_fixed_chunk(body)
    v0_durian = [c for c in v0_chunks if "榴莲空房/死包" in c][0]
    assert "PLUS会员赔付比例" not in v0_durian  # V0 丢失表头列名

    v1_chunks = chunk_mark_down_v1(body)
    assert len(v1_chunks) >= 3
    v1_durian = [c for c in v1_chunks if "榴莲空房/死包" in c][0]
    assert "# 生鲜水果坏果与腐损阶梯赔付细则" in v1_durian
    assert "## 二、坏果比例阶梯赔付核定标准表" in v1_durian
    assert "| 坏果数量占比区间 | 普通会员赔付比例 | PLUS会员赔付比例 |" in v1_durian


def test_qdrant_v1_search_returns_self_contained_table_chunk():
    """在线验证：Qdrant policies_v1 检索『榴莲死包』Top-1 同时包含规则数据行与完整表头。"""
    hits = search_dense("policies_v1", "榴莲死包怎么赔付？", limit=1)
    assert len(hits) == 1
    top_text = hits[0]["text"]
    assert "榴莲空房/死包" in top_text
    assert "PLUS会员赔付比例" in top_text
