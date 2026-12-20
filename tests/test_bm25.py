"""只测词项打分，不需要访问向量库和模型服务。"""
from math import log

import pytest

from app.rag.hybrid import rank_bm25


def test_term_frequency_saturates_for_equal_length_chunks():
    chunks = [
        {"text": "vr glass screen"},
        {"text": "vr vr screen"},
        {"text": "vr vr vr"},
        {"text": "shirt hat glove"},
    ]
    hits = rank_bm25(chunks, "VR")
    assert [h["text"] for h in hits] == [c["text"] for c in chunks[2::-1]]
    once, twice, three_times = [h["bm25_score"] for h in reversed(hits)]
    # N=4, df=3, dl=avgdl。k1=1.5 时，三种词频的权重分别是 1、10/7、5/3。
    idf = log(10 / 7)
    assert [once, twice, three_times] == pytest.approx(
        [idf, idf * 10 / 7, idf * 5 / 3], abs=0.00005
    )
    assert 0 < three_times - twice < twice - once < once


def test_common_term_still_matches_and_shorter_chunk_ranks_higher():
    chunks = [{"text": "退货 商品 条件"}, {"text": "退货"}]
    hits = rank_bm25(chunks, "退货")
    # 两段都含查询词时，平滑后的 IDF 仍大于零。分词后长度为 3、1，均值为 2。
    assert [h["text"] for h in hits] == ["退货", "退货 商品 条件"]
    assert [h["bm25_score"] for h in hits] == pytest.approx(
        [log(6 / 5) * 40 / 31, log(6 / 5) * 40 / 49], abs=0.00005
    )


def test_document_frequency_counts_a_term_once_per_chunk():
    chunks = [{"text": "vr vr vr"}, {"text": "vr glass screen"}, {"text": "hat shirt glove"}]
    # 第一段重复出现三次，仍然只有两段命中。
    hits = rank_bm25(chunks, "vr")
    assert [h["bm25_score"] for h in hits] == pytest.approx(
        [log(8 / 5) * 5 / 3, log(8 / 5)], abs=0.00005
    )


def test_rare_terms_and_repeated_query_terms_keep_their_weight():
    equal_length = [{"text": "vr"}, {"text": "vr"}, {"text": "glass"}]
    assert rank_bm25(equal_length, "vr glass", limit=1)[0]["text"] == "glass"
    assert rank_bm25(equal_length, "vr vr vr glass", limit=1)[0]["text"] == "vr"


def test_sort_before_rounding_for_display():
    # 同样长的两段。第 2 段分数略高，但四舍五入后都显示为 0.4482。
    chunks = [{"id": 1, "text": "a " * 88 + "b"}, {"id": 2, "text": "a " * 89}]
    hits = rank_bm25(chunks, "a")
    assert [(h["id"], h["bm25_score"]) for h in hits] == [(2, 0.4482), (1, 0.4482)]


def test_ties_keep_input_order_and_scoring_does_not_mutate_chunks():
    chunks = [{"id": 7, "text": "VR 头显"}, {"id": 4, "text": "vr 头显"}]
    assert [h["id"] for h in rank_bm25(chunks, "头显 VR")] == [7, 4]
    assert [h["id"] for h in rank_bm25(chunks, "VR", limit=1)] == [7]
    assert all("bm25_score" not in chunk for chunk in chunks)


@pytest.mark.parametrize(
    ("chunks", "query", "limit"),
    [
        ([], "退货", 5),
        ([{"text": ""}, {"text": "。"}], "退货", 5),
        ([{"text": "退货"}], " ?", 5),
        ([{"text": "退货"}], "退款", 5),
        ([{"text": "退货"}], "退货", 0),
    ],
)
def test_empty_input_or_no_match(chunks, query, limit):
    assert rank_bm25(chunks, query, limit) == []
