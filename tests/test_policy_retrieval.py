"""普通问答和条款工具共用检索层。内存 Qdrant 配合模型替身，测试不访问云服务。"""

from unittest.mock import Mock, patch

import httpx
import pytest
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.agent import policy
from app.config import settings
from app.rag import embedder, hybrid, reranker, service, store


@pytest.fixture(autouse=True)
def no_providers(monkeypatch):
    monkeypatch.setattr(settings, "sales_offline", True)
    monkeypatch.setattr(service, "client", None)
    monkeypatch.setattr(store, "embed_texts", Mock(return_value=[[1.0, 0.0]]))
    monkeypatch.setattr(reranker.httpx, "post", Mock(side_effect=AssertionError("不应访问网络")))


@pytest.fixture
def index(monkeypatch):
    """真实过滤、打分、融合、重排协议。向量故意让干扰项排在有效条款之前。"""
    db = QdrantClient(":memory:")
    db.create_collection("policies_v1", vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    points = []
    for doc in sorted({spec.doc_id for spec in policy.SOURCES.values()}):
        scope = store.active_policy_scope(doc)
        for text in scope.chunks:
            points.append(
                PointStruct(
                    id=len(points), vector=[0.0, 1.0], payload={**scope.metadata(), "text": text}
                )
            )
    db.upsert("policies_v1", points)
    monkeypatch.setattr(store, "get_qdrant", lambda **kw: db)
    monkeypatch.setattr(settings, "sales_offline", False)
    monkeypatch.setattr(settings, "sales_lab_tests", False)

    def reverse_order(**kwargs):
        body = kwargs["json"]
        n = len(body["input"]["documents"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", "https://invalid.test"),
            json={
                "output": {
                    "results": [
                        {"index": i, "relevance_score": 0.9}
                        for i in list(reversed(range(n)))[: body["parameters"]["top_n"]]
                    ]
                }
            },
        )

    monkeypatch.setattr(reranker.httpx, "post", Mock(side_effect=reverse_order))
    yield db
    db.close()


@pytest.mark.parametrize("topic", sorted(policy.SOURCES))
def test_online_and_offline_return_identical_verified_evidence(index, topic):
    spec = policy.SOURCES[topic]
    with patch.object(settings, "sales_offline", True):
        expected = policy.retrieve(topic)
    assert expected is not None
    with patch.object(service, "search_rag_v3", wraps=service.search_rag_v3) as retrieve:
        actual = policy.retrieve(topic)
    assert expected["retrieval_source"] == "lexical"
    assert actual == {**expected, "retrieval_source": "live"}
    assert retrieve.call_count == 1
    assert retrieve.call_args.args == ("policies_v1", spec.query)
    assert set(retrieve.call_args.kwargs) == {"scope"}
    store.embed_texts.assert_called_once_with([spec.query], timeout=3)
    assert reranker.httpx.post.call_count == 1
    payload = reranker.httpx.post.call_args.kwargs["json"]
    sent = payload["input"]
    assert sent["query"] == spec.query
    assert set(sent["documents"]) == set(retrieve.call_args.kwargs["scope"].chunks)
    assert payload["parameters"]["top_n"] == len(sent["documents"])


def test_same_filter_precedes_both_rankings_and_does_not_leak_to_normal_questions(index):
    scope = store.active_policy_scope("POL-RISK-01")
    query = policy.SOURCES["refund_review"].query
    changes = [
        {"doc_id": "OTHER"},
        {"source_file": "other.md"},
        {"effective_date": "2020-01-01"},
        {"status": "EXPIRED"},
    ]
    index.upsert(
        "policies_v1",
        [
            PointStruct(
                id=100 + i,
                vector=[1.0, 0.0],
                payload={**scope.metadata(), **changes[i % 4], "text": query + " 999 元"},
            )
            for i in range(20)
        ],
    )
    with patch.object(hybrid, "rrf_fuse", wraps=hybrid.rrf_fuse) as fuse:
        assert policy.retrieve("refund_review")["threshold"] == "200"
    dense, keyword = fuse.call_args.args
    for route in (dense, keyword):
        assert route and all(scope.matches(hit) for hit in route)
    # 普通问答仍能查其他有效文档，不能把上一次工具的限定范围带过来。
    hits = service.search_rag_v3("policies_v1", query)["hits"]
    assert any(hit["doc_id"] == "OTHER" for hit in hits)
    assert all(hit["status"] == "ACTIVE" for hit in hits)


def test_stale_index_body_is_rejected_before_rerank(index):
    scope = store.active_policy_scope("POL-RISK-01")
    stale = {**scope.metadata(), "text": "仅退款申请金额超过 999 元"}
    index.upsert("policies_v1", [PointStruct(id=999, payload=stale, vector=[1.0, 0.0])])
    assert policy.retrieve("refund_review") is None
    reranker.httpx.post.assert_not_called()


def test_no_hit_cannot_be_replaced_with_an_answer_from_disk(index):
    index.create_collection("empty", vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    with patch.object(service, "POLICY_COLLECTION", "empty"):
        assert policy.retrieve("shipping") is None
    reranker.httpx.post.assert_not_called()


def test_reranker_timeout_only_allows_verified_text(index):
    reranker.httpx.post.side_effect = httpx.ReadTimeout("测试超时")
    rule = policy.retrieve("review_limits")
    assert rule["limits"] == {"仅退款": "200", "退货退款": "500"}
    assert rule["rerank_degraded"]
    assert reranker.httpx.post.call_count == 1


def test_shipping_follows_changed_text_without_assuming_who_pays(tmp_path, monkeypatch):
    original = next(policy.POLICY_DIR.glob("08_*.md"))
    (tmp_path / original.name).write_text(original.read_text().replace("商家", "卖方"))
    monkeypatch.setattr(policy, "POLICY_DIR", tmp_path)
    assert "由卖方承担" in policy.retrieve("shipping")["evidence"]
    assert "商家" not in policy.SOURCES["shipping"].query


@pytest.mark.parametrize("other", ["仅退款申请金额超过 220 元", "退货退款申请金额超过 500 元"])
def test_hidden_conflict_or_missing_second_clause_cannot_pass(tmp_path, monkeypatch, other):
    (tmp_path / "risk.md").write_text(
        "---\ndoc_id: POL-RISK-01\nstatus: ACTIVE\neffective_date: 2024-01-01\n---\n"
        f"## 第一节\n仅退款申请金额超过 210 元\n## 第二节\n{other}\n"
    )
    monkeypatch.setattr(policy, "POLICY_DIR", tmp_path)
    scope = store.active_policy_scope("POL-RISK-01", tmp_path)
    first_only = {**scope.metadata(), "text": scope.chunks[0]}
    topic = "refund_review" if other.startswith("仅退款") else "review_limits"
    with patch.object(service, "search_rag_v3", return_value={"hits": [first_only]}):
        assert policy.retrieve(topic) is None


def test_lab_chat_model_does_not_turn_on_external_retrieval(monkeypatch):
    monkeypatch.setattr(settings, "sales_offline", False)
    monkeypatch.setattr(settings, "sales_lab_tests", True)
    assert policy.retrieve("return_review")["threshold"] == "500"
    store.embed_texts.assert_not_called()
    reranker.httpx.post.assert_not_called()


@pytest.mark.parametrize("bad", ["不超过 200 元", "超过 0 元", "超过 0.001 元", "超过 200 元或 500 元"])
def test_invalid_comparison_cannot_become_an_approval_limit(tmp_path, monkeypatch, bad):
    (tmp_path / "risk.md").write_text(
        "---\ndoc_id: POL-RISK-01\nstatus: ACTIVE\neffective_date: 2024-01-01\n---\n"
        f"仅退款申请金额{bad}\n"
    )
    monkeypatch.setattr(policy, "POLICY_DIR", tmp_path)
    assert policy.retrieve("refund_review") is None


def test_keyword_scan_keeps_scope_on_every_page(index):
    scope = store.active_policy_scope("POL-RISK-01")
    index.upsert(
        "policies_v1",
        [
            PointStruct(id=i, vector=[0.0, 1.0], payload={**scope.metadata(), "text": scope.chunks[0]})
            for i in range(100, 601)
        ],
    )
    hits = store.fetch_all_chunks("policies_v1", scope=scope)
    assert len(hits) == 501 + len(scope.chunks)
    assert len({h["id"] for h in hits}) == len(hits)
    assert all(scope.matches(hit) for hit in hits)


def test_embedding_provider_error_is_not_retried_or_bypassed(index, monkeypatch):
    calls = []

    def unavailable(request):
        calls.append(request)
        return httpx.Response(503, json={"error": {"message": "unavailable"}})

    with OpenAI(
        api_key="offline-placeholder",
        base_url="https://invalid.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(unavailable)),
    ) as client:
        monkeypatch.setattr(embedder, "client", client)
        monkeypatch.setattr(store, "embed_texts", embedder.embed_texts)
        assert policy.retrieve("shipping") is None
    assert len(calls) == 1
    assert calls[0].extensions["timeout"]["read"] == 3
    reranker.httpx.post.assert_not_called()
