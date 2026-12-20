"""评测中的检索排名和生成前拒答是两项独立指标。"""
import json
from unittest.mock import Mock

from app.rag import service
from scripts import replay_bm25
from scripts import run_rag_ablation as benchmark


def test_replay_matches_both_recorded_rankings_without_external_calls(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("排名回放只应读取本地文件")

    monkeypatch.setattr("socket.socket.connect", offline)
    expected = json.loads((replay_bm25.SNAPSHOT / "comparison.json").read_bytes())
    actual = replay_bm25.replay()
    assert actual.keys() == expected["first_hit_rank_at_5"].keys()
    for qid, row in expected["first_hit_rank_at_5"].items():
        for label, version in (("before", "before"), ("current", "after")):
            assert actual[qid][label] == {k: row[version][k] for k in ("keyword", "v2")}, qid


def test_gate_agrees_with_real_answer_entry_point(monkeypatch):
    # 只替换外部模型。正常重排、降级和无结果都走实际问答入口。
    client = Mock()
    create = client.chat.completions.with_raw_response.create
    create.return_value.parse.return_value.choices = [Mock(message=Mock(content="示例"))]
    monkeypatch.setattr(service, "client", client)
    result = {"rewritten_query": "退货"}
    monkeypatch.setattr(service, "search_rag_v3", lambda *args: result)
    base = {"doc_id": "P", "text": "退货规则", "status": "ACTIVE", "rerank_degraded": False}
    for hits in (
        [],
        [dict(base, rerank_score=0.2499)],
        [dict(base, rerank_score=0.25)],
        [dict(base, rerank_score=None, rerank_degraded=True)],
    ):
        result["hits"] = hits
        create.reset_mock()
        actual = service.answer_policy_query("退货")
        assert benchmark.check_refusal(hits)["refused"] == actual["refused"]
        assert create.called == (not actual["refused"])


def test_rank_one_can_still_be_rejected_and_degraded_query_is_visible(tmp_path, monkeypatch, capsys):
    cases = [
        {"qid": qid, "query": qid, "expected_doc_id": "P", "must_contain": ["退货"]}
        for qid in ("low", "at_threshold", "fallback")
    ]
    cases.append({"qid": "outside", "query": "outside", "is_ood": True})
    data, output = tmp_path / "cases.json", tmp_path / "report.json"
    data.write_text(json.dumps(cases), encoding="utf-8")
    monkeypatch.setattr(benchmark, "EVAL_SET_PATH", data)
    monkeypatch.setattr(benchmark, "REPORT_OUT_PATH", output)

    clause = {"doc_id": "P", "text": "退货规则"}
    unrelated = {"doc_id": "Other", "text": "退货规则"}
    scores = {"low": 0.24, "at_threshold": 0.25, "fallback": None}

    def fake_search(collection, query, **kwargs):
        if query == "outside":
            return {"hits": []}
        hit = {**clause, "rerank_score": scores[query], "rerank_degraded": query == "fallback"}
        if query == "at_threshold":
            return {"hits": [{**unrelated, "rerank_score": scores[query]}, hit]}
        return {"hits": [hit]}

    monkeypatch.setattr(benchmark, "search_dense", lambda *args, **kwargs: [unrelated])
    monkeypatch.setattr(benchmark, "search_hybrid_v2", lambda *args, **kwargs: [clause])
    monkeypatch.setattr(benchmark, "search_rag_v3", fake_search)
    benchmark.run_ablation()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [row["top1_hits"] for row in report["summaries"].values()] == [0, 0, 3, 2]
    log = capsys.readouterr().out
    assert "[V1 → V2 上升] at_threshold 未命中 → 1" in log
    assert "[V2 → V3 下降] at_threshold 1 → 2" in log
    assert report["v3_positive_gate"] == {
        "low": {"top_score": 0.24, "refused": True},
        "at_threshold": {"top_score": 0.25, "refused": False},
        "fallback": {"top_score": None, "refused": False},
    }
    assert report["rerank_degraded_qids"] == ["fallback"]
    assert report["v3_ood_refusal_rate"] == 1.0
