"""P-D6（升级 V3）单元测试：验证精排降级兜底、域外低分硬拒答、多轮指代消解与有据问答。"""
import httpx
from app.rag.reranker import rerank_chunks
from app.rag.service import answer_policy_query


def test_rerank_timeout_graceful_degradation(monkeypatch):
    """模拟百炼 Rerank 接口超时时，不抛异常崩溃，自动降级退回粗排顺序并标记 rerank_degraded=True。"""
    def fake_post(*args, **kwargs):
        raise httpx.ReadTimeout("Simulated rerank timeout")

    monkeypatch.setattr(httpx, "post", fake_post)
    candidates = [
        {"id": 1, "doc_id": "POL-A", "text": "规则A"},
        {"id": 2, "doc_id": "POL-B", "text": "规则B"},
        {"id": 3, "doc_id": "POL-C", "text": "规则C"},
    ]
    res = rerank_chunks("测试问题", candidates, top_n=2)
    assert len(res) == 2
    assert res[0]["doc_id"] == "POL-A"
    assert res[0]["rerank_degraded"] is True
    assert res[0]["rerank_score"] is None


def test_rag_v3_refuses_irrelevant_query():
    """域外无关提问（如问天气）经 Rerank 打出极低分后，应在前置阈值层直接拒答（refused=True）。"""
    out = answer_policy_query("今天杭州西湖天气怎么样，适合穿短袖吗？")
    assert out["refused"] is True
    assert out["citations"] == []
    assert out["top_score"] is not None and out["top_score"] < 0.25


def test_rag_v3_multiturn_rewrite_and_grounded_answer():
    """多轮省主语提问应自动补全『VR头显』，命中 POL-3C-01 并给出带规则引用的拒退解释。"""
    history = [
        {"role": "user", "content": "我前天在店里买了一台VR头显，包装盒里送了随机游戏兑换码。"},
        {"role": "assistant", "content": "您好！请问这台VR头显目前拆封或激活使用了吗？"},
    ]
    out = answer_policy_query("刚开机把送的游戏领了，现在觉得头晕还能7天无理由退吗？", history=history)
    assert out["refused"] is False
    assert "VR" in out["rewritten_query"].upper() or "头显" in out["rewritten_query"]
    assert "POL-3C-01" in out["citations"]
    assert "不支持" in out["answer"] or "不可" in out["answer"] or "不能" in out["answer"]
