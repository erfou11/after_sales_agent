"""只用本地题集和 SDK 替身，回归网关接入，不发起云端调用。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.rag import service
from scripts.replay_gateway import catalogue

DOC = {
    "doc_id": "POL-A",
    "text": "签收七天",
    "status": "ACTIVE",
    "rerank_degraded": False,
    "rerank_score": 0.92,
}


def test_gateway_config_is_optional_and_paired():
    cfg = Settings(
        _env_file=None,
        gateway_url="",
        gateway_key="",
        llm_api_key="local-test",
        llm_model="demo",
    )
    assert cfg.chat_model == "demo" and cfg.chat_options()["api_key"] == "local-test"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gateway_url="http://internal/v1", gateway_key="")
    cfg = Settings(
        _env_file=None, gateway_url="http://internal/v1", gateway_key="virtual"
    )
    assert cfg.chat_model == "gateway-chat" and cfg.chat_options()["max_retries"] == 0
    assert cfg.chat_options()["api_key"] == "virtual"


def test_only_active_single_turn_rules_are_eligible():
    def allowed(q="退货几天？", history=None, **changes):
        return service.policy_request(q, [{**DOC, **changes}], history=history)[1]

    assert allowed()
    assert not allowed(history=[{"role": "user", "content": "你好"}])
    assert not allowed(rerank_degraded=True)
    assert not allowed(status="DEPRECATED")
    for query in (
        "查 ORD-1001",
        "订单号是？",
        "电话 13000000000",
        "地址 a@b.c",
        "退货\n库存",
    ):
        assert not allowed(query)
    assert not service.policy_request("退货", [])[1]


@pytest.mark.parametrize("history", [None, [{"role": "user", "content": "你好"}]])
def test_cache_header_and_public_usage_are_limited(monkeypatch, history):
    cfg = Settings(
        _env_file=None, gateway_url="http://internal/v1", gateway_key="virtual"
    )
    monkeypatch.setattr(service, "settings", cfg)
    monkeypatch.setattr(
        service,
        "search_rag_v3",
        lambda *args: {"hits": [DOC], "rewritten_query": "退货几天？"},
    )
    raw = Mock(
        headers={
            "x-request-id": "abc",
            "x-route": "primary",
            "x-cache": "miss",
            "extra": "private",
        }
    )
    raw.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="七天"))],
        usage=SimpleNamespace(total_tokens=42),
    )
    create = Mock(return_value=raw)
    fake_client = Mock()
    fake_client.chat.completions.with_raw_response.create = create
    monkeypatch.setattr(service, "client", fake_client)
    reply = service.answer_policy_query("退货几天？", history)
    assert create.call_args.kwargs["extra_headers"] == (
        {} if history else {"X-Cache": "policy"}
    )
    assert reply["gateway"] == {
        "request_id": "abc",
        "route": "primary",
        "cache": "miss",
        "tokens": 42,
    }
    assert reply["citations"] == ["POL-A"] and reply["answer"] == "七天"


def test_replay_catalogue_uses_actual_policy_format():
    positive, other = catalogue()
    assert len(positive) == 47 and len(other) == 8
    assert all(
        allowed
        and messages[0]["content"] == service.POLICY_SYSTEM_PROMPT
        and "规则编号" in messages[1]["content"]
        for _, messages, allowed in positive
    )
