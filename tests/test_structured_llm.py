"""验证结构化意图提取：1) 脏 Markdown 外壳剥离；2) 校验失败自动重试自愈；3) 真实千问调用。"""
import asyncio
from types import SimpleNamespace
import pytest
from pydantic import ValidationError

from tests.conftest import run_async
from app.llm import structured
from app.llm.structured import IntentDecision, RouteIntent, extract_json_object, route_user_intent


def test_extract_dirty_markdown_json() -> None:
    dirty = '好的，分析如下：\n```json\n{"intent": "POLICY_QA", "order_no": null, "confidence": 0.9, "reason": "问规则"}\n```\n希望帮到您！'
    clean = extract_json_object(dirty)
    decision = IntentDecision.model_validate_json(clean)
    assert decision.intent == RouteIntent.POLICY_QA
    assert decision.order_no is None


def test_auto_retry_recovers_on_second_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟大模型第 1 次胡填越界 confidence=9.9，验证第 2 次带着报错自动修正成功。"""
    replies = [
        '{"intent": "ORDER_QUERY", "order_no": "ORD-1001", "confidence": 9.9, "reason": "越界测试"}',
        '```json\n{"intent": "ORDER_QUERY", "order_no": "ORD-1001", "confidence": 0.92, "reason": "已修正"}\n```',
    ]
    calls: list[list[dict[str, str]]] = []

    async def fake_create(**kwargs):
        calls.append([dict(m) for m in kwargs["messages"]])
        text = replies[len(calls) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    monkeypatch.setattr(structured.client.chat.completions, "create", fake_create)
    decision = run_async(route_user_intent("帮我查下 ORD-1001 到哪了", max_retries=2))

    assert len(calls) == 2, f"期望触发 1 次重试共调 2 次，实际调用 {len(calls)} 次"
    assert decision.intent == RouteIntent.ORDER_QUERY
    assert decision.confidence == 0.92


def test_exhausted_retries_raises_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟连续 3 次全部吐垃圾，验证达到重试上限后如实抛错而非悄悄返回 None。"""
    async def always_bad(**_kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="不是JSON"))])

    monkeypatch.setattr(structured.client.chat.completions, "create", always_bad)
    with pytest.raises((ValueError, ValidationError)):
        run_async(route_user_intent("乱七八糟", max_retries=2))


def test_live_qwen_route_intent() -> None:
    """真刀真枪调通义千问：验证真实售后话术能准确分类并抠出订单号。"""
    decision = run_async(route_user_intent("我昨天买的羽绒服 ORD-1001 拉链坏了想退货"))
    assert decision.intent == RouteIntent.APPLY_AFTER_SALE
    assert decision.order_no == "ORD-1001"
    assert 0.0 <= decision.confidence <= 1.0
