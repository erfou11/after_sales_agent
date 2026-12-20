"""验证 P-D3 原生工具调用闭环：1) 越权白名单拦截；2) 多轮回填配对；3) 死循环熔断；4) 真实千问连查本地 MySQL。"""
import asyncio
import json
from types import SimpleNamespace
import pytest

from tests.conftest import run_async
from app.llm import tool_loop
from app.llm.tool_loop import execute_tool_call, run_agent


def _make_fake_msg(content: str | None = None, tool_calls: list | None = None):
    """构造带 model_dump 方法的轻量模拟 Message 对象。"""
    class FakeMsg:
        def __init__(self):
            self.role = "assistant"
            self.content = content
            self.tool_calls = tool_calls

        def model_dump(self, exclude_none: bool = True) -> dict:
            d: dict = {"role": "assistant"}
            if self.content is not None or not exclude_none:
                d["content"] = self.content
            if self.tool_calls is not None:
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in self.tool_calls
                ]
            return d

    return FakeMsg()


def test_unauthorized_tool_blocked() -> None:
    """红线安全验证：大模型若被注入调用未注册的危险函数，白名单必须拦截且不崩溃。"""
    res = execute_tool_call("delete_all_orders", '{"confirm": true}')
    data = json.loads(res)
    assert "error" in data
    assert "未授权" in data["error"]


def test_multi_step_tool_loop_pairing(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证多步循环中 assistant(tool_calls) 与 role='tool'(tool_call_id) 严格成对回填。"""
    tc1 = SimpleNamespace(
        id="call_step_1",
        function=SimpleNamespace(name="get_order_by_no", arguments='{"order_no": "ORD-1001"}'),
    )
    replies = [
        _make_fake_msg(content=None, tool_calls=[tc1]),
        _make_fake_msg(content="已查清 ORD-1001 订单信息", tool_calls=None),
    ]
    recorded_messages: list[list[dict]] = []

    async def fake_create(**kwargs):
        recorded_messages.append([dict(m) for m in kwargs["messages"]])
        msg = replies[len(recorded_messages) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    monkeypatch.setattr(tool_loop.client.chat.completions, "create", fake_create)
    monkeypatch.setattr(tool_loop, "execute_tool_call", lambda name, args: '{"id": 1, "order_no": "ORD-1001"}')

    ans = run_async(run_agent("查 ORD-1001"))
    assert ans == "已查清 ORD-1001 订单信息"
    second_round_msgs = recorded_messages[1]
    assert second_round_msgs[-2]["role"] == "assistant" and "tool_calls" in second_round_msgs[-2]
    assert second_round_msgs[-1] == {
        "role": "tool",
        "tool_call_id": "call_step_1",
        "content": '{"id": 1, "order_no": "ORD-1001"}',
    }


def test_max_steps_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证大模型陷入无限调工具死循环时，到达 max_step 准时抛 RuntimeError 止损。"""
    tc_loop = SimpleNamespace(
        id="call_inf",
        function=SimpleNamespace(name="get_order_by_no", arguments='{"order_no": "ORD-1001"}'),
    )

    async def infinite_tool_call(**_kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=_make_fake_msg(tool_calls=[tc_loop]))])

    monkeypatch.setattr(tool_loop.client.chat.completions, "create", infinite_tool_call)
    monkeypatch.setattr(tool_loop, "execute_tool_call", lambda _n, _a: "{}")

    with pytest.raises(RuntimeError):
        run_async(run_agent("死循环测试", max_step=2))


def test_live_qwen_queries_mysql_two_steps() -> None:
    """真刀真枪端到端验证：通义千问自主连调两步本地 MySQL（先查订单再查明细）并汇总回答。"""
    from app.mcp_tools.after_sales_server import buyer_context
    with buyer_context(1):
        answer = run_async(run_agent("请帮我查一下订单 ORD-1001 实付了多少钱，以及里面具体买了哪几件商品？"))
    print(f"\n[千问真实查库回复]: {answer}")
    assert "250" in answer and "羽绒服" in answer
