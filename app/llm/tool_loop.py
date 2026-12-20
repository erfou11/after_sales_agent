"""原生 Function Calling 安全白名单工具调用闭环（红线项：请亲手敲通核心逻辑）。"""

import asyncio
import json

from sqlmodel import Session

from app.config import settings
from app.db import engine
from app.llm.client import client
from app.llm.metrics import track_llm_call
from app.mcp_tools.after_sales_server import get_current_user_id
from app.models import Order
from app.repositories.order_repo import get_order_by_no, get_order_items_by_order_id
from app.sales.memory import check_pairs
from app.sales.trace import record_usage


def tool_get_order(order_no: str) -> str:
    with Session(engine) as session:
        order = get_order_by_no(session, order_no)
        if order is None or order.user_id != get_current_user_id():
            return json.dumps({"error": "未找到订单或无权访问"}, ensure_ascii=False)
        return order.model_dump_json()


def tool_get_order_item(order_id: int) -> str:
    with Session(engine) as session:
        order = session.get(Order, order_id)
        if not order or order.user_id != get_current_user_id():
            return json.dumps({"error": "未找到订单或无权访问"}, ensure_ascii=False)
        items = get_order_items_by_order_id(session, order_id)
        data = []
        for it in items:
            data.append(it.model_dump(mode="json"))
        return json.dumps(data, ensure_ascii=False)


TOOL_REGISTRY = {
    "get_order_by_no": tool_get_order,
    "get_order_items": tool_get_order_item,
}

# 工具静态说明书（OpenAI 固定样板字典，已帮你填好，无需死背缩进格式）
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_order_by_no",
            "description": "根据订单编号（如 ORD-1001）查询订单主表信息，返回包含订单内部整数 id、金额和状态的 JSON",
            "parameters": {
                "type": "object",
                "properties": {"order_no": {"type": "string", "description": "订单编号，如 ORD-1001"}},
                "required": ["order_no"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_items",
            "description": "根据订单内部整数 id（如 1）查询该订单包含的所有商品明细列表",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "integer", "description": "订单主表的内部整数 id"}},
                "required": ["order_id"],
            },
        },
    },
]


def execute_tool_call(func_name: str, raw_arguments: str) -> str:
    func = TOOL_REGISTRY.get(func_name)
    if func is None:
        return json.dumps({"error": f"未授权工具{func_name}"}, ensure_ascii=False)
    field, kind = ("order_no", str) if func_name == "get_order_by_no" else ("order_id", int)
    try:
        arguments = json.loads(raw_arguments)
        if (
            not isinstance(arguments, dict)
            or set(arguments) != {field}
            or type(arguments[field]) is not kind
            or not arguments[field]
        ):
            raise ValueError
        return func(**arguments)
    except (TypeError, ValueError):
        return json.dumps({"error": f"请只提供有效的 {field}，缺失时向买家确认"}, ensure_ascii=False)
    except TimeoutError:
        return json.dumps({"error": "查询超时，请确认订单后再试"}, ensure_ascii=False)
    except Exception:
        return json.dumps({"error": "工具执行失败，请稍后重试"}, ensure_ascii=False)


@track_llm_call
async def run_agent(query: str, max_step: int = 5, *, tool_timeout: float = 2.0) -> str:
    message = [
        {"role": "system", "content": "你是电商售后助手,请调用工具查询真实数据后再回答,严禁编造"},
        {"role": "user", "content": query},
    ]
    for _ in range(max_step):
        resp = await client.chat.completions.create(
            model=settings.chat_model, messages=message, tools=TOOLS_SCHEMA, temperature=0
        )
        record_usage(resp)
        msg = resp.choices[0].message

        if not msg.tool_calls:
            return msg.content or ""
        # 不把服务商扩展字段（如 reasoning_content）作为下一轮的聊天协议字段。
        message.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": t.id,
                        "type": "function",
                        "function": {"name": t.function.name, "arguments": t.function.arguments},
                    }
                    for t in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            try:
                output = await asyncio.wait_for(
                    asyncio.to_thread(execute_tool_call, tc.function.name, tc.function.arguments),
                    timeout=tool_timeout,
                )
            except asyncio.TimeoutError:
                output = json.dumps({"error": "查询超时，请稍后重试"}, ensure_ascii=False)
            message.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                }
            )
        check_pairs(message)
    raise RuntimeError("工具调用超出最大步数限制")
