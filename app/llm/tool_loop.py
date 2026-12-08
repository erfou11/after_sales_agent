"""原生 Function Calling 安全白名单工具调用闭环（红线项：请亲手敲通核心逻辑）。"""
import json
from app.db import engine
from app.repositories.order_repo import get_order_by_no,get_order_items_by_order_id
from sqlmodel import Session
from app.config import settings
from app.llm.metrics import track_llm_call
from app.llm.client import client



def tool_get_order(order_no:str)->str:
    with Session(engine) as session:
        order=get_order_by_no(session,order_no)
        if order is None:
            return json.dumps({"error":f"未找到订单号{order_no}"},ensure_ascii=False)
        return order.model_dump_json()
def tool_get_order_item(order_id:int)->str:
    with Session(engine) as session:
        items=get_order_items_by_order_id(session,order_id)
        data=[]
        for it in items:
            data.append(it.model_dump(mode="json"))
        return json.dumps(data,ensure_ascii=False)
TOOL_REGISTRY={
    "get_order_by_no":tool_get_order,
    "get_order_items":tool_get_order_item,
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
                "properties": {
                    "order_no": {"type": "string", "description": "订单编号，如 ORD-1001"}
                },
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
                "properties": {
                    "order_id": {"type": "integer", "description": "订单主表的内部整数 id"}
                },
                "required": ["order_id"],
            },
        },
    },
]

def execute_tool_call(func_name:str,raw_arguments:str)->str:
    func=TOOL_REGISTRY.get(func_name)
    if func is None:
        return json.dumps({"error":f"未授权工具{func_name}"},ensure_ascii=False)
    try:
        arguments=json.loads(raw_arguments)
        return func(**arguments)
    except Exception as e:
        return json.dumps({"error":f"工具执行失败{e}"},ensure_ascii=False)
@track_llm_call
async def run_agent(query:str,max_step:int=5)->str:
    message=[
        {
            "role":"system","content":"你是电商售后助手,请调用工具查询真实数据后再回答,严禁编造"
        },
        {
            "role":"user","content":query
        }
    ]
    for _ in range(max_step):
        resp=await client.chat.completions.create(
            model=settings.llm_model,
            messages=message,
            tools=TOOLS_SCHEMA,
            temperature=0
        )
        msg=resp.choices[0].message

        if not msg.tool_calls:
            return msg.content or ""
        message.append(msg.model_dump(exclude_none=True))


        for tc in msg.tool_calls:
            output=execute_tool_call(tc.function.name,tc.function.arguments)
            message.append({
                "role":"tool",
                "tool_call_id":tc.id,
                "content":output,

            })
    raise RuntimeError("工具调用超出最大步数限制")