"""LLM 结构化意图路由与脏 JSON 自愈重试（红线项：请亲手敲通核心逻辑）。"""
from enum import Enum
from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.sales.trace import record_usage
from app.llm.client import client
from app.llm.metrics import track_llm_call


# TODO（红线项：亲手实现 1. 意图数据结构、2. 脏外壳剥离函数、3. 校验失败自动重试闭环）
#
# 一、定义路由意图枚举与 Pydantic 校验模型：
# 1) class RouteIntent(str, Enum):
#      POLICY_QA = "POLICY_QA"               # 咨询退换货/价保规则（走左脑 RAG）
#      ORDER_QUERY = "ORDER_QUERY"           # 查询订单或工单状态（走右脑查询）
#      APPLY_AFTER_SALE = "APPLY_AFTER_SALE" # 申请退货/退款/价保（走右脑受控建单）
#      CHITCHAT = "CHITCHAT"                 # 打招呼或无关闲聊
class RouteIntent(str,Enum):
    POLICY_QA="POLICY_QA"
    ORDER_QUERY="ORDER_QUERY"
    APPLY_AFTER_SALE="APPLY_AFTER_SALE"
    CHITCHAT="CHITCHAT"
    AGENT_LOOP="AGENT_LOOP"



    
# 2) class IntentDecision(BaseModel):
#      intent: RouteIntent
#      order_no: str | None = None
#      confidence: float = Field(ge=0.0, le=1.0)  # 限制在 0~1 之间，越界自动触发 ValidationError！
#      reason: str
class IntentDecision(BaseModel):
    intent:RouteIntent=Field(description="问政策用 POLICY_QA，单独查进度用 ORDER_QUERY，单件退货试算用 APPLY_AFTER_SALE。需要结合工单状态决定是否试算、解释历史退款或比较多件商品时用 AGENT_LOOP。闲聊用 CHITCHAT。")
    order_no:str|None=Field(default=None,description="用户有发送订单编号就填入没有就填None")
    confidence:float=Field(ge=0.0,le=1.0,description="分析出的意图的可信度")
    reason:str=Field(description="申请用户原因",default="")

# 二、实现剥壳小刀 extract_json_object(raw_text: str) -> str：
#   - 用 raw_text.find("{") 找第一个左花括号下标 start
#   - 用 raw_text.rfind("}") 找最后一个右花括号下标 end
#   - 如果 start == -1 或 end == -1 或 start >= end：直接 raise ValueError("未找到合法 JSON 对象边界")
#   - 否则返回切片 raw_text[start : end + 1]（包头不包尾，记得 +1 把 '}' 包进来）
def extract_json_object(raw_text:str)->str:
    start=raw_text.find("{")
    end=raw_text.rfind("}")
    if((start==-1 or end==-1)or(start>=end)):
        raise ValueError("未找到合法json")
    else:
        return raw_text[start:end+1]
    
# 三、实现带自动重试的异步路由函数（头顶可戴上 @track_llm_call 自动打耗时日志！）：
# @track_llm_call
# async def route_user_intent(query: str, max_retries: int = 2) -> IntentDecision:
#   - 拼初始 messages（system 说明 4 种 intent 含义并要求只输出包含 intent/order_no/confidence/reason 的 JSON；user 放 query）
#   - 循环 range(max_retries + 1)（首调 1 次 + 最多重试 2 次 = 共 3 次）：
#       a. 调 await client.chat.completions.create(model=settings.chat_model, messages=messages, temperature=0)
#          （注意这里不开 stream=True，用 resp.choices[0].message.content 一次性拿完整文本 raw）
#       b. try 块里：先调 extract_json_object(raw) 剥壳，再调 IntentDecision.model_validate_json(...) 过安检并返回
#       c. except (ValueError, ValidationError) as err 块里：
#          - 如果已经是最后一次尝试（attempt == max_retries），直接 raise 把异常抛出去
#          - 否则往 messages 追加两条记录：
#              {"role": "assistant", "content": raw}
#              {"role": "user", "content": f"输出格式校验失败：{err}。请修正并仅输出合法 JSON！"}
import json

@track_llm_call
async def route_user_intent(query:str,max_retries:int=2):
    demand=json.dumps(IntentDecision.model_json_schema(),ensure_ascii=False)
    message=[
        {
            "role":"system","content":f"请严格遵循以下Schema仅输出纯JSON:\n{demand}"
        },
        {
            "role":"user","content":query
        },
    ]
    for attempt in range(max_retries+1):
        
        try:
            resp= await client.chat.completions.create(model=settings.chat_model,messages=message,temperature=0)
            record_usage(resp)
            raw=resp.choices[0].message.content or ""
            clean=extract_json_object(raw)
            return IntentDecision.model_validate_json(clean)
        except (ValidationError,ValueError) as e:
            if(attempt==max_retries):raise ValueError
            message.append({"role":"assistant","content":raw})
            message.append({"role":"user","content":f"error:{e}"})
