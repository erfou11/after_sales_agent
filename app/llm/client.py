"""LLM 原生异步客户端与 SSE 流式生成器（红线项：请亲手敲通核心逻辑）。"""
from collections.abc import AsyncGenerator
from fastapi import Request
from openai import AsyncOpenAI

from app.config import settings
from app.llm.metrics import StreamMetricsTimer,track_llm_call

# 1. 初始化全局复用 AsyncOpenAI 客户端（从 settings 读取 api_key 与 base_url）
client = AsyncOpenAI(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url
)


# TODO（红线项：亲手实现异步流式 SSE 生成器）
# 函数签名建议：
# async def stream_chat_sse(
#     messages: list[dict[str, str]],
#     request: Request,
# ) -> AsyncGenerator[str, None]:
#
# 实现步骤提示：
# 1) 创建 timer = StreamMetricsTimer("sse_chat")，定义 disconnected = False
# 2) await client.chat.completions.create(
#        model=settings.llm_model,
#        messages=messages,
#        stream=True,
#        stream_options={"include_usage": True},  # 让最后一个 chunk 带上 token 用量！
#    )
# 3) 在 try 块中 async for chunk in stream:
#    - 如果 await request.is_disconnected(): 把 disconnected 设为 True 并 break
#    - 如果 chunk.usage 存在：把 chunk.usage.total_tokens 记入 timer.total_tokens
#    - 如果 chunk.choices 非空且 chunk.choices[0].delta.content 非空：
#        调 timer.mark_token()，并 yield f"data: {content}\n\n"
#    - 循环正常走完（未断流）时，yield "data: [DONE]\n\n"
# 4) 在 finally 块中：
#    - await stream.close()  # 释放连接防白烧 Token
#    - timer.log_done(disconnected=disconnected)



async def stream_chat_sse(message:list[dict[str,str]],request:Request):
    timer=StreamMetricsTimer("sse_chat")
    stream=await client.chat.completions.create(
        model=settings.llm_model,
        messages=message,
        stream=True,
        stream_options={"include_usage":True}
    )
    
    try:
        async for chunk in stream :
            if await request.is_disconnected():
                break
            if(chunk.usage):
                timer.total_tokens=chunk.usage.total_tokens
            if chunk.choices:
                word=chunk.choices[0].delta.content
                if word:
                    timer.mark_token()
                    yield f"data: {word}\n\n"
        yield "data: [DONE]\n\n"
        
    finally:
        await stream.close()
        timer.log_done()
