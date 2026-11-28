"""LLM 调用耗时、首字延迟 (TTFT) 与 Token 用量统计样板（AI 辅助生成）。"""
from functools import wraps
import logging
import time
from typing import Any, Callable

logger = logging.getLogger("uvicorn.error")


class StreamMetricsTimer:
    """用于流式 SSE 生成器：记录首字延迟 (TTFT) 与总耗时、总 Token。"""

    def __init__(self, label: str = "stream_chat") -> None:
        self.label = label
        self.start = time.perf_counter()
        self.ttft_ms: int | None = None
        self.total_tokens: int = 0

    def mark_token(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = int((time.perf_counter() - self.start) * 1000)

    def log_done(self, disconnected: bool = False) -> None:
        total_ms = int((time.perf_counter() - self.start) * 1000)
        state = "DISCONNECTED" if disconnected else "OK"
        logger.info(
            "[LLM %s] status=%s ttft_ms=%s latency_ms=%d total_tokens=%d",
            self.label, state, self.ttft_ms, total_ms, self.total_tokens,
        )

#写的相当于一个装饰器
def track_llm_call(func: Callable[..., Any]) -> Callable[..., Any]:
    """用于非流式异步调用装饰器：自动在控制台打印每次调用的耗时。"""

    @wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return await func(*args, **kwargs)
        finally:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.info("[LLM %s] latency_ms=%d", func.__name__, elapsed_ms)

    return wrapper
