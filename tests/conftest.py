"""测试公共夹具：全仓共享单一 asyncio.Runner，防止跨文件多次 asyncio.run 关闭底层 httpx 连接池绑定的事件循环。"""
import asyncio
import pytest

_SHARED_RUNNER = asyncio.Runner()


def run_async(coro):
    """在全测试会话共享的同一个事件循环中执行协程。"""
    return _SHARED_RUNNER.run(coro)


def pytest_sessionfinish(session, exitstatus):
    _SHARED_RUNNER.close()
