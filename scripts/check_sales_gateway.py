"""显式运行的付费小样本验证。只发公开规则问题，禁止记录正文、凭证或响应头全集。"""

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx

from app.config import settings

QUESTION = "按平台售后规则，退款金额超过多少元需要转人工审批？只咨询规则。"


async def main():
    if (
        sys.argv[1:] != ["--live"]
        or settings.gateway_url != "http://sales-gateway:8000/v1"
    ):
        raise SystemExit("需要内部真实网关。加 --live 会产生少量模型调用。")
    from app.agent.graph import after_sales_graph

    async with httpx.AsyncClient(timeout=130, trust_env=False) as http:
        base = settings.gateway_url.removesuffix("/v1")
        auth = {"Authorization": "Bearer " + settings.gateway_key.get_secret_value()}

        async def recent():
            response = await http.get(base + "/v1/usage", headers=auth)
            response.raise_for_status()
            return response.json()["recent"]

        health = (await http.get(base + "/health/ready")).json()
        if health["mode"] != "live":
            raise RuntimeError("未进入真实模式")
        before = {r["request_id"] for r in await recent()}
        result = {
            "time": datetime.now(timezone(timedelta(hours=8))).isoformat(
                timespec="seconds"
            )
        }
        state = await after_sales_graph.ainvoke(
            {"user_id": 0, "query": QUESTION, "steps": 0},
            config={"configurable": {"thread_id": uuid4().hex}},
        )
        result["intent"] = state.get("intent")
        result["graph_answer_contains_threshold"] = "200" in state.get(
            "final_answer", ""
        )
        response = await http.post(
            "http://127.0.0.1:8000/policies/ask", json={"query": QUESTION}
        )
        response.raise_for_status()
        reply = response.json()
        result["citations"] = reply["citations"]
        result["policy_answer_contains_threshold"] = "200" in reply["answer"]
        result["repeat"] = {
            k: v for k, v in reply.get("gateway", {}).items() if k != "request_id"
        }
        async with http.stream(
            "POST",
            "http://127.0.0.1:8000/chat/stream",
            json={"query": "请只回复两个汉字：收到"},
        ) as stream:
            stream.raise_for_status()
            frames = [
                line async for line in stream.aiter_lines() if line.startswith("data: ")
            ]
            result["stream_complete"] = (
                len(frames) >= 2 and frames[-1] == "data: [DONE]"
            )
        for _ in range(40):
            rows = [r for r in (await recent()) if r["request_id"] not in before]
            if any(row["streamed"] for row in rows):
                break
            await asyncio.sleep(0.1)
        fields = (
            "created",
            "streamed",
            "route",
            "cache",
            "status",
            "source",
            "tokens",
            "elapsed_ms",
        )
        result["ledger"] = [{k: r[k] for k in fields} for r in reversed(rows)]
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not (
            result["intent"] == "POLICY_QA"
            and result["graph_answer_contains_threshold"]
            and result["policy_answer_contains_threshold"]
            and result["stream_complete"]
            and result["citations"]
            and result["repeat"].get("cache") == "exact"
            and result["repeat"]["tokens"] == 0
            and any(r["source"] == "provider" and r["streamed"] for r in rows)
        ):
            raise SystemExit("验证未全部通过，请核查路由和用量")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:  # noqa: BLE001 - 对外只展示错误类别，避免原始响应包含凭证或提示词。
        print(
            "检查失败",
            type(exc).__name__,
            getattr(exc, "status_code", None),
            getattr(exc, "code", None),
            file=sys.stderr,
        )
        raise SystemExit(1) from None
