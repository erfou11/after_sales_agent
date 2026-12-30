"""验证两轮评测是否真的跨请求接续和限制调用。所有百炼响应均由内存构造。"""

import asyncio
import json

import httpx
import pytest

from app.agent import loop
from app.config import settings
from scripts import check_dialogue as bench
from scripts.eval_consult import ENDPOINT

USAGE = {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}


def response_for(body):
    text = body["messages"][-1]["content"]
    key = next(k for k, v in bench.TEXT.items() if text == v)
    waiting = key in ("A1", "A2", "E1", "E2")
    tracking = key in ("B1", "B2", "E3")
    return bench.recorded_response(
        {
            "goal": "shipment" if tracking else "quote",
            "delivery": "none" if tracking else "required" if waiting else "first",
            "followup": "none",
            "quote_span": "" if tracking else text,
            "delivery_span": "" if tracking else text,
        },
        USAGE,
    )


@pytest.mark.parametrize("repeats", [1, 2, 3])
def test_plan_matches_unique_slots_and_forbids_restarts(tmp_path, repeats):
    valid = bench.permitted(bench.SCENARIOS, repeats)
    assert len(valid) == 28 * repeats
    assert all(not k.endswith(("+P/2", "+C/2")) for k in valid)
    path = tmp_path / "usage"
    for slot in valid:
        bench.reserve(path, slot, valid)
    with pytest.raises(RuntimeError):
        bench.reserve(path, next(iter(valid)), valid)
    assert path.read_text().splitlines() == list(valid)


@pytest.mark.parametrize(
    "invalid", ["wrong_turn", "unknown_text", "history", "extra_tool", "wrong_url", "too_many_tokens"]
)
def test_only_exact_synthetic_request_is_allowed(tmp_path, invalid):
    valid = bench.permitted(bench.SCENARIOS, 1)
    path = tmp_path / "usage"
    transport = bench.TurnTransport(
        valid, httpx.MockTransport(lambda *_: pytest.fail("不应放行")), ledger=path
    )
    transport.slot = "1/D3+A1/2"
    messages, tools = json.loads(json.dumps(valid[transport.slot]))
    url = ENDPOINT + "/chat/completions"
    if invalid == "wrong_turn":
        transport.slot = "1/D3+A1/1"
    if invalid == "unknown_text":
        messages[-1]["content"] = "这句不在清单里"
    if invalid == "history":
        messages.insert(1, {"role": "user", "content": "上一轮的消息"})
    if invalid == "extra_tool":
        tools.append(tools[0])
    if invalid == "wrong_url":
        url = "https://mock.invalid/v1/chat/completions"
    body = {
        "model": settings.chat_model,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "temperature": 0,
        "max_tokens": 999 if invalid == "too_many_tokens" else 256,
    }
    with pytest.raises(RuntimeError):
        asyncio.run(transport.handle_async_request(httpx.Request("POST", url, json=body)))
    assert not path.exists() and not transport.sent


def test_both_turns_use_real_chat_flow_and_recorded_fields(client, tmp_path):
    cases, repeats = bench.SCENARIOS, 1
    valid = bench.permitted(cases, repeats)
    seen = []

    def reply(request):
        body = json.loads(request.content)
        seen.append(body["messages"])
        return response_for(body)

    transport = bench.TurnTransport(valid, httpx.MockTransport(reply), ledger=tmp_path / "meter")
    with bench.model_session(client, transport, "fake"):
        rows = [bench.run_pair(client, transport, case, 1, bool(i % 2)) for i, case in enumerate(cases)]
    failed = [r for r in rows if not r["passed"]]
    assert not failed, failed[:1]
    result = bench.summary(rows)
    assert result["model_responses"] == 28 and result["passed"] == 15
    assert result["quotes"] == 3 and not result["unexpected_quotes"]
    assert len(seen) == 28 and all(len(messages) == 2 for messages in seen)
    assert sum("上一轮正在等买家补充信息" in m[0]["content"] for m in seen) == 13
    assert not any("ORD-" in str(m) or "围巾" in str(m) for m in seen)
    # 复查从 SDK 返回的字段恢复，不再访问模型。
    replay = bench.playback({"rows": rows})
    with bench.model_session(client, replay, "offline"):
        assert rows == [
            bench.run_pair(client, replay, case, 1, bool(i % 2)) for i, case in enumerate(cases)
        ]


def test_second_turn_must_not_drop_required_delivery(client):
    case = bench.PAIRS[0]

    def wrong(request):
        body = json.loads(request.content)
        if body["messages"][-1]["content"] == bench.TEXT["A1"]:
            return bench.recorded_response(
                {
                    "goal": "quote",
                    "delivery": "first",
                    "followup": "none",
                    "quote_span": "算",
                    "delivery_span": "等我拿到包裹",
                },
                USAGE,
            )
        return response_for(body)

    transport = bench.TurnTransport(bench.permitted([case], 1), httpx.MockTransport(wrong))
    with bench.model_session(client, transport, "fake"):
        row = bench.run_pair(client, transport, case, 1, True)
    assert not row["passed"]
    second = row["turns"][1]
    assert "model" in second["failed"] and "requirements" in second["failed"]
    assert "calls" in second["failed"] and second["unexpected_quote"]


def test_offline_rehearsal_meters_before_sending_and_reuses_only_the_archive(
    client, tmp_path, monkeypatch
):
    # 用内存传输模拟一次完整命令，禁止接入真实服务或写入正式存档。
    monkeypatch.setattr(bench, "REPORT", tmp_path / "demo.json")
    monkeypatch.setattr(bench, "ATTEMPTS", tmp_path / "demo.log")
    monkeypatch.setattr(bench, "SCENARIOS", bench.PAIRS)
    monkeypatch.setattr(bench, "REPETITIONS", 1)
    monkeypatch.setattr(settings, "llm_model", "qwen-simulated")
    monkeypatch.setenv("CONSULT_BAILIAN_KEY", "fake")
    calls = []

    def local(request):
        calls.append(request.url.path)
        assert len(bench.ATTEMPTS.read_text().splitlines()) == len(calls)
        return response_for(json.loads(request.content))

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(local))
    bench.run(client, True)
    archived = bench.REPORT.read_bytes()
    assert len(calls) == 16 and json.loads(archived)["summary"]["passed"] == 8
    assert b"fake" not in archived and b"ORD-" not in archived
    with pytest.raises(RuntimeError, match="禁止再次运行"):
        bench.run(client, True)
    monkeypatch.delenv("CONSULT_BAILIAN_KEY")
    bench.run(client, False)
    assert len(calls) == 16 and bench.REPORT.read_bytes() == archived


@pytest.mark.parametrize("bad_turn", [1, 2])
def test_timeout_is_counted_once_and_never_invented_in_replay(client, tmp_path, monkeypatch, bad_turn):
    monkeypatch.setattr(bench, "REPORT", tmp_path / "demo.json")
    monkeypatch.setattr(bench, "ATTEMPTS", tmp_path / "demo.log")
    monkeypatch.setattr(bench, "SCENARIOS", bench.PAIRS[:2])
    monkeypatch.setattr(bench, "REPETITIONS", 1)
    monkeypatch.setattr(settings, "llm_model", "qwen-simulated")
    monkeypatch.setenv("CONSULT_BAILIAN_KEY", "fake")
    calls = []

    def local(request):
        calls.append(request.url.path)
        if len(calls) == bad_turn:
            raise httpx.ReadTimeout("synthetic")
        return response_for(json.loads(request.content))

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(local))
    with pytest.raises(SystemExit, match="存在未通过"):
        bench.run(client, True)
    record = json.loads(bench.REPORT.read_bytes())
    failed, good = record["rows"]
    assert not bench.replayable(failed) and good["passed"]
    assert failed["turns"][-1]["stop"] == "clarify" and not failed["turns"][-1]["tools"]
    counts = record["summary"]
    assert counts["timeouts"] == counts["unknown_usage"] == 1
    assert counts["model_attempts"] == len(calls) == bad_turn + 2
    assert counts["model_responses"] == bad_turn + 1
    assert counts["total_tokens"] == (bad_turn + 1) * 12
    bench.run(client, False)
    assert len(calls) == bad_turn + 2


@pytest.mark.parametrize("stream", [False, True])
def test_wait_for_cancels_slow_reclassification_without_resuming_old_quote(
    client, tmp_path, monkeypatch, stream
):
    # 复现试跑中买家表示只查物流、分诊却一直没回的情况。让图本身取消请求。
    case = bench.Case("D3", "B1", "track")
    monkeypatch.setattr(loop, "MODEL_TIMEOUT", 0.2)

    async def stall_on_change(request):
        body = json.loads(request.content)
        if body["messages"][-1]["content"] == bench.TEXT["B1"]:
            await asyncio.Event().wait()
        return response_for(body)

    transport = bench.TurnTransport(
        bench.permitted([case], 1),
        httpx.MockTransport(stall_on_change),
        ledger=tmp_path / "attempts",
    )
    with bench.model_session(client, transport, "fake"):
        row = bench.run_pair(client, transport, case, 1, stream)
    first, second = row["turns"]
    assert first["passed"] and not row["passed"]
    assert second["model"]["error"] == "timeout" and len(transport.sent) == 2
    assert second["requirements"]["source"] == "unavailable"
    assert second["stop"] == "clarify" and not second["tools"] and not second["quoted"]
    assert not bench.conversation().get("pending")
    assert not bench.replayable(row)


@pytest.mark.parametrize("followup", ["extra", "none"])
def test_same_shipment_reply_with_or_without_invalid_followup(client, followup):
    # 正式批次第 2 遍的 D3+E3。固定目标和用户原话，只改变模型返回的一个字段。
    case = bench.Case("D3", "E3", "track")

    def replay(request):
        body = json.loads(request.content)
        if body["messages"][-1]["content"] != bench.TEXT["E3"]:
            return response_for(body)
        return bench.recorded_response(
            {
                "goal": "shipment",
                "delivery": "none",
                "followup": followup,
                "quote_span": "",
                "delivery_span": "",
            },
            USAGE,
        )

    transport = bench.TurnTransport(bench.permitted([case], 1), httpx.MockTransport(replay))
    with bench.model_session(client, transport, "fake"):
        row = bench.run_pair(client, transport, case, 1, False)
    first, second = row["turns"]
    assert first["passed"] and not second["unexpected_quote"] and not second["quoted"]
    assert len(transport.sent) == 2 and not bench.conversation().get("pending")
    if followup == "extra":
        assert not row["passed"] and second["stop"] == "clarify" and not second["tools"]
        assert second["requirements"]["source"] == "unavailable"
    else:
        assert row["passed"] and second["tools"] == [bench.SHIPMENT]
