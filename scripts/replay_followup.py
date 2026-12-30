"""把三版提示的真实分诊字段接回同一个模拟追问。全程离线，不计入真实双轮成绩。"""

import json
import logging
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent import graph, understanding
from app.agent.planner import QUOTE
from app.main import app
from app.models import OrderStatus
from app.sales.idempotency import redis_client
from scripts.check_dialogue import ORDER, digest, triple
from scripts.eval_consult import business_state
from scripts.prepare_lab import require_lab, reset_cases
from tests.flows.consult_cases import ask
from tests.flows.harness import Flow, conversation
from tests.flows.test_inquiry import order_with

FIRST = "帮我试算这单里一件商品的退款金额。"


def replay(client, phrase, proposal):
    reset_cases()
    order_with([("羽绒服", "190"), ("围巾", "30")], number=ORDER, status=OrderStatus.SHIPPED)
    before = business_state()
    flow = Flow(client)
    seen = []

    async def read(state):
        seen.append(state["query"])
        if state["query"] == FIRST:
            return understanding.Request(goal="quote")
        assert state["query"] == phrase and state["pending"]
        return understanding.confirm(understanding.Proposal.model_validate(proposal), phrase)

    with patch.object(graph, "read_request", new=read):
        ask(flow, FIRST, order_no=ORDER)
        assert conversation().get("pending")
        result, calls = ask(flow, phrase)
    assert seen == [FIRST, phrase] and before == business_state()
    stop = (result.get("agent") or {}).get("stop") or result["intent"]
    return stop, tuple(calls)


def review(client, archive):
    rows = archive["rows"]
    assert len({r["slot"] for r in rows}) == len(rows)
    total = Counter()
    passed = Counter()
    outcomes = Counter()
    skipped = 0
    for row in rows:
        _, question, arm = row["slot"].split("/")
        phrase, expected = archive["phrases"][question]
        messages, tools = understanding.model_input({"query": phrase, "pending": True})
        messages[0]["content"] = archive["base_prompt"] + archive.get("pending_suffix_" + arm, "")
        assert digest([messages, tools]) == row["result"]["input_sha256"]
        total[arm] += 1
        proposal = row["result"].get("proposal")
        if not proposal:
            assert not row["passed"] and not row["accepted"]
            skipped += 1
            continue
        try:
            request = understanding.confirm(understanding.Proposal.model_validate(proposal), phrase)
            fields = request.model_dump()
        except ValueError:
            fields = None
        assert fields == row["accepted"]
        assert (list(triple(fields)) == expected) == row["passed"]
        passed[arm] += row["passed"]
        stop, calls = replay(client, phrase, proposal)
        if expected[0] == "shipment":
            assert QUOTE not in calls
        outcomes[arm, question, stop, calls] += 1
    for arm in sorted(total):
        assert total[arm] == len(archive["phrases"]) * 3
        assert passed[arm] == archive["summary"][arm + "_pass"]
        print(f"{arm} 版分诊字段符合预期 {passed[arm]}/{total[arm]}")
    for (arm, question, stop, calls), count in sorted(outcomes.items()):
        print(arm, question, count, stop, " → ".join(calls) or "未调工具")
    print(f"有字段可回放 {len(rows) - skipped} 份，缺失 {skipped} 份")


def main():
    require_lab(tests=True)
    logging.disable(logging.WARNING)
    print("离线复查，云端请求 0 次。第一轮模拟只问试算，第二轮使用实际记录。")
    with (
        redis_client.lock("sales:lab:pytest", timeout=240, blocking_timeout=0),
        TestClient(app) as client,
    ):
        for name in ("ab", "check"):
            path = Path(f"reports/learning-followup-{name}-20261229.json")
            archive = json.loads(path.read_text(encoding="utf-8"))
            review(client, archive)
        # 额外对照只换条款名称，保留当时的 branch 结果。两次都不计入模型得分。
        short = archive["phrases"]["F8"][0]
        full = short.replace("仅退款门槛", "仅退款人工审批门槛")
        row = next(r for r in archive["rows"] if r["slot"] == "2/F8/C")
        proposal = row["result"]["proposal"]
        assert proposal["followup"] == "branch"
        for phrase in (short, full):
            print(phrase, *replay(client, phrase, proposal))


if __name__ == "__main__":
    main()
