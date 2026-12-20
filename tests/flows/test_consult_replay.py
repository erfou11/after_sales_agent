"""离线复盘只允许复用能对上实测的步骤。测试中只有合成记录。"""

import asyncio
import json
from hashlib import sha256

import pytest

from app.agent.planner import DETAIL, DONE, QUOTE, Action, initial_messages, observe
from scripts.consult_report import checked_replay
from scripts.replay_consult import Recorder, Unseen


def history():
    observation = {"available": ["甲", "乙"], "unit_price": {"甲": "21.00", "乙": "15.00"}}
    return {
        "tools": ["detail", "quote:乙"],
        "observations": [observation, {"refund_amount": "15.00"}],
        "steps": [
            {"source": "forced", "selected": DETAIL},
            {"source": "model", "selected": QUOTE, "items": 2, "topics": []},
        ],
        "decisions": [{"selected": QUOTE, "allowed": [QUOTE, DONE]}],
    }


@pytest.mark.parametrize("change", ["price", "choices", "tools", "missing_observation", "reuse"])
def test_replay_rejects_new_decision_points(change):
    record = history()
    sim = Recorder([record])
    fact = history()["observations"][0]
    allowed, items = [QUOTE, DONE], ["甲", "乙"]
    if change == "price":
        fact["unit_price"]["乙"] = "23.00"
    elif change == "choices":
        items = ["甲", "丙"]
    elif change == "tools":
        allowed = [DONE]
    elif change == "missing_observation":
        record["observations"].pop()
    messages = observe(initial_messages("试算最便宜的", False, ""), Action(DETAIL), fact)
    if change == "reuse":
        assert asyncio.run(sim.choose(messages, allowed, items, [])).sku == "乙"
    with pytest.raises(Unseen):
        asyncio.run(sim.choose(messages, allowed, items, []))


def test_corrected_result_must_be_bound_to_source_and_offline():
    raw = json.dumps(
        {
            "summary": {"hybrid": {"tasks": 1, "model_calls": 1}},
            "results": {
                "hybrid": [
                    {
                        "run": 1,
                        "id": "Z",
                        "pass": True,
                        "turns": [{"tools": ["detail"], "stop": "answered", "model_calls": 1}],
                    }
                ]
            },
        }
    ).encode()
    replay = {
        "summary": {
            "base_sha256": sha256(raw).hexdigest(),
            "offline_only": True,
            "live_calls": 0,
            "matched_executions": 1,
            "original_decisions": 1,
            "replayed_decisions": 0,
            "new_all_runs": 1,
        },
        "results": [
            {
                "run": 1,
                "id": "Z",
                "before": True,
                "after": True,
                "before_steps": [["detail"]],
                "before_stop": ["answered"],
                "original_decisions": 1,
                "replayed_decisions": 0,
            }
        ],
    }
    assert set(checked_replay(raw, replay)) == {"Z-1"}
    with pytest.raises(ValueError):
        checked_replay(raw + b" ", replay)
    replay["summary"]["live_calls"] = 1
    with pytest.raises(ValueError):
        checked_replay(raw, replay)
    replay["summary"]["live_calls"] = 0
    replay["results"][0]["before_steps"] = [["shipment"]]
    with pytest.raises(ValueError):
        checked_replay(raw, replay)
