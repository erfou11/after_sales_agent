"""反事实验证。只在历史可见事实和候选一致时复用百炼选择，不从预期答案推测新选择。"""

import json
import logging
from contextlib import ExitStack
from hashlib import sha256
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent import loop, planner
from app.agent.planner import POLICY, QUOTE, Action
from app.main import app
from app.sales.idempotency import redis_client
from scripts import consult_bench as bench
from scripts.consult_report import FIXTURE, REPORTS, verify
from scripts.prepare_lab import require_lab
from tests.flows.harness import read_trace


class Unseen(RuntimeError):
    """历史数据没有覆盖这个决策点。不能用规则或者评分标准冒充模型结果。"""


def prior_observations(messages, turn):
    """看得到的是报告中的工具名和字段投影，无法证明原始请求逐字节完全相同。"""
    calls = [m["tool_calls"][0]["function"] for m in messages if m["role"] == "assistant"]
    observed = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if (
        len(calls) != len(observed)
        or len(calls) > len(turn["tools"])
        or len(turn["observations"]) != len(turn["tools"])
    ):
        raise Unseen("历史深度不符")
    for i, (call, data) in enumerate(zip(calls, observed, strict=True)):
        key = bench.action_name({"name": call["name"], "arguments": json.loads(call["arguments"])})
        stored = turn["observations"][i]
        if key != turn["tools"][i] or any(
            name not in data or data[name] != value for name, value in stored.items()
        ):
            raise Unseen("前置工具或已保存的观察值改变")
    return len(calls)


class Recorder:
    def __init__(self, turns):
        self.turns = turns
        self.current = 0
        self.used = set()

    def trace(self, identifier):
        result = read_trace(identifier)
        self.current += 1
        return result

    async def choose(self, messages, allowed, candidates, topics):
        if self.current >= len(self.turns):
            raise Unseen("多出一轮用户提问")
        turn = self.turns[self.current]
        pos = prior_observations(messages, turn)
        index = sum(s["source"] == "model" for s in turn["steps"][:pos])
        slot = (self.current, index)
        if slot in self.used or index >= len(turn["decisions"]):
            raise Unseen("缺少对应的模型选择")
        decision = turn["decisions"][index]
        if decision["allowed"] != allowed or pos > len(turn["steps"]):
            raise Unseen("可用工具改变")
        self.used.add(slot)
        if decision.get("error") == "ValueError" and pos == len(turn["steps"]):
            # 只有错误类型，没有原始无效内容。重放相同的拒绝结果，不推测错误成因。
            raise ValueError("重放已记录的动作校验失败")
        if pos >= len(turn["steps"]):
            raise Unseen("该位置没有可验证的动作")
        step = turn["steps"][pos]
        name = decision.get("selected")
        if step["source"] != "model" or step["selected"] != name or name not in allowed:
            raise Unseen("实际动作不一致")
        if (QUOTE in allowed and step["items"] != len(candidates)) or (
            POLICY in allowed and step["topics"] != topics
        ):
            raise Unseen("可选参数范围变化")
        if name == QUOTE:
            if pos >= len(turn["tools"]) or not turn["tools"][pos].startswith("quote:"):
                raise Unseen("试算参数不可恢复")
            sku = turn["tools"][pos].split(":", 1)[1]
            if sku not in candidates:
                raise Unseen("商品范围改变")
            return Action(name, sku=sku)
        topic = decision.get("topic", "")
        if name == POLICY and topic not in topics:
            raise Unseen("条款主题不在原范围内")
        return Action(name, topic=topic)


def projected(row):
    return [
        (t["route"], t["tools"], t["stop"], t["checks"], t["answer"], t["steps"]) for t in row["turns"]
    ]


def replay(client, case, baseline, *, updated):
    sim = Recorder(baseline["turns"])
    with ExitStack() as stack:
        stack.enter_context(patch.object(planner, "choose", sim.choose))
        stack.enter_context(patch.object(loop, "decision_mode", return_value="hybrid"))
        stack.enter_context(patch.object(bench, "read_trace", sim.trace))
        if not updated:
            # 原实验把全部候选商品交给模型。新实现先按买家的原价条件缩小集合。
            stack.enter_context(patch.object(loop.Task, "quote_targets", loop.Task.remaining))
        actual = bench.evaluate(client, case)
    if sim.current != len(baseline["turns"]):
        raise Unseen("对话轮数变化")
    if not updated and projected(baseline) != projected(actual):
        raise Unseen(f"{case['id']} 原版回放与实测有差异")
    return actual, len(sim.used)


def run():
    require_lab(tests=True)
    logging.disable(logging.WARNING)
    raw = (REPORTS / "consult-comparison.json").read_bytes()
    trial = json.loads(raw)
    cases = verify(trial, FIXTURE.read_bytes())
    if (
        trial["provider"] != "bailian"
        or trial["dataset"] != bench.LOCK
        or not trial["summary"]["hybrid"]["model_calls"]
    ):
        raise ValueError("请提供完整的百炼混合模式对照")
    tasks = {c["id"]: c for c in cases}
    records = []
    version = bench.fingerprint()
    with (
        redis_client.lock("sales:lab:pytest", timeout=600, blocking_timeout=0),
        TestClient(app) as client,
    ):
        for baseline in trial["results"]["hybrid"]:
            case = tasks[baseline["id"]]
            old, calls = replay(client, case, baseline, updated=False)
            new, reused = replay(client, case, baseline, updated=True)
            records.append(
                {
                    "run": baseline["run"],
                    "id": case["id"],
                    "before": old["pass"],
                    "after": new["pass"],
                    "original_decisions": calls,
                    "replayed_decisions": reused,
                    "before_steps": [t["tools"] for t in old["turns"]],
                    "after_steps": [t["tools"] for t in new["turns"]],
                    "before_stop": [t["stop"] for t in old["turns"]],
                    "after_stop": [t["stop"] for t in new["turns"]],
                }
            )
    if bench.fingerprint() != version:
        raise RuntimeError("回放时业务代码变更")
    failures = {r["id"] for r in records if not r["after"]}
    summary = {
        "offline_only": True,
        "live_calls": 0,
        "base_sha256": sha256(raw).hexdigest(),
        "source": version,
        "scope": "Same 24 cases. Reused prior logged model actions for unchanged observations. Does not measure new model behavior or latency.",
        "matched_executions": len(records),
        "new_all_runs": len(tasks) - len(failures),
        "missed": sorted(failures),
        "original_decisions": sum(r["original_decisions"] for r in records),
        "replayed_decisions": sum(r["replayed_decisions"] for r in records),
        "changed": sorted({r["id"] for r in records if r["before"] != r["after"]}),
        "regressed": sorted({r["id"] for r in records if r["before"] and not r["after"]}),
    }
    if summary["original_decisions"] != trial["summary"]["hybrid"]["model_calls"]:
        raise Unseen("原版模型调用数不同")
    out = REPORTS / "consult-price-replay.json"
    out.write_text(
        json.dumps({"summary": summary, "results": records}, indent=2, ensure_ascii=False) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    run()
