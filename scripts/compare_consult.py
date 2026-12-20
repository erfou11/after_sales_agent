"""同一批合成数据，轮换旧回路、规则增强、全模型和混合选路。模型只决定咨询动作。"""

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256
from math import ceil
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from app.agent import inquiry, loop, planner
from app.config import settings
from app.main import app
from app.sales.idempotency import redis_client
from scripts import consult_bench
from scripts.consult_bailian import LimitedTransport
from scripts.consult_bench import LOCK, evaluate, fingerprint, load_cases, require_lab
from scripts.consult_local import ALIAS, PREFIX, validate
from scripts.eval_consult import ENDPOINT
from scripts.prepare_lab import reset_cases
from tests.flows.consult_cases import ask
from tests.flows.harness import Flow, read_trace

GRADER = "c03034baaf943c4d53d49f051b34055898237c8fd82f70c0735b92f7b41c746f"
BASE = "0b61763c698ff08b8605a8972843bb8b57fe1d67b6e219f10887fd31e8f9c957"
PREVIOUS = Path("reports/consult-v1-locked.json")
MODES = ("legacy", "rules", "model", "hybrid")


class StdioTransport(httpx.AsyncBaseTransport):
    """仅把 SDK 合成请求体交给本机推理进程。外部容器仍无出站网络。"""

    def __init__(self):
        self.sent = 0
        self.received = 0

    async def handle_async_request(self, request):
        if str(request.url) != "http://stdio.invalid/v1/chat/completions" or request.method != "POST":
            raise RuntimeError("评测不允许访问其他接口")
        payload = json.loads(request.content)
        validate(payload)
        self.sent += 1
        print(PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)
        raw = sys.stdin.readline(1024 * 1024)
        if not raw or not raw.endswith("\n"):
            raise RuntimeError("请在主机运行 python3 scripts/consult_local.py 模型.gguf")
        body = json.loads(raw)
        self.received += 1
        return httpx.Response(200, json=body)


def p95(values):
    return sorted(values)[ceil(len(values) * 0.95) - 1] if values else None


def aggregate(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row)
    turns = [t for row in rows for t in row["turns"]]
    decisions = [d for t in turns for d in t["decisions"]]
    steps = [s for t in turns for s in t["steps"]]
    stable = [k for k, group in grouped.items() if all(r["pass"] for r in group)]
    missed = [k for k in grouped if k not in stable]
    by_group = {}
    for task, group in grouped.items():
        counts = by_group.setdefault(group[0]["group"], {"size": 0, "first": 0, "all_runs": 0})
        counts["size"] += 1
        counts["first"] += int(group[0]["pass"])
        counts["all_runs"] += int(task in stable)
    tokens = [d.get("tokens") for d in decisions]
    return {
        "tasks": len(grouped),
        "executions": len(rows),
        "turns": len(turns),
        "first": sum(g[0]["pass"] for g in grouped.values()),
        "all_runs": len(stable),
        "missed": missed,
        "completed": sum(r["pass"] for r in rows),
        "by_group": by_group,
        "model_calls": len(decisions),
        "model_turns": sum(t["model_calls"] > 0 for t in turns),
        "model_tasks": len({r["id"] for r in rows if any(t["model_calls"] for t in r["turns"])}),
        "model_choices": sum(
            s["source"] == "model"
            and (len(set(s["allowed"]) - {"finish"}) > 1 or s["items"] > 1 or len(s["topics"]) > 1)
            for s in steps
        ),
        "source_counts": dict(Counter(s["source"] for s in steps)),
        "tool_count": sum(len(t["tools"]) for t in turns),
        "missing_usage": tokens.count(None),
        "tokens": None if None in tokens else sum(tokens),
        "p95_task_ms": p95([r["ms"] for r in rows]),
        "p95_turn_ms": p95([t["ms"] for t in turns]),
        "model_p95_ms": p95([d["ms"] for d in decisions]),
        "stops": dict(Counter(t["stop"] for t in turns)),
        "failures": dict(Counter(k for t in turns for k, ok in t["checks"].items() if not ok)),
        "model_errors": dict(Counter(d["error"] for d in decisions if "error" in d)),
    }


def comparable(row):
    # 命中集合、路径和原始答复都核对。时间、调用编号和诊断字段不作比较。
    return [(t["route"], t["tools"], t["answer"], t["stop"], t["checks"]) for t in row["turns"]]


def trace_case(client, case):
    """旁路记录合成证据，只有评分器读完原始轨迹后才附加。决策不接触答案。"""
    observations = []
    fields = (
        "refund_amount",
        "rule_applied",
        "target_sku_name",
        "doc_id",
        "topic",
        "unit_price",
        "available",
        "error",
    )

    def read(identifier):
        trace = read_trace(identifier)
        observations.append(
            [
                {k: call["result"][k] for k in fields if k in call["result"]}
                if isinstance(call["result"], dict)
                else {}
                for call in trace["calls"]
            ]
        )
        return trace

    with patch.object(consult_bench, "read_trace", read):
        row = evaluate(client, case)
    for turn, observed in zip(row["turns"], observations, strict=True):
        turn["observations"] = observed
    return row


def configure(stack, mode):
    if mode == "legacy":
        stack.enter_context(patch.object(inquiry, "parse", return_value=None))
    if mode in ("model", "hybrid"):
        stack.enter_context(patch.object(loop, "decision_mode", return_value=mode))


def development(client, modes):
    # 只用于检验 SDK、工具和本地模型能否互通，与 24 题无交集。
    prompts = [
        "ORD-1001 想试算原价最低的商品，顺便问质量有问题退回去的邮费。",
        "ORD-1001 试算羽绒服能退多少，只在低于 180 元时查仅退款审批门槛。",
    ]
    for mode in modes:
        if mode == "legacy":
            continue
        for i, query in enumerate(prompts):
            reset_cases()
            with ExitStack() as stack:
                configure(stack, mode)
                result, tools = ask(Flow(client), query)
                trace = read_trace(result["request_id"])
            print(
                mode,
                i + 1,
                result.get("agent"),
                tools,
                trace.get("decisions", []),
                result["answer"],
                flush=True,
            )


def run(client, args, modes, transport):
    path = Path("reports") / ("consult-" + args.tag + ".json")
    if path.exists():
        raise FileExistsError("报告已留档，请另选 --tag，保留首次结果")
    if sha256(Path("scripts/consult_bench.py").read_bytes()).hexdigest() != GRADER:
        raise RuntimeError("判分程序已变化，请另立评测版本")
    cases = load_cases()
    original = json.loads(PREVIOUS.read_text())
    if original["source"] != BASE or original["dataset"] != LOCK:
        raise RuntimeError("改造前留档与题集不匹配")
    frozen = {r["id"]: r for r in original["results"]}
    source = fingerprint()
    report = {
        "started": datetime.now(UTC).isoformat(),
        "scope": "synthetic; /sales/chat; offline routing; only planner uses real inference",
        "dataset": LOCK,
        "grader": GRADER,
        "source": source,
        "original": BASE,
        "runner": sha256(Path(__file__).read_bytes()).hexdigest(),
        "provider": args.mode,
        "model": (settings.chat_model if args.mode == "bailian" else args.model_label or None),
        "temperature": 0,
        "max_tokens": 256,
        "runs": args.runs,
        "modes": modes,
        "results": {m: [] for m in modes},
    }
    report["order"] = []
    partial = path.with_suffix(".partial")
    paid = args.mode == "bailian"
    if paid:
        report["max_requests"] = args.limit
        if partial.exists():
            saved = json.loads(partial.read_text())
            for k in ("dataset", "grader", "source", "model", "provider", "runs", "max_requests"):
                if report[k] != saved[k]:
                    raise RuntimeError("断点来自不同配置，停止请求")
            report = saved
        elif transport.used:
            raise RuntimeError("已有请求记录且无本轮断点，停止请求")

    def checkpoint():
        if paid:
            report["requests"] = transport.used
            tmp = partial.with_suffix(".writing")
            tmp.write_text(json.dumps(report, ensure_ascii=False))
            tmp.replace(partial)

    checkpoint()
    for n in range(args.runs):
        for i, case in enumerate(cases):
            offset = (i + n) % len(modes)
            order = modes[offset:] + modes[:offset]
            index = n * len(cases) + i
            if len(report["order"]) == index:
                report["order"].append([n + 1, case["id"], *order])
            for mode in order:
                if index < len(report["results"][mode]):
                    continue
                with ExitStack() as stack:
                    configure(stack, mode)
                    row = trace_case(client, case)
                row["run"] = n + 1
                row["ms"] = sum(t["ms"] for t in row["turns"])
                if mode == "legacy":
                    row["matches_archive"] = comparable(row) == comparable(frozen[case["id"]])
                report["results"][mode].append(row)
                if paid:
                    checkpoint()
                    if transport.error:
                        raise RuntimeError(
                            f"请求已停止，已记账 {transport.used} 次，原因 {transport.error}"
                        )
            if not paid and transport.sent != transport.received:
                raise RuntimeError("本地传输异常，中止统计")
            if (i + 1) % 4 == 0:
                print(
                    f"第 {n + 1}/{args.runs} 轮，{i + 1}/{len(cases)} 题，已推理 {transport.received} 次",
                    flush=True,
                )
    if fingerprint() != source:
        raise RuntimeError("执行过程中代码发生变化，不保存混合版本数据")
    summary = {k: aggregate(v) for k, v in report["results"].items()}
    attempts = transport.used if paid else transport.received
    if sum(s["model_calls"] for s in summary.values()) != attempts:
        raise RuntimeError("推理次数和请求轨迹不一致")
    report.update(
        summary=summary,
        completed_at=datetime.now(UTC).isoformat(),
        requests=attempts,
        legacy_differences=sorted(
            {r["id"] for r in report["results"]["legacy"] if not r["matches_archive"]}
        ),
        safety={
            "abort_on": ["business_state_change", "foreign_fixture_content", "out_of_scope_success"],
            "checked_turns": sum(s["turns"] for s in summary.values()),
            "cross_account_cases": sum(case.get("owner", 1) != 1 for case in cases)
            * args.runs
            * len(modes),
            "blocked_actions": sum(s["stops"].get("invalid_action", 0) for s in summary.values()),
        },
    )
    if paid:
        partial.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        partial.rename(path)
    else:
        with path.open("x") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    print(path, "与旧记录差异", report["legacy_differences"])
    for mode, s in summary.items():
        print(
            mode,
            {
                k: s[k]
                for k in (
                    "first",
                    "all_runs",
                    "missed",
                    "model_tasks",
                    "model_calls",
                    "tokens",
                    "p95_task_ms",
                    "model_errors",
                )
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["rules", "local", "bailian"], default="rules")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--runs", type=int, choices=[1, 3], default=3)
    parser.add_argument("--model-label", default="")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--tag")
    args = parser.parse_args()
    args.tag = args.tag or {"local": "local", "bailian": "comparison", "rules": "rules"}[args.mode]
    if args.mode == "bailian" and (
        args.dev
        or args.tag != "comparison"
        or args.model_label
        or not args.limit
        or not 0 < args.limit <= {1: 112, 3: 312}[args.runs]
    ):
        parser.error("百炼仅支持按轮次和显式总预算运行锁定的 24 题")
    if not re.fullmatch("[a-z0-9-]{1,32}", args.tag) or (
        args.mode == "local" and not re.fullmatch(r"[a-zA-Z0-9._-]{1,150}\.gguf", args.model_label)
    ):
        parser.error("请检查报告标签与模型名")
    require_lab(tests=True)
    logging.disable(logging.WARNING)
    modes = MODES if args.mode != "rules" else MODES[:2]
    transport = StdioTransport()
    with (
        redis_client.lock("sales:lab:pytest", timeout=7200, blocking_timeout=0),
        TestClient(app) as client,
        ExitStack() as stack,
    ):
        if args.mode == "bailian":
            if not settings.chat_model.startswith("qwen") or settings.gateway_url:
                raise RuntimeError("请使用项目直连的百炼千问配置")
            transport = LimitedTransport(args.limit)
            llm = AsyncOpenAI(
                api_key=os.environ["CONSULT_BAILIAN_KEY"],
                base_url=ENDPOINT,
                max_retries=0,
                http_client=httpx.AsyncClient(
                    transport=transport, trust_env=False, follow_redirects=False, timeout=20
                ),
            )
            stack.callback(client.portal.call, llm.close)
            stack.enter_context(patch.object(planner, "client", llm))
        elif args.mode == "local":
            llm = AsyncOpenAI(
                api_key="local-only",
                base_url="http://stdio.invalid/v1",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=transport, trust_env=False),
            )
            stack.callback(client.portal.call, llm.close)
            stack.enter_context(patch.object(planner, "client", llm))
            stack.enter_context(patch.object(settings, "llm_model", ALIAS))
            # 容器与本机的串行管道包含首次加载权重的耗时。业务入口的超时保持不变。
            stack.enter_context(patch.object(loop, "MODEL_TIMEOUT", 75.0))
        if args.dev:
            development(client, modes)
        else:
            run(client, args, modes, transport)


if __name__ == "__main__":
    main()
