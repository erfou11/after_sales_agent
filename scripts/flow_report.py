"""只用实际执行的场景计算指标。记录测试客户端延迟，单独声明模型类型。"""

import hashlib
import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path


def fingerprint(paths):
    sha = hashlib.sha256()
    for p in sorted(paths):
        sha.update(p.as_posix().encode())
        sha.update(p.read_bytes())
    return sha.hexdigest()


def write_report(results):
    results.sort(key=lambda r: r["case"])
    ids = [r["case"] for r in results]
    assert len(ids) == len(set(ids))
    calls = [tx for r in results for tx in r["transactions"]]
    auth = [r for r in results if 41 <= int(r["case"]) <= 50]
    latencies = sorted(tx["ms"] for tx in calls)
    metrics = dict(
        planned=50,
        executed=len(results),
        passed=sum(row["passed"] for row in results),
        not_run=50 - len(results),
        authorization_cases=len(auth),
        authorization_passed=sum(r["passed"] for r in auth),
        tool_calls_checked=sum(tx["checked_calls"] for tx in calls if "checked_calls" in tx),
        tool_calls_correct=sum(tx["correct_calls"] for tx in calls if "correct_calls" in tx),
        api_requests=len(calls),
        trace_records=sum("trace" in tx for tx in calls),
        p95_client_ms=latencies[ceil(len(latencies) * 0.95) - 1] if latencies else None,
        live_model_requests=0,
        provider_cost_cny=0,
        provider_tokens=None,
    )
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "scope": "FastAPI TestClient, MySQL 8, Redis, LangGraph. Offline routing, saved ranks and local evidence extraction. No cloud models or payment.",
        "latency": "Per FastAPI test-client request, excluding assertions, SQL verification and process startup.",
        "code_sha256": fingerprint(
            [
                *Path("app").rglob("*.py"),
                *Path("tests/flows").rglob("*.py"),
                Path("scripts/prepare_lab.py"),
                Path("scripts/flow_report.py"),
            ]
        ),
        "cases_sha256": fingerprint(
            [Path("tests/flows/scenarios.json"), *Path("data/policies").glob("*.md")]
        ),
        "scenarios": results,
    }
    dest = Path("reports") / (
        "sales-flow-50.json" if ids == [f"{i:02}" for i in range(1, 51)] else "sales-flow-subset.json"
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(dest)
    if dest.name == "sales-flow-50.json":
        template = Path(__file__).with_name("journey.html").read_text()
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        viewer = dest.with_name("售后流程回放.html")
        viewer.write_text(template.replace("REPORT_DATA", payload))
    print(dest, metrics)
