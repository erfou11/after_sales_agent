"""从完整的对照报告生成静态回放。只需要 Python 标准库，不会触发模型请求。"""

import hashlib
import json
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/flows/consult_holdout.json"
REPORTS = ROOT / "reports"
HISTORY = ("rules", "audit-fix", "scope-fix")


def verify(report, fixture):
    """从逐轮记录重算面板数字，拒绝题目、轮数和总请求数不一致的报告。"""
    cases = json.loads(fixture)["cases"]
    if hashlib.sha256(fixture).hexdigest() != report["dataset"] or len(cases) != 24:
        raise ValueError("测试集已变化")
    by_id = {c["id"]: c for c in cases}
    expected = [(n, c["id"]) for n in range(1, report["runs"] + 1) for c in cases]
    if (
        not expected
        or not report.get("completed_at")
        or not report["modes"]
        or len(report["modes"]) != len(report["results"])
        or set(report["modes"]) != set(report["results"])
    ):
        raise ValueError("实验尚未完成")
    count = 0
    for mode in report["modes"]:
        rows = report["results"][mode]
        if [(r["run"], r["id"]) for r in rows] != expected:
            raise ValueError("回放缺少任务或重复计分")
        for row, (_, case) in zip(rows, expected, strict=True):
            if row["group"] != by_id[case]["group"] or len(row["turns"]) != len(by_id[case]["turns"]):
                raise ValueError("用例分组或对话轮数不符")
            for t in row["turns"]:
                if not t["checks"] or t["pass"] != all(t["checks"].values()):
                    raise ValueError("单轮评分不符")
                if t["model_calls"] != len(t["decisions"]) or len(t["observations"]) != len(t["tools"]):
                    raise ValueError("决策或工具记录不完整")
            if row["pass"] != all(all(t["checks"].values()) for t in row["turns"]):
                raise ValueError(f"{mode} {case} 评分不符")
            if row["ms"] != sum(t["ms"] for t in row["turns"]):
                raise ValueError("累计耗时不符")
        turns = [t for r in rows for t in r["turns"]]
        used = [d.get("tokens") for t in turns for d in t["decisions"]]
        latencies = sorted(r["ms"] for r in rows)
        misses = {r["id"] for r in rows if not r["pass"]}
        recalculated = {
            "tasks": len(cases),
            "executions": len(rows),
            "turns": len(turns),
            "completed": sum(r["pass"] for r in rows),
            "model_tasks": len({r["id"] for r in rows if any(t["decisions"] for t in r["turns"])}),
            "missed": [c["id"] for c in cases if c["id"] in misses],
            "first": sum(r["pass"] for r in rows if r["run"] == 1),
            "all_runs": len(cases) - len(misses),
            "model_calls": len(used),
            "tokens": sum(used) if None not in used else None,
            "p95_task_ms": latencies[ceil(len(rows) * 0.95) - 1],
        }
        if any(report["summary"][mode][k] != v for k, v in recalculated.items()):
            raise ValueError(f"{mode} 概览与实测记录不符")
        count += len(used)
    if count != report["requests"] or count > report.get("max_requests", count):
        raise ValueError("实际推理次数与预算不符")
    return cases


def checked_replay(original, replay):
    """实测表永远读取原报告。只在原始文件和逐题记录都一致时展示离线修复。"""
    summary = replay["summary"]
    if (
        summary["offline_only"] is not True
        or summary["live_calls"] != 0
        or hashlib.sha256(original).hexdigest() != summary["base_sha256"]
    ):
        raise ValueError("修复回放与原始实测文件不匹配")
    trial = json.loads(original)
    rows = trial["results"]["hybrid"]
    results = replay["results"]
    if len(results) != len(rows) or summary["matched_executions"] != len(rows):
        raise ValueError("离线回放不完整")
    changed = {}
    for row, result in zip(rows, results, strict=True):
        if (
            (row["run"], row["id"], row["pass"]) != (result["run"], result["id"], result["before"])
            or [t["tools"] for t in row["turns"]] != result["before_steps"]
            or [t["stop"] for t in row["turns"]] != result["before_stop"]
            or sum(t["model_calls"] for t in row["turns"]) != result["original_decisions"]
            or not 0 <= result["replayed_decisions"] <= result["original_decisions"]
        ):
            raise ValueError("离线回放与原始动作不符")
        if result["original_decisions"] != result["replayed_decisions"]:
            changed[f"{row['id']}-{row['run']}"] = result
    missed = {r["id"] for r in results if not r["after"]}
    if (
        summary["new_all_runs"] != trial["summary"]["hybrid"]["tasks"] - len(missed)
        or summary["replayed_decisions"] != sum(r["replayed_decisions"] for r in results)
        or summary["original_decisions"] != trial["summary"]["hybrid"]["model_calls"]
    ):
        raise ValueError("离线回放汇总不符")
    return changed


def generate(report_path, target):
    original = report_path.read_bytes()
    report = json.loads(original)
    raw = FIXTURE.read_bytes()
    cases = verify(report, raw)
    history = []
    for name in HISTORY:
        path = REPORTS / f"consult-{name}.json"
        if not path.is_file():
            continue
        previous = json.loads(path.read_text())
        verify(previous, raw)
        if previous["grader"] != report["grader"]:
            raise ValueError("两份报告的评分方式不一致")
        history.append(
            {
                "name": name,
                "missed": previous["summary"]["rules"]["missed"],
                "stable": previous["summary"]["rules"]["all_runs"],
            }
        )
    # 排除与界面无关的字段。问题限定为锁定的合成题，页面不读线上会话。
    payload = {k: report[k] for k in ["model", "summary", "runs", "requests", "completed_at"]}
    payload["questions"] = {c["id"]: [t["query"] for t in c["turns"]] for c in cases}
    payload["history"] = history
    replay = report_path.with_name("consult-price-replay.json")
    if report_path.name == "consult-comparison.json" and replay.is_file():
        payload["replay"] = checked_replay(original, json.loads(replay.read_bytes()))
    payload["results"] = {
        k: {f"{r['id']}-{r['run']}": r for r in rows} for k, rows in report["results"].items()
    }
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("consult_replay.html").read_text()
    if template.count("REPORT_DATA") != 1:
        raise ValueError("模板数据占位符不唯一")
    target.write_text(template.replace("REPORT_DATA", data))
    print(target.name, "任务数", len(cases), "模型请求数", report["requests"])


if __name__ == "__main__":
    generate(REPORTS / "consult-comparison.json", REPORTS / "售后决策对照.html")
