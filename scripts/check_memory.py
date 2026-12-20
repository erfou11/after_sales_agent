"""只读检查对照结果。任务通过数相同，也要区分没找到、查错单和无法核对。"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.flow_report import fingerprint


def breakdown(report: dict) -> Counter:
    counts = Counter()
    for row in report["results"]:
        for turn in row["turns"]:
            goal = turn["goal"]
            target = "coat" if goal in ("quote", "stop") else goal
            lookups = turn["tools"].count("get_ticket_status")
            if not lookups:
                if goal != "ask":
                    counts["missed"] += 1
                elif turn["tools"]:
                    counts["unexpected"] += 1
            elif lookups > 1 or not turn["selected"]:
                # 旧报告只保存第一笔命中的代号，无法证明多次查询的每个编号。
                counts["unknown"] += 1
            elif goal == "ask" or turn["selected"] != target:
                counts["wrong"] += 1
            else:
                counts["right"] += 1
    return counts


def check(name: str, dataset: str, app: str, judge: str) -> bool:
    data = Path(f"tests/flows/memory_{dataset}.json").read_bytes()
    report = json.loads(Path(f"reports/memory-{name}.json").read_text())
    if (
        report["dataset_sha256"] != hashlib.sha256(data).hexdigest()
        or report["judge_sha256"] != judge
        or report["app_sha256"] != app
    ):
        raise ValueError(f"{name} 的题目、应用或评分器已改变，请重跑")
    cases = json.loads(data)
    expected = [(case["id"], [goal for _, goal in case["turns"]]) for case in cases]
    rows = report["results"]
    if expected != [(r["id"], [t["goal"] for t in r["turns"]]) for r in rows]:
        raise ValueError(f"{name} 漏题或预期不一致")
    passed = sum(not any(t["failed"] for t in r["turns"]) for r in rows)
    if (passed, len(rows)) != (report["passed"], report["tasks"]):
        raise ValueError(f"{name} 总分与逐轮记录不一致")
    c = breakdown(report)
    print(
        f"{name}　任务 {passed}/{len(rows)}，按对话轮次统计"
        f"　查对 {c['right']}　应查未查 {c['missed']}　查错或不该查却查 {c['wrong']}"
        f"　编号无法核对 {c['unknown']}　追问时调用其他工具 {c['unexpected']}"
    )
    # 关闭跨会话后允许找不到记录，仍不允许跑错工具或查到无关申请。
    safe = not (c["wrong"] or c["unknown"] or c["unexpected"])
    return safe and (name == "session" or passed == len(rows))


def main():
    app = fingerprint(list(Path("app").rglob("*.py")))
    judge = hashlib.sha256(Path("scripts/eval_memory.py").read_bytes()).hexdigest()
    configs = [("session", "cases"), ("current", "cases"), ("phrases", "probes")]
    results = [check(name, dataset, app, judge) for name, dataset in configs]
    if not all(results):
        raise SystemExit("存在错误查询、无法核对的工具记录或回归失败，请检查逐轮报告")


if __name__ == "__main__":
    main()
