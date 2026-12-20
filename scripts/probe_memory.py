"""第二批自然问法沿用第一批的动作、答复和业务表判分，不覆盖首次记录。"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.sales.idempotency import redis_client
from scripts import eval_memory
from scripts.flow_report import fingerprint
from scripts.prepare_lab import require_lab

SOURCE = Path("tests/flows/memory_probes.json")
LOCK = "a82c7a3f1ab8d3ecb102688e9935fcedcfdc599711dc92d600a66fbbe41da991"


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", action="store_true", help="保存首次运行，不覆盖历史结果")
    args = parser.parse_args()
    require_lab(tests=True)
    report = Path(
        "reports/memory-phrases-first.json" if args.first else "reports/memory-phrases.json"
    )
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK:
        raise ValueError("题目有变化，请创建新版本")
    if args.first and report.exists():
        raise FileExistsError("已保存首次数据")
    with (
        redis_client.lock("sales:lab:pytest", timeout=240, blocking_timeout=0),
        TestClient(app) as client,
    ):
        rows = [eval_memory.run_one(client, case, session_only=False) for case in json.loads(raw)]
    data = {
        "date": datetime.now(UTC).isoformat(),
        "scope": "Synthetic offline wording probes. Not a generalization estimate.",
        "dataset_sha256": LOCK,
        "judge_sha256": hashlib.sha256(Path(eval_memory.__file__).read_bytes()).hexdigest(),
        "app_sha256": fingerprint(list(Path("app").rglob("*.py"))),
        "tasks": len(rows),
        "passed": sum(row["pass"] for row in rows),
        "turns": sum(len(row["turns"]) for row in rows),
        "results": rows,
    }
    with report.open("x" if args.first else "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(report, data["passed"], "/", data["tasks"])
    for row in rows:
        if not row["pass"]:
            print(row["id"], [t["failed"] for t in row["turns"]])


if __name__ == "__main__":
    run()
