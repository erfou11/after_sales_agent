"""为跨进程审批测试提供一次性 FastAPI 进程，不接收外部 URL。"""

import json
import sys
from time import perf_counter

from fastapi.testclient import TestClient

from app.main import app
from scripts.prepare_lab import require_lab
from tests.flows.harness import auth

if __name__ == "__main__":
    require_lab(tests=True)
    entry = json.load(sys.stdin)
    assert entry["url"].startswith("/sales/")
    headers = auth(entry["role"])
    if entry["key"]:
        headers["Idempotency-Key"] = entry["key"]
    with TestClient(app) as client:
        started = perf_counter()
        r = client.request(entry["method"], entry["url"], headers=headers, json=entry["data"])
        print(
            json.dumps(
                {
                    "status": r.status_code,
                    "result": r.json(),
                    "ms": round((perf_counter() - started) * 1000, 2),
                }
            )
        )
