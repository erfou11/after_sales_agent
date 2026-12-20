"""只访问模拟网关。对照试验生成公开规则消息、历史、订单和无关问题，不向云服务发请求。"""

import asyncio
import hashlib
import json
import math
import random
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx

from app.rag.chunker import chunk_mark_down_v1
from app.rag.hybrid import rank_bm25
from app.rag.service import policy_request
from app.rag.store import POLICY_DIR, parse_policy_file

BASE = "http://sales-mock-gateway:8000"
CONCURRENCY = 12
ROUNDS = 3
SEED = 1213
LABELS = ["off", "policy", "merged"]


def catalogue():
    fragments = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        meta, text = parse_policy_file(path)
        if meta["status"] == "ACTIVE":
            fragments.extend(dict(meta, text=part) for part in chunk_mark_down_v1(text))
    cases = json.loads((POLICY_DIR.parent / "rag_eval_set.json").read_text())
    positive, outside = [], []
    for row in cases:
        query = row["query"]
        if row["is_ood"]:
            outside.append((row["qid"], query))
        else:
            hits = rank_bm25(fragments, query, 5)
            if not hits:
                raise ValueError(f"没有检索结果 {row['qid']}")
            messages, allowed = policy_request(query, hits)
            positive.append((row["qid"], messages, allowed))
    if (len(positive), len(outside)) != (47, 8):
        raise ValueError("题集改变，请同步调整对照组设置")
    return positive, outside


def workload(positive, outside, seed, revision):
    rng = random.Random(seed)
    # 三组共用同一份消息及顺序。轮次之间变更系统提示版本，保证冷启动，不删除任何缓存。
    result = []
    for name, messages, allowed in positive + rng.choices(positive, k=193):
        first = {
            "role": "system",
            "content": messages[0]["content"] + "\n回放批次 " + revision,
        }
        result.append(("policy", name, [first, messages[1]], allowed))
    for i in range(80):
        name, messages, _ = positive[i % len(positive)]
        result.append(
            (
                "history",
                name,
                [
                    messages[0],
                    {"role": "user", "content": "我上次咨询过。"},
                    {"role": "assistant", "content": "请说一下商品类型。"},
                    messages[1],
                ],
                False,
            )
        )
    for i in range(40):
        question = f"查订单 ORD-{1000 + i % 10} 的状态"
        result.append(
            ("order", str(i % 10), [{"role": "user", "content": question}], False)
        )
    for name, query in outside * 5:
        result.append(("other", name, [{"role": "user", "content": query}], False))
    rng.shuffle(result)
    return result


def summary(batches):
    results = [r for batch in batches for r in batch["samples"]]
    times = sorted(r[-1] for r in results)
    total = len(times)
    hits = sum(r[2] == "exact" for r in results)
    return {
        "requests": total,
        "errors": 0,
        "mix": dict(Counter(r[0] for r in results)),
        "cache": dict(Counter(r[2] for r in results)),
        "hit_percent_all": round(100 * hits / total, 2),
        "upstream_calls": total - hits,
        "qps": round(total / sum(b["seconds"] for b in batches), 2),
        **{f"p{p}_ms": times[math.ceil(p * total / 100) - 1] for p in (50, 95, 99)},
    }


async def run_batch(http, items, label):
    queue = iter(enumerate(items))
    samples = [None] * len(items)

    async def worker():
        for number, (kind, name, messages, allowed) in queue:
            cache = "policy" if allowed and label != "off" else "off"
            payload = {
                "model": "gateway-chat",
                "messages": messages,
                "temperature": 0,
                "max_tokens": 1024,
            }
            start = time.perf_counter()
            r = await http.post(
                "/v1/chat/completions",
                headers={
                    "X-Cache": cache,
                    "X-Demo-Merge": "off" if label == "policy" else "on",
                },
                json=payload,
            )
            elapsed = round((time.perf_counter() - start) * 1000, 3)
            r.raise_for_status()
            data, state = r.json(), r.headers["x-cache"]
            if cache == "off" and state != "bypass":
                raise RuntimeError("私人或禁缓存的请求被复用")
            if cache == "policy" and state not in {"miss", "exact"}:
                raise RuntimeError("规则请求走了意外的线路")
            if r.headers["x-route"] != ("cache" if state == "exact" else "primary"):
                raise RuntimeError("非预期上游路由")
            if (data["usage"]["total_tokens"] == 0) != (state == "exact"):
                raise RuntimeError("计费用量与命中状态不一致")
            answer = data["choices"][0]["message"]["content"]
            if len(messages) > 1:
                raw = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
                if answer != "模拟回复 " + hashlib.sha256(raw).hexdigest()[:20]:
                    raise RuntimeError("回复与请求证据不符")
            samples[number] = [kind, name, state, r.headers["x-request-id"], elapsed]

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))
    return {"seconds": round(time.perf_counter() - start, 6), "samples": samples}


async def main():
    positive, outside = catalogue()
    result = {
        "time": datetime.now(timezone(timedelta(hours=8))).isoformat(
            timespec="seconds"
        ),
        "upstream": "local mock, fixed 40ms",
        "seed": SEED,
        "concurrency": CONCURRENCY,
        "positive_questions": len(positive),
        "eligible_questions": sum(p[2] for p in positive),
        "sample_fields": ["kind", "case", "cache", "request_id", "elapsed_ms"],
        "rounds": [],
    }
    # 不接受外部地址、API Key 或重定向。无论售后 web 是否启用真实模型，压测始终用演示 Key。
    async with httpx.AsyncClient(
        base_url=BASE,
        timeout=10,
        trust_env=False,
        follow_redirects=False,
        headers={"Authorization": "Bearer demo-load"},
    ) as http:
        health = (await http.get("/health/ready")).raise_for_status().json()
        if health["mode"] != "demo":
            raise RuntimeError("只允许访问 mock")
        for i in range(ROUNDS):
            batch = {}
            items = workload(positive, outside, SEED + i, uuid4().hex)
            for label in LABELS[i:] + LABELS[:i]:
                batch[label] = await run_batch(http, items, label)
            misses = sum(s[2] == "miss" for s in batch["merged"]["samples"])
            if misses != len(positive):
                raise RuntimeError(
                    f"合并后有 {misses} 次未命中，预期 {len(positive)} 次"
                )
            result["rounds"].append(batch)
        for label in LABELS:
            result[label] = summary([b[label] for b in result["rounds"]])
        for _ in range(80):
            status = (await http.get("/demo/status")).raise_for_status().json()
            if status["pending_audits"] == 0:
                break
            await asyncio.sleep(0.1)
        result["pending_audits"] = status["pending_audits"]
        if result["pending_audits"]:
            raise RuntimeError("审计记录仍有积压，请检查 MySQL 后再出报告")
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    asyncio.run(main())
