"""执行已知无云端调用的回归以及编号 01–50 的场景。"""

import subprocess
import sys

from scripts.prepare_lab import require_lab, reset_cases


def main():
    require_lab(tests=True)
    from app.sales.idempotency import redis_client

    with redis_client.lock("sales:lab:pytest", timeout=240, blocking_timeout=0):
        reset_cases()
        return run()


def run():
    original = [
        "tests/test_bm25.py",
        "tests/test_policy_retrieval.py",
        "tests/test_rag_ablation.py",
        "tests/test_eval_metrics.py",
        "tests/test_gateway_integration.py",
        "tests/test_rag_v1.py::test_chunk_v1_preserves_headers_and_table_columns",
        "tests/test_rag_v2.py::test_rrf_fuse_promotes_dual_ranked_candidate",
        "tests/test_rag_v3.py::test_rerank_timeout_graceful_degradation",
        "tests/test_p_d10_langgraph.py",
        "tests/test_p_d9_mcp.py",
        "tests/test_optimistic_lock.py",
        "tests/test_structured_llm.py",
        "tests/test_tool_loop.py",
    ]
    args = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        *original,
        "tests/flows",
        "-k",
        # 按联网测试前缀筛选。仅排除 live 会误跳过 delivery（签收）用例。
        "not test_live_",
    ]
    return subprocess.run([*args, *sys.argv[1:]], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
