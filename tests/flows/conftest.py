"""每例重新准备隔离的测试表。生产设置或普通项目数据库绝不允许运行清理。"""

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.db import init_db
from app.main import app
from scripts.prepare_lab import require_lab, reset_cases

RESULTS = []


@pytest.fixture(scope="session", autouse=True)
def setup_lab():
    if not settings.sales_lab_tests:
        pytest.skip("请在 bash scripts/lab.sh test 的隔离环境运行")
    require_lab(tests=True)
    init_db()
    yield
    if RESULTS:
        from scripts.flow_report import write_report

        write_report(RESULTS)


@pytest.fixture
def client():
    reset_cases()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def flow(client, request):
    from tests.flows.harness import Flow

    run = Flow(client)
    yield run
    if run.number:
        verdict = getattr(request.node, "verdict", None)
        RESULTS.append(run.report(verdict))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    result = (yield).get_result()
    if result.when == "call":
        item.verdict = result
