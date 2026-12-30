#!/usr/bin/env bash
# 仅在专用 Compose 项目里操作。仅带 -live 的评测入口会加载百炼配置。
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f .env.lab ]]; then
  (umask 077
    python3 - <<'PY'
import json, secrets
from pathlib import Path
tokens = {secrets.token_hex(24): role for role in [1, 2, 3, "reviewer"]}
with Path(".env.lab").open("x") as f:
    print("LAB_PASSWORD=" + secrets.token_hex(24), file=f)
    print("SALES_ACCESS='" + json.dumps(tokens) + "'", file=f)
PY
  )
fi
unset SALES_ACCESS LAB_PASSWORD
compose_lab() {
  docker compose --env-file .env.lab -p "$project" -f compose.lab.yml "$@"
}
action="${1:-test}"
if [[ $# -gt 0 ]]; then shift; fi
project=sales-practice
if [[ "$action" == demo || "$action" == status ]]; then project=sales-demo; fi
case "$action" in
  up) compose_lab up -d --wait practice-db practice-redis ;;
  run) compose_lab run --rm -T runner "$@" ;;
  test) compose_lab run --rm -T runner python -m scripts.verify_lab "$@" ;;
  memory)
    compose_lab run --rm -T runner python -m scripts.eval_memory --name session
    compose_lab run --rm -T runner python -m scripts.eval_memory --name current
    compose_lab run --rm -T runner python -m scripts.probe_memory
    python3 -m scripts.check_memory
    ;;
  consult) compose_lab run --rm -T runner python -m scripts.eval_consult ;;
  compare) compose_lab run --rm -T runner python -m scripts.compare_consult --mode rules "$@" ;;
  routing) compose_lab run --rm -T runner python -m scripts.check_routing ;;
  routing-rules) compose_lab run --rm -T runner python -m scripts.check_routing --mode offline ;;
  routing-live)
    unset LLM_API_KEY LLM_MODEL
    docker compose --env-file .env --env-file .env.lab -p "$project" \
      -f compose.lab.yml -f compose.consult.yml run --rm -T runner \
      python -u -m scripts.check_routing --mode bailian --runs "${1:-1}" ;;
  compare-live)
    unset LLM_API_KEY LLM_MODEL
    docker compose --env-file .env --env-file .env.lab -p "$project" \
      -f compose.lab.yml -f compose.consult.yml run --rm -T runner \
      python -u -m scripts.compare_consult --mode bailian "$@" ;;
  consult-live)
    # 内部应用仍使用隔离库和离线地址。只把 Key 和模型名交给限额评测进程。
    unset LLM_API_KEY LLM_MODEL
    docker compose --env-file .env --env-file .env.lab -p "$project" \
      -f compose.lab.yml -f compose.consult.yml run --rm -T runner \
      python -m scripts.eval_consult --live "$@" ;;
  demo) compose_lab --profile demo up -d --wait demo ;;
  ui) exec .venv/bin/python -m streamlit run scripts/workbench.py --server.address=127.0.0.1 --server.port=8516 --server.headless=true --browser.gatherUsageStats=false ;;
  restart) project=sales-demo; compose_lab --profile demo restart demo ;;
  status) compose_lab --profile demo ps ;;
  test-down) compose_lab --profile test down ;;
  down) compose_lab --profile test down; project=sales-demo; compose_lab --profile demo down ;;
  *) echo "Usage: bash scripts/lab.sh [up|test|memory|run|consult|consult-live|compare|compare-live|routing|routing-rules|routing-live|demo|ui|restart|status|test-down|down]" >&2; exit 2 ;;
esac
