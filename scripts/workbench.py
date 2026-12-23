"""仅绑定本机的 Streamlit 教学台。不接收自定义后端地址，不加载业务 .env。"""

import json
from pathlib import Path
from uuid import uuid4

import httpx
import streamlit as st

st.set_page_config(page_title="售后工作台", layout="wide", initial_sidebar_state="collapsed")
BASE = "http://127.0.0.1:8116"
SAMPLES = {
    1: ("ORD-1001", ["波司登短款羽绒服-黑色-XL", "纯棉中筒袜-白色-均码"], "¥250.00"),
    2: ("ORD-1003", ["旗舰降噪笔记本电脑-16G"], "¥5,799.00"),
    3: ("ORD-1008", ["机械键盘"], "¥100.00"),
}
COMPARE = "ORD-1001 对比退羽绒服和袜子分别能退多少，顺便查签收时间。"
AFTER_SETTLEMENT = "上次申请的羽绒服退款结算了吗？结算了再算算同一单的袜子能退多少，先别提交。"
BRANCH = "ORD-1001 先试算羽绒服能退多少。如果满减失效就查满减规则，否则查签收时间。"
RANK = "ORD-1001 只算最便宜的一件，顺便查质量问题退货的运费由谁承担。"
USE_RULE = (
    "ORD-1001 先查仅退款转人工的门槛，再试算羽绒服。"
    "如果超过这条线就查质量问题退货的运费，否则查签收时间。"
)
TOOLS = {
    "get_ticket_status": "查工单",
    "get_order_detail": "查商品",
    "get_shipment_status": "查签收",
    "preview_item_refund": "试算退款",
    "lookup_policy": "核对生效条款",
}
STOPS = {
    "answered": "已核实",
    "not_settled": "结算条件未满足",
    "not_delivered": "签收条件未满足",
    "clarify": "等买家补充商品",
    "missing_reference": "需要补充编号",
    "cancelled": "买家取消",
    "no_item": "没有可试算的商品",
    "denied": "无权查询",
    "timeout": "查询超时",
    "limit": "达到查询上限",
    "incomplete": "信息不足",
    "unavailable": "订单需重新核对",
    "tool_error": "查询失败",
    "invalid_action": "已拦截不合规操作",
    "model_error": "决策服务不可用",
    "policy_unavailable": "没有可靠的条款依据",
}
RECALL = {
    "explicit": "按你提供的工单号查询",
    "session": "沿用本次会话的工单",
    "account": "从本人其他会话找回工单",
    "ambiguous": "符合条件的申请不止一笔",
    "missing": "没有找到唯一匹配的工单",
    "conflict": "需要核对商品或编号",
    "invalid": "编号不完整",
    "uncertain": "需要确认要查哪一笔",
    "settings": "会话记忆说明",
    "cancel": "已取消追问",
}
QUESTIONS = [
    "PLUS会员买的车厘子坏果率在35%左右，按规定能退实付金额的多少？",
    "洗地机水箱加过水试拖了一次有残留水渍，退货要扣多少比例清洁费？",
    "实付350元的订单申请仅退款，AI客服能直接自动秒退无需人工审批吗？",
    "我买了VR头显",
    "已经激活并领了游戏，还能无理由退吗？",
]
NODES = {
    "triage": "识别意图",
    "agent_plan": "核对分档计划",
    "refund_calc_node": "试算",
    "rag_node": "查规则",
    "order_query_node": "查订单",
    "human_escalate": "转人工",
    "chitchat_node": "咨询",
}
LABEL = {
    "PENDING_APPROVAL": "待审批",
    "APPROVED": "审批通过，尚未结算",
    "REJECTED": "已拒绝",
    "COMPLETED": "已记录结算",
}
st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] {background:#f6f7f9;color:#172437}

[data-testid="stHeader"] {background:transparent;height:1.4rem}
[data-testid="stAppDeployButton"] {display:none}
[data-testid="stVerticalBlockBorderWrapper"]>div, [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"][class*="st-key-panel"]) {background:#fff;border:1px solid #dbe3e7;border-radius:15px}
div[class*="st-key-panel"] {background:white;padding:1.1rem 1.35rem 1.45rem!important;border-radius:15px}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:1.8rem}
@media(max-width:700px){[data-testid="stMainBlockContainer"] {padding:2rem 1rem!important}}

[data-testid="stMainBlockContainer"] {max-width:1200px;padding:1.45rem 2rem 2rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlockBorderWrapper"]>div {
  background:white;border-color:#dbe1e8;border-radius:15px}
[data-testid="stMetricValue"] {font-size:1.45rem;font-weight:650}
h1,h2,h3 {letter-spacing:0!important;color:#11293d}
h1 {font-size:1.85rem!important}
h3 {font-size:1.15rem!important}
[data-testid="stCaptionContainer"] p {color:#526379}
[data-testid="stBaseButton-primary"] {background:#145744;border-color:#145744}
[data-testid="stBaseButton-primary"]:hover{background:#0d4737;border-color:#0d4737}
</style>
""",
    unsafe_allow_html=True,
)


def credentials():
    raw = (Path(__file__).resolve().parent.parent / ".env.lab").read_text().splitlines()
    value = next(t.split("=", 1)[1] for t in raw if t.startswith("SALES_ACCESS="))
    return {role: key for key, role in json.loads(value.strip("'")).items()}


def request(role, method, route, body=None, key=None, stream=False):
    headers = {"Authorization": "Bearer " + credentials()[role]}
    if key:
        headers["Idempotency-Key"] = key
    try:
        with httpx.Client(base_url=BASE, timeout=15, trust_env=False) as client:
            if not stream:
                response = client.request(method, "/sales" + route, json=body, headers=headers)
                if response.is_success:
                    return response.json()
                detail = response.json().get("detail")
                st.error(detail if isinstance(detail, str) else "请检查输入内容。")
                return None
            stage = st.empty()
            with client.stream(method, "/sales" + route, json=body, headers=headers) as response:
                if not response.is_success:
                    st.error("请求没有通过，请核对登录身份或输入。")
                    return None
                steps = []
                kind = ""
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        kind = line.removeprefix("event: ")
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line.removeprefix("data: "))
                    if kind == "node":
                        if data["name"] == "agent_decide":
                            stage.caption(" → ".join([*steps, "核对下一步…"]))
                            continue
                        if data["name"] == "agent_tool":
                            continue
                        steps.append(NODES.get(data["name"], data["name"]))
                    elif kind == "tool":
                        label = TOOLS.get(data["name"], data["name"])
                        steps.append(label if data["ok"] else label + "未成功")
                    elif kind == "approval":
                        steps.append("待人工审批")
                    elif kind == "error":
                        stage.empty()
                        st.error(data["detail"])
                        return None
                    elif kind == "final":
                        stage.empty()
                        return dict(data, path=" → ".join(steps))
                    if steps:
                        stage.caption(" → ".join(steps))
                st.warning("连接已断开。重新查询工单，或重试同一笔申请。")
    except (httpx.HTTPError, ValueError, OSError, StopIteration):
        st.error("未连接到本机演示服务。请先启动独立演示环境。")
    return None


def chat(uid, question, sku=None):
    body = {"session_id": st.session_state[f"session-{uid}"], "query": question}
    if sku:
        body["target_sku_name"] = sku
    return request(uid, "POST", "/chat/stream", body, stream=True)


def start_over(uid):
    state = st.session_state
    state[f"session-{uid}"] = uuid4().hex
    state.pop(f"qa-{uid}", None)
    state.pop("ready", None)
    st.rerun()


def memory_panel(uid):
    info = request(uid, "GET", "/memory")
    if info is None:
        return
    enabled = info["cross_session"]
    count = info["active_tickets"]
    status = f"可找回 {count} 笔申请" if enabled else "仅限当前会话"
    with st.expander(f"会话记忆　·　{status}"):
        if enabled:
            st.write("提交申请，或用工单号查到申请后，在新会话中也可以追问进度。")
            st.caption(
                f"系统最多记录 {info['limit']} 个工单号，记下后 {info['retention_days']} 天内有效。"
                "每次查询都会重新核实进度。"
            )
        else:
            st.write("换到新会话后，请提供工单号来查询进度。")
        confirmed = st.checkbox(
            f"清空买家 {uid} 的所有会话、摘要和工单记忆",
            key=f"forget-{st.session_state[f'session-{uid}']}",
        )
        st.caption("保留订单、已提交的申请和操作日志。")
        erase = st.button("确认清空记忆", disabled=not confirmed, key=f"erase-{uid}")
        if erase and confirmed and request(uid, "DELETE", "/memory", {"confirmed": True}):
            start_over(uid)


def memory_replay():
    """并排展示实际记录，不发起申请或依赖演示账号的状态。"""
    root = Path(__file__).resolve().parent.parent / "reports"
    try:
        first, fixed = [
            json.loads((root / f"memory-phrases{suffix}.json").read_text())
            for suffix in ("-first", "")
        ]
        if any(first[k] != fixed[k] for k in ("dataset_sha256", "judge_sha256")):
            return
        old, new = [next(x for x in r["results"] if x["id"] == "P05") for r in (first, fixed)]
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return
    with st.expander("买家问羽绒服，为什么会查成耳机？"):
        st.caption("离线回放 · 两笔模拟申请，当前会话刚查过耳机")
        st.text("上次申请怎么样了？我问的是羽绒服。")
        for col, label, row in zip(st.columns(2), ("第一次运行", "调整后复测"), (old, new)):
            turn = row["turns"][0]
            item = {"headset": "耳机", "coat": "羽绒服"}.get(turn["selected"], "未定位")
            col.markdown(f"**{label}　·　{item}**")
            col.caption(RECALL.get(turn["source"], "未用记忆"))
            col.text("通过" if row["pass"] else "未通过")
        st.caption("只读到问号会漏掉商品名。先看完整的追问，再从本人的申请中筛选。")


def settlement_replay():
    """回放已有的合成任务报告。页面不会触发外部请求或改变演示库的结算状态。"""
    root = Path(__file__).resolve().parent.parent / "reports"
    for filename, mode in [("consult-live.json", "model"), ("consult-offline.json", "offline")]:
        try:
            report = json.loads((root / filename).read_text(encoding="utf-8"))
            runs = {r["case"]: r["turns"][0] for r in report["results"][mode]}
            pair = [runs["approved"], runs["settled"]]
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
        with st.expander("同一句话，为什么一次停下来，一次继续算？"):
            source = "百炼选工具" if mode == "model" else "离线规则选工具"
            st.caption(f"合成任务回放 · {source} · {report['date'][:10]} · 与当前买家订单无关")
            st.text(AFTER_SETTLEMENT)
            for col, label, turn in zip(st.columns(2), ("审批通过，尚未结算", "已经结算"), pair):
                with col:
                    st.markdown("**" + label + "**")
                    path = [TOOLS.get(n, n) for n in turn["tools"]]
                    st.caption(" → ".join([*path, "结束"]))
                    st.text(turn["answer"])
            if all(t["pass"] for t in pair):
                st.caption(
                    "如果原单只退袜子，满减失效，250 − 240 = 10 元。右侧的羽绒服已经退了 190 元，最后一件退剩下的 60 元。"
                )
        return report


def buyer_panel(uid):
    no, options, paid = SAMPLES[uid]
    state = st.session_state
    session = state.setdefault(f"session-{uid}", uuid4().hex)
    st.subheader("买家申请")
    st.caption(f"{no}　·　实付 {paid}")
    if f"last-{uid}" not in state:
        recent = request(uid, "GET", "/tickets")
        if recent:
            state[f"last-{uid}"] = recent[0]
    sku = st.selectbox("商品", options, key=f"sku-{uid}")
    mode = st.radio("申请类型", ["仅退款", "退货退款"], horizontal=True, key=f"type-{uid}")
    token = (uid, no, sku, mode)
    if st.button("试算退款金额", key="preview", use_container_width=True):
        r = chat(uid, "请试算 " + no + " 的退款", sku)
        state.pop("ready", None)
        if r:
            if r.get("quote"):
                state.ready = (token, r, uuid4().hex)
            else:
                st.info(r["answer"])
    ready = state.get("ready")
    if ready and ready[0] == token:
        _, preview, retry = ready
        quote = preview["quote"]
        st.metric("预计退款", f"¥{float(quote['refund_amount']):,.2f}")
        st.write(quote["formula_note"])
        reason = st.text_input("申请原因", "商品与预期不符", key="reason-" + retry, max_chars=200)
        confirmed = st.checkbox("确认提交这笔申请", key="confirm-" + retry)
        if st.button(
            "提交申请",
            key="submit",
            type="primary",
            disabled=not confirmed or not reason.strip(),
            use_container_width=True,
        ):
            body = {
                "order_no": no,
                "target_sku_name": sku,
                "ticket_type": "REFUND_ONLY" if mode == "仅退款" else "RETURN_REFUND",
                "expected_version": quote["version"],
                "session_id": session,
                "reason": reason,
                "confirmed": True,
            }
            result = request(uid, "POST", "/tickets/stream", body, key=retry, stream=True)
            if result:
                state[f"last-{uid}"] = result
                state.pop("ready", None)
                st.rerun()
    last = state.get(f"last-{uid}")
    if last:
        st.divider()
        st.markdown("**最近一笔申请**")
        st.write(LABEL.get(last["status"], last["status"]))
        st.code(last["ticket_no"], language=None)
        if last.get("note"):
            st.text("审批备注　" + last["note"])
        if st.button("刷新工单状态", key="refresh", use_container_width=True):
            current = request(uid, "GET", "/tickets/" + last["ticket_no"] + "/events", stream=True)
            if current:
                state[f"last-{uid}"] = current
                st.rerun()
        st.caption("建单请求　" + last["created_trace"])


def review_panel():
    st.subheader("客服审批")
    st.caption("以独立客服身份查看所有待审申请")
    pending = request("reviewer", "GET", "/review/pending")
    if pending is None:
        return
    if not pending:
        st.info("暂无待审批工单")
        st.markdown("**试一笔大额申请**")
        st.write("选买家 2，试算笔记本的退款金额，勾选确认并提交。这里会出现一张待审工单。")
        st.caption("想看小额自动审批，可以切换到买家 1，选择羽绒服。")
        if st.button("刷新待审列表", use_container_width=True):
            st.rerun()
    else:
        item = st.selectbox(
            "待审订单", pending, format_func=lambda t: t["order_no"] + "  ·  " + t["target_sku_name"]
        )
        no = item["ticket_no"]
        st.metric("申请金额", f"¥{float(item['requested_amount']):,.2f}")
        st.write(item["review_reason"])
        st.text("申请原因　" + item["reason"])
        st.caption(no)
        note = st.text_input("审批备注", "已核对订单和申请金额", key="note-" + no, max_chars=200)
        accept, reject = st.columns(2)
        yes = accept.button("批准", type="primary", use_container_width=True, disabled=not note.strip())
        no_btn = reject.button("拒绝", use_container_width=True, disabled=not note.strip())
        if yes or no_btn:
            result = request("reviewer", "POST", "/review/" + no, {"approved": yes, "note": note})
            if result:
                st.session_state.verdict = result
                st.rerun()
    v = st.session_state.get("verdict")
    if v:
        st.success(v["order_no"] + "　" + LABEL[v["status"]])
        st.caption("审批请求　" + v["request_id"])
        st.write("回到买家侧刷新工单，可核对两边的结果。")


def decision_replay(report):
    """只重放已保存的选项与动作，让人分清哪些选择来自模型。"""
    results = (report or {}).get("results", {})
    example = {}
    for mode in ("model", "offline"):
        row = next((r for r in results.get(mode, []) if r["case"] == "compare" and r["pass"]), None)
        if not row:
            return
        example[mode] = row["turns"][0]
    turn = example["model"]
    decisions = turn.get("decisions")
    if not decisions or not all(d.get("selected") and d.get("allowed") for d in decisions):
        return
    with st.expander("模型自己选了哪一步？"):
        st.caption(
            f"已保存的合成任务 · {report['model']} · {turn['calls']} 次模型请求 · {turn['ms'] / 1000:.1f} 秒"
        )
        st.text(COMPARE)
        for mode, label in (("model", "百炼"), ("offline", "离线规则")):
            path = " → ".join(TOOLS.get(n, n) for n in example[mode]["tools"])
            st.markdown(f"**{label}**　{path}")
        number = st.radio(
            "逐步查看百炼当时的选项",
            range(len(decisions)),
            format_func=lambda i: f"第 {i + 1} 步",
            horizontal=True,
            key="replay-step",
        )
        decision = decisions[number]
        names = {**TOOLS, "finish": "结束", "ask_item": "追问商品"}
        st.text("可选动作　" + "、".join(names[n] for n in decision["allowed"]))
        st.text("实际选择　" + names[decision["selected"]])
        st.caption(
            "这次买家说“顺便”，先查哪项都行。如果要求“签收后才算”，后端会先核实签收，再允许试算。"
        )


def threshold_replay():
    """从同一轮的真实记录还原两个决策，未完成的实验不得显示为正式结果。"""
    root = Path(__file__).resolve().parent.parent / "reports"
    try:
        report = json.loads((root / "consult-comparison.json").read_text())
        if not report.get("completed_at") or report.get("provider") != "bailian":
            return
        pairs = {
            (r["id"], r["run"]): r["turns"][0]
            for r in report["results"]["hybrid"]
            if r["id"] in {"C3", "C4"}
        }
        if len(pairs) != 2 * report["runs"]:
            return
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return
    with st.expander("试算金额差一分钱，模型会查哪条规则？"):
        st.caption(f"已保存的合成任务 · {report['model']} · 每次只在有选择时请求模型")
        st.text("先试算降噪耳机。超过 200 元就查仅退款的人工审批线，否则只查质量问题退货运费。")
        number = st.radio(
            "查看同一轮的两笔试算",
            range(1, report["runs"] + 1),
            format_func=lambda n: f"第 {n} 轮",
            horizontal=True,
            key="threshold-run",
        )
        topics = {"shipping": "质量问题退货运费", "refund_review": "仅退款人工门槛"}
        for column, key in zip(st.columns(2), ("C3", "C4")):
            with column:
                turn = pairs[key, number]
                price = next(
                    (o["refund_amount"] for o in turn["observations"] if "refund_amount" in o), None
                )
                selected = next((d["topic"] for d in turn["decisions"] if d.get("topic")), None)
                st.markdown("**" + (f"试算 ¥{price}" if price else "没有取得报价") + "**")
                st.text("模型选择　" + topics.get(selected, "没有有效的条款选择"))
                status = "通过" if turn["pass"] else "未通过"
                st.caption(f"{status} · {turn['model_calls']} 次模型请求 · {turn['ms'] / 1000:.2f} 秒")
                st.text(turn["answer"])
        st.caption("前两步由后端查商品、做试算。最后一步才让模型在两个条款主题和结束之间选。")


st.title("电商售后工作台")
st.caption("模拟买家与客服共用本机演示台。检索使用本地规则，审批不涉及真实付款。")
uid = st.radio(
    "选择模拟买家",
    list(SAMPLES),
    format_func=lambda i: f"买家 {i} · {SAMPLES[i][0]}",
    horizontal=True,
    label_visibility="collapsed",
)
rules, sales, progress = st.tabs(["售后咨询", "申请与审批", "查询工单"])
with sales:
    left, right = st.columns(2, gap="medium")
    with left.container(border=True, key="panel-buyer"):
        buyer_panel(uid)
    with right.container(border=True, key="panel-review"):
        review_panel()
with rules:
    with st.container(border=True):
        heading, new_session = st.columns([4, 1])
        heading.subheader("查订单、试算退款或问规则")
        if new_session.button("新会话", key=f"new-chat-{uid}", use_container_width=True):
            start_over(uid)
        st.caption("本机演示用离线规则选择工具。咨询只读，不会提交申请，也不会调用付费模型。")
        memory_panel(uid)
        no, products, _ = SAMPLES[uid]
        examples = [f"{no} 如果已签收，再试算{products[0]}能退多少。"]
        if uid == 1:
            examples = [COMPARE, AFTER_SETTLEMENT, *examples]
        examples.extend(["上次申请的审批结果呢？", *QUESTIONS])
        if uid == 1:
            examples.extend([USE_RULE, BRANCH, RANK])
        choice = st.selectbox("示例问题", examples, key=f"example-{uid}")
        session_key = st.session_state[f"session-{uid}"]
        text = st.text_input("提问", value=choice, key=f"question-{session_key}-{examples.index(choice)}")
        if st.button("发起咨询", key="consult", type="primary", disabled=not text.strip()):
            response = chat(uid, text)
            if response:
                st.session_state.setdefault(f"qa-{uid}", []).append((text, response))
                if response.get("recall") == "explicit":
                    st.rerun()
        for question, response in reversed(st.session_state.get(f"qa-{uid}", [])[-5:]):
            st.divider()
            st.text(question)
            source = response.get("recall")
            if source in RECALL:
                st.caption(RECALL[source])
            agent = response.get("agent")
            if agent and source not in {"cancel", "settings"}:
                st.caption(response["path"] + " → " + STOPS.get(agent["stop"], "本轮结束"))
                if len(response["quotes"]) > 1:
                    st.caption("两种退法分别按原订单试算，金额不能相加。")
                    for col, quote in zip(st.columns(len(response["quotes"])), response["quotes"]):
                        col.metric(quote["target_sku_name"], "¥" + quote["refund_amount"])
            else:
                st.caption(response["path"])
            st.text(response["answer"])
            evidence = (response.get("policy") or {}).get("evidence")
            if evidence:
                with st.expander("查看命中原文"):
                    if response["policy"].get("method") == "verified_clause":
                        for rule in response["policy"]["clauses"]:
                            st.caption(f"{rule['doc_id']}　{rule['source']}　生效于 {rule['date']}")
                    else:
                        st.caption("部分问题回放已存的向量排名和重排结果。其他问法只查本机条款。")
                    st.text(evidence)
    memory_replay()
    threshold_replay()
    decision_replay(settlement_replay())
with progress, st.container(border=True):
    st.subheader("查询自己的申请")
    recent = request(uid, "GET", "/tickets")
    if recent:
        for item in recent[:5]:
            st.text(item["order_no"] + "　" + LABEL[item["status"]] + "　" + item["ticket_no"])
    number = st.text_input("输入工单号", placeholder="AS-…", key=f"number-{uid}", max_chars=35)
    if st.button("查进度", disabled=not number.strip()):
        import re

        if not re.fullmatch(r"AS-[a-f0-9]{32}", number.strip()):
            st.warning("请粘贴完整工单号。")
            st.stop()
        response = request(uid, "GET", "/tickets/" + number.strip())
        if response:
            st.write(response["answer"])
            st.text(response["target_sku_name"])
            if response.get("note"):
                st.text(response["note"])
