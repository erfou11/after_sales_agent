"""先追问商品，再改口。使用隔离库和确定的分诊输入，不发出真实模型请求。"""

from unittest.mock import patch

import pytest

from app.agent import graph, items, understanding
from app.agent.planner import DETAIL, QUOTE, SHIPMENT
from app.agent.understanding import Request
from app.models import OrderStatus
from scripts.check_routing import CASES
from scripts.eval_consult import business_state
from scripts.prepare_lab import COAT, SOCKS
from tests.flows.consult_cases import ask, settled
from tests.flows.harness import conversation, read_trace
from tests.flows.test_consult_model import sdk, tool
from tests.flows.test_inquiry import order_with

# 旧的单句用例重新组合。只提供分诊器该读出的要求，工具真实读写隔离环境。
UTTERANCES = {key: text for key, text, *_ in CASES}
REQUESTS = {text: Request(goal=goal, delivery=delivery) for _, text, goal, delivery in CASES}
ORDER = "ORD-3589"
FIRST = "先查物流，再试算其中一件。"


def in_transit():
    order_with([("羽绒服", "190"), ("围巾", "30")], status=OrderStatus.SHIPPED)


def no_action_model(*_):
    pytest.fail("这些查件和改口场景的下一步都能确定")


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("start", ["D3", "D4"])
@pytest.mark.parametrize("change", ["A1", "A2", "B1", "B2"])
def test_reinterpret_changes_within_item_reply(flow, start, change, stream):
    in_transit()
    before = business_state()
    inputs = []

    async def interpret(state):
        inputs.append(state["query"])
        return REQUESTS[state["query"]]

    with (
        sdk(flow, no_action_model, mode="hybrid"),
        patch.object(understanding, "from_model", new=interpret),
    ):
        first, calls = ask(flow, UTTERANCES[start], order_no=ORDER, stream=stream)
        assert calls == [SHIPMENT, DETAIL] and first["agent"]["stop"] == "clarify"
        reply, calls = ask(flow, UTTERANCES[change], stream=stream)
    assert calls == [SHIPMENT] and not reply["quote"] and not reply.get("quotes")
    assert inputs == [UTTERANCES[start], UTTERANCES[change]]
    if change.startswith("A"):
        assert reply["agent"]["stop"] == "not_delivered"
    else:
        assert "签收" in reply["answer"] and "agent" not in reply
    trace = read_trace(reply["request_id"])
    assert trace["calls"][0]["arguments"]["order_no"] == ORDER
    assert not conversation().get("pending") and business_state() == before


@pytest.mark.parametrize("stream", [False, True])
def test_changed_delivery_requirement_is_real_sdk_input(flow, stream):
    in_transit()
    ask(flow, FIRST, order_no=ORDER)
    text = "羽绒服，等我收到货再算。"

    def read(body, turn):
        assert turn == 1 and body["messages"][-1]["content"] == text
        assert "围巾" not in str(body["messages"])
        return [
            tool(
                "read_request",
                goal="quote",
                delivery="required",
                followup="none",
                quote_span="算",
                delivery_span="等我收到货再算",
            )
        ]

    with sdk(flow, read, mode="hybrid", include_router=True) as seen:
        result, calls = ask(flow, text, stream=stream)
    assert len(seen) == 1 and calls == [SHIPMENT]
    assert result["agent"]["stop"] == "not_delivered" and not result["quote"]


@pytest.mark.parametrize("reply", ["羽绒服", "取消试算"])
def test_only_an_answer_or_cancel_skips_new_model_request(flow, reply):
    in_transit()
    ask(flow, FIRST, order_no=ORDER)
    with patch.object(graph, "read_request", side_effect=AssertionError("纯补充不应再次分诊")):
        result, calls = ask(flow, reply)
    if reply == "羽绒服":
        assert calls == [SHIPMENT, DETAIL, QUOTE] and result["quote"]["target_sku_name"] == reply
    else:
        assert calls == [] and result["agent"]["stop"] == "cancelled"
    assert not conversation().get("pending")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "query",
    ["试算羽绒服能退多少", "签收后再试算羽绒服", "试算羽绒服，再查满减规则", "先算羽绒服，再查物流"],
)
def test_form_and_explicit_product_conflict(flow, query, stream):
    before = business_state()
    first, calls = ask(flow, query, order_no="ORD-1001", target_sku_name=SOCKS, stream=stream)
    assert QUOTE not in calls and not first["quote"] and "确认" in first["answer"]
    assert "冲突" in first["answer"] or "不一致" in first["answer"]
    second, more = ask(flow, "羽绒服", stream=not stream)
    assert second["quote"]["target_sku_name"] == COAT and more.count(QUOTE) == 1
    if "再查物流" in query:
        assert calls == [DETAIL] and more == [DETAIL, QUOTE, SHIPMENT]
    assert not conversation().get("pending") and business_state() == before


def test_form_and_label_disagree_in_followup(flow):
    ask(flow, FIRST, order_no="ORD-1001")
    result, calls = ask(flow, "羽绒服", target_sku_name=SOCKS)
    assert QUOTE not in calls and not result["quote"] and "确认" in result["answer"]
    result, calls = ask(flow, "袜子")
    assert result["quote"]["target_sku_name"] == SOCKS and calls == [SHIPMENT, DETAIL, QUOTE]


def test_fixed_ambiguous_item_allows_bare_reply(flow):
    result, calls = ask(flow, "退其中一件能拿回多少", order_no="ORD-1001")
    assert calls == [DETAIL] and "哪件" in result["answer"]
    result, calls = ask(flow, "羽绒服")
    assert calls == [DETAIL, QUOTE] and result["quote"]["target_sku_name"] == COAT


def test_changed_reply_does_not_fall_back_on_reader_error(flow):
    ask(flow, FIRST, order_no="ORD-1001")
    with patch.object(graph, "read_request", side_effect=TimeoutError):
        result, calls = ask(flow, "羽绒服，等包裹送到手上才行。")
    assert calls == [] and not result["quote"] and result["agent"]["stop"] == "clarify"
    assert not conversation().get("pending")


@pytest.mark.parametrize("where", ["text", "form"])
def test_new_order_starts_fresh(flow, where):
    in_transit()
    ask(flow, FIRST, order_no=ORDER)
    fields = {"order_no": "ORD-1001"} if where == "form" else {}
    result, calls = ask(flow, ("ORD-1001 " if not fields else "") + "帮我算袜子能退多少", **fields)
    assert calls == [DETAIL, QUOTE] and result["quote"]["target_sku_name"] == SOCKS
    assert result["quote"]["order_no"] == "ORD-1001"


def test_rephrasing_item_does_not_drop_receipt_requirement(flow):
    ask(flow, "如果已签收，再试算一件", order_no="ORD-1001")
    with patch(
        "app.mcp_tools.after_sales_server.get_shipment_status",
        return_value='{"order_no":"ORD-1001","status":"SHIPPED","delivered_at":null}',
    ):
        r, calls = ask(flow, "就帮我算羽绒服能退多少")
    assert QUOTE not in calls and not r["quote"]
    assert r["agent"]["stop"] in ("not_delivered", "clarify")


def test_previous_ticket_is_not_a_blanket_quote_permission(flow):
    settled(flow, three=True)
    ask(flow, "上次申请结算了就算另一件")
    r, calls = ask(flow, "围巾，先不试算了，查这单物流。")
    assert calls == [SHIPMENT] and not r["quote"]
    assert not conversation().get("pending")


@pytest.mark.parametrize("query", ["试算围巾能退多少", "先查物流再试算围巾", "试算羽绒服和袜子"])
def test_form_alone_cannot_resolve_missing_or_multiple_products(flow, query):
    r, calls = ask(flow, query, order_no="ORD-1001", target_sku_name=SOCKS)
    assert QUOTE not in calls and not r["quote"] and "确认" in r["answer"]
    assert conversation()["pending"]["order_no"] == "ORD-1001"


def test_product_from_previous_list_cannot_turn_into_another_variant(flow):
    order_with([("羽绒服-黑", "240"), ("围巾", "30")])
    first, calls = ask(flow, FIRST, order_no=ORDER)
    assert calls == [SHIPMENT, DETAIL] and "羽绒服-黑" in first["answer"]
    original = graph.loop.read

    def changed(uid, name, args):
        data = original(uid, name, args)
        if name == DETAIL:
            for item in data["items"]:
                if item["sku_name"] == "羽绒服-黑":
                    item["sku_name"] = "羽绒服-白"
        return data

    with patch.object(graph.loop, "read", new=changed):
        result, calls = ask(flow, "羽绒服")
    assert calls == [SHIPMENT, DETAIL] and not result["quote"]
    assert "羽绒服-白" in result["answer"] and result["agent"]["stop"] == "clarify"


def test_shared_description_does_not_identify_another_item():
    assert items.matching_items("退保暖手套", ["保暖围巾-红", "保暖手套-黑"]) == ["保暖手套-黑"]
    assert not items.resolve("试算保暖浴巾", ["保暖围巾-红"], "保暖围巾-红")
    assert not items.resolve("试算羽绒服", ["羽绒服-黑", "羽绒服-白"])
    assert not items.resolve("试算羽绒服", ["羽绒服", "羽绒服"], "羽绒服")


def test_form_and_text_agree_after_receipt(flow):
    result, calls = ask(flow, "签收后再试算羽绒服", order_no="ORD-1001", target_sku_name=COAT)
    assert calls == [SHIPMENT, DETAIL, QUOTE] and result["quote"]["target_sku_name"] == COAT


def test_new_constraints_do_not_silently_replace_an_existing_branch(flow):
    _, calls = ask(flow, "先试算一件，再查满减规则", order_no="ORD-1001")
    assert calls == [DETAIL]
    result, calls = ask(flow, "我改主意了，签收后再试算羽绒服")
    assert not calls and not result["quote"] and result["agent"]["stop"] == "clarify"


@pytest.mark.parametrize("other", [{"uid": 2}, {"session": "new"}])
def test_pending_item_is_local_to_buyer_and_session(flow, other):
    ask(flow, FIRST, order_no="ORD-1001")
    r, calls = ask(flow, "羽绒服", **other)
    assert not r["quote"] and not calls
    r, calls = ask(flow, "羽绒服")
    assert calls == [SHIPMENT, DETAIL, QUOTE] and r["quote"]["target_sku_name"] == COAT


@pytest.mark.parametrize(
    "query",
    ["试算羽绒服-白色", "签收后再试算白色羽绒服", "退白色羽绒服能退多少", "白色羽绒服能退多少？"],
)
def test_selection_cannot_silently_override_a_different_variant(flow, query):
    order_with([("羽绒服-黑色", "240"), ("围巾", "30")])
    data, calls = ask(flow, query, order_no=ORDER, target_sku_name="羽绒服-黑色")
    assert QUOTE not in calls and "确认" in data["answer"] and not data["quote"]


def test_matching_color_is_valid_in_either_order(flow):
    order_with([("羽绒服-黑色", "240"), ("羽绒服-白色", "210")])
    result, calls = ask(flow, "黑色羽绒服能退多少？", order_no=ORDER, target_sku_name="羽绒服-黑色")
    assert calls == [QUOTE] and result["quote"]["target_sku_name"] == "羽绒服-黑色"
    result, calls = ask(flow, "试算羽绒服-白色", order_no=ORDER, target_sku_name="羽绒服-黑色")
    assert calls == [DETAIL] and not result["quote"]
    result, calls = ask(flow, "白色羽绒服")
    assert calls == [DETAIL, QUOTE] and result["quote"]["target_sku_name"] == "羽绒服-白色"

    # 商品在开头时，同样要验证颜色，不能只对照末尾的“试算一下”。
    for color, tools in [("黑色", [QUOTE]), ("白色", [DETAIL])]:
        result, calls = ask(
            flow, f"{color}羽绒服退货，帮我试算一下。", order_no=ORDER, target_sku_name="羽绒服-黑色"
        )
        assert calls == tools and bool(result["quote"]) == (color == "黑色")


def test_clarify_or_change_topic_never_restores_a_stale_quote(flow):
    ask(flow, FIRST, order_no="ORD-1001")
    result, calls = ask(flow, "你好")
    assert not calls and not result["quote"] and not conversation().get("pending")
    result, calls = ask(flow, "羽绒服")
    assert not calls and not result["quote"]


def test_declining_to_check_receipt_does_not_remove_the_original_requirement(flow):
    ask(flow, "签收后再算其中一件", order_no="ORD-1001")
    result, calls = ask(flow, "不用查签收了，试算羽绒服")
    assert not calls and not result["quote"] and result["agent"]["stop"] == "clarify"


def test_unusable_saved_requirements_do_not_enable_a_quote(flow):
    from app.sales import memory

    ask(flow, FIRST, order_no="ORD-1001")
    context = memory.context

    def old_memory(uid, form):
        past, epoch, decision = context(uid, form)
        past["pending"]["requirements"] = {"delivery": "obsolete"}
        return past, epoch, decision

    with patch.object(memory, "context", new=old_memory):
        result, calls = ask(flow, "羽绒服")
    assert not calls and not result["quote"] and result["agent"]["stop"] == "clarify"


def test_plan_clarification_is_not_a_shortcut_for_new_goals(flow):
    from tests.flows.test_refund_plan import INFORMAL, REVIEW, question

    order_with([("降噪耳机", "200.00")])
    ask(flow, question(REVIEW, INFORMAL))
    assert conversation()["pending"]["plan_side"]
    answer, calls = ask(flow, "运费不用查了，只查物流")
    assert calls == [SHIPMENT] and not answer["quote"] and not conversation().get("pending")


def test_ordinary_workbench_submission_still_skips_extra_lookup(flow):
    answer, calls = ask(flow, "请试算 ORD-1001 的退款", target_sku_name=COAT)
    assert calls == [QUOTE] and answer["quote"]["target_sku_name"] == COAT


@pytest.mark.parametrize("query", ["夏凉被退货，请估算一下", "夏凉被，帮我试算", "试算一下夏凉被"])
def test_subject_first_and_action_first_both_check_the_full_name(flow, query):
    order_with([("夏凉被", "145"), ("枕套", "10")])
    result, calls = ask(flow, query, order_no=ORDER, target_sku_name="夏凉被")
    assert calls == [QUOTE] and result["quote"]["target_sku_name"] == "夏凉被"
    result, calls = ask(flow, query, order_no=ORDER, target_sku_name="枕套")
    assert calls == [DETAIL] and not result["quote"] and "确认" in result["answer"]
    # 表单只列出另一款时也不能默认通过。
    mismatch = query.replace("夏凉被", "儿童夏凉被")
    result, calls = ask(flow, mismatch, order_no=ORDER, target_sku_name="夏凉被")
    assert calls == [DETAIL] and not result["quote"] and "确认" in result["answer"]
