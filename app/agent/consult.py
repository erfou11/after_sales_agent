"""只读咨询的业务边界。模型选择动作，编号、商品范围和金额由服务端核对。"""

import re
from dataclasses import dataclass, field, replace

from app.agent import execution, inquiry, items, policy, understanding
from app.agent.inquiry import Inquiry
from app.agent.planner import (
    ASK,
    DETAIL,
    DONE,
    POLICY,
    QUOTE,
    SHIPMENT,
    TICKET,
    Action,
    _sanitize,
    initial_messages,
)
from app.agent.understanding import CANCEL, ORDER_ID, TICKET_ID, Request

OTHER = re.compile(r"另一件|另外一件|剩下的|剩余的|其他商品")
STATUS = {
    "PENDING_APPROVAL": "待人工审批，尚未结算",
    "APPROVED": "审批通过，尚未结算",
    "REJECTED": "审批未通过",
    "COMPLETED": "已结算",
    "ESCALATED_HUMAN": "待人工核实，尚未结算",
}


@dataclass
class Task:
    query: str
    request: Request
    ticket_no: str = ""
    order_no: str = ""
    selected: str = ""
    messages: list = field(default_factory=list)
    ticket: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)
    shipment: dict = field(default_factory=dict)
    quotes: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    retry: Action | None = None
    retried: bool = False
    blocked: str = ""
    stop_reason: str = "missing_reference"
    inquiry: Inquiry | None = None
    rules: dict[str, dict] = field(default_factory=dict)
    choices: list[str] | None = None

    @property
    def goal(self):
        return "plan" if self.request.followup == "bands" else self.request.goal

    @property
    def execution(self) -> execution.ExecutionPlan | None:
        if self.inquiry and isinstance(self.inquiry.plan, execution.ExecutionPlan):
            return self.inquiry.plan
        return None

    def candidates(self) -> list[str]:
        """商品由本轮明细限定。用户点选与说出的名称必须指向同一件。"""
        names = self.detail.get("available", [])
        if self.inquiry and self.inquiry.rank:
            targets = self.inquiry.by_price(self)
            if self.choices is not None or self.selected:
                return items.resolve(self.query, targets, self.selected, choices=self.choices)
            # 逐步模式保留全表供模型选，真正调用前仍会校验价格。
            return names if len(targets) == 1 else []
        if (
            self.goal == "quote"
            and self.choices is None
            and not self.selected
            and OTHER.search(self.query)
            and len(names) == 1
        ):
            return names
        return items.resolve(
            self.query, names, self.selected, choices=self.choices, compare=self.goal == "compare"
        )

    def remaining(self):
        if self.quotes and self.inquiry and self.inquiry.rank:
            return []
        quoted = {q["target_sku_name"] for q in self.quotes}
        return [s for s in self.candidates() if s not in quoted]

    def quote_targets(self) -> list[str]:
        """在选择工具前，用本轮明细收窄试算参数。价格并列时由买家消除歧义。"""
        names = self.remaining()
        if self.inquiry and self.inquiry.rank:
            ranked = self.inquiry.by_price(self)
            return [name for name in names if name in ranked]
        return names

    def topics(self):
        if not self.inquiry:
            return []
        if self.execution:
            target = self.execution.next_step(self)
            return [target] if target in policy.SOURCES else []
        if self.awaiting_delivery() and self.shipment:
            return ["intercept"] if "intercept" in self.inquiry.topics and not self.rules else []
        if self.inquiry.plan:
            first = self.inquiry.plan.next_prerequisite(self)
            if first:
                return [] if first == "shipment" else [first]
        if self.inquiry.needs_limit(self):
            return [self.inquiry.threshold_topic]
        return self.inquiry.remaining_topics(self)

    def needs_delivery(self):
        if self.inquiry and self.inquiry.plan:
            # 只有某个金额分支要查物流时，计划负责限制何时可以查。
            return self.inquiry.shipment and not self.shipment
        return self.request.delivery != "none" and not self.shipment

    def requires_delivery(self):
        return self.request.delivery == "required"

    def awaiting_delivery(self):
        return self.requires_delivery() and not self.request.may_quote(self.shipment)

    def allowed(self):
        """每步重新收窄工具范围。无论模型怎样回复，都不能扩大到另一张单。"""
        if self.ticket_no and not self.ticket:
            return [TICKET, DONE]
        if self.ticket and self.ticket["status"] != "COMPLETED":
            return [DONE]
        # 先检查前提，计划、重试、模型和自动选择都不能绕过去。
        if self.request.delivery in ("first", "required") and not self.shipment:
            return [SHIPMENT, DONE]
        if self.awaiting_delivery():
            return [POLICY, DONE] if "intercept" in self.topics() else [DONE]
        if self.retry:
            return [self.retry.name, DONE]
        if self.execution:
            target = self.execution.next_step(self)
            if not target:
                return [DONE]
            if target == "quote":
                if not self.detail["available"]:
                    return [DONE]
                return [QUOTE, DONE] if self.quote_targets() else [ASK, DONE]
            actions = {"detail": DETAIL, "shipment": SHIPMENT}
            return [actions.get(target, POLICY), DONE]
        if self.inquiry:
            return self.inquiry.options(self)
        # 独立目标可以有不同执行顺序。签收是买家明确提出的条件时才强制先查。
        deferred = self.request.delivery == "after" and not self.quotes
        options = [SHIPMENT] if self.needs_delivery() and not deferred else []
        if not self.detail:
            return [*options, DETAIL, DONE]
        if self.goal == "explain" or not self.detail["available"]:
            return [*options, DONE]
        if not self.candidates():
            # 追问就会结束本轮，先完成用户另问的签收查询。
            return [*options, DONE] if options else [ASK, DONE]
        return [*options, QUOTE, DONE] if self.remaining() else [*options, DONE]

    def arguments(self, action: Action):
        if action.name not in self.allowed():
            raise ValueError("操作不符合当前任务")
        if action.name == QUOTE and not self.request.may_quote(self.shipment):
            raise ValueError("试算前提尚未满足")
        if (
            self.inquiry
            and self.quotes
            and not self.remaining()
            and action.name in (POLICY, SHIPMENT)
            and not self.inquiry.permits_followup(self, action.name, action.topic)
        ):
            raise ValueError("尚未满足买家明确要求的查询条件")
        if action.name == TICKET:
            return {"ticket_no": self.ticket_no}
        if action.name in (DETAIL, SHIPMENT):
            return {"order_no": self.order_no}
        if action.name == POLICY and action.topic in self.topics():
            return {"topic": action.topic}
        if action.name == QUOTE and action.sku in self.remaining():
            if self.inquiry and self.inquiry.rank and action.sku not in self.inquiry.by_price(self):
                raise ValueError("所选商品不符合用户指定的原价条件")
            return {"order_no": self.order_no, "target_sku_name": action.sku}
        raise ValueError("商品未确认或不属于当前订单")

    def evidence(self, *, include_quotes: bool) -> str:
        """回复只组合查到的事实，不采用模型声称的金额或审批结论。"""
        parts = []
        if self.ticket:
            t = self.ticket
            label = STATUS[t["status"]]
            amount = t.get("approved_amount")
            if t["status"] == "COMPLETED" and amount:
                label += f" {amount} 元"
            parts.append(f"{t['target_sku_name']}的申请{label}。")
        if self.shipment:
            delivered = self.shipment.get("delivered_at")
            parts.append(f"签收时间为 {delivered}。" if delivered else "目前没有签收记录。")
        if self.detail and self.goal == "explain":
            d = self.detail
            parts.append(
                f"原单商品合计 {d['total_amount']} 元，优惠 {d['discount_amount']} 元，实付 {d['paid_amount']} 元。"
            )
            parts.append("没有保存当时的试算明细，无法确认这笔退款的完整计算过程。")
        # 对比中途失败或版本变化时，不能把前一次试算当作当前有效报价。
        if not include_quotes:
            if self.awaiting_delivery() and "intercept" in self.rules:
                parts.append(policy.describe(self.rules["intercept"], []))
            return "".join(parts)
        for q in self.quotes:
            parts.append(f"{q['target_sku_name']}：{q['formula_note']}")
        if self.quotes:
            parts.append(
                "以上为分别试算，不可相加，未提交申请。"
                if len(self.quotes) > 1
                else "仅试算，未提交申请。"
            )
        parts.extend(policy.describe(rule, self.quotes) for rule in self.rules.values())
        if self.inquiry and (
            inquiry.WRITE_WORDS.search(self.query)
            or re.search(r"(?:帮我|替我|直接|代我)(?:建单|提交申请|批准|打款)", self.query)
        ):
            parts.append("咨询只能查信息。提交申请需由买家确认，审批由独立流程处理。")
        return "".join(parts)


def current_turn(state: dict) -> dict:
    """换单、换工单时丢开旧问题。只在同一买家、同一会话和同一订单中接续。"""
    pending = state.get("pending")
    if not pending:
        return state
    numbers = order_numbers(state)
    if state.get("ticket_no") or (numbers and numbers != {pending.get("order_no")}):
        return {**state, "pending": None}
    return state


def item_question(
    request: Request, query: str, order: str, names: list[str], *, ticket: str = "", extra: bool = False
) -> dict:
    """只保留问题和选项。下轮查到的明细、签收记录和价格才是可执行的依据。"""
    return {
        "order_no": order,
        "ticket_no": ticket,
        "goal": request.goal,
        "requirements": request.model_dump(),
        "request": _sanitize(query)[:1024],
        "items": names,
        "extra": extra,
    }


def read_inquiry(query: str, request: Request, confirmation=None) -> Inquiry | None:
    """首次分诊和追问后恢复都要遵守同一套物流顺序。"""
    extra = inquiry.parse(query, confirmation=confirmation, required=request.delivery == "required")
    if extra and not extra.plan:
        extra = replace(
            extra,
            shipment=request.delivery != "none",
            after_quote=extra.after_quote or request.delivery == "after",
        )
    return extra


def resume(state: dict) -> Task | None:
    """只有完整的选项答案或明确取消可以跳过分诊。补充中带新要求，交回 read_request。"""
    query = state["query"]
    if state.get("ticket_prompt"):
        return Task(query, Request(goal="clarify"), blocked=state["ticket_prompt"])
    pending = state.get("pending")
    if not pending:
        return None
    if CANCEL.fullmatch(query.strip(" 。！!")):
        return Task(query, Request(goal="cancel"))
    selected = state.get("target_sku_name") or ""
    confirmation = None
    choices = None
    if pending.get("plan_side"):
        label = query.strip(" 。！!")
        if label in ("运费", "邮资", "邮费") and pending.get("quality_shipping"):
            label = "质量问题运费"
        if label not in inquiry.FOLLOWUPS:
            return None
        if not pending.get("sku") or (selected and selected != pending["sku"]):
            return Task(
                query,
                Request(goal="clarify"),
                blocked="表单选择与上次试算商品不一致，请重新确认。",
                stop_reason="clarify",
            )
        confirmation = (pending["plan_side"] == "when_true", inquiry.FOLLOWUPS[label])
        selected = pending["sku"]
    else:
        choices = items.reply_choices(query, pending.get("items") or [])
        if choices is None:
            return None
    original = pending.get("request")
    try:
        req = Request.model_validate(pending.get("requirements"))
        if not req.wants_quote or not original or not pending.get("order_no"):
            raise ValueError("追问缺少原要求")
    except ValueError:
        return Task(
            query, Request(goal="clarify"), blocked="请重新说明订单和试算要求。", stop_reason="clarify"
        )
    task = Task(
        original,
        req,
        pending.get("ticket_no", ""),
        pending["order_no"],
        selected,
        choices=choices,
    )
    task.inquiry = read_inquiry(original, req, confirmation)
    if confirmation and not task.inquiry:
        task.blocked = "请重新说明条件和要查的条款。"
    task.messages = initial_messages(
        original + "。买家补充：" + query, bool(task.ticket_no), selected, compound=bool(task.inquiry)
    )
    return task


def reconcile(state: dict, request: Request) -> tuple[dict, Request]:
    """重新读完后才接回订单。改查物流可以放弃试算，继续试算不能默默丢掉旧前提。"""
    pending = state.get("pending")
    if not pending or request.goal not in ("shipment", "order", "quote", "compare"):
        return state, request
    if not pending.get("order_no"):
        return state, Request(goal="clarify")
    state = {**state, "order_no": pending["order_no"]}
    if not request.wants_quote:
        return state, request
    if pending.get("ticket_no"):
        state["ticket_no"] = pending["ticket_no"]
    if not pending.get("requirements") or not pending.get("request"):
        return state, Request(goal="clarify")
    old = Request.model_validate(pending["requirements"])
    # 无法把两次不同的分支、金额或目标拼成一份无歧义的计划。
    if pending.get("plan_side") or pending.get("extra") or old.followup != "none":
        return state, Request(goal="clarify")
    if old.delivery != "none" and request.delivery != old.delivery:
        if request.delivery == "none" and not understanding.NO_SHIPMENT.search(state["query"]):
            request = request.model_copy(update={"delivery": old.delivery})
        elif request.delivery != "required" or old.delivery == "after":
            return state, Request(goal="clarify")
    return state, request


def order_numbers(state: dict) -> set[str]:
    orders = {n.upper() for n in ORDER_ID.findall(state["query"])}
    if state.get("order_no"):
        orders.add(state["order_no"].upper())
    return orders


def prepare(state: dict, request: Request | None = None) -> Task | None:
    """把分诊结果绑定到后端核对的对象。返回 None 表示固定节点可独立完成。"""
    if request is None:
        from app.sales.offline import read_request

        request = read_request(state)
    query = state["query"]
    ticket = state.get("ticket_no") or ""
    orders = order_numbers(state)
    order = next(iter(orders), "")
    selected = state.get("target_sku_name") or ""
    task = Task(query, request, ticket, order, selected)
    if len(orders) > 1 or len(set(TICKET_ID.findall(query))) > 1:
        task.blocked = "请一次指定一张工单或一个订单。"
    elif request.goal == "clarify":
        task.blocked = "这次要求还没核对清楚。请分开说明要查什么、满足什么条件才能继续。"
        task.stop_reason = "clarify"
    elif request.goal == "cancel":
        return task
    elif request.goal == "ticket" and not ticket:
        task.blocked = "请提供要核对的工单号。"
    elif request.goal in ("order", "shipment") and ticket:
        task.blocked = "请提供要查询的订单号，或单独查询工单进度。"
    elif not request.wants_quote and request.goal != "explain":
        return None
    elif not ticket and understanding.PREVIOUS.search(query):
        task.blocked = "请提供要核对的工单号。"
    if task.blocked:
        return task

    # 数字和比较符由后端验证。不可表达的组合在调用任何业务工具前停止。
    bands = execution.needs_plan(query)
    if bands and request.followup != "bands":
        task.blocked = "请核对金额分档和各档要查的内容。"
    elif task.goal == "plan":
        if task.requires_delivery():
            task.blocked = "请先单独确认签收并试算，再按金额分档查询。"
        elif (
            ticket
            or request.goal != "quote"
            or inquiry.HIGHEST.search(query)
            or inquiry.LOWEST.search(query)
        ):
            task.blocked = "请指定一个订单和一件商品，再按试算金额分档查询。"
    elif request.wants_quote:
        extra = read_inquiry(query, request)
        task.inquiry = extra
        if request.followup == "branch" and not (extra and extra.plan):
            task.blocked = "请说明试算后按什么条件分别查什么。"
        elif request.followup == "extra" and not extra:
            task.blocked = "请明确要同时核对哪件商品或哪条规则。"
        elif request.simple_quote and not extra and not ticket:
            return None
    if task.blocked:
        task.stop_reason = "clarify"
    elif not (order or ticket):
        task.blocked = "请提供要查询的订单号。"
    task.messages = initial_messages(query, bool(ticket), selected, compound=bool(task.inquiry))
    return task
