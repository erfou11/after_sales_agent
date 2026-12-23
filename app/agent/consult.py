"""只读咨询的业务边界。模型选择动作，编号、商品范围和金额由服务端核对。"""

import re
from dataclasses import dataclass, field

from app.agent import execution, inquiry, policy
from app.agent.inquiry import IF_DELIVERED, Inquiry
from app.agent.planner import (
    ASK,
    DETAIL,
    DONE,
    POLICY,
    QUOTE,
    SHIPMENT,
    TICKET,
    Action,
    initial_messages,
)

ORDER_ID = re.compile(r"\bORD-[A-Z0-9-]+", re.ASCII | re.IGNORECASE)
TICKET_ID = re.compile(r"\bAS-[a-f0-9]{32}\b", re.ASCII | re.IGNORECASE)
PREVIOUS = re.compile(
    r"上次的?申请|上次的?工单|上次.*(?:退|结算)|之前的?申请|刚才的?申请|上一笔|工单进度|审批结果|审批进度|审完了|申请怎么样"
    r"|结算了(?:没|吗)|结算(?:后|了)(?:再|就)|退款到账了(?:没|吗)"
)
CANCEL = re.compile(r"不算了|取消试算|别算了|不用了|算了吧|^(?:取消|算了|不要了)[。！!]*$")
NO_QUOTE = re.compile(
    r"只解释|(?:不要|不用|别|不必|停止|取消)(?:再|重新|给我|帮我)?(?:试算|算|计算|估算)"
)
COMPARE = re.compile(r"对比|比较|分别(?:退|算|试算)|各退|各能退|哪个退|哪件退")
EXPLAIN = re.compile(r"为什么|怎么算的|怎么退的|怎么算出|解释|明细依据")
WANTS_QUOTE = re.compile(r"试算|估算|算算|再算|退多少|能退|退多少钱|可退|能拿回|算一下")
OTHER = re.compile(r"另一件|另外一件|剩下的|剩余的|其他商品")
SHIPPING = re.compile(r"物流|签收|快递|发货")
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
    ticket_no: str = ""
    order_no: str = ""
    selected: str = ""
    goal: str = "quote"
    messages: list = field(default_factory=list)
    ticket: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)
    shipment: dict = field(default_factory=dict)
    quotes: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    retry: Action | None = None
    retried: bool = False
    blocked: str = ""
    inquiry: Inquiry | None = None
    rules: dict[str, dict] = field(default_factory=dict)
    clarification: str = ""

    @property
    def execution(self) -> execution.ExecutionPlan | None:
        if self.inquiry and isinstance(self.inquiry.plan, execution.ExecutionPlan):
            return self.inquiry.plan
        return None

    def candidates(self) -> list[str]:
        """允许试算的商品必须来自当前订单。简称歧义和多个剩余商品都不能靠猜。"""
        names = self.detail.get("available", [])
        if self.inquiry and self.inquiry.rank:
            targets = self.inquiry.by_price(self)
            if self.clarification or self.selected:
                confirmed = [n for n in targets if n == self.selected or n in self.clarification]
                return confirmed if len(confirmed) == 1 else []
            # 同价时先追问。逐步模型模式保留全表，混合模式在执行前筛出唯一目标。
            return names if len(targets) == 1 else []
        if self.selected and self.goal != "compare":
            return [self.selected] if names.count(self.selected) == 1 else []
        query = self.clarification or self.query
        # 完整款式比简称更可靠。例如“保暖围巾-红”不能同时命中“保暖手套-黑”。
        full = [n for n in names if n in query]
        full = [n for n in full if not any(n != other and n in other for other in full)]
        if full and self.goal != "compare":
            return full if len(full) == 1 else []
        found = []
        for name in names:
            base = name.split("-")[0]
            if (
                name in query
                or (len(base) >= 2 and any(base[i : i + 2] in query for i in range(len(base) - 1)))
                or ("袜子" in query and "袜" in base)
            ):
                found.append(name)
        if self.goal == "compare":
            targets = names if "全部" in self.query or "每件" in self.query else found
            return targets if len(set(targets)) == len(targets) >= 2 else []
        if not found and OTHER.search(query) and len(names) == 1:
            return names
        return found if len(found) == 1 else []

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
        if self.inquiry:
            return self.inquiry.shipment and not self.shipment
        return bool(SHIPPING.search(self.query)) and not self.shipment

    def requires_delivery(self):
        return bool(IF_DELIVERED.search(self.query))

    def awaiting_delivery(self):
        return self.requires_delivery() and not self.shipment.get("delivered_at")

    def allowed(self):
        """每步重新收窄工具范围。无论模型怎样回复，都不能扩大到另一张单。"""
        if self.retry:
            return [self.retry.name, DONE]
        if self.ticket_no and not self.ticket:
            return [TICKET, DONE]
        if self.ticket and self.ticket["status"] != "COMPLETED":
            return [DONE]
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
        options = [SHIPMENT] if self.needs_delivery() else []
        if self.awaiting_delivery():
            return [*options, DONE]
        if not self.detail:
            return [*options, DETAIL, DONE]
        if self.goal == "explain" or not self.detail["available"]:
            return [*options, DONE]
        if not self.candidates():
            # 追问就会结束本轮，先完成用户另问的签收查询。
            return [*options, DONE] if options else [ASK, DONE]
        return [*options, QUOTE, DONE] if self.remaining() else [*options, DONE]

    def arguments(self, action: Action):
        if self.execution and action.name not in self.allowed():
            raise ValueError("操作不符合已核对的计划")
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


def resume_branch(query: str, pending: dict) -> Task | None:
    """只接受本会话明确选择的查询项。保留问题，不复用上一轮的报价和判断结果。"""
    label = query.strip(" 。！!")
    if label in ("运费", "邮资", "邮费") and pending.get("quality_shipping"):
        label = "质量问题运费"
    if label not in inquiry.FOLLOWUPS:
        return None
    matched = pending["plan_side"] == "when_true"
    request = pending["request"]
    extra = inquiry.parse(request, confirmation=(matched, inquiry.FOLLOWUPS[label]))
    if not extra:
        return Task(query, blocked="无法继续上次的条件查询，请带上订单号重新说明。")
    task = Task(
        request,
        ticket_no=pending["ticket_no"],
        order_no=pending["order_no"],
        selected=pending["sku"],
        inquiry=extra,
    )
    side = "满足" if matched else "不满足"
    clarified = f"{request}。买家已明确，{side}条件时选择「{label}」。"
    task.messages = initial_messages(clarified, bool(task.ticket_no), task.selected, compound=True)
    return task


def prepare(state: dict, *, classified=False) -> Task | None:
    """只把组合咨询和对商品追问的回复送给循环。明确的单步请求仍走原图。"""
    query = state["query"]
    if state.get("ticket_prompt"):
        return Task(query, blocked=state["ticket_prompt"])
    pending = state.get("pending") or {}
    ticket = state.get("ticket_no") or ""
    orders = {n.upper() for n in ORDER_ID.findall(query)}
    if state.get("order_no"):
        orders.add(state["order_no"].upper())
    order = next(iter(orders), "")
    selected = state.get("target_sku_name") or ""
    continuing = False
    clarification = ""
    if pending and not (ticket or order):
        if CANCEL.search(query) or NO_QUOTE.search(query):
            return Task(query, goal="cancel")
        if pending.get("plan_side"):
            if not selected:
                resumed = resume_branch(query, pending)
                if resumed:
                    return resumed
            # 新话题不能被当作上次待补充的商品。
        elif selected or (
            len(query) <= 150
            and not re.search("规则|物流|签收|几天|你好|谢谢|换个话题|工单|申请|进度|审批", query)
        ):
            # 只记住目标和已核对的定位信息。新一轮必须重新查工单和商品。
            ticket, order = pending["ticket_no"], pending["order_no"]
            continuing = True
            prefix = "确认上次申请已结算后再试算" if ticket else "继续试算"
            if pending.get("require_delivery"):
                prefix = "如果已签收，" + prefix
            if pending.get("goal") == "compare":
                prefix += "并对比"
            if pending.get("request"):
                prefix = pending["request"]
                clarification = query
            query = prefix + "，商品是" + query
    compare = COMPARE.search(query)
    explain = EXPLAIN.search(query)
    previous = bool(ticket or PREVIOUS.search(query))
    multi = not NO_QUOTE.search(query) and execution.needs_plan(query)
    extra = None
    if (order or ticket) and not multi and not NO_QUOTE.search(query):
        extra = inquiry.parse(query)
    if previous and not explain and (NO_QUOTE.search(query) or CANCEL.search(query)) and not classified:
        # 不能因为“别试算”中出现了“试算”就开始计算。
        return None
    if not (
        classified
        or multi
        or extra
        or continuing
        or (order and SHIPPING.search(query) and WANTS_QUOTE.search(query))
        or (compare and (order or previous or WANTS_QUOTE.search(query)))
        or (previous and (explain or WANTS_QUOTE.search(query) or OTHER.search(query)))
    ):
        return None
    task = Task(query, ticket, order, selected, inquiry=extra, clarification=clarification)
    if len(orders) > 1 or len(set(TICKET_ID.findall(query))) > 1:
        task.blocked = "请一次指定一张工单或一个订单。"
    elif previous and not ticket:
        task.blocked = "请提供要核对的工单号。"
    elif not (ticket or order):
        task.blocked = "请提供要查询的订单号。"
    if multi:
        task.goal = "plan"
        ranked = inquiry.HIGHEST.search(query) or inquiry.LOWEST.search(query)
        if not task.blocked and (ticket or compare or ranked):
            task.blocked = "请指定一个订单和一件商品，再按试算金额分档查询。"
    elif (explain or NO_QUOTE.search(query)) and not extra:
        task.goal = "explain"
    elif compare:
        task.goal = "compare"
    task.messages = initial_messages(query, bool(ticket), selected, compound=bool(extra))
    return task
