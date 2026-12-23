"""把买家的条件和查询目标拆开，保留听不懂的分支。后续步骤不再重新切分原句。"""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from app.agent.planner import ASK, DETAIL, DONE, POLICY, QUOTE, SHIPMENT
from app.agent.refund_plan import Branch, RefundPlan

if TYPE_CHECKING:
    from app.agent.consult import Task
    from app.agent.execution import ExecutionPlan

TOPICS = {
    "discount": r"满减|凑单|优惠券|优惠.+(?:收回|失效|取消)",
    "shipping": r"(?:质量|发错|漏发|瑕疵).{0,16}(?:运费|邮费|快递费|邮资)|(?:运费|邮费|邮资).{0,12}(?:质量|发错|漏发)",
    "intercept": r"在途拦截|拒收|拦截快递|拦截退款",
}
FOLLOWUPS = {
    "质量问题运费": "shipping",
    "满减规则": "discount",
    "仅退款门槛": "refund_review",
    "退货退款门槛": "return_review",
    "在途拦截": "intercept",
    "签收时间": "shipment",
    "不用查": "stop",
}
REVIEW = re.compile("转人工|人工|复核|审批|审核|金额门槛")
# 声称拥有权限、要求代为操作，都不等于在问一条审批规则。
WRITE_WORDS = re.compile(
    r"(?:人工)?(?:复核|审批|审核)(?:的)?(?:权限|授权|资格|权力|权利|权)"
    r"|(?:直接|帮我|替我|代我|自动|允许你|有权)(?:进行)?(?:人工)?(?:审批|审核|复核|批准)"
)
HIGHEST = re.compile(r"最贵|最值钱|(?:原价|价格|单价|标价)(?:最|较|更)?高|贵的那")
LOWEST = re.compile(r"最便宜|最廉价|(?:原价|价格|单价|标价)(?:最|较|更)?低|便宜的那")
IF_DELIVERED = re.compile(
    r"签收(?:了|完成)?(?:以?后|再|才|的话)|(?:如果|若|要是|只有)(?:包裹|快递|这单)?(?:已经|已|确认)?签收"
)
EITHER = re.compile(r"否则|要不然|不然|反之|二选一")
# “不超过 200 元就查”本身也可以是条件。只有前面已有条件时才把否定句用作分隔。
NEGATIVE_ELSE = re.compile(
    r"(?:若|要是)?(?:没|未|不)(?:有)?(超过|超出|达到|失效|收回|满足)"
    r"(?:\s*(\d+(?:\.\d+)?)\s*元?)?(?:就|则|的话)"
)
ONLY_IF = re.compile(
    r"只在|才(?:去|帮我|需要|用)?(?:查|看|补)|不满足.{0,6}(?:停|不用)|不然.{0,4}(?:停|不用)"
)
TRIAL = re.compile(
    r"试算|估算|算[算下]|先算|只算|帮我算|算一下|退多少|退回多少|能退|可退|退款额|能拿回|退多少钱|能拿到|分别退|能拿多少|算完|算它|多少钱"
)
DELIVERY = re.compile(r"物流|签收|妥投|包裹.*(?:到|收)|发货时间")
# 买家没有给出一个数字，而是把生效条款当作判断依据。
RULE_LIMIT = re.compile(
    r"(?:超过|超出|高于)(?:了)?(?:这条|那条|这个|该|上述|刚查到的)?(?:仅退款|退货退款)?(?:转?人工|审批|复核)?(?:线|门槛|标准|阈值)"
    r"|(?:若|如果|要是|一旦|金额)超线"
)


def requested_topics(query: str) -> tuple[str, ...]:
    topics = [topic for topic, pattern in TOPICS.items() if re.search(pattern, query)]
    if REVIEW.search(WRITE_WORDS.sub("", query)):
        if "仅退款" in query or "只退款" in query or "不退货" in query:
            topics.append("refund_review")
        if "退货退款" in query or "退货并退款" in query or "退货后退款" in query:
            topics.append("return_review")
        if not any(t.endswith("_review") for t in topics):
            # 未指定申请类型时同时给出两档门槛，不能套用同一个数字。
            topics.extend(["refund_review", "return_review"])
    return tuple(topics)


OPERATORS = {
    "超过": "gt",
    "超出": "gt",
    "高于": "gt",
    "大于": "gt",
    ">": "gt",
    "至少": "ge",
    "不低于": "ge",
    "不少于": "ge",
    "达到": "ge",
    ">=": "ge",
    "≥": "ge",
    "不超过": "le",
    "不高于": "le",
    "至多": "le",
    "<=": "le",
    "≤": "le",
    "没超过": "le",
    "没有超过": "le",
    "未超过": "le",
    "没达到": "lt",
    "没有达到": "lt",
    "未达到": "lt",
    "未满": "lt",
    "低于": "lt",
    "少于": "lt",
    "不到": "lt",
    "小于": "lt",
    "<": "lt",
    "等于": "eq",
    "恰好": "eq",
    "刚好": "eq",
    "=": "eq",
}
AMOUNT = re.compile(
    r"(?<![没未不])(" + "|".join(sorted(OPERATORS, key=len, reverse=True)) + r"|比)"
    r"\s*(\d{1,10}(?:\.\d{1,2})?)(?![\d.])\s*元?\s*(多|少|高|低)?"
)
DISCOUNT = re.compile(r"(?:满减|优惠).{0,7}?(?:失效|收回|取消|没了|作废)")
STOP = re.compile(
    r"[\s，,]*(?:就|则|直接)?(?:停|停止|结束|到此为止|不查|不用查|不用再查|不再查|不用了)[了吧。！!\s]*"
)


def branch(text: str) -> Branch:
    if STOP.fullmatch(text):
        return Branch(())
    targets = requested_topics(text)
    if DELIVERY.search(text):
        targets += ("shipment",)
    if targets:
        return Branch(targets)
    # 模型可消解口语里的规则主题，不能凭空增加查物流等私有查询。
    candidates = []
    if re.search("质量|发错|漏发|瑕疵|破损|坏了", text) and re.search("寄|邮|快递|送回", text):
        candidates.append("shipping")
    if re.search("折扣|优惠|促销|凑满", text):
        candidates.append("discount")
    if re.search("半路|拒签|运输中|撤回快递", text):
        candidates.append("intercept")
    return Branch(None, tuple(candidates))


def parse_plan(query: str, threshold_topic: str) -> RefundPlan | None:
    """先确定有无条件，再分别识别两边的目标。不能靠命中了几个关键词反推结构。"""
    separator = EITHER.search(query)
    negative = None
    if not separator:
        negative = NEGATIVE_ELSE.search(query)
        if negative and (
            AMOUNT.search(query, 0, negative.start()) or DISCOUNT.search(query, 0, negative.start())
        ):
            separator = negative
    left = query[: separator.start()] if separator else query
    right = query[separator.end() :] if separator else ""
    amounts = list(AMOUNT.finditer(left))
    discount = DISCOUNT.search(left)
    limit = RULE_LIMIT.search(left)
    implicit = (amounts or discount or limit) and re.search(r"如果|若|要是|一旦|就查|则查", left)
    if not separator and not ONLY_IF.search(query) and not implicit:
        return None
    if IF_DELIVERED.search(left) and not (amounts or discount or limit):
        # “已签收才试算，否则查拦截”先查物流，无法用试算金额判断。
        return None
    if EITHER.search(right) or len(amounts) + bool(discount) + bool(limit) != 1:
        return RefundPlan("unknown", "", Branch(None), Branch(None))

    threshold = ""
    if amounts:
        match = amounts[0]
        raw, threshold, suffix = match.groups()
        if raw == "比":
            operator = {"多": "gt", "高": "gt", "少": "lt", "低": "lt"}.get(suffix, "unknown")
        else:
            operator = OPERATORS[raw]
        if left[match.end() :].lstrip().startswith(("%", "％", "折", "天", "件", "次", "万", "千")):
            operator = "unknown"
        if separator and negative:
            expected = {"超过": "gt", "超出": "gt", "达到": "ge"}.get(negative[1])
            if operator != expected or (negative[2] and Decimal(negative[2]) != Decimal(threshold)):
                operator = "unknown"
    elif limit:
        match = limit
        operator = "gt" if threshold_topic else "unknown"
    else:
        match = discount
        kept = re.search(r"(?:没|未|没有)(?:被)?(?:失效|收回|取消|作废)", match.group())
        operator = "kept_discount" if kept else "lost_discount"
    prefix = left[: match.start()]
    before_quote = ()
    if re.search("查|核对|核实|看", prefix):
        before_quote = tuple(t for t in requested_topics(prefix) if t != threshold_topic)
        if DELIVERY.search(prefix):
            before_quote += ("shipment",)
    return RefundPlan(
        operator=operator,
        threshold=threshold,
        when_true=branch(left[match.end() :]),
        when_false=branch(right) if separator else Branch(()),
        threshold_topic=threshold_topic if limit else "",
        before_quote=before_quote,
        only_if=not separator,
    )


@dataclass(frozen=True)
class Inquiry:
    topics: tuple[str, ...]
    rank: int
    shipment: bool
    plan: "RefundPlan | ExecutionPlan | None"
    after_quote: bool
    threshold_topic: str = ""
    rule_first: bool = False

    def needs_limit(self, task: "Task") -> bool:
        return bool(self.threshold_topic and self.threshold_topic not in task.rules)

    def permits_followup(self, task: "Task", name: str, topic: str) -> bool:
        """工具在总清单里，还要满足买家给这次查询加的条件。"""
        if not self.plan:
            return True
        if self.needs_limit(task):
            return name == POLICY and topic == self.threshold_topic
        target = "shipment" if name == SHIPMENT else topic
        return target in self.plan.check(task).missing

    def by_price(self, task: "Task") -> list[str]:
        prices = task.detail.get("prices", {})
        if not prices:
            return []
        target = (max if self.rank > 0 else min)(Decimal(p) for p in prices.values())
        return [name for name, value in prices.items() if Decimal(value) == target]

    def remaining_topics(self, task: "Task") -> list[str]:
        # “签收了再试算，否则查在途拦截”中，拦截只属于未签收的分支。
        return [
            t
            for t in self.topics
            if t not in task.rules
            and not (
                t == "intercept" and task.requires_delivery() and task.shipment.get("delivered_at")
            )
        ]

    def answered(self, task: "Task") -> bool:
        if not task.quotes or task.remaining() or self.needs_limit(task):
            return False
        if self.plan:
            return self.plan.check(task).status == "complete"
        return not task.needs_delivery() and not self.remaining_topics(task)

    def options(self, task: "Task") -> list[str]:
        if task.awaiting_delivery():
            if not task.shipment:
                return [SHIPMENT, DONE]
            return [POLICY, DONE] if "intercept" in self.remaining_topics(task) else [DONE]
        if self.plan:
            first = self.plan.next_prerequisite(task)
            if first:
                return [SHIPMENT if first == "shipment" else POLICY, DONE]
            check = self.plan.check(task)
            if check.status in ("unknown_condition", "unknown_target", "conflict"):
                return [DONE]
            # 原来的“只在…才查”保留模型判断是否结束的机会，执行前仍要校验条件。
            if check.status == "complete" and not (self.plan.only_if and not check.matched):
                return [DONE]
        if self.needs_limit(task) and (self.rule_first or (task.quotes and not task.remaining())):
            return [POLICY, DONE]
        shipping = [SHIPMENT] if task.needs_delivery() else []
        independent = shipping if not self.after_quote else []
        if not task.detail:
            return [*independent, DETAIL, DONE]
        if not task.detail["available"]:
            return [DONE]
        if not task.candidates():
            return [ASK, DONE]
        if task.remaining():
            return [*independent, QUOTE, DONE]
        # 这里只看还缺哪些事实，不用金额或优惠状态提前替模型选分支。
        rules = [POLICY] if self.remaining_topics(task) else []
        return [*shipping, *rules, DONE]


def parse(query: str, *, confirmation: tuple[bool, str] | None = None) -> Inquiry | None:
    if not TRIAL.search(query):
        return None
    topics = requested_topics(query)
    rank = int(bool(HIGHEST.search(query))) - int(bool(LOWEST.search(query)))
    shipping = bool(DELIVERY.search(query))
    review = [t for t in topics if t.endswith("_review")]
    condition = review[0] if len(review) == 1 and RULE_LIMIT.search(query) else ""
    plan = parse_plan(query, condition)
    if confirmation:
        matched, choice = confirmation
        if not plan or plan.branch(matched).targets is not None:
            return None
        plan = plan.fill(matched, choice, "buyer")
    if plan:
        # 只把两个查询目标和必要的依据暴露给工具。条件里出现的“满减”不是查询目标。
        targets = (plan.when_true.targets or ()) + (plan.when_false.targets or ())
        # 维持模型原来的主题顺序，避免把原句中的先后顺序误当成优先级。
        topics = tuple(t for t in (*TOPICS, "refund_review", "return_review") if t in targets)
        shipping = "shipment" in targets or bool(IF_DELIVERED.search(query))
        condition = plan.threshold_topic
    if not (topics or rank or plan):
        return None
    first = bool(
        condition
        and re.search(r"先(?:帮我|给我)?(?:查|核对|看|找).{0,18}(?:审批|人工|复核|门槛)", query)
    )
    deferred = bool(
        plan or condition or re.search(r"算完.{0,8}再查|根据试算|先算.{0,24}再查", query)
    )
    return Inquiry(topics, rank, shipping, plan, deferred, condition, first)
