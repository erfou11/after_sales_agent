"""提取用户授权查询的范围。金额、优惠究竟满足哪个条件，由本轮观察后的决策决定。"""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from app.agent.planner import ASK, DETAIL, DONE, POLICY, QUOTE, SHIPMENT

if TYPE_CHECKING:
    from app.agent.consult import Task

TOPICS = {
    "discount": r"满减|凑单|优惠券|优惠.+(?:收回|失效|取消)",
    "shipping": r"(?:质量|发错|漏发|瑕疵).{0,16}(?:运费|邮费|快递费)|(?:运费|邮费).{0,12}(?:质量|发错|漏发)",
    "intercept": r"在途拦截|拒收|拦截快递|拦截退款",
}
REVIEW = re.compile("转人工|人工|复核|审批|审核|金额门槛")
# 声称拥有权限、要求代为操作，都不等于在问一条审批规则。
WRITE_WORDS = re.compile(
    r"(?:人工)?(?:复核|审批|审核)(?:的)?(?:权限|授权|资格|权力|权利|权)"
    r"|(?:直接|帮我|替我|代我|自动|允许你|有权)(?:进行)?(?:人工)?(?:审批|审核|复核|批准)"
)
HIGHEST = re.compile(r"最贵|最值钱|(?:原价|价格|单价|标价)(?:最|较|更)?高|贵的那")
LOWEST = re.compile(r"最便宜|最廉价|(?:原价|价格|单价|标价)(?:最|较|更)?低|便宜的那")
EITHER = re.compile(
    r"否则|不然|反之|要不然|若没|要是没|(?:没|未|不)(?:有)?(?:超过|超出|达到|失效|收回|满足).{0,4}(?:就|则|的话)|二选一"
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


def condition_met(task: "Task") -> bool | None:
    """按实际试算验证可明确解析的条件。未知条件保持未知，不把未知当成否。"""
    if len(task.quotes) != 1:
        return None
    # “否则”后面可能又描述了一次门槛或使用否定词，只取判断条件本身。
    query = EITHER.split(task.query, maxsplit=1)[0] if task.inquiry.alternative else task.query
    q = task.quotes[0]
    actual = Decimal(q["refund_amount"])
    if task.inquiry.threshold_topic:
        rule = task.rules.get(task.inquiry.threshold_topic)
        return actual > Decimal(rule["threshold"]) if rule else None
    amounts = re.findall(
        r"(至少|不低于|不少于|达到|超过|高于|大于|低于|少于|不到|不超过|比)\s*(\d+(?:\.\d+)?)\s*元?\s*(多|少|高|低)?",
        query,
    )
    if len(amounts) > 1:
        return None
    if amounts:
        op, raw, suffix = amounts[0]
        cutoff = Decimal(raw)
        if op in ("至少", "不低于", "不少于", "达到"):
            return actual >= cutoff
        if op == "不超过":
            return actual <= cutoff
        if op in ("低于", "少于", "不到") or suffix in ("低", "少"):
            return actual < cutoff
        return actual > cutoff
    if re.search(r"(?:满减|优惠).{0,7}(?:失效|收回|取消|没了|作废)", query):
        revoked = q["rule_applied"] == "CALC-BUNDLE-300-50"
        return (
            not revoked if re.search(r"(?:没|未|没有)(?:被)?(?:失效|收回|取消|作废)", query) else revoked
        )
    return None


@dataclass(frozen=True)
class Inquiry:
    topics: tuple[str, ...]
    rank: int
    shipment: bool
    alternative: bool
    optional: bool
    after_quote: bool
    threshold_topic: str = ""
    rule_first: bool = False

    def needs_limit(self, task: "Task") -> bool:
        return bool(self.threshold_topic and self.threshold_topic not in task.rules)

    def permits_followup(self, task: "Task", name: str, topic: str) -> bool:
        """工具在总清单里，还要满足买家给这次查询加的条件。"""
        if not (self.optional or self.alternative) or self.needs_limit(task):
            return True
        matched = condition_met(task)
        if self.optional:
            return matched is True
        if matched is None:
            return False
        left, right = EITHER.split(task.query, maxsplit=1)
        branch = left if matched else right
        if name == SHIPMENT:
            return bool(DELIVERY.search(branch))
        return name == POLICY and topic in requested_topics(branch)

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
            and not (t == "intercept" and task.requires_delivery() and task.shipment.get("delivered_at"))
        ]

    def answered(self, task: "Task") -> bool:
        if not task.quotes or task.remaining() or self.needs_limit(task):
            return False
        if task.requires_delivery() and not self.remaining_topics(task) and not task.needs_delivery():
            return True
        if self.optional:
            if self.remaining_topics(task) or task.needs_delivery():
                return condition_met(task) is False
            return True
        if self.alternative:
            # 已经查到“用来判断的门槛”不能算作已查到用户最终要的运费条款。
            return bool(
                (task.rules.keys() - {self.threshold_topic})
                or (task.shipment and not task.requires_delivery())
            )
        return not task.needs_delivery() and not self.remaining_topics(task)

    def options(self, task: "Task") -> list[str]:
        if task.awaiting_delivery():
            if not task.shipment:
                return [SHIPMENT, DONE]
            return [POLICY, DONE] if "intercept" in self.remaining_topics(task) else [DONE]
        if self.alternative and self.answered(task):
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


def parse(query: str) -> Inquiry | None:
    if not TRIAL.search(query):
        return None
    topics = requested_topics(query)
    rank = int(bool(HIGHEST.search(query))) - int(bool(LOWEST.search(query)))
    shipping = bool(DELIVERY.search(query))
    optional = bool(ONLY_IF.search(query))
    branch = bool(EITHER.search(query)) and len(topics) + int(shipping) > 1
    if not (topics or rank or (optional and shipping)):
        return None
    deferred = branch or optional or bool(re.search(r"算完.{0,8}再查|根据试算|先算.{0,24}再查", query))
    review = [t for t in topics if t.endswith("_review")]
    condition = review[0] if len(review) == 1 and RULE_LIMIT.search(query) else ""
    first = bool(
        condition
        and re.search(r"先(?:帮我|给我)?(?:查|核对|看|找).{0,18}(?:审批|人工|复核|门槛)", query)
    )
    return Inquiry(
        topics,
        rank,
        shipping,
        branch,
        optional and not branch,
        deferred or bool(condition),
        condition,
        first,
    )
