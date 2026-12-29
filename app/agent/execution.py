"""多档金额咨询。先核对计划是否覆盖原话，再用真实报价选择路径。"""

import re
from dataclasses import dataclass
from decimal import Decimal

from app.agent import inquiry
from app.agent.planner import ExecutionDraft, Step, _sanitize
from app.agent.refund_plan import Branch, Check

NUMBER = r"\d{1,10}(?:\.\d{1,2})?(?![\d.])"
RANGE = rf"(?<![\d.])({NUMBER})\s*元?\s*(?:到|至|~|～|–|-)\s*({NUMBER})\s*元?(?:之间)?"
MARKER = re.compile(rf"{RANGE}|{inquiry.AMOUNT.pattern}|{inquiry.EITHER.pattern}")
EXTRA = re.compile(r"另外(?!一件)|此外|除此之外|独立查询|无论如何|顺便|最后再|同时帮我|还想知道")


def needs_plan(query: str) -> bool:
    """长短不决定是否规划。关注多个独立条件、区间和分支之外的附加要求。"""
    if not inquiry.TRIAL.search(query):
        return False
    query = _sanitize(query)
    markers = list(MARKER.finditer(query))
    if not markers:
        return False
    if any(m[1] for m in markers) or EXTRA.search(query, markers[-1].end()):
        return True
    if len(markers) < 3:
        return False
    # “高于100且低于200”是一条复合条件，不能当作两档。
    return bool(
        re.search(
            "查|看|问|核对|告诉|了解|规则|运费|审批", query[markers[0].end() : markers[1].start()]
        )
    )


def cents(amount: str) -> int:
    return int(Decimal(amount) * 100)


@dataclass(frozen=True)
class Band:
    label: str
    low: int
    high: int | None

    def contains(self, amount: int) -> bool:
        return self.low <= amount and (self.high is None or amount <= self.high)


def band(label: str) -> Band:
    """按分表示闭区间，严格大于 200 元从 20001 分开始。"""
    span = re.fullmatch(RANGE, label)
    if span:
        return Band(label, cents(span[1]), cents(span[2]))
    match = inquiry.AMOUNT.fullmatch(label)
    if not match or match[1] == "比" or match[3]:
        raise ValueError("金额条件不明确")
    value = cents(match[2])
    bounds = {
        "gt": (value + 1, None),
        "ge": (value, None),
        "lt": (0, value - 1),
        "le": (0, value),
        "eq": (value, value),
    }
    return Band(label, *bounds[inquiry.OPERATORS[match[1]]])


def targets(text: str) -> tuple[str, ...]:
    """用原句约束每个分支能查的范围，不能把审批门槛当成仅退款资格。"""
    if inquiry.STOP.fullmatch(text):
        return ("stop",)
    text = re.sub(r"(仅退款|退货退款)(的)?门槛", r"\1审批门槛", text)
    requested = list(inquiry.requested_topics(text))
    if "refund_review" in requested and "return_review" in requested:
        requested.remove("refund_review")
        requested.remove("return_review")
        requested.append("review_limits")
    if "shipping" not in requested and re.search("运费|邮资|邮费|寄回去的钱", text):
        requested.append("shipping_terms")
    if not {"review_limits", "refund_review"}.intersection(requested) and re.search(
        "仅退款|只退款|不退货", text
    ):
        requested.append("refund_only")
    if inquiry.DELIVERY.search(text):
        requested.append("shipment")
    return tuple(requested)


@dataclass(frozen=True)
class Scope:
    bands: tuple[Band, ...]
    # 下标 0 是无条件目标，其余按买家原话顺序编号。否则只能位于最后。
    goals: tuple[Branch, ...]
    shipment_first: bool

    def labels(self) -> list[str]:
        labels = [b.label for b in self.bands]
        if len(self.goals) > len(labels) + 1:
            labels.append("否则")
        return labels

    def select(self, amount: str) -> int:
        for index, item in enumerate(self.bands, 1):
            if item.contains(cents(amount)):
                return index
        if len(self.goals) == len(self.bands) + 2:
            return len(self.goals) - 1
        raise ValueError("试算结果没有对应分支")

    def offline_draft(self) -> ExecutionDraft:
        steps = []
        for index, branch in enumerate(self.goals):
            if branch.targets is None:
                raise ValueError("离线时不能猜测口语目标")
            for action in branch.targets:
                steps.append(Step(when=index, action=action))
        return ExecutionDraft(steps=steps)

    def validate(self, draft: ExecutionDraft, budget: int, source: str) -> "ExecutionPlan":
        actual = validate_paths(draft, len(self.goals), self.shipment_first, budget)
        for index, branch in enumerate(self.goals):
            proposed = actual[index]
            if branch.targets is None:
                # 口语表述只允许模型在已有线索支持的公开条款里选一项。
                if len(proposed) != 1 or proposed[0] not in branch.candidates:
                    raise ValueError("原话不支持这一条款")
            elif sorted(proposed) != sorted(branch.targets):
                raise ValueError("计划漏项、重复或改变了查询范围")
        return ExecutionPlan(self, tuple(draft.steps), source)


def validate_paths(draft: ExecutionDraft, count: int, shipment_first: bool, budget: int):
    """按条件分组，逐条检查依赖和实际开销，不判断买家想查哪条规则。"""
    actual = [[] for _ in range(count)]
    for step in draft.steps:
        if step.when >= count:
            raise ValueError("计划引用了不存在的条件")
        if step.when and "quote" not in actual[0]:
            raise ValueError("必须先试算才能选分支")
        actual[step.when].append(step.action)
    if actual[0].index("detail") > actual[0].index("quote"):
        raise ValueError("必须先查订单")
    if shipment_first and actual[0].index("shipment") > actual[0].index("quote"):
        raise ValueError("买家要求先查签收")
    for branch in actual[1:]:
        path = actual[0] + [a for a in branch if a != "stop"]
        if len(path) > budget or len(path) != len(set(path)):
            raise ValueError("单条路径超出预算或重复查询")
    return actual


def amount_markers(query: str):
    """两种规划共用的金额、单位和支持范围检查。query 已脱敏。"""
    markers = list(MARKER.finditer(query))
    if not 1 <= len(markers) <= 5 or inquiry.IF_DELIVERED.search(query):
        raise ValueError("仅支持单次试算的金额分支")
    if re.search(
        r"[%％]|美元|万元|[不没未](?:用|要|必|再)?(?:查|看).{0,8}(?:物流|签收|运费|审批)", query
    ):
        raise ValueError("无法确定单位或查询范围")
    return markers


def read_scope(query: str) -> Scope:
    query = _sanitize(query)
    markers = amount_markers(query)
    prefix = query[: markers[0].start()]
    independent = list(targets(prefix))
    first = "shipment" in independent and bool(re.search(r"先.{0,10}(?:签收|物流)", prefix))
    bands = []
    branches = []
    for i, match in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(query)
        text = query[match.end() : end]
        text, *additional = EXTRA.split(text)
        for instruction in additional:
            extra = targets(instruction)
            if not extra or "stop" in extra or i != len(markers) - 1:
                raise ValueError("独立目标不明确")
            independent.extend(extra)
        targets_in_text = targets(text)
        branch = Branch(targets_in_text) if targets_in_text else inquiry.branch(text)
        if branch.targets is None and not branch.candidates:
            raise ValueError("未识别分支目标")
        branches.append(branch)
        if inquiry.EITHER.fullmatch(match[0]):
            if not i or i != len(markers) - 1:
                raise ValueError("否则只能放在末尾")
        else:
            bands.append(band(match[0].strip()))

    validate_bands(bands, len(branches) > len(bands))
    common = ["detail", "quote", *independent]
    if first:
        common.remove("shipment")
        common.insert(0, "shipment")
    return Scope(tuple(bands), (Branch(tuple(common)), *branches), first)


def validate_bands(bands, has_else):
    # “否则”可以承接剩余金额，但不能用来掩盖两个条件同时成立。
    next_cent = 1
    gap = False
    for item in sorted(bands, key=lambda b: b.low):
        low = max(1, item.low)
        if next_cent is None or low < next_cent or (item.high is not None and item.high < low):
            raise ValueError("金额区间重叠或为空")
        gap |= low > next_cent
        next_cent = None if item.high is None else item.high + 1
    if (gap or next_cent is not None) != has_else:
        raise ValueError("遗漏金额范围或否则分支永远不会执行")


@dataclass(frozen=True)
class ExecutionPlan:
    scope: Scope
    steps: tuple[Step, ...]
    source: str
    review: str = ""

    def selected(self, task) -> int | None:
        if not task.quotes:
            return None
        return self.scope.select(task.quotes[0]["refund_amount"])

    def check(self, task) -> Check:
        selected = self.selected(task)
        required = []
        for step in self.steps:
            if step.when in (0, selected) and step.action != "stop":
                required.append(step.action)
        done = set(task.rules)
        if task.detail:
            done.add("detail")
        if task.shipment:
            done.add("shipment")
        if task.quotes:
            done.add("quote")
        missing = tuple(action for action in required if action not in done)
        if self.source == "semantic" and selected and not self.review:
            return Check("waiting", required=tuple(required), missing=missing)
        if not missing and "refund_only" in required and task.detail.get("status") != "PAID":
            # 查到未发货条款不能证明已签收商品符合条件。
            return Check("unknown_condition", required=tuple(required))
        status = "missing" if missing else "complete"
        return Check(status, required=tuple(required), missing=missing)

    def next_step(self, task) -> str:
        check = self.check(task)
        return check.missing[0] if check.status == "missing" else ""
