"""试算后的条件查询。计划只写用户的要求，达成情况始终从本轮工具结果计算。"""

from dataclasses import dataclass, replace
from decimal import Decimal
from operator import eq, ge, gt, le, lt
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from app.agent.consult import Task


COMPARISONS = {"gt": gt, "ge": ge, "lt": lt, "le": le, "eq": eq}
Operator = Literal["gt", "ge", "lt", "le", "eq", "lost_discount", "kept_discount", "unknown"]
Target = Literal[
    "shipping",
    "discount",
    "refund_review",
    "return_review",
    "intercept",
    "shipment",
    "stop",
    "unknown",
]


class PlanProposal(BaseModel):
    """模型只能提议如何理解原句，无法提供业务编号、试算结果或工具参数。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    operator: Operator
    threshold: str
    when_true: Target
    when_false: Target


@dataclass(frozen=True)
class Branch:
    # 空元组表示用户要求到此为止。None 表示尚未理解，不能当作用户要求停止。
    targets: tuple[str, ...] | None
    candidates: tuple[str, ...] = ()

    def label(self) -> str:
        if self.targets is None:
            return "unknown"
        if not self.targets:
            return "stop"
        return self.targets[0] if len(self.targets) == 1 else "multiple"


@dataclass(frozen=True)
class Check:
    status: Literal[
        "waiting", "unknown_condition", "unknown_target", "conflict", "missing", "complete"
    ]
    matched: bool | None = None
    required: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class RefundPlan:
    operator: Operator
    threshold: str
    when_true: Branch
    when_false: Branch
    threshold_topic: str = ""
    before_quote: tuple[str, ...] = ()
    only_if: bool = False
    source: Literal["rules", "buyer", "model"] = "rules"

    def branch(self, matched: bool) -> Branch:
        return self.when_true if matched else self.when_false

    def fill(self, matched: bool, target: str, source: Literal["buyer", "model"]) -> "RefundPlan":
        if self.branch(matched).targets is not None:
            raise ValueError("不能替换已确认的分支")
        resolved = Branch(()) if target == "stop" else Branch((target,))
        if matched:
            return replace(self, when_true=resolved, source=source)
        return replace(self, when_false=resolved, source=source)

    def next_prerequisite(self, task: "Task") -> str | None:
        """买家独立要求先查的内容，不随报价改变。"""
        for target in self.before_quote:
            if target == "shipment" and task.shipment:
                continue
            if target not in task.rules:
                return target
        return None

    def matches(self, task: "Task") -> bool | None:
        """金额用实际报价比较。用户说‘超过这条线’时，只读生效条款中的门槛。"""
        if len(task.quotes) != 1 or self.operator == "unknown":
            return None
        quote = task.quotes[0]
        if self.operator in ("lost_discount", "kept_discount"):
            if quote.get("rule_applied") not in (
                "CALC-BUNDLE-300-50",
                "PROPORTIONAL_SHARE",
                "FULL_REFUND",
            ):
                return None
            lost = quote["rule_applied"] == "CALC-BUNDLE-300-50"
            return lost if self.operator == "lost_discount" else not lost
        threshold = self.threshold
        if self.threshold_topic:
            threshold = task.rules.get(self.threshold_topic, {}).get("threshold")
        if not threshold:
            return None
        return COMPARISONS[self.operator](Decimal(quote["refund_amount"]), Decimal(threshold))

    def check(self, task: "Task") -> Check:
        """同一个检查负责执行前授权和结束前验收，另一支的证据不能抵数。"""
        if not task.quotes or task.remaining():
            return Check("waiting")
        if self.next_prerequisite(task):
            return Check("conflict")
        if self.threshold_topic and self.threshold_topic not in task.rules:
            return Check("waiting")
        matched = self.matches(task)
        if matched is None:
            return Check("unknown_condition")
        branch = self.branch(matched)
        if branch.targets is None:
            return Check("unknown_target", matched)

        observed = set(task.rules)
        if task.shipment:
            observed.add("shipment")
        prerequisites = {self.threshold_topic, *self.before_quote}
        if task.requires_delivery():
            prerequisites.add("shipment")
        if observed.difference(prerequisites, branch.targets):
            return Check("conflict", matched, branch.targets)
        missing = tuple(target for target in branch.targets if target not in observed)
        return Check("missing" if missing else "complete", matched, branch.targets, missing)

    def resolve(self, matched: bool, proposal: PlanProposal) -> "RefundPlan":
        """模型只能补当前缺的一支。保留原比较方向、金额、另一支及数据来源。"""
        if proposal.operator != self.operator or proposal.threshold != self.threshold:
            raise ValueError("模型改变了用户的条件")
        target = proposal.when_true if matched else proposal.when_false
        unchanged = proposal.when_false if matched else proposal.when_true
        if (
            target not in self.branch(matched).candidates
            or unchanged != self.branch(not matched).label()
        ):
            raise ValueError("模型改变了查询范围")
        return self.fill(matched, target, "model")
