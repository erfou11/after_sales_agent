"""把“上次那笔”定位到一张工单。定位不返回金额、状态，也不授予工具权限。"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from app.agent.consult import CANCEL, ORDER_ID, PREVIOUS, TICKET_ID
from app.sales.contracts import Chat

PROGRESS = re.compile(
    r"(?:申请|退款|售后|工单)(?:的)?(?:状态|进度|结果|怎么样|到哪|到账|退到|通过|处理完)"
    r"|(?:审批|审核)(?:通过|完了|好没)|审完(?:没|了)|(?:钱|款)(?:退了|退没|退回来|到了)"
    r"|(?:上次|之前|那笔|那件|售后|工单).{0,35}(?:退了|退没|到账|处理好|处理完|怎么样)"
)
GENERAL = re.compile(
    r"规则|标准|门槛|政策|一般|通常|多久|几天|多长时间|能否申请|能不能退|能退吗|可以退吗"
)
# 先剔除被否定的商品，不能在两个名字中随便选一个。
CORRECT = re.compile(r"^(?:不对[，, ]*)?(?:我说的)?不是.+?[，, ]*(?:而是|是指|是|改查|换成)(.+)$")
FOLLOWUP = re.compile(
    r"^(?:(?:不对|说错了)[，, ]*)?(?:我(?:想|要)?(?:问|查|指|说)的是|改查|换成)(.+)$"
)
NEW_TOPIC = re.compile(
    r"取消|不用了|别查|算了|再见|谢谢|你好|试算|能退多少|规则|政策|物流|签收|运费|换个话题"
)
CONTROL = re.compile(
    r"^(?:请|帮我|请帮我)?(?:清空|清除|删除|忘记|忘掉|关闭|开启).*(?:记忆|对话记录|聊天记录)"
)
# 用任务关系切分。问号后可能是补充商品，也可能是“结算了再算袜子”。
NEXT_ACTION = re.compile(
    r"(?:结算|到账|批准|通过)(?:了|以|之)?(?:后|再|就)"
    r"|[，,。？?！!；;]\s*(?:再算|再试算|如果|若已|然后|顺便|先别|别提交|不用|不要|不必)"
)
FILLER = re.compile(
    r"(?:可以|能否|能不能|能|方便|麻烦)?(?:帮我|帮忙|替我|给我)|"
    r"我(?:想|要)?(?:问|查|指|说)的是|说错了|是不是|你好|您好|请你|[这那](?:一)?[副款台件笔单个]|就行|"
    r"钱退了|钱退没|钱到了|款退了|钱退回来|"
    r"上一次|上次|之前|前面|刚才|此前|昨天|最近|一下子|请问|麻烦|我想|能不能|看看|看下|"
    r"查询|查一下|查查|查下|只查|告诉我|请|查|"
    r"工单号|订单号|工单|订单|仅退款|退款|退货|售后|申请|审批|审核|进度|结果|现在|目前|状态|"
    r"怎么样|怎么了|处理好了|处理好|处理完|到哪了|通过|批准|是否|已经|还没|完成|结算|到账|退了|退没|"
    r"审完|一下|我的|我|的|了|吗|呢|呀|没|啊|是"
)
ASK = "请提供工单号或补充订单号、商品名，确认要查哪一笔申请。"
AMBIGUOUS = "有多笔申请符合条件，请补充订单号或工单号，确认要查哪一笔。"
CONFLICT = "补充的信息和刚才的申请对不上。请核对订单号或工单号，想换一笔可以说“改查”并说明商品。"


@dataclass(frozen=True)
class Reference:
    ticket: str
    order: str
    sku: str


@dataclass(frozen=True)
class Resolution:
    query: str
    source: str = "none"
    ticket: str = ""
    prompt: str = ""
    # 只留在当前会话，不能在换窗口后继续未完成的请求。
    question: dict | None = None


def normalized(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def subject(query: str) -> str:
    head = NEXT_ACTION.split(query, maxsplit=1)[0]
    return normalized(FILLER.sub("", ORDER_ID.sub("", head)))


def matches(hint: str, sku: str) -> bool:
    """允许属性换序，如“黑色羽绒服”对应“羽绒服-黑色”。限定词必须全部匹配。"""
    title = normalized(sku)
    if len(hint) < 2 or len(hint) > len(title):
        return False
    if hint in title:
        return True
    # 至多两段，每段至少两个字，分别占用标题的不同部分。
    for i in range(2, len(hint) - 1):
        left, right = hint[:i], hint[i:]
        if left in title and right in title.replace(left, " ", 1):
            return True
    return False


def resolve(
    form: Chat,
    past: dict,
    references: Callable[[], list[Reference]],
) -> Resolution:
    """只在买家追问工单时取候选。无法唯一匹配的情况不派发任何订单工具。"""
    query = form.query
    if CONTROL.search(query):
        if re.search("关闭|开启", query):
            return Resolution(query, "settings", prompt="不支持手动切换记忆范围。本条消息不会更改或清空记忆。")
        return Resolution(
            query, "settings", prompt="请在会话记忆设置中确认操作。本条消息不会清空记录。"
        )
    pending = past.get("ticket_question") or {}
    if isinstance(pending, str):
        pending = {"query": pending}
    question = pending.get("query", "")
    correction = CORRECT.fullmatch(query) or FOLLOWUP.fullmatch(query)
    positive = correction[1] if correction else query
    requested = PREVIOUS.search(query) or PROGRESS.search(query)
    switch = bool(correction and re.search("改查|换成|不是|说错了", query))
    # “审批结果呢”也可能是在追问上一轮没找到的商品，不能回到更早的话题。
    follow = bool(question and not (switch or NEW_TOPIC.search(query)) and len(query) <= 100)
    if question and CANCEL.search(query):
        return Resolution(query, "cancel", prompt="已取消本次追问，没有更改工单。")
    # 补充商品或编号时沿用原任务。编号显式给出时仍由工具校验所有权。
    task = question if follow else query
    # 追问是从上轮候选中确认一笔。明确改口或发起新问题时，才重新选择范围。
    choices = set(pending.get("choices", [])) if follow else set()
    numbers = {s.lower() for s in TICKET_ID.findall(positive)}
    if len(numbers) == 1 and not re.search(
        r"\bAS-", TICKET_ID.sub("", positive), re.IGNORECASE | re.ASCII
    ):
        number = "AS-" + numbers.pop()[3:]
        if choices and number not in choices:
            return Resolution(task, "conflict", prompt=CONFLICT, question=pending)
        return Resolution(task, "explicit", ticket=number)
    if numbers or re.search(r"\bAS-", positive, re.IGNORECASE | re.ASCII):
        return Resolution(query, "invalid", prompt="请提供一张完整、准确的工单号。")
    focus = past.get("facts", {}).get("ticket_no")
    if not (requested or follow or (correction and (focus or question))):
        return Resolution(query)
    if GENERAL.search(query) and not re.search("上次的?申请|上次的?工单|结算了再", query):
        return Resolution(query)
    if re.search("(?<!是)不是", query) and not correction:
        return Resolution(query, "uncertain", prompt=ASK)
    orders = {x.upper() for x in ORDER_ID.findall(positive)}
    if form.order_no:
        orders.add(form.order_no)
    if len(orders) > 1 or re.search("ORD-", ORDER_ID.sub("", positive), re.IGNORECASE):
        return Resolution(query, "conflict", prompt="请只提供一张完整的订单号或工单号。")
    hint = subject(positive)
    if question and not (hint or orders or correction):
        source = "ambiguous" if pending.get("choices") else "missing"
        return Resolution(task, source, prompt=ASK, question=pending)
    rows = references()
    # 对于无商品限定的追问，本会话刚核实过的工单优先。换商品或换订单不得沿用。
    if not (hint or orders or correction or follow) and any(r.ticket == focus for r in rows):
        return Resolution(task, "session", ticket=focus)
    if orders:
        rows = [r for r in rows if r.order in orders]
        # 没找到耳机后，补充羽绒服的订单号仍然不能证明买家想查羽绒服。
        if follow and not choices and pending.get("subject"):
            rows = [r for r in rows if matches(pending["subject"], r.sku)]
            if not rows:
                return Resolution(task, "conflict", prompt=CONFLICT, question=pending)
    if hint:
        rows = [r for r in rows if matches(hint, r.sku)]
    elif (follow or correction) and not orders:
        rows = []
    if choices:
        rows = [r for r in rows if r.ticket in choices]
        if not rows:
            return Resolution(task, "conflict", prompt=CONFLICT, question=pending)
    if len(rows) == 1:
        ref = rows[0]
        return Resolution(task, "session" if ref.ticket == focus else "account", ticket=ref.ticket)
    ambiguous = len(rows) > 1
    return Resolution(
        task,
        "ambiguous" if ambiguous else "missing",
        prompt=AMBIGUOUS if ambiguous and hint else ASK,
        question={"query": task, "subject": hint, "choices": [r.ticket for r in rows]},
    )
