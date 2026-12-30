"""识别买家选中的名称。能不能试算，必须再核对当前订单的商品。"""

import re
from unicodedata import normalize

from app.agent.understanding import ORDER_ID


def normalized(text: str) -> str:
    return "".join(c for c in normalize("NFKC", text).casefold() if c.isalnum())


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


def label_matches(label: str, sku: str) -> bool:
    """与工单定位共用名称核对，同时允许完整的单字名和常见称呼。"""
    label, name = normalized(label), normalized(sku)
    if label == "袜子":
        return "袜" in name
    return bool(label) and (label == name or matches(label, sku))


def reply_choices(text: str, names: list[str]) -> list[str] | None:
    """只认整句选项。None 表示要重新分诊，空列表表示简称有歧义，需要再问。"""
    text = ORDER_ID.sub("", text).strip(" 。，,！!？?")
    parts = [text] if any(label_matches(text, n) for n in names) else re.split(r"[、，,和与]", text)
    options = [[n for n in names if label_matches(p, n)] for p in parts]
    if not all(options):
        return None
    if any(len(group) != 1 for group in options):
        return []
    return [group[0] for group in options]


def matching_items(query: str, names: list[str]) -> list[str]:
    """先对完整款式，再对简称。多个匹配交给买家确认，不能猜。"""
    text = normalized(ORDER_ID.sub("", query))
    full = [n for n in names if normalized(n) and normalized(n) in text]
    full = [
        n for n in full if not any(n != other and normalized(n) in normalized(other) for other in full)
    ]
    for name in full:
        text = text.replace(normalized(name), " ")
    # 简称至少包含品名末尾两个字。只凭共同前缀“保暖”不能把手套认成围巾。
    bases = {n: normalized(n.split("-")[0]) for n in names if n not in full}
    suffixes = {b[-2:] for b in bases.values() if len(b) >= 2 and b[-2:] in text}
    matched = list(full)
    for name in names:
        if name in full:
            continue
        base = bases[name]
        # “耳机”可能同时指向“降噪耳机”和“耳机套”，仍应追问。
        if ("袜子" in text and "袜" in base) or any(s in base for s in suffixes):
            matched.append(name)
    return matched


def without_suffix(text: str) -> str:
    return re.sub(r"(?:能退多少(?:钱)?|的?退款)$", "", text).strip()


def can_use_form(query: str, selected: str) -> bool:
    """仅给无歧义的简短表单请求省一次查单。其他问法要用当前订单的全部名称再核对。"""
    if not selected:
        return False
    text = ORDER_ID.sub("", query).strip(" 。！!？?")
    # 只接受没有其他商品说明的试算请求，或指向所选商品的单一名称。
    # 买家可能先说动作，也可能先说商品。只去掉一个完整动作，其余文字都要核对。
    action = r"(?:请|帮我|替我|我要|我想|只)?(?:试算|估算|退|申请)(?:一下)?"
    hint = re.sub(rf"^{action}\s*", "", text)
    if hint == text:
        hint = re.sub(rf"(?:退货|退款)?[\s，,]*{action}$", "", text)
    hint = without_suffix(hint)
    if not hint:
        return True
    return label_matches(hint, selected)


def mentions_selection(text: str, selected: str) -> bool:
    """复杂问法要有一处完整的名称能和表单对上。只靠共有的几个字不能确认款式。"""
    for clause in re.split(r"[，。？！；,.!?;\n]", ORDER_ID.sub("", text)):
        # “签收后再试算白色羽绒服”取动作后的名称。
        # “白色羽绒服，帮我试算”在前一分句就能确认名称。
        name = re.split(r"(?:试算|估算|先算|退(?!款|货|多少))(?:一下)?", clause, maxsplit=1)[-1]
        hint = without_suffix(name.strip()).removesuffix("退货")
        if label_matches(hint, selected):
            return True
    return False


def resolve(
    text: str,
    names: list[str],
    selected: str = "",
    *,
    choices: list[str] | None = None,
    compare: bool = False,
) -> list[str]:
    """文字、表单和当前明细要一致。补选时必须仍有同名商品，不能把同类新品当成原选项。"""
    if choices is not None:
        found = choices
    elif compare and ("全部" in text or "每件" in text):
        found = names
    elif not compare and can_use_form(text, selected):
        found = [selected]
    elif selected and not compare and not mentions_selection(text, selected):
        return []
    else:
        found = matching_items(text, names)
    if selected and selected not in found:
        return []
    if any(names.count(sku) != 1 for sku in found):
        return []
    if compare:
        return found if len(set(found)) == len(found) >= 2 else []
    return found if len(found) == 1 else []
