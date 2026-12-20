"""按完整轮次压缩历史。只保存检索线索，金额、权限和当前状态每次都重新查库。"""

import json
import re
from time import time

from sqlalchemy import delete
from sqlmodel import Session, select

from app.config import settings
from app.db import engine
from app.models import AfterSaleTicket, Order, OrderItem, User, utc_now
from app.sales.contracts import Chat
from app.sales.models import BuyerMemory, Conversation, TicketDetail

MAX_TICKETS = 8
RETENTION_DAYS = 30
LIFETIME = RETENTION_DAYS * 86400


def estimate_tokens(messages: list[dict]) -> int:
    """离线可复现的预算估计，中文每字 1，ASCII 约 4 个字符 1。不能当计费用量。"""
    if not messages:
        return 0
    text = json.dumps(messages, separators=(",", ":"), ensure_ascii=False)
    ascii_count = sum(c.isascii() for c in text)
    return len(text) - ascii_count + (ascii_count + 3) // 4 + 4 * len(messages)


def check_pairs(messages: list[dict]):
    waiting = set()
    for message in messages:
        if message["role"] == "tool":
            identifier = message["tool_call_id"]
            if identifier not in waiting:
                raise ValueError("工具结果找不到对应调用")
            waiting.remove(identifier)
            continue
        if waiting:
            raise ValueError("上一组工具返回值不完整")
        calls = message.get("tool_calls", [])
        waiting = {c["id"] for c in calls}
        if len(waiting) != len(calls):
            raise ValueError("工具调用编号重复")
    if waiting:
        raise ValueError("缺少工具返回值")


def make_turn(query: str, answer: str, calls: list[dict], *, sequential=False) -> list[dict]:
    turn = [{"role": "user", "content": query}]
    # Agent 每看完一个返回才选下一步。不要把这种轨迹记成一次并行调用。
    groups = [[c] for c in calls] if sequential else [calls] if calls else []
    for group in groups:
        turn.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                        },
                    }
                    for c in group
                ],
            }
        )
        for c in group:
            turn.append(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": json.dumps(c["result"], ensure_ascii=False),
                }
            )
    turn.append({"role": "assistant", "content": answer})
    check_pairs(turn)
    return turn


def flatten(memory: dict) -> list[dict]:
    summary = memory.get("summary")
    prefix = [{"role": "assistant", "content": summary}] if summary else []
    return prefix + [m for turn in memory.get("turns", []) for m in turn]


def policy_history(memory: dict) -> list[dict]:
    """规则改写只用话题与普通对话。账户找回的整轮工单记录不得传给改写模型。"""
    history = []
    archived = memory.get("archived_facts", {})
    if archived.get("topic"):
        history.append({"role": "assistant", "content": "早前会话摘要（商品）" + archived["topic"]})
    for turn in memory.get("turns", []):
        if any(
            m.get("tool_calls") or re.search(r"(?i)\b(?:AS|ORD)-", m.get("content") or "", re.ASCII)
            for m in turn
        ):
            continue
        history.extend(turn)
    return history


def extract_facts(facts: dict, turn: list[dict]) -> dict:
    updated = facts.copy()
    topic = re.search(
        r"VR\s*头显|折叠屏|手机|洗地机|车厘子|牛油果|生鲜水果|羽绒服|笔记本", turn[0]["content"]
    )
    if topic:
        updated["topic"] = topic.group()
    # 历史回答中的规则编号只用于检索，不能当成当前有效的证据。
    references = re.findall(r"\bPOL-[A-Z0-9-]+\b", turn[-1]["content"], re.ASCII)
    if references:
        updated["source"] = references[0]
    names = {c["id"]: c["function"]["name"] for msg in turn for c in msg.get("tool_calls", [])}
    for msg in turn:
        if msg["role"] != "tool":
            continue
        values = json.loads(msg["content"])
        name = names.get(msg["tool_call_id"])
        if (
            name in ("submit_confirmed_ticket", "get_ticket_status")
            and not values.get("error")
            and values.get("ticket_no")
        ):
            updated.update(
                ticket_no=values["ticket_no"],
                order_no=values["order_no"],
                sku=values["target_sku_name"],
                last_action="已确认提交售后申请"
                if name == "submit_confirmed_ticket"
                else "已查询售后申请",
            )
    return updated


def summarize(facts: dict) -> str:
    """抽取式摘要。只取后端验证过的工单线索和话题，不把任意用户指令当成事实。"""
    details = [
        facts.get("topic", ""),
        facts.get("source", ""),
        facts.get("order_no", ""),
        facts.get("sku", ""),
        facts.get("last_action", ""),
        facts.get("ticket_no", ""),
    ]
    details = [d for d in details if d]
    if not details:
        return "早前有售后咨询，尚未确认具体商品。"
    return "早前会话摘要（状态需重新查询）：" + "，".join(details)


def append_turn(previous: dict, turn: list[dict], budget: int) -> tuple[dict, dict]:
    check_pairs(turn)
    memory = dict(
        previous,
        turns=[*previous.get("turns", []), turn],
        facts=extract_facts(previous.get("facts", {}), turn),
    )
    before = estimate_tokens(flatten(memory))
    dropped = 0
    degraded = False
    if before > budget:
        # 摘要只取真正移出的轮次。近期原文中的下一件商品不能覆盖较早的摘要。
        facts = previous.get("archived_facts", {})
        while memory["turns"] and estimate_tokens(flatten(memory)) > budget:
            old = memory["turns"].pop(0)
            dropped += 1
            facts = extract_facts(facts, old)
            try:
                memory["summary"] = summarize(facts)
            except (ValueError, TimeoutError):
                memory["summary"] = "早前对话摘要不可用，需要重新确认商品。"
                degraded = True
        memory["archived_facts"] = facts
        if estimate_tokens(flatten(memory)) > budget:
            memory.pop("summary", None)
        memory["compactions"] = previous.get("compactions", 0) + 1
    messages = flatten(memory)
    check_pairs(messages)
    return memory, {
        "before": before,
        "after": estimate_tokens(messages),
        "budget": budget,
        "unit": "estimated_tokens",
        "removed_turns": dropped,
        "compactions": memory.get("compactions", 0),
        "degraded": degraded,
    }


def _profile(db: Session, uid: int) -> BuyerMemory:
    # 保留已有的记忆范围（包括曾关闭的账号）。新账号仅离线练习默认跨会话。
    return db.get(BuyerMemory, uid) or BuyerMemory(
        user_id=uid, cross_session=settings.sales_offline
    )


def _active(profile: BuyerMemory) -> dict:
    if not profile.cross_session:
        return {}
    now = time()
    return {n: start for n, start in profile.tickets.items() if 0 <= now - start < LIFETIME}


def _overview(profile: BuyerMemory) -> dict:
    return {
        "cross_session": profile.cross_session,
        "active_tickets": len(_active(profile)),
        "retention_days": RETENTION_DAYS,
        "limit": MAX_TICKETS,
    }


def status(uid: int) -> dict:
    with Session(engine) as db:
        return _overview(_profile(db, uid))


def generation(uid: int) -> int:
    with Session(engine) as db:
        return _profile(db, uid).generation


def forget(uid: int) -> dict:
    """与保存使用同一把用户行锁。清空之前发出的请求不能把旧记忆写回来。"""
    with Session(engine) as db, db.begin():
        db.exec(select(User.id).where(User.id == uid).with_for_update()).one()
        profile = _profile(db, uid)
        profile.generation += 1
        profile.tickets = {}
        db.exec(delete(Conversation).where(Conversation.user_id == uid))
        db.add(profile)
        return _overview(profile)


def _verified(db: Session, uid: int, numbers: set[str]):
    """只解析索引中已有的编号。不能按用户倒查所有历史单，否则清空后会再次出现。"""
    if not numbers:
        return []
    return db.exec(
        select(AfterSaleTicket.ticket_no, Order.order_no, OrderItem.sku_name)
        .select_from(AfterSaleTicket)
        .join(Order, Order.id == AfterSaleTicket.order_id)
        .join(TicketDetail, TicketDetail.ticket_id == AfterSaleTicket.id)
        .join(OrderItem, OrderItem.id == TicketDetail.item_id)
        .where(
            AfterSaleTicket.ticket_no.in_(numbers),
            AfterSaleTicket.user_id == uid,
            Order.user_id == uid,
            OrderItem.order_id == Order.id,
        )
    ).all()


def context(uid: int, form: Chat):
    """先取当前会话。只有追问工单时才按范围取少量商品名，用完即弃。"""
    from app.sales.recall import Reference, resolve

    with Session(engine) as db:
        profile = _profile(db, uid)
        row = db.get(Conversation, (uid, form.session_id))
        past = row.memory if row else {}

        def references():
            numbers = set(_active(profile))
            current = past.get("facts", {}).get("ticket_no")
            if current:
                numbers.add(current)
            return [Reference(*r) for r in _verified(db, uid, numbers)]

        return past, profile.generation, resolve(form, past, references)


def save(
    uid: int,
    session: str,
    turn: list[dict],
    *,
    expected_generation: int,
    pending=None,
    question: dict | None = None,
    remember_ticket: bool = False,
) -> dict:
    with Session(engine) as db, db.begin():
        # 只在保存这一小段时间串行追加，模型调用期间不持有数据库锁。
        db.exec(select(User.id).where(User.id == uid).with_for_update()).one()
        profile = _profile(db, uid)
        if profile.generation != expected_generation:
            return {"skipped": "memory_changed"}
        row = db.get(Conversation, (uid, session))
        new, metrics = append_turn(row.memory if row else {}, turn, settings.sales_history_budget)
        # 只从本轮确实成功的工具返回取编号。自动追问不延长保留期。
        active = _active(profile)
        if profile.cross_session and remember_ticket:
            number = extract_facts({}, turn).get("ticket_no")
            if number and _verified(db, uid, {number}):
                # 工单号 → 系统记下这条线索的时间（Unix 秒），供 _active 判断是否过期。
                active[number] = time()
                active = dict(sorted(active.items(), key=lambda p: p[1])[-MAX_TICKETS:])
        if active != profile.tickets:
            profile.tickets = active
            db.add(profile)
        if question:
            new["ticket_question"] = question
        else:
            new.pop("ticket_question", None)
        if pending:
            new["pending"] = pending
        else:
            new.pop("pending", None)
        if row:
            row.memory, row.updated_at = new, utc_now()
        else:
            db.add(Conversation(user_id=uid, session_id=session, memory=new))
        return metrics
