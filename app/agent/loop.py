"""只读 LangGraph 回路。decide 只选动作，observe_tool 只执行一次，下一步重看证据。"""

import asyncio
import json
from dataclasses import replace
from time import perf_counter
from uuid import uuid4

from httpx import HTTPError
from openai import OpenAIError
from sqlalchemy.exc import SQLAlchemyError

from app.agent import planner, policy
from app.agent.consult import STATUS, Task
from app.agent.planner import ASK, DETAIL, DONE, POLICY, QUOTE, SHIPMENT, TICKET, Action
from app.config import settings
from app.mcp_tools import after_sales_server as mcp
from app.sales.contracts import SalesError
from app.sales.trace import active_trace

MAX_TOOLS = 4
MAX_GRAPH_STEPS = 6
TOOL_TIMEOUT = 2.0
MODEL_TIMEOUT = 20.0


def decision_mode():
    return "offline" if settings.sales_offline else settings.sales_consult_mode


def finish(state, reason, text="", status="SUCCESS", pending=None):
    task = state["consult"]
    return {
        "steps": state["steps"] + 1,
        "final_answer": task.evidence(include_quotes=reason == "answered") + text,
        "quote": task.quotes[0] if len(task.quotes) == 1 and reason == "answered" else None,
        "pending": pending,
        "action": None,
        "agent": {
            "mode": decision_mode(),
            "stop": reason,
            "tool_count": len(task.attempts),
            "status": status,
        },
    }


def conclude(state):
    task = state["consult"]
    if task.retry:
        return finish(state, "timeout", "工具暂时不可用，无法核实，请稍后再试。", "FAILED")
    if task.ticket and task.ticket["status"] != "COMPLETED":
        return finish(state, "not_settled", "未继续试算。")
    if task.inquiry and task.inquiry.answered(task):
        return finish(state, "answered")
    if not task.inquiry and task.needs_delivery():
        return finish(state, "incomplete", "签收情况尚未核实。", "INCOMPLETE")
    if task.awaiting_delivery() and task.shipment:
        if "intercept" in task.topics():
            return finish(state, "incomplete", "尚未查到在途拦截条款，未试算。", "INCOMPLETE")
        return finish(state, "not_delivered", "未满足签收条件，没有试算。")
    if task.detail:
        if task.goal == "explain":
            return finish(state, "answered")
        if not task.detail["available"]:
            return finish(state, "no_item", "这笔订单没有剩余可试算的商品。")
        if not task.candidates():
            candidates = (
                task.inquiry.by_price(task)
                if task.inquiry and task.inquiry.rank
                else task.detail["available"]
            )
            items = "、".join(candidates)
            question = "要对比哪几件商品" if task.goal == "compare" else "要试算哪件商品"
            return finish(
                state,
                "clarify",
                f"请确认{question}？可选商品有{items}。",
                pending={
                    "ticket_no": task.ticket_no,
                    "order_no": task.order_no,
                    "goal": task.goal,
                    "require_delivery": task.requires_delivery(),
                    **({"request": planner._sanitize(task.query)[:1024]} if task.inquiry else {}),
                },
            )
        if not task.inquiry and not task.remaining():
            return finish(state, "answered")
    return finish(state, "incomplete", "现有信息不足，暂时无法完成核对。", "INCOMPLETE")


def forced_action(task: Task, allowed: list[str]) -> Action | None:
    """当继续完成本轮咨询只有一条合法路径时，可跳过一次模型请求。"""
    choices = [name for name in allowed if name != DONE]
    if len(choices) != 1 or (task.inquiry and task.inquiry.optional and task.quotes):
        return None
    if task.retry:
        return replace(task.retry, call_id="")
    if choices[0] == POLICY:
        return Action(POLICY, topic=task.topics()[0]) if len(task.topics()) == 1 else None
    if choices[0] == QUOTE:
        items = task.quote_targets()
        return Action(QUOTE, items[0]) if len(items) == 1 else None
    return Action(choices[0])


async def decide(state):
    task = state["consult"]
    if task.goal == "cancel":
        return finish(state, "cancelled", "已取消本次试算，原工单没有变化。")
    if task.blocked:
        return finish(state, "missing_reference", task.blocked)
    if len(task.attempts) >= MAX_TOOLS or state["steps"] >= MAX_GRAPH_STEPS - 1:
        result = conclude(state)
        if result["agent"]["stop"] in ("incomplete", "timeout"):
            return finish(state, "limit", "已达到本次查询上限，请稍后再试。", "INCOMPLETE")
        return result
    allowed = task.allowed()
    if allowed == [DONE]:
        # 无其他合法动作时直接用工具结果回答，省掉一次无意义的模型请求。
        return conclude(state)
    try:
        mode = decision_mode()
        items = []
        if QUOTE in allowed:
            # 比价已经能确定商品时，即使还可选查签收，试算也只暴露合格的商品。
            items = task.remaining() if mode == "model" else task.quote_targets()
        source = "rules"
        if mode == "offline":
            from app.sales.offline import choose_action

            action = choose_action(task)
        else:
            action = forced_action(task, allowed) if mode == "hybrid" else None
            source = "forced"
            if action is None:
                source = "model"
                action = await asyncio.wait_for(
                    planner.choose(task.messages, allowed, items, task.topics()),
                    MODEL_TIMEOUT,
                )
        trace = active_trace.get()
        if trace:
            trace.extra.setdefault("choices", []).append(
                {
                    "source": source,
                    "allowed": allowed,
                    "selected": action.name,
                    "items": len(items),
                    "topics": task.topics() if POLICY in allowed else [],
                }
            )
        if action.name not in allowed:
            raise ValueError("未授权动作")
        if action.name in (DONE, ASK):
            return conclude(state)
        args = task.arguments(action)
        if action.call_id and any(a["id"] == action.call_id for a in task.attempts):
            raise ValueError("重复调用编号")
        if task.retry:
            if (action.name, action.arguments()) != (task.retry.name, task.retry.arguments()):
                raise ValueError("只能重试同一操作")
        elif any(a["name"] == action.name and a["arguments"] == args for a in task.attempts):
            raise ValueError("重复工具请求")
    except (ValueError, TypeError, RecursionError):
        return finish(state, "invalid_action", "无法安全执行这一步，请核对问题。", "BLOCKED")
    except (TimeoutError, OpenAIError, HTTPError):
        return finish(state, "model_error", "暂时无法继续判断，请稍后再试。", "FAILED")
    return {"action": action}


def read(uid: int, name: str, args: dict) -> dict:
    # 严格白名单。没有授权写入的上下文，模型也不传 uid 或业务编号。
    if name == POLICY:
        try:
            result = policy.retrieve(args["topic"])
        except (OSError, ValueError):
            result = None
        if not result:
            raise SalesError("暂时没有能核实的生效条款，请联系人工核实。", 424)
        return result
    tools = {
        TICKET: mcp.get_ticket_status,
        DETAIL: mcp.get_order_detail,
        SHIPMENT: mcp.get_shipment_status,
        QUOTE: mcp.preview_item_refund,
    }
    with mcp.buyer_context(uid):
        data = json.loads(tools[name](**args))
    if not isinstance(data, dict):
        raise TypeError("工具没有返回对象")
    if data.get("error"):
        raise SalesError(data["error"], data.get("code", 409))
    return data


def accept(task: Task, action: Action, data: dict) -> dict:
    """工具输出投影为本轮所需的字段。回填给模型的观察不含工单号、审批备注或内部 ID。"""
    if action.name == POLICY:
        if (
            data["topic"] != action.topic
            or not data["evidence"]
            or data["doc_id"] != policy.SOURCES[action.topic][1]
        ):
            raise ValueError("条款证据不匹配")
        task.rules = {**task.rules, action.topic: data}
        return {k: data[k] for k in ("topic", "doc_id", "evidence", "threshold") if k in data}
    if action.name == TICKET:
        if data["ticket_no"] != task.ticket_no or data["status"] not in STATUS:
            raise ValueError("工单返回不匹配")
        if task.order_no and data["order_no"] != task.order_no:
            raise SalesError("工单与指定订单不一致，请核对。")
        task.order_no = data["order_no"]
        task.ticket = {k: data[k] for k in ("status", "approved_amount", "target_sku_name")}
        return task.ticket
    if action.name == SHIPMENT:
        if data["order_no"] != task.order_no:
            raise ValueError("物流返回不匹配")
        task.shipment = {k: data[k] for k in ("status", "delivered_at")}
        return task.shipment
    if action.name == DETAIL:
        order = data["order"]
        if order["order_no"] != task.order_no:
            raise ValueError("订单返回不匹配")
        task.detail = {
            k: order[k] for k in ("paid_amount", "discount_amount", "total_amount", "version")
        }
        task.detail["available"] = [i["sku_name"] for i in data["items"] if i["item_status"] == "NORMAL"]
        if task.inquiry and task.inquiry.rank:
            items = [i for i in data["items"] if i["item_status"] == "NORMAL"]
            if len({i["sku_name"] for i in items}) != len(items):
                raise SalesError("商品名称不唯一，请人工核实。")
            task.detail["prices"] = {i["sku_name"]: str(i["unit_price"]) for i in items}
            return {"available": task.detail["available"], "unit_price": task.detail["prices"]}
        return {
            "available": task.detail["available"],
            "matched": task.candidates(),
            "discount_amount": task.detail["discount_amount"],
        }
    if (
        action.name != QUOTE
        or data["order_no"] != task.order_no
        or data["target_sku_name"] != action.sku
    ):
        raise ValueError("试算返回不匹配")
    if task.detail["version"] != data["version"]:
        raise SalesError("订单已变化，请重新试算。")
    if not data.get("formula_note") or not data.get("refund_amount") or not data.get("rule_applied"):
        raise ValueError("试算缺少金额或规则说明")
    task.quotes = [*task.quotes, data]
    return {k: data[k] for k in ("target_sku_name", "refund_amount", "rule_applied")}


async def observe_tool(state):
    task = replace(state["consult"])
    action = state["action"]
    args = task.arguments(action)
    record = {"id": action.call_id or "call_" + uuid4().hex, "name": action.name, "arguments": args}
    task.attempts = [*task.attempts, record]
    change = {"consult": task, "steps": state["steps"] + 1, "tool_calls": [record]}
    start = perf_counter()
    try:
        data = await asyncio.wait_for(
            asyncio.to_thread(read, state["user_id"], action.name, args), TOOL_TIMEOUT
        )
        observation = accept(task, action, data)
        record["result"] = dict(observation)
        if action.name == TICKET:
            # 本地会话保留下一轮定位所需的编号，模型只收到上面的 observation。
            record["result"].update(ticket_no=task.ticket_no, order_no=task.order_no)
        task.retry = None
    except TimeoutError:
        record["result"] = observation = {"error": "工具超时"}
        if task.retried:
            task.blocked = "工具暂时不可用，无法确认结果。"
        else:
            task.retried = True
            task.retry = action
    except SalesError as exc:
        record["result"] = {"error": str(exc)}
        if action.name == POLICY and exc.code == 424:
            return {**change, **finish({**state, **change}, "policy_unavailable", str(exc), "REFUSED")}
        denied = exc.code in (403, 404)
        return {
            **change,
            **finish(
                {**state, **change},
                "denied" if denied else "unavailable",
                str(exc),
                "DENIED" if denied else "FAILED",
            ),
        }
    except (KeyError, ValueError, TypeError, SQLAlchemyError, HTTPError):
        record["result"] = {"error": "工具返回异常"}
        return {
            **change,
            **finish({**state, **change}, "tool_error", "工具暂时不可用，无法确认结果。", "FAILED"),
        }
    finally:
        record["ms"] = round((perf_counter() - start) * 1000)
    if task.blocked:
        return {**change, **finish({**state, **change}, "timeout", task.blocked, "FAILED")}
    task.messages = planner.observe(task.messages, replace(action, call_id=record["id"]), observation)
    return change
