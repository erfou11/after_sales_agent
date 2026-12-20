"""扩展表。旧订单库不用删表或改动原有列。"""

from datetime import datetime
from decimal import Decimal

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel

from app.models import OrderStatus, utc_now


class TicketDetail(SQLModel, table=True):
    """一张工单处理一条商品明细。工单号同时是审批图的 thread_id。"""

    __tablename__ = "ticket_details"
    ticket_id: int = Field(primary_key=True, foreign_key="after_sale_tickets.id")
    item_id: int = Field(index=True, foreign_key="order_items.id")
    original_status: OrderStatus
    pending_version: int
    request_digest: str = Field(max_length=64)
    review_reason: str = Field(max_length=80)
    trace_id: str = Field(max_length=40)
    reviewer: str | None = Field(default=None, max_length=48)
    review_trace_id: str | None = Field(default=None, max_length=40)


class OrderSignal(SQLModel, table=True):
    """由可信的风控数据源提供，买家不能通过申请参数传入。"""

    __tablename__ = "order_signals"
    order_id: int = Field(primary_key=True, foreign_key="orders.id")
    refund_only_rate: Decimal = Field(default=Decimal("0"), max_digits=6, decimal_places=5)
    abnormal_delivery: bool = False
    account_flagged: bool = False
    # 旧测试订单按满 300 减 50 识别。无门槛券可明确设为 False。
    bundle_coupon: bool | None = None


class Conversation(SQLModel, table=True):
    """同一个会话号可被不同用户使用，读写必须同时给出买家编号。"""

    __tablename__ = "sales_conversations"
    user_id: int = Field(primary_key=True, foreign_key="users.id")
    session_id: str = Field(primary_key=True, max_length=64)
    memory: dict = Field(sa_column=Column(JSON, nullable=False))
    updated_at: datetime = Field(default_factory=utc_now)


class BuyerMemory(SQLModel, table=True):
    """每个买家一行。只保存已核实的工单号和记住它的时间，不存历史结论。"""

    __tablename__ = "sales_buyer_memory"
    user_id: int = Field(primary_key=True, foreign_key="users.id")
    cross_session: bool = False
    generation: int = 0
    tickets: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))


class Settlement(SQLModel, table=True):
    """可信结算记录。仅供内部回执处理，买家和模型都不能写。"""

    __tablename__ = "sales_settlements"
    ticket_id: int = Field(primary_key=True, foreign_key="after_sale_tickets.id")
    reference: str = Field(max_length=80, unique=True)
    amount: Decimal = Field(max_digits=10, decimal_places=2)
    created_at: datetime = Field(default_factory=utc_now)
