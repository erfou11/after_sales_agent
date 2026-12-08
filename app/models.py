from enum import Enum
from sqlmodel import SQLModel,Field
from typing import Optional
from datetime import datetime,timezone
from decimal import Decimal
from sqlalchemy import Column,Text,Index
def utc_now():
      return datetime.now(timezone.utc)
# TODO（红线项：必须你亲手敲通 5 张核心业务表、状态枚举与联合索引）
# 面试必追问：1) 订单和工单表建了什么索引？为什么？ 2) 为什么订单表要有 version 字段？
#
# 建议用 SQLModel（table=True）+ sqlalchemy.Index 定义 __table_args__：
#
# 1. 枚举（继承 str, Enum）：
#    - VipLevel: NORMAL / PLUS / BLACK
#    - ProductCategory: FRESH（生鲜）/ ELECTRONICS（3C）/ APPAREL（服饰）
#    - OrderStatus: PAID / SHIPPED / DELIVERED / AFTER_SALE_PENDING / REFUNDED / CLOSED
#    - TicketType: REFUND_ONLY / RETURN_REFUND / PRICE_PROTECT
#    - TicketStatus: PENDING_APPROVAL / APPROVED / REJECTED / COMPLETED / ESCALATED_HUMAN
class VipLevel(str, Enum):
    NORMAL = "NORMAL"
    PLUS = "PLUS"
    BLACK = "BLACK"
class ProductCategory(str, Enum):
    FRESH = "FRESH"
    ELECTRONICS = "ELECTRONICS"
    APPAREL = "APPAREL"
class OrderStatus(str, Enum):
    PAID = "PAID"
    SHIPPED = "SHIPPED"
    DELIVERED = "DELIVERED"
    AFTER_SALE_PENDING = "AFTER_SALE_PENDING"
    REFUNDED = "REFUNDED"
    CLOSED = "CLOSED"
class TicketType(str, Enum):
    REFUND_ONLY = "REFUND_ONLY"
    RETURN_REFUND = "RETURN_REFUND"
    PRICE_PROTECT = "PRICE_PROTECT" 
class TicketStatus(str, Enum):
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    COMPLETED = "COMPLETED"
    ESCALATED_HUMAN = "ESCALATED_HUMAN"
class ItemStatus(str,Enum):
    NORMAL="NORMAL"
    REFUNDED="REFUNDED"
# 2. 五张表：
#    - User（表名 users）：
#        id, username(unique), vip_level, created_at
class User(SQLModel, table=True):
    __tablename__="users"
    id: int |None = Field(primary_key=True, default=None)
    username: str = Field(unique=True, index=True)
    vip_level: VipLevel = Field(default=VipLevel.NORMAL)
    created_at: datetime = Field(default_factory=utc_now, nullable=False)


#    - Order（表名 orders）：
#        id, order_no(unique, index), user_id(foreign_key="users.id"),
#        category, total_amount(Decimal), discount_amount(Decimal), paid_amount(Decimal),
#        status, delivered_at(Optional[datetime]),
#        version(int, default=1  <-- 乐观锁核心字段！),
#        created_at, updated_at
#        联合索引：idx_orders_user_status(user_id, status)


class Order(SQLModel, table=True):
    """总订单,只存总账"""
    __tablename__ = "orders"
    __table_args__ = (Index("idx_orders_user_status", "user_id", "status"),)
    id : int | None = Field(primary_key=True, default=None)
    order_no : str = Field(unique=True, index=True)
    user_id : int = Field(foreign_key="users.id")
    category : ProductCategory
    total_amount : Decimal = Field(default=Decimal("0.00"),max_digits=10,decimal_places=2)
    discount_amount : Decimal = Field(default=Decimal("0.00"),max_digits=10,decimal_places=2)
    paid_amount : Decimal = Field(default=Decimal("0.00"),max_digits=10,decimal_places=2)
    status : OrderStatus = Field(default=OrderStatus.PAID)
    delivered_at : Optional[datetime] = None
    version : int = Field(default=1, nullable=False)
    created_at : datetime = Field(default_factory=utc_now, nullable=False)
    updated_at : datetime = Field(default_factory=utc_now, nullable=False)

    




#    - OrderItem（表名 order_items，支撑“凑单满减退单件”确定性算账）：
#        id, order_id(foreign_key="orders.id", index), sku_name, category,
#        unit_price(Decimal), quantity(int), item_status(str, default="NORMAL")

class OrderItem(SQLModel,table=True):
    """总账下的具体的一种商品,具体到商品的价格数量状态,通过order_id相同和别的商品组成一个商品清单"""
    __tablename__="order_items"
    id:Optional[int]=Field(primary_key=True,default=None)
    order_id:int=Field(foreign_key="orders.id",index=True)
    sku_name:str
    category:ProductCategory=Field(default=ProductCategory.ELECTRONICS)
    unit_price:Decimal=Field(default=Decimal("0.00"),max_digits=10,decimal_places=2)
    quantity:int=Field(default=1)
    item_status:ItemStatus=Field(default=ItemStatus.NORMAL)

#    - AfterSaleTicket（表名 after_sale_tickets）：
#        id, ticket_no(unique), order_id(foreign_key="orders.id"), user_id(foreign_key="users.id"),
#        idempotency_key(unique  <-- 配合 Redis SET NX EX 的数据库最后一道防重保险！),
#        ticket_type, reason, requested_amount(Decimal), approved_amount(Optional[Decimal]),
#        status, approver_note(Optional[str]), created_at, updated_at
#        联合索引：idx_tickets_order_status(order_id, status) + idx_tickets_user_created(user_id, created_at)
class AfterSaleTicket(SQLModel,table=True):
    """"""
    __tablename__="after_sale_tickets"
    __table_args__=(Index("idx_tickets_order_status","order_id","status"),
                    Index("idx_tickets_user_create","user_id","created_at"),)

    id:Optional[int]=Field(default=None,primary_key=True)
    ticket_no:str=Field(unique=True,max_length=64)
    order_id:int=Field(foreign_key="orders.id")
    user_id:int=Field(foreign_key="users.id")
    idempotency_key:str=Field(unique=True,max_length=128)
    ticket_type:TicketType=Field(default=TicketType.RETURN_REFUND)
    reason:str=Field(default="", sa_column=Column(Text))
    requested_amount:Decimal=Field(default=Decimal("0.00"),decimal_places=2,max_digits=10)
    approved_amount:Optional[Decimal]=Field(default=None,decimal_places=2,max_digits=10)
    status:TicketStatus=Field(default=TicketStatus.PENDING_APPROVAL)
    approved_note:Optional[str]=Field(default=None)
    created_at:datetime=Field(default_factory=utc_now)
    updated_at:datetime=Field(default_factory=utc_now)



#    - AgentTrace（表名 agent_traces，W4 链路追踪与 50 场景评测审计）：
#        id, trace_id(unique), session_id, user_id, user_query, route_intent,
#        tool_calls_json(Text), final_answer(Text), status, total_tokens(int), latency_ms(int), created_at
#        联合索引：idx_traces_session_created(session_id, created_at)
class AgentTrace(SQLModel,table=True):
    """"""
    __tablename__="agent_traces"
    __table_args__=(Index("idx_trace_session_create","session_id","created_at"),)
    
    id:Optional[int]=Field(primary_key=True,default=None)
    trace_id:str=Field(unique=True)
    session_id:str
    user_id:int=Field(foreign_key="users.id")
    status:str=Field(default="SUCCESS",max_length=32)
    user_query:str=Field(default="")
    route_intent:str=Field(default="")
    tool_calls_json:str=Field(sa_column=Column(Text),default="[]")
    final_answer:str=Field(sa_column=Column(Text),default="")
    total_tokens:int=Field(default=0)
    latency_ms:int|None=Field(default=None)
    created_at:datetime=Field(default_factory=utc_now)
    
