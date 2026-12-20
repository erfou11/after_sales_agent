"""HTTP 和内部服务共用的输入约束。这里没有身份、审批状态或退款金额字段。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from app.models import TicketType

SessionId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
OrderNo = Annotated[str, Field(pattern=r"^ORD-[A-Z0-9-]{1,55}$")]
Sku = Annotated[str, Field(min_length=1, max_length=150)]
RequestKey = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._-]{8,100}$")]


class SalesError(Exception):
    def __init__(self, message: str, code: int = 409):
        super().__init__(message)
        self.code = code


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    @field_validator("session_id", check_fields=False)
    @classmethod
    def normalize_session(cls, value: str) -> str:
        # 与 MySQL 默认大小写不敏感的会话主键保持一致。
        return value.lower()


class Chat(Input):
    session_id: SessionId
    query: str = Field(min_length=1, max_length=1024)
    order_no: OrderNo | None = None
    target_sku_name: Sku | None = None


class ForgetMemory(Input):
    confirmed: StrictBool

    @field_validator("confirmed")
    @classmethod
    def require_confirmation(cls, value: bool) -> bool:
        if not value:
            raise ValueError("请确认清空本账号的售后对话记忆")
        return value


class Submit(Input):
    session_id: SessionId
    order_no: OrderNo
    target_sku_name: Sku
    ticket_type: Literal[TicketType.REFUND_ONLY, TicketType.RETURN_REFUND]
    reason: str = Field(min_length=1, max_length=500)
    confirmed: StrictBool
    expected_version: int | None = Field(default=None, ge=1, strict=True)

    @field_validator("confirmed")
    @classmethod
    def require_confirmation(cls, value: bool) -> bool:
        if not value:
            raise ValueError("请先确认提交")
        return value


class Review(Input):
    approved: StrictBool
    note: str = Field(min_length=1, max_length=240)
