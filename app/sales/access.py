"""练习环境用随机 Bearer 凭据替代登录。接入现有登录系统时可只换这两个依赖。"""

import hmac
import json
from hashlib import sha256
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session

from app.config import settings
from app.db import engine
from app.models import User

bearer = HTTPBearer(auto_error=False)


def principals() -> dict:
    raw = json.loads(settings.sales_access.get_secret_value())
    if not isinstance(raw, dict) or any(
        not token.isascii()
        or len(token) < 24
        or not (role == "reviewer" or (type(role) is int and role > 0))
        for token, role in raw.items()
    ):
        raise RuntimeError("请检查售后身份配置")
    return raw


def identify(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
    if auth and auth.credentials.isascii():
        for token, role in principals().items():
            if hmac.compare_digest(token, auth.credentials):
                return role, sha256(token.encode()).hexdigest()[:16]
    raise HTTPException(401, "请先登录", headers={"WWW-Authenticate": "Bearer"})


def buyer(account=Depends(identify)) -> int:
    uid, _ = account
    if type(uid) is not int:
        raise HTTPException(403, "该入口仅供买家使用")
    with Session(engine) as db:
        if not db.get(User, uid):
            raise HTTPException(401, "买家身份无效")
    return uid


def reviewer(account=Depends(identify)) -> str:
    role, identifier = account
    if role != "reviewer":
        raise HTTPException(403, "仅授权客服可审批")
    return "staff-" + identifier
