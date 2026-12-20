"""Redis 把短时间内的重复请求挡在事务外，最终裁决仍由 MySQL 负责。"""

from contextlib import contextmanager
from hashlib import sha256
from time import monotonic, sleep
from uuid import uuid4

from redis import Redis, RedisError

from app.config import settings
from app.sales.contracts import Submit


def request_ids(uid: int, key: str, form: Submit) -> tuple[str, str]:
    # 用户间幂等键互不影响。重试时允许重开会话，但不能换订单、商品、类型或原因。
    business = form.model_dump_json(exclude={"session_id", "confirmed", "expected_version"})
    return (sha256(f"{uid}:{key}".encode()).hexdigest(), sha256(business.encode()).hexdigest())


redis_client = Redis.from_url(
    settings.redis_url, socket_connect_timeout=0.35, socket_timeout=0.45, decode_responses=True
)


def redis_key(digest: str) -> str:
    return "sales:submit:" + digest


# 锁过期后，慢请求不能覆盖其他请求接手的新锁。
FINISH = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
if ARGV[2] == 'done' then
  return redis.call('SET', KEYS[1], 'done', 'EX', 60)
end
return redis.call('DEL', KEYS[1])
"""


@contextmanager
def submit_guard(digest: str):
    name, owner = redis_key(digest), uuid4().hex
    until = monotonic() + 1.5
    acquired = False
    try:
        while monotonic() < until:
            acquired = bool(redis_client.set(name, owner, nx=True, ex=8))
            if acquired or redis_client.get(name) == "done":
                break
            sleep(0.02)
        mode = "lock" if acquired else "check_db"
    except RedisError:
        mode = "db_only"
    result = "release"
    try:
        yield mode
        result = "done"
    finally:
        if acquired:
            try:
                redis_client.eval(FINISH, 1, name, owner, result)
            except RedisError:
                pass  # 有过期时间。MySQL 已提交的结果不能被 Redis 故障改成失败。
