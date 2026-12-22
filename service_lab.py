"""A bounded Redis work queue plus a dependency-free lease experiment."""
from hashlib import sha256
import json
import os
import re
import time
from uuid import uuid4

import a2a_peer
from registry import lesson


PREFIX = "harness:v1:"
DUE = PREFIX + "due"
HEARTBEAT = PREFIX + "worker"
RETENTION = 3600
LEASE = 15
DEADLINE = 45
CAPACITY = 128


def advance(job, now, action, *, attempt=None, result=None, error=None, lease=LEASE):
    """Pure transition shared by the Redis queue and the offline lesson."""
    if job["status"] not in ("queued", "running"):
        return job
    if now >= job["deadline"]:
        error = "deadline_exceeded"
    elif action == "claim" and now >= job["due"]:
        return {**job, "status": "running", "attempt": job["attempt"] + 1,
                "due": min(now + lease, job["deadline"])}
    elif (action != "finish" or job["status"] != "running"
          or job["attempt"] != attempt or now >= job["due"]):
        return job
    # Drop the source log when publishing a terminal state.
    final = {key: value for key, value in job.items() if key not in ("input", "due")}
    return {**final, "status": "failed" if error else "completed",
            "error": error, "result": None if error else result}


@lesson(
    "redis-queue", "platform", "异步队列与任务租约", "FastAPI · Redis · Worker Leases",
    "API 将任务写入 Redis，worker 领取后获得有限时长的租约。若进程崩溃，其他 worker 可在租约到期后接手。"
    "本课用本地逻辑时钟运行真实队列的状态转移函数，无需连接 Redis。服务部署见 SERVICE.md。",
    "任务重复执行时，如何防止旧 worker 覆盖新结果？",
    "入队时用幂等键和请求摘要合并重试。领取时增加 attempt，将下次可领取时间推迟到租约到期。"
    "提交时核对当前 attempt 和有效期，通过 Redis WATCH 与事务提交状态和队列变动。"
    "这只能限制结果发布，外部支付或写库还需要独立的幂等控制。任务总截止时间限制重试，保留期决定多久后清理结果。",
    "A 在第 0 秒领取，B 在 retry_at 秒尝试接手，接着 A 尝试回写。观察谁有发布权。"
    "把 retry_at 改为 2，此时 A 的租约依然有效。再改为 10，任务超过总时限，两者都无法提交。",
    {"lease": 4, "retry_at": 5, "deadline": 10},
    check=lambda r: r["attempts"] == 2 and r["winner"] == "B" and r["status"] == "completed",
)
def lease_experiment(lease, retry_at, deadline):
    if any(type(n) is not int or not 1 <= n <= 60 for n in (lease, retry_at, deadline)):
        raise ValueError("时长需为 1 到 60 秒之间的整数")
    job = {"status": "queued", "attempt": 0, "due": 0, "deadline": deadline}
    first = advance(job, 0, "claim", lease=lease)
    retry = advance(first, retry_at, "claim", lease=lease)
    late = advance(retry, retry_at, "finish", attempt=1, result="A")
    final = advance(late, retry_at, "finish", attempt=2, result="B")
    return {"backend": "本地逻辑时钟，未连接 Redis", "attempts": final["attempt"],
            "winner": final["result"], "status": final["status"],
            "steps": {"A 领取": first, "B 尝试领取": retry, "A 尝试回写": late, "最终": final}}


class Conflict(Exception):
    """An idempotency key was reused with a different payload."""


class QueueBusy(Exception):
    """Admission limit or optimistic retry budget exhausted."""


def redis_client():
    from redis import Redis

    return Redis.from_url(os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
                          decode_responses=True, socket_timeout=2, socket_connect_timeout=2)


class RedisQueue:
    """Each sorted-set member is a job ID scored by its next eligible claim time."""

    def __init__(self, client, clock=time.time):
        self.db = client
        self.clock = clock

    def _atomic(self, keys, operation):
        from redis.exceptions import WatchError

        for _ in range(16):
            with self.db.pipeline() as pipe:
                try:
                    pipe.watch(*keys)
                    return operation(pipe)
                except WatchError:
                    continue
        raise QueueBusy()

    def submit(self, key, log, trace):
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", key):
            raise ValueError("幂等键需为 1 到 96 个英文字母、数字、点、下划线或短横线")
        a2a_peer.check_trace(trace)
        payload = {"log": a2a_peer.clean_log(log), "trace": trace}
        digest = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        idem = PREFIX + "idem:" + sha256(key.encode()).hexdigest()

        def create(pipe):
            previous = pipe.get(idem)
            if previous:
                record = json.loads(previous)
                if record["digest"] != digest:
                    raise Conflict()
                return record["id"]
            if pipe.zcard(DUE) >= CAPACITY:
                raise QueueBusy()
            now = self.clock()
            identity = uuid4().hex
            job = {"id": identity, "status": "queued", "attempt": 0, "due": now,
                   "deadline": now + DEADLINE, "input": payload}
            pipe.multi()
            pipe.set(idem, json.dumps({"id": identity, "digest": digest}), ex=RETENTION)
            pipe.set(PREFIX + "job:" + identity, json.dumps(job), ex=RETENTION)
            pipe.zadd(DUE, {identity: now})
            pipe.expire(DUE, RETENTION)
            pipe.execute()
            return identity

        return self._atomic([idem, DUE], create)

    def _update(self, identity, action, **kwargs):
        key = PREFIX + "job:" + identity

        def update(pipe):
            raw = pipe.get(key)
            if not raw:
                if action == "claim":
                    pipe.multi()
                    pipe.zrem(DUE, identity)
                    pipe.execute()
                return None
            current = json.loads(raw)
            job = advance(current, self.clock(), action, **kwargs)
            if job is current:
                return current if action == "read" else None
            pipe.multi()
            pipe.set(key, json.dumps(job), keepttl=True)
            if job["status"] == "running":
                pipe.zadd(DUE, {identity: job["due"]})
            else:
                pipe.zrem(DUE, identity)
            pipe.execute()
            return job

        return self._atomic([key], update)

    def claim(self):
        due = self.db.zrangebyscore(DUE, "-inf", self.clock(), start=0, num=1)
        if due:
            job = self._update(due[0], "claim")
            if job and job["status"] == "running":
                return job
        return None

    def read(self, identity):
        job = self._update(identity, "read")
        if job:
            return {key: value for key, value in job.items() if key not in ("input", "due")}
        return None

    def finish(self, job, *, result=None, error=None):
        return self._update(job["id"], "finish", attempt=job["attempt"], result=result, error=error)


def create_app(client=None):
    """uvicorn service_lab:create_app --factory --host 127.0.0.1 --port 8780"""
    from contextlib import asynccontextmanager
    from fastapi import FastAPI, Header, HTTPException, Request, Response
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, ConfigDict
    from redis.exceptions import RedisError

    class JobInput(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        log: str
        trace: str

    db = redis_client() if client is None else client
    queue = RedisQueue(db)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if client is None:
                db.close()

    app = FastAPI(title="Harness Lab · Redis Queue", lifespan=lifespan,
                  docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        headers = request.headers
        host = headers.get("host", "")
        if (not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", host)
                or headers.get("origin") not in (None, "http://" + host)):
            return JSONResponse({"detail": "仅支持本机同源请求"}, status_code=403)
        if request.method == "POST":
            if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                return JSONResponse({"detail": "需要 JSON"}, status_code=415)
            size = headers.get("content-length", "")
            if "transfer-encoding" in headers or not re.fullmatch(r"[0-9]{1,5}", size) or not 0 < int(size) <= 32768:
                return JSONResponse({"detail": "请求为空或超过 32 KiB"}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "请检查 Idempotency-Key 与 log、trace 字段"}, status_code=422)

    @app.exception_handler(RedisError)
    @app.exception_handler(QueueBusy)
    async def unavailable(request, exc):
        return JSONResponse({"detail": "队列繁忙或不可用，请稍后用相同幂等键重试"},
                            status_code=503, headers={"Retry-After": "2"})

    @app.get("/health")
    def health():
        return {"backend": type(db).__name__, "redis": bool(db.ping()), "worker_seen": bool(db.exists(HEARTBEAT)),
                "outstanding": db.zcard(DUE)}

    @app.post("/jobs", status_code=202)
    def submit(data: JobInput, response: Response, idempotency_key: str = Header()):
        try:
            identity = queue.submit(idempotency_key, data.log, data.trace)
        except Conflict:
            raise HTTPException(409, "该幂等键已用于其他输入") from None
        except ValueError:
            raise HTTPException(422, "请检查幂等键、日志长度和请求标识") from None
        response.headers["Location"] = "/jobs/" + identity
        return {"id": identity}

    @app.get("/jobs/{identity}")
    def status(identity: str):
        job = queue.read(identity) if re.fullmatch(r"[0-9a-f]{32}", identity) else None
        if not job:
            raise HTTPException(404, "任务不存在或已过期")
        return job

    return app
