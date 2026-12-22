"""Run one isolated A2A diagnosis per queue lease. Start with python -m worker."""
import json
import subprocess
import sys
from threading import Event, Thread

from service_lab import HEARTBEAT, LEASE, QueueBusy, RedisQueue, redis_client


def diagnose(payload):
    from a2a_lab import parallel_investigation

    report = parallel_investigation(payload["log"], payload["trace"], "none")
    if report["status"] == "degraded":
        raise RuntimeError("expert_unavailable")
    return {"status": report["status"], "verdict": report["verdict"],
            "lines": [row["line"] for row in report["evidence"]]}


def isolated_diagnosis(payload, timeout):
    child = subprocess.run(
        [sys.executable, "-m", "worker", "--diagnose"],
        input=json.dumps(payload).encode(), capture_output=True, timeout=timeout, check=True,
    )
    return json.loads(child.stdout)


def run_once(queue, handler=isolated_diagnosis):
    from observability_lab import trace_step

    queue.db.set(HEARTBEAT, "1", ex=2 * LEASE)
    job = queue.claim()
    if not job:
        return False
    timeout = max(0.01, job["due"] - queue.clock() - 1)
    try:
        with trace_step("worker.triage", attempt=job["attempt"]):
            result = handler(job["input"], timeout)
    except (subprocess.TimeoutExpired, TimeoutError):
        queue.finish(job, error="execution_timeout")
    except Exception:
        # Child diagnostics can include request content. Never expose them in the API.
        queue.finish(job, error="diagnosis_failed")
    else:
        queue.finish(job, result=result)
    return True


def consume(client, stop):
    from redis.exceptions import RedisError

    queue = RedisQueue(client)
    while not stop.is_set():
        try:
            if not run_once(queue):
                stop.wait(0.25)
        except (RedisError, QueueBusy):
            print("Redis unavailable or queue busy, retrying", file=sys.stderr, flush=True)
            stop.wait(2)


def serve_demo():
    """Single-process API and worker for machines without a Redis server."""
    from fakeredis import FakeRedis
    import uvicorn
    from service_lab import create_app

    print("Demo mode: in-memory FakeRedis, no Redis server. Data expires on exit.", flush=True)
    with FakeRedis(decode_responses=True) as client:
        stop = Event()
        consumer = Thread(target=consume, args=(client, stop))
        consumer.start()
        try:
            uvicorn.run(create_app(client), host="127.0.0.1", port=8780, proxy_headers=False)
        finally:
            stop.set()
            consumer.join()


if __name__ == "__main__":
    if sys.argv[1:] == ["--diagnose"]:
        print(json.dumps(diagnose(json.load(sys.stdin.buffer))))
    elif sys.argv[1:] == ["--demo"]:
        serve_demo()
    elif sys.argv[1:]:
        raise SystemExit("Usage: python -m worker [--demo]")
    else:
        try:
            with redis_client() as db:
                consume(db, Event())
        except KeyboardInterrupt:
            pass
