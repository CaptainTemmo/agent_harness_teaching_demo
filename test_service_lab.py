"""Offline transitions, real A2A subprocess and optional FastAPI/Redis adapter tests."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import unittest
from unittest.mock import patch

import service_lab as service
import team
import worker


class LeaseTest(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(service.lease_experiment(4, 2, 10)["winner"], "A")
        self.assertEqual(service.lease_experiment(4, 4, 10)["winner"], "B")
        self.assertEqual(service.lease_experiment(4, 10, 10)["status"], "failed")
        with self.assertRaises(ValueError):
            service.lease_experiment(4, True, 10)

    def test_subprocess_uses_a2a_and_omits_wire_logs(self):
        result = worker.isolated_diagnosis({"log": team.SAMPLE_LOG, "trace": "ord-802"}, 14)
        self.assertEqual(result["lines"], [9])
        self.assertEqual(result["status"], "verified")
        self.assertNotIn("ord-801", str(result))
        self.assertNotIn("wire", result)


def installed(*names):
    return all(importlib.util.find_spec(name) for name in names)


@unittest.skipUnless(installed("redis", "fakeredis"), "optional Redis tests need redis and fakeredis")
class QueueTest(unittest.TestCase):
    def setUp(self):
        import fakeredis
        self.db = fakeredis.FakeRedis(decode_responses=True)
        self.addCleanup(self.db.close)
        self.now = 100
        self.queue = service.RedisQueue(self.db, clock=lambda: self.now)

    def submit(self, key="request-1"):
        return self.queue.submit(key, team.SAMPLE_LOG, "ord-801")

    def test_concurrent_deduplication_and_claim(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(lambda _: self.submit(), range(8)))
            jobs = list(pool.map(lambda _: self.queue.claim(), range(8)))
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(len([job for job in jobs if job]), 1)
        with self.assertRaises(service.Conflict):
            self.queue.submit("request-1", team.SAMPLE_LOG, "ord-802")

    def test_crash_and_late_publish(self):
        identity = self.submit()
        first = self.queue.claim()
        self.now += service.LEASE
        second = self.queue.claim()
        self.assertIsNone(self.queue.finish(first, result="late"))
        self.assertEqual(self.queue.read(identity)["status"], "running")
        self.queue.finish(second, result="current")
        self.assertEqual(self.queue.read(identity)["result"], "current")
        self.assertIsNone(self.queue.claim())
        self.assertEqual(self.submit(), identity)
        key = service.PREFIX + "job:" + identity
        self.assertGreater(self.db.ttl(key), 0)
        self.assertNotIn("input", json.loads(self.db.get(key)))
        self.assertEqual(self.db.zcard(service.DUE), 0)

    def test_deadline_during_queue_or_run(self):
        for claim in (False, True):
            identity = self.submit(str(claim))
            if claim:
                job = self.queue.claim()
            self.now += service.DEADLINE
            if claim:
                self.queue.finish(job, result="should not be published")
            status = self.queue.read(identity)
            self.assertEqual(status["error"], "deadline_exceeded")
            self.assertIsNone(status["result"])
            self.assertEqual(self.db.zcard(service.DUE), 0)

    def test_worker_success_and_failures(self):
        for idx, exc, expected in [(0, None, None), (1, TimeoutError, "execution_timeout"),
                                   (2, ValueError, "diagnosis_failed")]:
            identity = self.submit(str(idx))

            def stub(payload, timeout):
                if exc:
                    raise exc("private data")
                return {"lines": [5]}

            self.assertTrue(worker.run_once(self.queue, stub))
            status = self.queue.read(identity)
            self.assertEqual(status["error"], expected)
            self.assertNotIn("private data", str(status))
            self.assertEqual(status["status"], "failed" if exc else "completed")
        self.assertFalse(worker.run_once(self.queue, stub))

    @unittest.skipUnless(installed("fastapi", "httpx"), "optional FastAPI tests need fastapi and httpx")
    def test_api(self):
        from fastapi.testclient import TestClient
        payload = {"log": "ERROR trace_id=x token=supersecret", "trace": "x"}
        headers = {"Idempotency-Key": "test"}
        with TestClient(service.create_app(self.db), base_url="http://127.0.0.1:8780") as api:
            self.assertTrue(api.get("/health").json()["redis"])
            self.assertEqual(api.get("/health", headers={"Host": "invalid.test"}).status_code, 403)
            self.assertEqual(api.post("/jobs", headers={"Origin": "https://invalid.test"}).status_code, 403)
            self.assertEqual(api.post("/jobs", json=payload).status_code, 422)
            self.assertEqual(api.post("/jobs", json={"log": "x" * 34000}).status_code, 413)
            self.assertEqual(api.get("/jobs/bad-id").status_code, 404)
            created = api.post("/jobs", headers=headers, json=payload)
            self.assertEqual(created.status_code, 202)
            url = created.headers["Location"]
            self.assertEqual(created.json(), api.post("/jobs", headers=headers, json=payload).json())
            self.assertEqual(api.post("/jobs", headers=headers, json={**payload, "trace": "y"}).status_code, 409)
            queued = api.get(url)
            self.assertEqual(queued.json()["status"], "queued")
            self.assertNotIn("input", queued.json())
            self.assertNotIn("supersecret", str(self.db.get(service.PREFIX + "job:" + created.json()["id"])))
            self.assertTrue(worker.run_once(service.RedisQueue(self.db)))
            self.assertEqual(api.get(url).json()["result"]["lines"], [1])
            self.assertTrue(api.get("/health").json()["worker_seen"])
            with patch.object(service, "CAPACITY", 0):
                response = api.post("/jobs", headers={"Idempotency-Key": "other"}, json=payload)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["Retry-After"], "2")
