"""Recoverable stage runner. The filesystem is the handoff and commit boundary."""
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import threading
import time
import uuid

import models
import team
from observability_lab import trace_step
from file_ops import retry_busy

ACTIVE = {"running", "pausing", "waiting_network"}
ARTIFACTS = [team.Sandbox.outputs[role] for role, _ in team.STAGES]


def durable_write(path, text):
    partial = path.with_suffix(".pending")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    retry_busy(os.replace, partial, path)


def valid_evidence(record):
    if (not isinstance(record, dict) or type(record.get("lines")) is not int
            or not isinstance(record.get("samples"), list)
            or not isinstance(record.get("counts"), dict)):
        return False
    for row in record["samples"]:
        if (not isinstance(row, dict) or row.get("kind") not in team.SIGNALS
                or type(row.get("line")) is not int or not 1 <= row["line"] <= record["lines"]
                or not all(isinstance(row.get(key), str) for key in ("text", "trace"))):
            return False
    return True


def valid_hypothesis(record, samples):
    if (not isinstance(record, dict) or not isinstance(record.get("lines"), list)
            or not isinstance(record.get("trace"), str)):
        return False
    if not samples:
        return record.get("focus") == "证据不足" and not record["lines"]
    selected = record["lines"]
    primary = record.get("primary")
    return (all(type(line) is int and line in samples for line in selected)
            and type(primary) is int and primary in selected
            and record.get("focus") == samples[primary]["kind"]
            and record["trace"] == samples[primary]["trace"])


def checked_path(root, name):
    path = root.resolve() / name
    if path.is_symlink() or path.parent.resolve() != path.parent:
        raise PermissionError("拒绝重定向任务文件")
    return path


def committed(root, digests=None):
    """Only a contiguous, valid prefix can be reused after a crash."""
    digests = digests or {}
    completed = []
    samples = {}
    for name in ARTIFACTS:
        artifact = checked_path(root, name)
        if not artifact.is_file():
            break
        data = artifact.read_bytes()
        if name in digests and sha256(data).hexdigest() != digests[name]:
            break
        try:
            text = data.decode("utf-8")
            if name == team.EVIDENCE:
                record = json.loads(text)
                if not valid_evidence(record):
                    break
                samples = {row["line"]: row for row in record["samples"]}
            elif name == team.HYPOTHESIS:
                if not valid_hypothesis(json.loads(text), samples):
                    break
            elif not text.startswith(("优先排查：", "证据不足：")):
                break
        except (ValueError, TypeError, RecursionError):
            break
        completed.append(name)
    return completed


class Job:
    def __init__(self, folder, state, pace):
        self.root = folder
        self.state = state
        self.pace = pace
        self.lock = threading.RLock()
        self.wake = threading.Event()

    def save(self):
        durable_write(self.root / "state.json", json.dumps(self.state, ensure_ascii=False))

    def note(self, message):
        self.emit({"role": "Harness", "message": message})

    def emit(self, event):
        with self.lock:
            if event.get("file") in ARTIFACTS:
                name = event["file"]
                data = checked_path(self.root, name).read_bytes()
                self.state.setdefault("digests", {})[name] = sha256(data).hexdigest()
            self.state["events"] = (self.state["events"] + [event])[-60:]
            self.save()

    def snapshot(self):
        with self.lock:
            data = self.state.copy()
            data["files"] = {name: checked_path(self.root, name).read_text(encoding="utf-8")
                             for name in ARTIFACTS[:data["stage"]]}
            return data

    def finish(self):
        self.state.update(status="completed", retry_at=None)
        self.save()
        retry_busy(checked_path(self.root, team.SOURCE).unlink, missing_ok=True)

    def reconcile(self):
        """Keep verified handoffs. Never replay from missing or modified input."""
        digests = self.state.setdefault("digests", {})
        files = committed(self.root, digests)
        old_stage = self.state["stage"]
        self.state.update(stage=len(files), retry_at=None)
        remaining = ARTIFACTS[len(files):]
        self.state["events"] = [event for event in self.state["events"]
                                if event.get("file") not in remaining]
        for index, name in enumerate(files):
            if name not in digests:
                digests[name] = sha256(checked_path(self.root, name).read_bytes()).hexdigest()
            if index >= old_stage:
                if self.state["online"]:
                    self.state["mode"] = "mixed"
                if not any(event.get("file") == name for event in self.state["events"]):
                    self.emit({"role": team.STAGES[index][0], "file": name,
                               "message": "恢复时已确认交接文件发布，跳过重复执行"})
        if not remaining:
            self.finish()
            return False
        source = checked_path(self.root, team.SOURCE)
        if (not source.is_file() or (self.state.get("input_digest")
                and sha256(source.read_bytes()).hexdigest() != self.state["input_digest"])):
            self.state["status"] = "unrecoverable"
            self.note("原始日志缺失或已改变，保留已验证的交接文件。请用原始日志新建任务。")
            return False
        # Preserve the invalid file and all derived outputs for inspection.
        quarantine = self.root / (".quarantine-" + uuid.uuid4().hex)
        for name in remaining:
            path = checked_path(self.root, name)
            if path.is_file():
                quarantine.mkdir(exist_ok=True)
                retry_busy(os.replace, path, quarantine / path.name)
            digests.pop(name, None)
        if quarantine.exists() or len(files) < old_stage:
            self.note(f"交接不完整，保留有效进度 {len(files)}/3，已隔离失效产物")
        return True

    def recover(self):
        with self.lock:
            previous = self.state["status"]
            if not self.reconcile():
                return
            if previous in ("paused", "pausing"):
                self.state["status"] = "paused"
                self.note("保留手动暂停，等待继续")
            elif previous == "failed":
                self.note("保留失败现场，可手动重试")
            elif self.state["online"]:
                self.state["status"] = "needs_key"
                self.note("服务已重启，请重新设置 Key 后继续")
            else:
                self.state["status"] = "queued"
                self.note("检测到上次进程中断，已对账并自动恢复")
                self.start("")

    def start(self, key):
        with self.lock:
            if self.state["status"] in ACTIVE | {"completed"}:
                return
            if self.state["status"] == "unrecoverable":
                raise ValueError("无法从当前文件恢复，请用原始日志新建任务")
            if self.state["status"] != "queued" and not self.reconcile():
                return
            if self.state["online"] and not key:
                raise ValueError("该任务使用智谱模型，请先在模型设置中输入 API Key")
            ask = models.make_router(key, self.state["models"], self.emit) if self.state["online"] else None
            self.wake.clear()
            self.state.update(status="running", retry_at=None)
            self.note(f"从第 {self.state['stage'] + 1} 个角色开始执行")
            threading.Thread(target=self.work, args=(ask,), daemon=True).start()

    def pause(self):
        with self.lock:
            if self.state["status"] in ("running", "waiting_network"):
                self.state["status"] = "pausing"
                self.note("已请求暂停，等待当前动作到达安全点")
                self.wake.set()

    def at_pause(self):
        if self.state["status"] == "pausing":
            self.state.update(status="paused", retry_at=None)
            self.note("已暂停，交接文件和下一步已保存")
            return True
        return False

    def work(self, ask):
        with trace_step("team.run") as meta:
            self._work(ask)
            meta["job.status"] = self.state["status"]

    def _work(self, ask):
        failures = 0
        try:
            while True:
                with self.lock:
                    if self.at_pause():
                        return
                    stage = self.state["stage"]
                    self.state.update(status="running", retry_at=None)
                    self.note(f"即将执行{team.STAGES[stage][0]}，已提交 {stage}/3")
                self.wake.wait(self.pace)
                with self.lock:
                    if self.at_pause():
                        return
                try:
                    with self.lock:
                        if self.state["simulate"] and stage == 1:
                            self.state["simulate"] = False
                            self.note("教学演练：模拟一次断网")
                            raise team.NetworkInterrupted()
                    with trace_step("team.stage", stage=stage):
                        used = team.run_stage(self.root, stage, ask, self.emit)
                except team.NetworkInterrupted:
                    with self.lock:
                        if self.at_pause():
                            return
                        wait = min(30, 2 ** min(failures + 1, 5)) * random.uniform(.8, 1)
                        failures += 1
                        self.state.update(status="waiting_network", retry_at=time.time() + wait)
                        self.note(f"网络中断，约 {wait:.1f} 秒后自动重试当前角色（第 {failures} 次）")
                    self.wake.wait(wait)
                    continue
                failures = 0
                with self.lock:
                    if self.state["online"] and not used:
                        self.state["mode"] = "mixed"
                    self.state["stage"] = stage + 1
                    if self.state["stage"] == len(ARTIFACTS):
                        self.finish()
                        return
                    self.save()
        except Exception:
            with self.lock:
                self.state.update(status="failed", retry_at=None)
                self.note("执行中断，请检查日志与本地文件后重试")


class JobStore:
    def __init__(self, root: Path, pace=1.3):
        self.root = root
        self.pace = pace
        self.lock = threading.RLock()
        self.jobs = {}
        root.mkdir(exist_ok=True, parents=True)
        for filename in root.glob("*/state.json"):
            try:
                state = json.loads(filename.read_text(encoding="utf-8"))
                if filename.parent.name != state["id"] or filename.parent.is_symlink():
                    continue
                job = Job(filename.parent, state, pace)
                job.recover()
                self.jobs[state["id"]] = job
            except (ValueError, OSError, KeyError, TypeError, IndexError):
                print(f"无法读取任务 {filename.parent.name}，请检查本地交接文件", flush=True)

    def list(self):
        with self.lock:
            rows = [{key: job.state[key] for key in ("id", "created", "stage", "status", "online")}
                    for job in self.jobs.values()]
            return sorted(rows, key=lambda row: row["created"], reverse=True)

    def create(self, data):
        log = data.get("log")
        if not isinstance(log, str) or not log.strip() or len(log.encode()) > 12 * 1024 * 1024:
            raise ValueError("请输入非空日志，最大 12 MiB")
        key = data.get("key")
        order = data.get("models", list(models.MODELS))
        if key:
            models.make_router(key, order, lambda event: None)
        else:
            order = list(models.MODELS)
        with self.lock:
            self.check_capacity()
            ident = uuid.uuid4().hex
            folder = self.root / ident
            (folder / "input").mkdir(parents=True)
            durable_write(folder / team.SOURCE, log)
            state = dict(id=ident, created=time.time(), stage=0, status="queued",
                         input_digest=sha256(log.encode("utf-8")).hexdigest(), digests={},
                         online=bool(key), models=order, mode="online" if key else "offline",
                         events=[], retry_at=None, simulate=bool(data.get("simulate")))
            job = Job(folder, state, self.pace)
            job.note("沙箱已创建，日志保存为 input/application.log")
            self.jobs[ident] = job
            job.start(key)
            return job.snapshot()

    def check_capacity(self):
        if sum(job.state["status"] in ACTIVE for job in self.jobs.values()) >= 3:
            raise ValueError("已有三个任务运行，请先暂停或等待其他任务完成")

    def command(self, data):
        with self.lock:
            job = self.jobs.get(data.get("id"))
            if not job:
                raise ValueError("未找到该任务")
            action = data.get("action")
            with job.lock:
                if action == "pause":
                    job.pause()
                elif action == "resume":
                    if job.state["status"] not in ACTIVE | {"completed"}:
                        self.check_capacity()
                        job.start(data.get("key"))
                elif action == "delete":
                    if job.state["status"] in ACTIVE:
                        raise ValueError("请先暂停任务")
                    shutil.rmtree(job.root)
                    del self.jobs[job.state["id"]]
                    return {"deleted": True}
                elif action != "status":
                    raise ValueError("未知任务操作")
                return job.snapshot()
