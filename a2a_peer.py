"""A local, blocking subset of A2A 1.0 JSON-RPC. No model key or external network."""
import argparse
from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from threading import Lock, Thread
from uuid import uuid4

import team


CARD = "/.well-known/agent-card.json"
RPC = "/a2a"
SKILLS = {
    "signals": ("异常信号专家", "按日志原始行号标注异常。输入 JSON 对象 {log}。"),
    "timeline": ("请求时间线专家", "按请求标识提取行号。输入 {log, trace}，缺少 trace 时可再发送 {trace}。"),
}
WAITING = "TASK_STATE_INPUT_REQUIRED"
DONE = "TASK_STATE_COMPLETED"
CANCELED = "TASK_STATE_CANCELED"


def agent_card(port, skill):
    name, description = SKILLS[skill]
    return {
        "name": name, "description": description, "version": "1.0.0",
        "supportedInterfaces": [{"url": f"http://127.0.0.1:{port}{RPC}",
                                 "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
        "capabilities": {"streaming": False, "pushNotifications": False},
        "defaultInputModes": ["application/json"], "defaultOutputModes": ["application/json"],
        "skills": [{"id": skill, "name": name, "description": description, "tags": ["logs", skill]}],
    }


def clean_log(log):
    if not isinstance(log, str) or not log.strip() or len(log.encode()) > 8192:
        raise ValueError("请输入非空日志，UTF-8 最多 8192 字节")
    rows = log.splitlines()
    if len(rows) > 80 or any(len(line) > 500 for line in rows):
        raise ValueError("日志最多 80 行，每行最多 500 字符")
    cleaned = [team.redact(line) for line in rows]
    result = "\n".join(cleaned)
    if len(result.encode()) > 8192 or any(len(line) > 500 for line in cleaned):
        raise ValueError("脱敏后超过日志长度上限，请缩短日志")
    return result


def check_trace(trace):
    if not isinstance(trace, str) or not re.fullmatch(r"[\w.-]{1,80}", trace):
        raise ValueError("trace 需为 1–80 个字母、数字、下划线、点或短横线")


def trace_matches(line, trace):
    # Match complete fields. Ambiguous records are left out of the evidence.
    values = re.findall(
        r"""(?:^|[\s,{;\[])\s*["']?(?:trace|request)[_-]?id["']?\s*[:=]\s*["']?([\w.-]+)["']?(?=$|[\s,;}\]])""",
        line, re.I,
    )
    return set(values) == {trace}


def investigate(skill, log, trace):
    if skill == "timeline":
        lines = [i for i, line in enumerate(log.split("\n"), 1) if trace_matches(line, trace)]
        return {"trace": trace, "lines": lines}

    hits = []
    for i, line in enumerate(log.split("\n"), 1):
        for kind, pattern in team.PATTERNS.items():
            if pattern.search(line):
                hits.append({"line": i, "kind": kind})
                break
    return {"hits": hits}


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def identifier(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError("标识符需为非空短字符串")
    return value


def parse_message(message):
    if not isinstance(message, dict) or message.get("role") != "ROLE_USER":
        raise ValueError("需要 ROLE_USER 消息")
    identifier(message.get("messageId"))
    for field in ("taskId", "contextId"):
        if field in message:
            identifier(message[field])
    parts = message.get("parts")
    if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict):
        raise ValueError("需要一个 data Part")
    part = parts[0]
    if part.keys() & {"text", "raw", "url"} or part.get("mediaType", "application/json") != "application/json":
        raise RpcError(-32005, "本实验只接收 application/json 数据")
    data = part.get("data")
    if not isinstance(data, dict):
        raise ValueError("parts[0].data 应为对象")
    return data


class TaskBook:
    """Single-user lab. The lock covers lookup, transition and replay bookkeeping."""

    def __init__(self, skill):
        self.skill = skill
        self.tasks = OrderedDict()
        self.pending = {}
        self.seen = {}
        self.lock = Lock()

    def lookup(self, task_id):
        if identifier(task_id) not in self.tasks:
            raise RpcError(-32001, "找不到该任务")
        return self.tasks[task_id]

    def send(self, message):
        data = parse_message(message)
        mid = message["messageId"]
        fingerprint = sha256(json.dumps(message, sort_keys=True).encode()).digest()
        if mid in self.seen:
            task_id, previous = self.seen[mid]
            if previous != fingerprint:
                raise ValueError("同一 messageId 不可换用其他内容")
            return self.lookup(task_id)

        trace = data.get("trace")
        if "trace" in data:
            check_trace(trace)
        if "taskId" in message:
            task_id = message["taskId"]
            task = self.lookup(task_id)
            context = task["contextId"]
            if message.get("contextId", context) != context:
                raise ValueError("taskId 与 contextId 不匹配")
            if task["status"]["state"] != WAITING:
                raise RpcError(-32004, "终态任务不能追加消息")
            if data.keys() != {"trace"}:
                raise ValueError("补充消息只需提供 trace")
            log = self.pending.pop(task_id)
        else:
            log = clean_log(data.get("log"))
            task_id = str(uuid4())
            context = message.get("contextId") or str(uuid4())
            if len(self.tasks) >= 64:
                oldest, _ = self.tasks.popitem(last=False)
                self.pending.pop(oldest, None)
                self.seen = {key: pair for key, pair in self.seen.items() if pair[0] != oldest}

        task = {"id": task_id, "contextId": context}
        if self.skill == "timeline" and trace is None:
            self.pending[task_id] = log
            task["status"] = {"state": WAITING, "message": {
                "messageId": str(uuid4()), "role": "ROLE_AGENT", "taskId": task_id,
                "contextId": context, "parts": [{"text": "请补充要追踪的 trace 字段。"}]}}
        else:
            result = investigate(self.skill, log, trace)
            task["status"] = {"state": DONE}
            task["artifacts"] = [{"artifactId": str(uuid4()), "name": self.skill,
                                  "parts": [{"data": result, "mediaType": "application/json"}]}]
        self.seen[mid] = (task_id, fingerprint)
        self.tasks[task_id] = task
        return task

    def dispatch(self, method, params):
        if not isinstance(params, dict):
            raise ValueError("params 应为对象")
        with self.lock:
            if method == "SendMessage":
                if params.get("configuration"):
                    raise RpcError(-32004, "教学服务仅支持默认阻塞配置")
                return {"task": self.send(params.get("message"))}
            if method == "GetTask":
                return self.lookup(params.get("id"))
            if method == "CancelTask":
                task = self.lookup(params.get("id"))
                if task["status"]["state"] != WAITING:
                    raise RpcError(-32002, "终态任务不可取消")
                self.pending.pop(task["id"])
                canceled = {**task, "status": {"state": CANCELED}}
                self.tasks[task["id"]] = canceled
                return canceled
            if method in ("SendStreamingMessage", "SubscribeToTask", "ListTasks", "GetExtendedAgentCard"):
                raise RpcError(-32004, "教学服务不支持此操作")
            raise RpcError(-32601, "未知方法")


def handle_rpc(book, payload, version):
    reply = {"jsonrpc": "2.0", "id": None}
    try:
        call = json.loads(payload.decode("utf-8"))
        if (not isinstance(call, dict) or call.get("jsonrpc") != "2.0"
                or type(call.get("id")) not in (str, int) or not isinstance(call.get("method"), str)):
            raise RpcError(-32600, "需要带 id 的 JSON-RPC 2.0 请求")
        reply["id"] = call["id"]
        if version != "1.0":
            raise RpcError(-32009, "请指定 A2A-Version: 1.0")
        reply["result"] = book.dispatch(call["method"], call.get("params", {}))
    except RpcError as error:
        reply["error"] = {"code": error.code, "message": str(error)}
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        reply["error"] = {"code": -32700, "message": "JSON 解析失败"}
    except ValueError as error:
        reply["error"] = {"code": -32602, "message": str(error)[:160]}
    return reply


class PeerHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def reply(self, body, code=200):
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def local(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        return (host in (f"127.0.0.1:{port}", f"localhost:{port}")
                and self.headers.get("Origin") in (None, f"http://{host}"))

    def do_GET(self):
        if not self.local():
            return self.reply({}, 403)
        if self.path != CARD:
            return self.reply({}, 404)
        self.reply(agent_card(self.server.server_port, self.server.book.skill))

    def do_POST(self):
        if not self.local():
            return self.reply({}, 403)
        if self.path != RPC:
            return self.reply({}, 404)
        if self.headers.get_content_type() != "application/json":
            return self.reply({}, 415)
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,5}", length) or not 0 < int(length) <= 32768:
            return self.reply({}, 413)
        body = self.rfile.read(int(length))
        book = self.server.book
        if self.server.resolve_book is not None:
            # The coordinator's private header never appears in the browser wire trace.
            book = self.server.resolve_book(book.skill, self.headers.get("X-Lab-Scope"))
            if book is None:
                return self.reply({}, 403)
        self.reply(handle_rpc(book, body, self.headers.get("A2A-Version")))


def build_peer(skill, port, resolve_book=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), PeerHandler)
    server.book = TaskBook(skill)
    server.resolve_book = resolve_book
    return server


@contextmanager
def serve_peer(skill, port=0, *, resolve_book=None):
    with build_peer(skill, port, resolve_book) as server:
        # Long-lived peers need fewer idle wakeups. This only affects shutdown polling.
        interval = 0.1 if resolve_book else 0.02
        thread = Thread(target=server.serve_forever, args=(interval,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在回环地址启动单个 A2A 教学专家")
    parser.add_argument("skill", choices=SKILLS)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    with build_peer(args.skill, args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}{CARD}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
