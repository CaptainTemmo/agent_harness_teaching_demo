"""Loopback-only teaching server. Start with python server.py."""
import argparse
import ast
import inspect
import json
import mimetypes
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from urllib.parse import urlsplit

import context_lab
import harness
import jobs
import mcp_stdio
import models
import ops_lab
import retrieval
import team
import training
import recovery_lab
from jobs import JobStore
from registry import LESSONS, execute, source_for

STATIC = Path(__file__).parent / "web"
ASSETS = {"/": "index.html", "/app.js": "app.js", "/team.js": "team.js", "/style.css": "style.css"}
GROUPS = {"context": "上下文工程", "agent": "Agent 运行机制", "rag": "检索与生成",
          "ops": "协作、安全与评测", "recovery": "中断与任务恢复", "algorithm": "模型算法"}


def course_info(item):
    code = source_for(item.run)
    extras = {
        "fallback": [models.make_router, team.parse_choice, models.request_text],
        "sandbox": [team.Sandbox],
        "multi-agent": [team.run_team, team.Sandbox, team.scout, team.analyze, team.review,
                        team.decide, team.scan, team.excerpt],
        "mcp": [mcp_stdio.handle],
        "network-recovery": [jobs.Job.work, models.make_router],
        "pause-resume": [jobs.Job.pause, jobs.Job.at_pause, jobs.Job.start, jobs.Job.work],
        "crash-recovery": [jobs.Job.recover, jobs.Job.reconcile, jobs.committed, jobs.durable_write,
                           jobs.retry_busy],
    }
    for helper in extras.get(item.meta["id"], []):
        origin = f"{helper.__module__}.py · {helper.__qualname__}"
        code += f"\n\n\n# {origin}\n" + dedent(inspect.getsource(helper))
    syntax = ast.parse(inspect.getsource(item.run))
    check = next(kw.value for kw in syntax.body[0].decorator_list[0].keywords if kw.arg == "check")
    return {**item.meta, "code": code, "assertion": ast.unparse(check)}


def catalog():
    return {"lessons": [course_info(item) for group in GROUPS for item in LESSONS.values()
                        if item.meta["group"] == group], "models": models.MODELS,
            "log": team.SAMPLE_LOG, "groups": GROUPS}


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def log_message(self, *args):
        pass

    def headers_for(self, status, mime, size=None):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def reply(self, data, status=200):
        payload = json.dumps(data, ensure_ascii=True, allow_nan=False).encode()
        self.headers_for(status, "application/json", len(payload))
        self.wfile.write(payload)

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local():
            return self.reply({"error": "仅允许本机访问"}, 403)
        path = urlsplit(self.path).path
        if path == "/api/catalog":
            return self.reply(self.server.catalog)
        if path == "/api/jobs":
            return self.reply(self.server.jobs.list())
        if path not in ASSETS:
            return self.reply({"error": "页面不存在"}, 404)
        asset = STATIC / ASSETS[path]
        data = asset.read_bytes()
        mime = "text/javascript" if asset.suffix == ".js" else mimetypes.guess_type(asset)[0]
        self.headers_for(200, mime, len(data))
        self.wfile.write(data)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.local() or (origin and origin != "http://" + self.headers["Host"]):
            return self.reply({"error": "仅支持同源请求"}, 403)
        if self.headers.get_content_type() != "application/json":
            return self.reply({"error": "请求格式应为 JSON"}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = 16 * 1024 * 1024 if self.path == "/api/team" else 32768
            if not 0 < length <= limit:
                return self.reply({"error": "请求为空或过大，请缩短输入"}, 413)
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("请输入 JSON 对象")
            if self.path == "/api/team":
                return self.reply(self.server.jobs.create(data))
            if self.path == "/api/job":
                return self.reply(self.server.jobs.command(data))
            if self.path != "/api/run" or data.get("id") not in LESSONS:
                return self.reply({"error": "未找到对应实验"}, 404)
            start = time.perf_counter()
            result = execute(data["id"], data["args"])
            result["elapsed"] = round((time.perf_counter() - start) * 1000, 3)
            self.reply(result)
        except (ConnectionError, TimeoutError):
            return
        except (TypeError, KeyError, IndexError, ArithmeticError, RecursionError, UnicodeError):
            self.reply({"error": "参数类型、数值或结构有误，请对照默认用例检查"}, 400)
        except ValueError as error:
            self.reply({"error": str(error)[:200]}, 400)
        except Exception:
            self.reply({"error": "实验执行失败，请检查本地依赖和输入"}, 500)

def build_server(port, storage=None):
    data = catalog()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    if storage is None:
        server.scratch = TemporaryDirectory()
        storage = Path(server.scratch.name)
        server.jobs = JobStore(storage, pace=0)
    else:
        server.jobs = JobStore(storage)
    server.catalog = data
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    storage = Path(__file__).resolve().parent / ".runs"
    storage.mkdir(exist_ok=True)
    guard = (storage / "server.lock").open("a+b")
    try:
        guard.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        existing = int((storage / "port").read_text())
        address = f"http://127.0.0.1:{existing}/"
        print("服务已在运行", address)
        if not args.no_browser:
            webbrowser.open(address)
        raise SystemExit(0)
    try:
        httpd = build_server(args.port, storage)
    except OSError as error:
        if error.errno not in (48, 98, 10048, 10013):
            raise
        httpd = build_server(0, storage)
    (storage / "port").write_text(str(httpd.server_port))
    url = f"http://127.0.0.1:{httpd.server_port}/"
    print(f"Harness Lab  {url}   Ctrl+C 停止服务", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
