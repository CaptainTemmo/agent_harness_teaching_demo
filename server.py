"""Loopback-only teaching server. Start with python server.py."""
import argparse
import ast
import gzip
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
import a2a_lab
import a2a_peer
import benchmark_lab
import inference_lab
import neural_lab
import observability_lab
import serving_lab
import service_lab
import workflow_lab
import attention_lab
import quant_lab
import frontier_lab
import agent_rl_lab
import graph_lab
import vision_lab
import vision_train
import moe_lab
import pd_lab
from jobs import JobStore
from registry import LESSONS, execute, source_for

STATIC = Path(__file__).parent / "web"
ASSETS = {"/": "index.html", "/app.js": "app.js", "/team.js": "team.js",
          "/a2a.js": "a2a.js", "/workflow.js": "workflow.js", "/style.css": "style.css",
          "/frontier.js": "frontier.js", "/mark.svg": "mark.svg", "/studio.js": "studio.js"}
GROUPS = {"context": "上下文工程", "agent": "Agent 运行机制", "rag": "检索与生成",
          "a2a": "A2A 跨服务协作", "ops": "协作、安全与评测",
          "workflow": "工作流与长期记忆", "neural": "检索与训练实战", "platform": "部署与推理服务",
          "frontier": "前沿技术与性能", "advanced": "智能体与推理进阶",
          "recovery": "中断与任务恢复", "algorithm": "模型算法"}


def course_info(item):
    code = source_for(item.run)
    if item.meta["id"] == "tiny-lm":
        # Show the optional training source even on hosts without torch.
        code += "\n\n\n# tiny_lm.py\n" + Path(__file__).with_name("tiny_lm.py").read_text(encoding="utf-8")
    extras = {
        "fallback": [models.make_router, team.parse_choice, models.request_text],
        "sandbox": [team.Sandbox],
        "multi-agent": [team.run_team, team.Sandbox, team.scout, team.analyze, team.review,
                        team.decide, team.model_evidence, team.scan, team.excerpt],
        "mcp": [mcp_stdio.handle],
        "a2a-discovery": [a2a_peer.agent_card, a2a_peer.serve_peer, a2a_peer.build_peer, a2a_peer.PeerHandler.do_GET],
        "a2a-lifecycle": [a2a_peer.handle_rpc, a2a_peer.TaskBook, a2a_peer.parse_message],
        "a2a-parallel": [a2a_lab.ask_expert, a2a_lab.Client, a2a_lab.validate_artifact, a2a_peer.investigate,
                         a2a_peer.trace_matches, a2a_peer.clean_log, team.redact],
        "a2a-mcp": [harness.mcp_counter, team.run_team],
        "rag-ablation": [retrieval.hybrid_search],
        "rag-gate": [retrieval.hybrid_search],
        "network-recovery": [jobs.Job.work, jobs.Job._work, models.make_router],
        "pause-resume": [jobs.Job.pause, jobs.Job.at_pause, jobs.Job.start, jobs.Job.work, jobs.Job._work],
        "role-context": [team.model_evidence, team.decide],
        "a2a-pool": [a2a_lab.use_pool, a2a_lab.parallel_investigation, a2a_lab.coordinate, a2a_lab.ask_expert,
                     a2a_lab.Client.exchange, a2a_peer.serve_peer, a2a_peer.PeerHandler.do_POST],
        "turboquant": [quant_lab.codebook],
        "graph-rag": [retrieval.bm25, retrieval._tokens],
        "computer-use": [vision_lab.read_digit, graph_lab.graph_search, graph_lab.walk, vision_train.digit_pixels,
                         vision_train.fit, vision_train.frozen_reader],
        "pd-split": [pd_lab.serve_prefill, pd_lab.encode_frame],
        "neural-retrieval": [neural_lab.RetrievalWorker, neural_lab._serve_retrieval, neural_lab._build_retriever,
                             neural_lab._training_data, neural_lab._qdrant_index, neural_lab._milvus,
                             neural_lab.pretrained],
        "lora-train": [neural_lab._torch_adapter],
        "dpo-train": [neural_lab._torch_adapter],
        "token-cost": [observability_lab.account_usage],
        "supervisor-routing": [workflow_lab.compile_graph],
        "otel-tracing": [observability_lab.configure],
        "redis-queue": [service_lab.RedisQueue],
        "continuous-batching": [serving_lab._headers, serving_lab.chat, serving_lab.benchmark,
                                serving_lab.stream_chat, serving_lab._events, serving_lab._percentiles,
                                serving_lab.stream_benchmark],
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
            "log": team.SAMPLE_LOG, "groups": GROUPS, "glyphs": list(vision_lab.FONT)}


def accepts_gzip(value):
    for encoding in value.lower().split(","):
        name, _, option = encoding.strip().partition(";")
        if name.strip() == "gzip":
            if not option:
                return True
            key, _, quality = option.strip().partition("=")
            try:
                return key.strip() == "q" and 0 < float(quality) <= 1
            except ValueError:
                return False
    return False


class LabServer(ThreadingHTTPServer):
    def __init__(self, address, handler):
        self.peers = a2a_lab.ExpertPool()
        super().__init__(address, handler)

    def server_close(self):
        super().server_close()
        self.peers.close()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def log_message(self, *args):
        pass

    def headers_for(self, status, mime, size=None, compressed=None):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        if compressed is not None:
            self.send_header("Vary", "Accept-Encoding")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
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
            compressed = accepts_gzip(self.headers.get("Accept-Encoding", ""))
            body = self.server.catalog_gzip if compressed else self.server.catalog_json
            self.headers_for(200, "application/json", len(body), compressed)
            return self.wfile.write(body)
        if path == "/api/jobs":
            return self.reply(self.server.jobs.list())
        if path == "/api/traces":
            return self.reply(observability_lab.recent())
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
            if self.path == "/api/vision":
                if set(data) - {"reader"} != {"instruction", "frame"} or data.get("reader", "font") not in ("font", "model"):
                    raise ValueError("需要实验画布和目标指令")
                if data.get("reader") == "model":
                    vision_lab.validate_observation(data["instruction"], data["frame"])
                    reader, metrics = vision_train.web_model()
                    action = vision_lab.locate(data["instruction"], data["frame"], reader)
                    return self.reply({**action, "training": metrics})
                return self.reply(vision_lab.locate(data["instruction"], data["frame"]))
            if self.path == "/api/workflow":
                with a2a_lab.use_pool(self.server.peers), observability_lab.trace_step("workflow") as attrs:
                    result = self.server.workflow.command(data)
                    attrs.update(action=data["action"], engine=result["engine"], status=result["status"])
                return self.reply(result)
            if self.path != "/api/run" or data.get("id") not in LESSONS:
                return self.reply({"error": "未找到对应实验"}, 404)
            start = time.perf_counter()
            with a2a_lab.use_pool(self.server.peers), observability_lab.trace_step("lesson." + data["id"]):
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
    observability_lab.configure()
    data = catalog()
    server = LabServer(("127.0.0.1", port), Handler)
    if storage is None:
        server.scratch = TemporaryDirectory()
        storage = Path(server.scratch.name)
        server.jobs = JobStore(storage, pace=0)
    else:
        server.jobs = JobStore(storage)
    server.workflow = workflow_lab.WorkflowStore(storage)
    server.catalog = data
    # Only the immutable public lesson directory is pre-encoded and compressed.
    server.catalog_json = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    server.catalog_gzip = gzip.compress(server.catalog_json, compresslevel=5, mtime=0)
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--preview", action="store_true", help="单独启动预览，任务保存在 .runs/preview")
    args = parser.parse_args()
    storage = Path(__file__).resolve().parent / ".runs"
    if args.preview:
        storage = storage / "preview"
    if args.port is None:
        args.port = 8766 if args.preview else 8765
    storage.mkdir(parents=True, exist_ok=True)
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
        neural_lab.close_retrieval()
