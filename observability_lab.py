"""Bounded local traces. External OTLP export is explicit opt-in."""
import base64
from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from decimal import Decimal
import json
import math
import os
import secrets
from threading import Lock
import time
from urllib.parse import urlsplit

from registry import lesson


_records = deque(maxlen=64)
_lock = Lock()
_current = ContextVar("lab_span", default=None)
_provider = None
_tracer = None
_engine = "本地"
_export = "关闭"


def configure():
    """Use a private provider. Never change the global tracer provider."""
    global _provider, _tracer, _engine, _export
    with _lock:
        if _provider is not None:
            return
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
        except ImportError:
            _provider = False
            return
        _provider = TracerProvider(resource=Resource({"service.name": "harness-lab"}))
        _tracer = _provider.get_tracer("harness.lab")
        _engine = "OpenTelemetry"
        if os.getenv("LAB_LANGFUSE_EXPORT") != "1":
            return
        _export = "配置无效"
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            host = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
            url = urlsplit(host)
            if (not url.hostname or url.username or url.password or url.query or url.fragment or url.path
                    or (url.scheme != "https" and not (url.scheme == "http" and url.hostname == "127.0.0.1"))):
                return
            credentials = os.environ["LANGFUSE_PUBLIC_KEY"] + ":" + os.environ["LANGFUSE_SECRET_KEY"]
            auth = base64.b64encode(credentials.encode()).decode()
            exporter = OTLPSpanExporter(endpoint=host + "/api/public/otel/v1/traces",
                                        headers={"Authorization": "Basic " + auth}, timeout=3)
            _provider.add_span_processor(BatchSpanProcessor(exporter))
            _export = "已配置 OTLP"
        except (ImportError, KeyError, ValueError):
            return


def recent():
    with _lock:
        return {"engine": _engine, "export": _export, "traces": list(reversed(_records))}


@contextmanager
def trace_step(name, **attrs):
    """Use only constant names, model IDs and numeric metrics. Never pass user text."""
    if _provider is None:
        configure()
    parent = _current.get()
    started = time.perf_counter()
    flow = parent[0] if parent else {"started": started, "spans": []}
    manager = (_tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False)
               if _tracer else nullcontext())
    with manager as span:
        ctx = span.get_span_context() if span else None
        if not parent:
            flow["id"] = format(ctx.trace_id, "032x") if ctx else secrets.token_hex(16)
        sid = format(ctx.span_id, "016x") if ctx else secrets.token_hex(8)
        token = _current.set((flow, sid))
        failed = False
        try:
            yield attrs
        except BaseException as exc:
            failed = True
            attrs["error.type"] = type(exc).__name__
            if span:
                from opentelemetry.trace import StatusCode
                span.set_status(StatusCode.ERROR)
            raise
        finally:
            _current.reset(token)
            duration = round((time.perf_counter() - started) * 1000, 3)
            if span:
                span.set_attributes(attrs)
            row = {"name": name, "id": sid, "parent": parent[1] if parent else None,
                   "offset": round((started - flow["started"]) * 1000, 3),
                   "elapsed": duration, "failed": failed, "attrs": attrs}
            with _lock:
                flow["spans"].append(row)
                if not parent:
                    _records.append({"id": flow["id"], "name": name, "elapsed": duration,
                                     "spans": sorted(flow["spans"], key=lambda s: s["offset"])})


def account_usage(model, usage):
    active = _current.get()
    if not active or not isinstance(usage, dict):
        return
    inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if any(type(n) is not int or not 0 <= n <= 10**12 for n in (inputs, outputs)):
        return
    with trace_step("generation.usage") as tags:
        tags.update({"gen_ai.usage.input_tokens": inputs, "gen_ai.usage.output_tokens": outputs,
                     "gen_ai.request.model": model, "langfuse.observation.type": "generation"})
        try:
            rates = json.loads(os.environ.get("LAB_MODEL_RATES", "{}"))[model]
            tags["lab.cost_cny"] = estimate(inputs, outputs, *rates)["cost_cny"]
        except (KeyError, ValueError, TypeError, OverflowError):
            pass


@lesson(
    "token-cost", "platform", "Token 用量与成本", "Usage Accounting · Token Cost",
    "模型服务可能分别报告输入和输出 Token。这里按每百万 Token 的两种示例单价估算人民币费用。"
    "实战从响应的 usage 取数，未配置该模型费率时只显示用量。",
    "为什么统计模型开销时要逐次记录请求，而不能只看最终答案？",
    "重试和多角色都可能产生费用。按实际调用记录模型与 usage，再按各自费率结算。"
    "缺失用量代表未知，不能当成免费。缓存、阶梯价格和异常请求的费用需要供应商账单核对。",
    "输入 1200 个 Token，每百万 2 元，输出 300 个，每百万 8 元。两项都是 0.0024 元。"
    "将输出翻倍，观察哪一项成为主要开销。这里的数字仅用于练习。",
    {"inputs": 1200, "outputs": 300, "input_rate": 2.0, "output_rate": 8.0},
    check=lambda r: r["cost_cny"] == 0.0048 and r["total_tokens"] == 1500,
)
def estimate(inputs, outputs, input_rate, output_rate):
    if any(type(n) is not int or not 0 <= n <= 10**12 for n in (inputs, outputs)):
        raise ValueError("Token 数应为非负整数且不超过一万亿")
    if any(type(r) not in (int, float) or not 0 <= r <= 10**6 or not math.isfinite(r)
           for r in (input_rate, output_rate)):
        raise ValueError("单价应在 0 至 100 万之间")
    a = inputs * Decimal(str(input_rate)) / 1000000
    b = outputs * Decimal(str(output_rate)) / 1000000
    return {"total_tokens": inputs + outputs, "input_cny": float(a),
            "output_cny": float(b), "cost_cny": float(a + b)}


@lesson(
    "otel-tracing", "platform", "调用链与故障定位", "OpenTelemetry · Langfuse · Spans",
    "用父子跨度串联一次重试。执行后打开工作流页的调用链，找出失败的尝试和成功的重试。"
    "安装 SDK 时使用 OpenTelemetry，默认只在内存查看。Langfuse 导出需显式配置。",
    "如何避免在追踪系统里泄漏用户日志或模型凭证？",
    "固定跨度名，只附加数值、模型标识和错误类别。异常文本、请求体和完整提示都可能含敏感信息。"
    "并行任务还需逐个拷贝上下文，否则各线程会生成独立的追踪 ID。",
    "这里用可控的本地 TimeoutError 演示。第一次失败后仍可重试，子跨度标记错误，父任务可以成功。"
    "将 fail_first 改为 false 再看跨度数量。真实 A2A 课程也接入了相同的追踪器。",
    {"fail_first": True},
    check=lambda r: r["attempts"] == 2 and r["ok"],
)
def trace_retry(fail_first):
    with trace_step("demo.retry"):
        for attempt in (1, 2):
            try:
                with trace_step("demo.attempt", attempt=attempt):
                    if fail_first and attempt == 1:
                        raise TimeoutError("练习故障")
                return {"attempts": attempt, "ok": True, "engine": _engine}
            except TimeoutError:
                continue
