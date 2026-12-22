"""A2A discovery, multi-turn tasks and parallel incident triage over loopback HTTP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from http.client import HTTPConnection, HTTPException
import json
from math import ceil
from secrets import token_urlsafe
from statistics import median
from threading import Condition
from time import perf_counter
from uuid import uuid4

import a2a_peer as peer
import harness
from observability_lab import configure, trace_step
from registry import lesson
import team


class Client:
    def __init__(self, port, scope=None):
        self.port = port
        self.scope = scope
        self.base = f"http://127.0.0.1:{port}"
        self.wire = []

    def exchange(self, path, request=None):
        method = "GET" if request is None else "POST"
        body = None if request is None else json.dumps(request, ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json", "A2A-Version": "1.0"}
        if self.scope and method == "POST":
            headers["X-Lab-Scope"] = self.scope
        conn = HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            result = json.loads(response.read(131073))
        finally:
            conn.close()
        self.wire.append({"method": method, "url": self.base + path, "request": request,
                          "response": result})
        return result

    def discover(self):
        card = self.exchange(peer.CARD)
        # Pin the endpoint before sending data. A card cannot redirect the lab.
        if not any(item.get("protocolBinding") == "JSONRPC" and item.get("protocolVersion") == "1.0"
                   and item.get("url") == self.base + peer.RPC for item in card["supportedInterfaces"]):
            raise ValueError("未发现受信任的 JSONRPC 1.0 接口")
        return [item["id"] for item in card["skills"]]

    def call(self, method, **params):
        rpc_id = len(self.wire) + 1
        result = self.exchange(peer.RPC, {"jsonrpc": "2.0", "id": rpc_id,
                                          "method": method, "params": params})
        if result.get("jsonrpc") != "2.0" or result.get("id") != rpc_id:
            raise ValueError("响应与请求不匹配")
        if "error" in result:
            error = result["error"]
            raise ValueError(f"RPC {error['code']} · {error['message']}")
        return result["result"]


def user_message(data, **ids):
    return {"messageId": str(uuid4()), "role": "ROLE_USER", **ids,
            "parts": [{"data": data, "mediaType": "application/json"}]}


@lesson(
    "a2a-discovery", "a2a", "A2A 能力发现", "Agent Card · Skill Routing",
    "协调器只知道两个本机端口。先 GET 各自的 Agent Card，检查协议、版本和地址，再按技能选择服务。"
    "这一步不会发送日志，卡片中的端口仅在本次实验中生效。",
    "已经有 MCP 调工具了，为什么还要学习 A2A？",
    "MCP 可以让应用发现并调用工具、读取资源。A2A 允许另一个服务自行管理任务、要求补充输入并交付产物。"
    "同一个 Agent 可以对外用 A2A 接单，对内通过 MCP 操作工具。能力卡描述接口，生产环境仍要验证身份、授权和目标地址。",
    "discover 只允许刚启动的回环端口和固定路径。查看 supportedInterfaces 与 skills 的区别。"
    "把 skill 换成 timeline，再试 billing，观察没有合适技能时协调器怎样拒绝分派。"
    "实现只覆盖 A2A 1.0 的部分阻塞式 JSON-RPC 操作。",
    {"skill": "signals"},
    check=lambda r: r["selected"] == "异常信号专家" and len(r["cards"]) == 2,
)
def discover_agents(skill):
    cards = []
    selected = None
    for name in peer.SKILLS:
        with peer.serve_peer(name) as port:
            client = Client(port)
            skills = client.discover()
            card = client.wire[0]["response"]
            cards.append(card)
            if skill in skills:
                selected = card["name"]
    return {"selected": selected, "decision": "可分派" if selected else "无匹配技能，停止分派", "cards": cards}


@lesson(
    "a2a-lifecycle", "a2a", "A2A 多轮任务与幂等", "SendMessage · GetTask · CancelTask",
    "时间线专家收到日志却不知道要追踪哪个请求。先返回 INPUT_REQUIRED，再由客户端补充 trace 或取消。"
    "用同一条消息重试一次，检查服务端是否复用了任务。",
    "请求超时后重发，怎样避免创建两个任务？",
    "JSON-RPC 的 id 用于配对一次调用。业务重试沿用 messageId，服务端在锁内检查消息摘要并返回任务当前状态。"
    "补充输入用新的 messageId，携带原 taskId。contextId 可以串起多个任务。"
    "这里每个进程只保留最近创建的 64 个任务，重启或淘汰会失去去重记录。线上可用租户隔离的持久唯一键和事务，再对账外部副作用。",
    "对照 wire 中两次 SendMessage 的 id 与 messageId。第三次发送带上 taskId，GetTask 直接返回任务。"
    "把 cancel 改成 true，终态会变成 CANCELED，产物为空。再将 trace 改成 ord-802，比较行号。",
    {"trace": "ord-801", "cancel": False},
    check=lambda r: r["reused"] and r["states"] == ["TASK_STATE_INPUT_REQUIRED", "TASK_STATE_COMPLETED"]
    and r["lines"] == [5, 6, 7, 8],
)
def task_lifecycle(trace, cancel):
    peer.check_trace(trace)
    with peer.serve_peer("timeline") as port:
        client = Client(port)
        client.discover()
        message = user_message({"log": team.SAMPLE_LOG})
        initial = client.call("SendMessage", message=message)["task"]
        retry = client.call("SendMessage", message=message)["task"]
        task_id = initial["id"]
        if cancel:
            client.call("CancelTask", id=task_id)
        else:
            follow_up = user_message({"trace": trace}, taskId=task_id, contextId=initial["contextId"])
            client.call("SendMessage", message=follow_up)
        final = client.call("GetTask", id=task_id)
        lines = [] if cancel else final["artifacts"][0]["parts"][0]["data"]["lines"]
        return {"states": [initial["status"]["state"], final["status"]["state"]],
                "reused": initial["id"] == retry["id"], "lines": lines, "wire": client.wire}


def ask_expert(skill, port, log, trace, fault, context, start, scope=None):
    client = Client(port, scope)
    branch = {"skill": skill, "name": peer.SKILLS[skill][0], "wire": client.wire,
              "startMs": round(1000 * (perf_counter() - start), 3), "error": "", "data": None}
    try:
        if skill not in client.discover():
            raise ValueError("该端点未声明目标技能")
        data = {} if skill == fault else {"log": log}
        if skill == "timeline":
            data["trace"] = trace
        message = user_message(data, contextId=context)
        task = client.call("SendMessage", message=message)["task"]
        if task["contextId"] != context or task["status"]["state"] != peer.DONE:
            raise ValueError("任务上下文不匹配或未完成")
        artifact = task["artifacts"][0]
        if artifact["name"] != skill:
            raise ValueError("产物与技能不匹配")
        output = artifact["parts"][0]["data"]
        validate_artifact(skill, output, trace, log.split("\n"))
        branch["data"] = output
    except (OSError, HTTPException):
        branch["error"] = "专家未能在本次连接中响应"
    except (KeyError, IndexError, AttributeError, TypeError, ValueError) as error:
        branch["error"] = str(error)[:140] if isinstance(error, ValueError) else "专家响应格式错误"
    branch["endMs"] = round(1000 * (perf_counter() - start), 3)
    return branch


def validate_artifact(skill, data, trace, rows):
    if skill == "signals":
        numbers = [hit["line"] for hit in data["hits"]]
    else:
        numbers = data["lines"]
        if data["trace"] != trace:
            raise ValueError("返回了其他请求的时间线")
    if (not isinstance(numbers, list) or any(type(i) is not int or not 1 <= i <= len(rows) for i in numbers)
            or numbers != sorted(set(numbers))):
        raise ValueError("行号越界、重复或乱序")
    if skill == "signals":
        for hit in data["hits"]:
            if not team.PATTERNS[hit["kind"]].search(rows[hit["line"] - 1]):
                raise ValueError("原文不支持该异常类型")
    else:
        if numbers != [i for i, line in enumerate(rows, 1) if peer.trace_matches(line, trace)]:
            raise ValueError("时间线包含其他请求或遗漏了匹配行")


def reconcile(branches, log, trace):
    if all(b["error"] for b in branches):
        return "degraded", "两个专家均失败，无法联合判断。", []
    if any(b["error"] for b in branches):
        return "degraded", "部分专家失败，保留可用产物，暂停联合判断。", []
    results = {b["skill"]: b["data"] for b in branches}
    timeline = set(results["timeline"]["lines"])
    hits = [h for h in results["signals"]["hits"] if h["line"] in timeline]
    if not hits:
        return "insufficient", f"没有同时匹配 {trace} 和异常规则的行，请补充日志或核对请求标识。", []
    rows = log.split("\n")
    evidence = [{"line": h["line"], "text": rows[h["line"] - 1]} for h in hits]
    first = hits[0]
    kind = first["kind"]
    verdict = f"{trace} 返回的证据中最早匹配在 L{first['line']}，信号为「{kind}」。{team.SIGNALS[kind][1]}仅核实日志信号，根因仍需验证。"
    return "verified", verdict, evidence


def coordinate(ports, log, trace, fault, *, executor=None, scope=None):
    def branch(skill, port):
        with trace_step("a2a." + skill) as tags:
            result = ask_expert(skill, port, log, trace, fault, context, start, scope)
            tags["degraded"] = bool(result["error"])
            return result

    context = str(uuid4())
    start = perf_counter()
    with (nullcontext(executor) if executor else ThreadPoolExecutor(max_workers=2)) as pool:
        futures = [pool.submit(copy_context().run, branch, skill, port)
                   for skill, port in ports.items()]
        branches = [future.result() for future in futures]
    status, verdict, evidence = reconcile(branches, log, trace)
    return {"status": status, "verdict": verdict, "evidence": evidence,
            "contextId": context, "branches": branches}


_current_pool = ContextVar("a2a_pool", default=None)


@contextmanager
def use_pool(pool):
    """Only opt-in requests use a pool. Explicit None forces a fresh pair."""
    token = _current_pool.set(pool)
    try:
        yield
    finally:
        _current_pool.reset(token)


class ExpertPool:
    """One lazy pair of local HTTP servers. No shared request data or response cache."""
    def __init__(self, capacity=4):
        if type(capacity) is not int or not 1 <= capacity <= 4:
            raise ValueError("在途协作上限为 1–4")
        self.capacity = capacity
        self.guard = Condition()
        self.scopes = {}
        self.closed = False
        self.resources = None

    def _start(self):
        # Partial startup is reversible if the second local port cannot be opened.
        with ExitStack() as stack:
            self.ports = {skill: stack.enter_context(peer.serve_peer(skill, resolve_book=self.lookup))
                          for skill in peer.SKILLS}
            self.executor = stack.enter_context(ThreadPoolExecutor(max_workers=2 * self.capacity))
            self.resources = stack.pop_all()

    def lookup(self, skill, scope):
        with self.guard:
            return self.scopes.get(scope, {}).get(skill)

    @contextmanager
    def lease(self):
        with self.guard:
            if not self.guard.wait_for(lambda: self.closed or len(self.scopes) < self.capacity, timeout=3):
                raise ValueError("专家池繁忙，请稍后重试")
            if self.closed:
                raise ValueError("专家池已关闭")
            if self.resources is None:
                self._start()
            scope = token_urlsafe(24)
            self.scopes[scope] = {skill: peer.TaskBook(skill) for skill in self.ports}
        try:
            yield scope
        finally:
            with self.guard:
                del self.scopes[scope]
                self.guard.notify_all()

    def investigate(self, log, trace, fault):
        with self.lease() as scope:
            return coordinate(self.ports, log, trace, fault, executor=self.executor, scope=scope)

    def close(self):
        with self.guard:
            self.closed = True
            self.guard.notify_all()
            self.guard.wait_for(lambda: not self.scopes)
            resources, self.resources = self.resources, None
        # Never join HTTP threads while holding the lock used by lookup().
        if resources:
            resources.close()


@lesson(
    "a2a-parallel", "a2a", "A2A 并行取证与复核", "Fan-out / Fan-in · Evidence Verification",
    "协调器向两个本地 HTTP 服务并发发送同一份脱敏日志。一个标注异常，另一个提取指定请求的行号。"
    "汇合时核验原文并取交集。顶部「A2A 实战」可查看同一段代码的耗时与报文。",
    "并行协作怎样控制误判与长尾延迟？",
    "先提交全部独立分支，再等待结果。汇合延迟通常受最慢分支影响，还需计入通信和调度。"
    "这里使用连接超时、技能与产物校验。缺一个分支时保留成功结果并停止判断。"
    "两者读取同一日志，交集只能确认同请求出现了信号，不能证明因果。线上还要设置总截止时间、限流和跨服务追踪。",
    "coordinate 为两个独立任务共享 contextId。ask_expert 通过 Agent Card 校验能力，再发送 SendMessage。"
    "将 trace 改成 ord-802，检查 L5 会不会进入证据。将 fault 改成 signals 或 timeline，缺失 log 会触发真实的 RPC 参数错误。"
    "两名专家都使用本地规则，执行时间来自本次测量。网页按需复用专家服务，各轮单独分配任务账本。",
    {"log": team.SAMPLE_LOG, "trace": "ord-801", "fault": "none"},
    check=lambda r: r["status"] == "verified" and [e["line"] for e in r["evidence"]] == [5, 6, 7, 8]
    and "连接池耗尽" in r["verdict"],
)
def parallel_investigation(log, trace, fault):
    log = peer.clean_log(log)
    peer.check_trace(trace)
    if fault not in ("none", "signals", "timeline"):
        raise ValueError("fault 只支持 none、signals、timeline")
    pool = _current_pool.get()
    if pool is not None:
        return pool.investigate(log, trace, fault)
    with peer.serve_peer("signals") as signals, peer.serve_peer("timeline") as timeline:
        return coordinate({"signals": signals, "timeline": timeline}, log, trace, fault)


@lesson(
    "a2a-mcp", "a2a", "A2A 与 MCP 联合排查", "Conditional Routing · A2A + MCP",
    "如何让昂贵的复核只处理值得跟进的请求？先用 A2A 汇合证据，再通过 MCP 子进程统计命中行里的 ERROR。"
    "达到阈值时，让侦查员、分析员和复核员在临时目录中交接。三角色在本课中使用离线规则。",
    "为什么要先按请求筛选再调用工具？用 ERROR 计数决定是否升级有哪些风险？",
    "全局计数会把无关订单也算进来。工具只需读取已核对的行，用空行填补间隔就能保留引用位置。"
    "ERROR 区分大小写，重复打印会抬高计数，单条严重事故又可能漏掉。上线前应按故障等级评测漏报率并设置关键事件例外。"
    "证据不足或专家失败需单独处理，不能混作零次报错。",
    "先看 route 和 error_lines，再看 mcp 中实际调用的工具及输入，最后核对 report 中的 L5。"
    "把 trace 改成 ord-802，只有一次 ERROR，不进入三角色复核。将 threshold 降到 1，再运行观察 L9。"
    "改成 ord-999，协调器不调用工具。手动交接可在 A2A 实战中选择「交给三角色复核」。",
    {"log": team.SAMPLE_LOG, "trace": "ord-801", "threshold": 2},
    check=lambda r: r["route"] == "review" and r["error_lines"] == 4
    and "L5" in r["report"] and "ord-802" not in r["report"],
)
def triage(log, trace, threshold):
    if type(threshold) is not int or not 1 <= threshold <= 80:
        raise ValueError("升级阈值应为 1 到 80 的整数")
    result = parallel_investigation(log, trace, "none")
    summary = {"route": result["status"], "reason": result["verdict"],
               "error_lines": None, "mcp": None, "events": [], "report": None}
    if result["status"] != "verified":
        return summary
    selected = {row["line"]: row["text"] for row in result["evidence"]}
    scoped = "\n".join(selected.get(i, "") for i in range(1, max(selected) + 1))
    with trace_step("mcp.count_errors"):
        tool = harness.mcp_counter(scoped)
    summary.update(error_lines=tool["count"], mcp=tool)
    if tool["count"] < threshold:
        summary["route"] = "observe"
        return summary
    with trace_step("team.review"):
        review = team.run_team(scoped, None, summary["events"].append)
    summary.update(route="review", report=review["report"])
    return summary


def comparable(report):
    # UUIDs, port numbers and durations must differ across independent runs.
    return (report["status"], report["verdict"], report["evidence"],
            [(b["skill"], b["error"], b["data"]) for b in report["branches"]])


def latency(samples):
    ordered = sorted(samples)
    return {"p50_ms": round(median(ordered), 3),
            "p95_ms": round(ordered[ceil(len(ordered) * .95) - 1], 3),
            "samples_ms": [round(x, 3) for x in samples]}


@lesson(
    "a2a-pool", "frontier", "A2A 专家服务复用", "Agent Serving · Lifecycle & Isolation",
    "每次排查都启动再关闭两个 HTTP 服务，会花多少时间？两组交替执行相同订单。"
    "临时组每轮新建服务和线程池，常驻组只分配独立任务账本。两组都实际请求能力卡并发送消息。",
    "哪些资源值得复用？怎样证明速度提升没有引入跨任务数据污染？",
    "复用监听端口和执行线程。每轮生成独立随机凭据，在服务端选择本轮账本，结束时撤销。"
    "检查不同轮无法读取旧任务，并比较证据、专家结果与失败行为。延迟从调用前量到返回，覆盖临时服务的关闭等待。"
    "短样例的 P95 接近最大值，不能推算线上吞吐或模型速度。",
    "cold_ms 单列常驻服务首次请求。temporary 和 pooled 交替测量，speedup 是两组中位数之比。"
    "将 trace 改为 ord-802，检查只命中 L9。再让 fault 为 timeline，验证两种路径都按预期降级。"
    "本课每次建独立实验池，网页日常排查则共用随 Web 服务关闭的池。详见 A2A_PERF.md。",
    {"rounds": 6, "trace": "ord-801", "fault": "none"},
    check=lambda r: r["equivalent"] and r["lines"] == [5, 6, 7, 8] and r["http_per_request"] == 4,
)
def pool_benchmark(rounds, trace, fault):
    if type(rounds) is not int or not 2 <= rounds <= 40:
        raise ValueError("对照轮数为 2 至 40 的整数")
    configure()
    shared = ExpertPool()
    samples = {"temporary": [], "pooled": []}

    def measure(pool):
        with use_pool(pool):
            start = perf_counter()
            result = parallel_investigation(team.SAMPLE_LOG, trace, fault)
            elapsed = (perf_counter() - start) * 1000
        for branch in result["branches"]:
            if [entry["method"] for entry in branch["wire"]] != ["GET", "POST"]:
                raise ValueError("本轮 HTTP 交互不完整，无法比较耗时")
        return elapsed, result

    try:
        cold, reference = measure(shared)
        expected = comparable(reference)
        equivalent = True
        for i in range(rounds):
            order = ("temporary", "pooled") if i % 2 == 0 else ("pooled", "temporary")
            for mode in order:
                elapsed, result = measure(shared if mode == "pooled" else None)
                samples[mode].append(elapsed)
                equivalent &= comparable(result) == expected
    finally:
        shared.close()
    return {"rounds": rounds, "equivalent": equivalent, "cold_ms": round(cold, 3),
            "temporary": latency(samples["temporary"]), "pooled": latency(samples["pooled"]),
            "speedup": round(median(samples["temporary"]) / median(samples["pooled"]), 2),
            "http_per_request": sum(len(b["wire"]) for b in reference["branches"]),
            "status": reference["status"], "lines": [row["line"] for row in reference["evidence"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="向两个本机 A2A 专家发送内置订单样例")
    parser.add_argument("--signals", type=int)
    parser.add_argument("--timeline", type=int)
    parser.add_argument("--trace", default="ord-801")
    parser.add_argument("--benchmark", type=int, metavar="ROUNDS", help="交替测量 2 至 40 轮")
    parser.add_argument("--fault", choices=("none", "signals", "timeline"), default="none")
    args = parser.parse_args()
    peer.check_trace(args.trace)
    if args.benchmark is not None:
        if args.signals is not None or args.timeline is not None or not 2 <= args.benchmark <= 40:
            parser.error("基准模式仅启动内置专家，轮数为 2 至 40")
        report = pool_benchmark(args.benchmark, args.trace, args.fault)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(0 if report["equivalent"] else 1)
    if args.signals is None or args.timeline is None:
        parser.error("请提供 --signals 和 --timeline 端口，或使用 --benchmark")
    report = coordinate({"signals": args.signals, "timeline": args.timeline}, team.SAMPLE_LOG, args.trace, args.fault)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if report["status"] == "degraded" else 0)
