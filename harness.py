"""Small, executable training cases. The model router and MCP transport are real."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from models import MODELS, make_router
from registry import lesson
from team import NetworkInterrupted


@lesson("harness", "agent", "运行控制框架", "Agent Harness",
        "模型提出下一步动作，Harness 决定动作能否执行、要消耗多少预算以及何时结束。试着把写文件动作放进一次只读排查，观察执行记录。",
        "如何保证一个排障 Agent 只查日志，并且最多执行两次工具？",
        "把权限、配额和终止判断放进执行器。工具注册表只暴露获准能力，每次调用前核验权限并预扣预算，执行后记录结果。"
        "即使模型连续请求写入，运行器也会拒绝。真实系统还要限制总尝试次数、超时和资源，防止被拒动作无限重试。",
        "actions 模拟模型依次发出的请求。allowed 保存本次会话可用的工具。先判断剩余预算，再查白名单，拒绝操作记录为 denied。"
        "只有实际执行会消耗工具额度。把 budget 调到 1，第二个可执行动作就会被拦下。",
        {"actions": ["stats", "write", "search", "read"], "budget": 2},
        check=lambda result: result["trace"] == ["stats: ok", "write: denied", "search: ok", "read: limit"])
def control_actions(actions, budget):
    allowed = {"stats", "search", "read"}
    if not 0 <= budget <= 20 or not all(isinstance(name, str) for name in actions):
        raise ValueError("预算应为 0～20，动作应为字符串")
    trace = []
    for name in actions:
        if budget == 0:
            trace.append(f"{name}: limit")
            break
        if name not in allowed:
            trace.append(f"{name}: denied")
            continue
        budget -= 1
        trace.append(f"{name}: ok")
    return {"trace": trace, "remaining": budget}


@lesson("agent-loop", "agent", "决策与执行循环", "Agent Loop",
        "Agent 每轮依据新观测选择动作。把日志里的 HTTP 500 作为起点，先取出请求标识，再查同一请求的上游错误，最后用证据或预算结束循环。",
        "用户只说服务返回 500，怎么防止模型一直重复搜索同一行？",
        "把状态、观测和停止条件写清楚。第一次读症状拿到 trace，第二次检索同链路的其他事件。相同查询在数据版本未变时可去重。"
        "如果没有新增证据，就以信息不足结束。限制总步数还可覆盖查询字符串不停改变但结果相同的情况。",
        "history 是精简后的动作轨迹。第一次循环找含 500 的行，第二次把前一行命中的请求号作为过滤条件。"
        "将 steps 设为 1 会提前耗尽预算。把上游事件改成另一个请求号，可以观察链路缺失。",
        {"lines": ["t8 pool exhausted", "t2 healthy", "t8 HTTP 500"], "steps": 3},
        check=lambda result: result["evidence"] == ["t8 pool exhausted"] and len(result["history"]) == 2)
def investigate(lines, steps):
    if not all(isinstance(line, str) for line in lines) or not 1 <= steps <= 10:
        raise ValueError("请提供字符串数组，步数为 1～10")
    history = []
    trace = None
    for _ in range(steps):
        if trace is None:
            symptom = next((line for line in lines if "HTTP 500" in line), "")
            history.append({"search": "HTTP 500", "found": symptom})
            if not symptom:
                return {"history": history, "stop": "未找到症状", "evidence": []}
            trace = symptom.split()[0]
        else:
            related = [line for line in lines if line.startswith(trace + " ") and line != symptom]
            history.append({"trace": trace, "matches": len(related)})
            reason = "已找到同一请求的线索" if related else "缺少关联证据"
            return {"history": history, "stop": reason, "evidence": related}
    return {"history": history, "stop": "预算耗尽", "evidence": []}


@lesson("tool-calling", "agent", "工具调用", "Tool Calling",
        "模型生成工具名和结构化参数，宿主负责校验并执行。用一次按行读取日志的请求，观察参数越界、未知工具和合法结果的差别。",
        "开启严格 JSON Schema 后还需要服务端检查吗？",
        "需要。结构化生成约束了参数外形，真实的授权范围、文件归属和当前配额由宿主掌握。例如一个合法整数也可能超出用户可访问的行数。"
        "对失败返回可恢复的错误码，让模型能缩小范围再查，并保留调用 ID 做审计。",
        "模型请求放在 call 对象中。先按 name 限定工具，再验证 arguments 的键、类型和上限。"
        "start 使用从 1 开始的行号，切片前减 1。尝试把 count 改为 4 或 true，观察拒绝结果。",
        {"call": {"name": "read_lines", "arguments": {"start": 2, "count": 2}}},
        check=lambda result: result.get("lines") == ["WARN pool full", "ERROR 500"])
def dispatch(call):
    log = ["INFO boot", "WARN pool full", "ERROR 500"]
    if call.get("name") != "read_lines":
        return {"error": "unknown_tool"}
    args = call.get("arguments")
    if not isinstance(args, dict) or set(args) != {"start", "count"}:
        return {"error": "invalid_schema"}
    if not all(type(value) is int and 1 <= value <= 3 for value in args.values()):
        return {"error": "out_of_range"}
    offset = args["start"] - 1
    return {"lines": log[offset:offset + args["count"]]}


@lesson("mcp", "agent", "模型上下文协议", "MCP",
        "使用 MCP 的 stdio 传输启动独立 Python 工具进程。客户端完成初始化、发现工具并调用日志计数器，可以在结果里检查完整的 JSON-RPC 往返。",
        "MCP 和模型的 Function Calling 如何协作？",
        "客户端通过 tools/list 获取工具描述并转成模型可见的 schema。模型提出调用，宿主校验权限后通过 tools/call 交给服务端。"
        "这样一个日志服务可被多个客户端复用。这里固定 MCP 2025-06-18，仅演示初始化与工具子集，生产还要处理版本协商失败、断连和取消。",
        "子进程只执行仓库里的 mcp_stdio.py。initialize 返回协议与能力，initialized 通知没有响应。"
        "随后通过 tools/list 发现计数器，读取返回的工具名发起调用，最后解析 content 中的数字。修改 log 看命中行数变化。",
        {"log": "INFO start\nERROR timeout\nERROR HTTP 500"},
        check=lambda result: result["count"] == 2 and len(result["responses"]) == 3)
def mcp_counter(log):
    server = Path(__file__).with_name("mcp_stdio.py")
    requests = []
    responses = []
    with subprocess.Popen([sys.executable, "-I", "-u", str(server)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        def send(method, params, request_id=None):
            message = {"jsonrpc": "2.0", "method": method, "params": params}
            if request_id is not None:
                message["id"] = request_id
            requests.append(message)
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            if request_id is not None:
                reply = json.loads(process.stdout.readline())
                if reply.get("id") != request_id or "result" not in reply:
                    raise ValueError("MCP 响应异常")
                responses.append(reply)
                return reply["result"]

        init = send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "agent-lab", "version": "1.0"}}, 1)
        if init["protocolVersion"] != "2025-06-18" or "tools" not in init["capabilities"]:
            raise ValueError("协议或工具能力不兼容")
        send("notifications/initialized", {})
        tool = send("tools/list", {}, 2)["tools"][0]
        result = send("tools/call", {"name": tool["name"], "arguments": {"log": log}}, 3)
    return {"count": int(result["content"][0]["text"]), "requests": requests, "responses": responses}


@lesson("fallback", "agent", "模型故障切换", "Model Fallback",
        "在本地模拟限流、空响应和可用模型，复用多智能体实战的路由器。模型返回的动作也要通过校验，成功后才交给下一步。",
        "主模型超时或返回了无法执行的 JSON，怎样优雅降级？",
        "为每个模型限定超时，用同一份任务与校验标准尝试备用模型。HTTP 或格式错误会淘汰该候选，全部淘汰后用本地规则。"
        "如果余下候选都超时，保留进度并退避重试。切换模型时避免重新执行已经成功的外部写操作。",
        "simulated 用可改的状态列表代替网络传输。429 会抛出异常，invalid 返回不合规的动作。"
        "make_router 与在线实战共用，只有 parse_choice 接受的响应才算成功。三个 429 触发本地规则。"
        "三个 timeout 触发等待网络恢复，实战里由后台任务自动重试。",
        {"statuses": ["429", "invalid", "ok"]},
        check=lambda result: result["selected"] == MODELS[2])
def simulate_router(statuses):
    if len(statuses) != len(MODELS) or any(value not in ("429", "timeout", "invalid", "ok") for value in statuses):
        raise ValueError("请为三个模型分别填写 429、timeout、invalid 或 ok")
    events = []
    attempts = []

    def simulated(key, model, instruction, evidence):
        attempts.append(model)
        status = statuses[MODELS.index(model)]
        if status == "invalid":
            return "{}"
        if status == "timeout":
            raise NetworkInterrupted()
        if status != "ok":
            raise RuntimeError(status)
        return json.dumps({"action": "核对原文", "note": "回读原始异常"})

    ask = make_router("demo", MODELS, events.append, simulated)
    try:
        ask("复核员", "选择动作", "HTTP 500", ["核对原文"])
        selected = attempts[-1]
    except NetworkInterrupted:
        selected = "等待网络恢复"
    except RuntimeError:
        selected = "本地规则"
    return {"selected": selected, "events": events}


@lesson("checkpoint", "agent", "断点恢复与幂等", "Checkpoint & Idempotency",
        "模拟生成报告后、写入任务进度前发生中断。恢复时根据稳定任务号检查已发布的文件，避免同一次逻辑操作产生两份结果。",
        "写入操作已经成功，但 Agent 没收到成功响应，重试如何避免重复？",
        "把请求标识持久化，先对账再重试。案例用不可重复创建的文件模拟唯一键。实际使用数据库时可将状态和事件放入同一事务，"
        "外部服务需要幂等键、查询接口或补偿流程。还要校验同一个键下的请求内容是否一致。",
        "工作目录由系统生成。第一次发布后可以模拟漏记进度，第二次调用检查 checkpoint 和产物是否匹配。"
        "文件用 x 模式创建，避免覆盖。对比两种 crash 设置下的恢复轨迹与写入总数。",
        {"crash": True, "report": "连接池耗尽，待复核"},
        check=lambda result: result["writes"] == 1 and "对账" in result["events"][-1])
def resume_job(crash, report):
    events = []
    writes = 0
    with tempfile.TemporaryDirectory() as folder:
        artifact = Path(folder) / "job-1.txt"
        checkpoint = Path(folder) / "done"
        for attempt in range(2):
            if checkpoint.exists():
                events.append("已完成，跳过重试")
                break
            if artifact.exists():
                if artifact.read_bytes() != report.encode("utf-8"):
                    raise ValueError("幂等键冲突")
                events.append("对账成功，补记进度")
            else:
                with artifact.open("x", encoding="utf-8", newline="") as output:
                    output.write(report)
                writes += 1
                events.append("发布报告")
            if attempt == 0 and crash:
                events.append("写入进度前中断")
                continue
            checkpoint.touch()
        return {"writes": writes, "events": events, "done": checkpoint.exists()}
