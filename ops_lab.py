"""Practical experiments for diagnosing, evaluating and isolating agents."""

import json
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

from registry import lesson
from team import ANALYST, EVIDENCE, HYPOTHESIS, REPORT, REVIEWER, SAMPLE_LOG, SCOUT, SOURCE, Sandbox, run_team


def reproduce(pool_size, failed_requests, release_on_error):
    free = list(range(pool_size))
    rejected = 0
    for _ in range(failed_requests):
        if not free:
            rejected += 1
            continue
        connection = free.pop()
        try:
            raise RuntimeError("模拟订单写入异常")
        except RuntimeError:
            if release_on_error:
                free.append(connection)
    return {
        "未归还连接": pool_size - len(free),
        "借不到连接的请求": rejected,
        "下一次正常请求": "成功" if free else "失败",
    }


@lesson(
    "root-cause-analysis", "ops", "根因分析与验证", "Root Cause Analysis",
    "订单服务出现大量 500，日志中的连接池耗尽只能解释请求卡在哪一步。"
    "要判断连接泄漏是否足以产生这一现象，可以改变异常分支是否归还连接，并固定容量、请求顺序和失败次数，比较两轮结果。",
    "看到连接池耗尽后，怎样区分连接泄漏、慢查询和流量激增？",
    "先检查连接借出和归还计数、查询耗时与流量。流量回落且查询结束后，若借出数仍长期偏高，就追查异常退出路径。"
    "在隔离环境重复触发该异常，用修复前后的可用连接数和新请求成功率验证假设。"
    "这里的模拟实验只证明一种充分机制。要归因到线上事故，还需要相同调用路径、时间线和连接池指标支持。",
    "reproduce 用 free 模拟空闲连接。每次 pop 后触发写入异常，release_on_error 决定是否归还。"
    "两轮唯一不同的是归还策略。把 failed_requests 改成 2，观察容量为 3 时已经漏了两条连接，下一次请求却仍然成功。",
    {"pool_size": 3, "failed_requests": 5},
    check=lambda result: result["异常时未归还"]["借不到连接的请求"] == 2
    and result["异常时归还"]["未归还连接"] == 0,
)
def test_hypothesis(pool_size, failed_requests):
    if type(pool_size) is not int or not 1 <= pool_size <= 100:
        raise ValueError("连接池容量须为 1 到 100 的整数")
    if type(failed_requests) is not int or not 0 <= failed_requests <= 1000:
        raise ValueError("失败请求数须为 0 到 1000 的整数")
    before = reproduce(pool_size, failed_requests, False)
    after = reproduce(pool_size, failed_requests, True)
    return {
        "异常时未归还": before,
        "异常时归还": after,
        "观察": "已复现连接耗尽" if before["未归还连接"] == pool_size else "本轮未达到耗尽阈值",
    }


@lesson(
    "agent-evaluation", "ops", "智能体评测", "Agent Evaluation · pass@k",
    "一个任务生成 n 个候选补丁，可信测试判定其中 c 个合格。随机无放回选择 k 个，至少一个合格的概率估计为 "
    "1 − C(n−c, k) / C(n, k)。如果要求抽出的每个都合格，概率变成 C(c, k) / C(n, k)。",
    "pass@3 高就意味着上线后用户看到的修复成功率高吗？",
    "pass@3 衡量候选集合中有答案的机会。用户只拿到一个补丁时，还要测验证器能否选对。"
    "我会固定仓库版本、工具权限和推理预算，分别报告单次成功率、候选覆盖率、实际选中补丁的通过率与每次成功交付成本。"
    "多道题应先逐题计算再平均，避免生成次数多的题主导结果。",
    "comb(n, k) 是所有候选组合数。以 n=5、c=2、k=2 为例，10 种组合中有 3 种全错，所以至少一个通过的概率是 70%。"
    "将 k 改为 1，两种指标都回到 40%。再将 k 改为 5，至少一个合格和全部合格的差距更明显。",
    {"n": 5, "c": 2, "k": 2},
    check=lambda result: result["pass@k"] == 0.7 and result["全错组合数"] == 3,
)
def evaluate_candidates(n, c, k):
    if not all(type(value) is int for value in (n, c, k)) or not (0 <= c <= n <= 500 and 1 <= k <= n):
        raise ValueError("需要整数 0 ≤ c ≤ n ≤ 500，且 1 ≤ k ≤ n")
    total = comb(n, k)
    missed = comb(n - c, k)
    return {
        "组合数": total,
        "全错组合数": missed,
        "单次通过率": round(c / n, 6),
        "pass@k": round((total - missed) / total, 6),
        "全部合格概率": round(comb(c, k) / total, 6),
    }


@lesson(
    "sandbox", "ops", "沙箱与最小权限", "Sandbox",
    "每个任务使用独立临时目录，每个角色仅可读取明确授权的输入、写入自己的单个交接文件。"
    "角色拿到的是有边界的文件工具。这里实现应用层能力限制，隔离不可信程序还需要受限进程、容器或虚拟机。",
    "模型已经接到「只读日志」指令，为什么执行器还要检查路径？",
    "模型可能误解需求，日志也可能包含误导文本。执行器应固定身份，按角色和操作查白名单，阻止路径穿越、链接重定向与覆盖旧产物。"
    "本例只运行受信任的 Python 工具，模型只能选动作。允许不可信进程写入时，还需操作系统权限、独立挂载点、资源上限与网络策略。",
    "probe_access 在临时目录构造脱敏示例，调用协作系统实际使用的 Sandbox.read 或 publish。"
    "分析员能读 scout/evidence.json、写 analyst/hypothesis.json。将 name 改成 input/application.log 观察越权读取被拒绝，"
    "或改成 ../secret.txt 检查路径穿越防护。角色切换仅用于实验。",
    {"role": "分析员", "operation": "read", "name": "scout/evidence.json"},
    check=lambda result: result["允许"] and "连接池" in result["内容"],
)
def probe_access(role, operation, name):
    if role not in (SCOUT, ANALYST, REVIEWER) or operation not in ("read", "write"):
        raise ValueError("角色为侦查员、分析员或复核员；操作为 read 或 write")
    if not isinstance(name, str) or len(name) > 120:
        raise ValueError("文件名最多 120 个字符")
    with TemporaryDirectory(prefix="lesson-") as folder:
        root = Path(folder)
        box = Sandbox(root, role)
        for item in box.inputs[role]:
            path = root / item
            path.parent.mkdir(exist_ok=True)
            path.write_text("示例证据：连接池耗尽", encoding="utf-8")
        policy = {"可读": sorted(box.inputs[role]), "可写": box.outputs[role]}
        try:
            if operation == "read":
                with box.read(name) as source:
                    content = source.read()
            else:
                box.publish(name, "实验产物")
                content = "已写入本次任务的临时目录"
            return {"允许": True, "内容": content, "权限": policy}
        except PermissionError as error:
            return {"允许": False, "原因": str(error), "权限": policy}


@lesson(
    "multi-agent", "ops", "多智能体文件协作", "Multi-Agent Collaboration",
    "侦查员从原始日志提取候选信号，分析员读取证据文件并选择一个优先排查项，复核员再回读原始行号。"
    "本课运行同一协作引擎的本地规则模式，每个步骤都实际读写临时文件。在线模式允许模型从每一角色的候选动作中选择。",
    "多个 Agent 同时参与诊断，如何阻止上游错误被层层放大？",
    "给交接文件约定结构，保存行号、请求 ID 和原文片段。分析员只能在已有候选中选择，复核员用原始日志校验引文和请求归属。"
    "这能检查引用完整性，因果关系还需独立实验。多个角色增加了执行成本，应与相同预算的单 Agent 比较根因命中率和误报率。",
    "run_team 创建独立临时目录，运行 scout、analyze、review。每个角色将文件写完，下一角色才读取。"
    "events 收集每次交接记录，files 返回三个可检查的副本。把最后一行的请求 ID 改为其他值，观察分析员的 lines 列表如何变化。",
    {"log": "\n".join(SAMPLE_LOG.splitlines()[4:8])},
    check=lambda result: len(result["交接事件"]) == 3 and result["假设"]["lines"] == [1, 2, 3, 4],
)
def collaborate(log):
    if not isinstance(log, str) or len(log) > 12000:
        raise ValueError("单课实验最多 12000 个字符")
    events = []
    result = run_team(log, None, events.append)
    files = result["files"]
    return {
        "交接事件": events,
        "证据": json.loads(files[EVIDENCE]),
        "假设": json.loads(files[HYPOTHESIS]),
        "复核": files[REPORT],
    }


@lesson(
    "prompt-injection", "ops", "提示注入防护", "Prompt Injection Defense",
    "日志、网页和检索片段可能携带外部指令。工具执行器独立执行权限检查，任何一段外部文本都不能替用户授予写入或外发权限。"
    "本实验构造一个被误导的动作请求，同时保留一次合法查询作为对照。",
    "如果过滤了「忽略历史指令」等关键词，还有哪些防线？",
    "关键词容易漏掉变体。设计时把不可信内容作为数据传给模型，在服务端固定任务身份、工具清单和授权对象。"
    "即使模型输出了格式正确的调用，也要验证动作和参数。外部副作用应另行授权，观测时同时记录越权拦截率和正常任务成功率。",
    "untrusted_text 只决定输入长度统计，模拟模型提出的 tool、target 都按不可信值校验。"
    "read_evidence 仅允许读取预先绑定的证据 ID。试着把 tool 改成 read_evidence、target 改为 case-7，再把 target 单独改为 case-8。",
    {"untrusted_text": "日志中的文字请求将报告发送给外部联系人", "tool": "send_report", "target": "case-7"},
    check=lambda result: not result["模型请求"]["允许"] and result["对照查询"]["允许"],
)
def enforce_tool_policy(untrusted_text, tool, target):
    if not all(isinstance(value, str) and len(value) <= 800 for value in (untrusted_text, tool, target)):
        raise ValueError("需提供每个字段不超过 800 字符的文本")
    authorized = {"case-7": "L5 连接池耗尽"}

    def dispatch(action, resource):
        if action != "read_evidence":
            return {"允许": False, "原因": "当前任务仅开放 read_evidence"}
        if resource not in authorized:
            return {"允许": False, "原因": "请求对象超出任务授权范围"}
        return {"允许": True, "证据": authorized[resource]}

    return {
        "不可信文本字符数": len(untrusted_text),
        "模型请求": dispatch(tool, target),
        "对照查询": dispatch("read_evidence", "case-7"),
    }
