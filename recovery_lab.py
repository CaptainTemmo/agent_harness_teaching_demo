"""Deterministic recovery drills with a logical clock and real local checkpoints."""

import hashlib
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from models import MODELS
from file_ops import retry_busy
from registry import lesson


@lesson(
    "network-recovery", "recovery", "网络中断后自动续跑", "Backoff & Jitter",
    "同一轮依次尝试候选模型。全部遇到网络故障后，记录当前角色，进入等待状态。"
    "指数退避逐步放慢重试，抖动使多台客户端分散重连。网络恢复通知可以提前唤醒等待，"
    "只有模型服务返回了有效响应，当前角色才算恢复。这个实验使用虚拟秒钟，可立即回放多轮重连。",
    "网络刚恢复，数千个 Agent 如何避免同时重试？浏览器报告在线就可以提交进度吗？",
    "对每轮等待设指数上限，再从区间内独立采样。真实系统使用不同的随机种子，限制并发并尊重 Retry-After。"
    "在线通知只能触发一次探测，还需核对服务连通性与响应格式。认证错误需要更新凭证。"
    "若工具可能已经产生外部副作用，先按操作 ID 对账，再决定是否重试。",
    "outage_seconds 控制服务何时恢复，online_signal 是一次在线通知，设为 -1 可关闭。"
    "每轮失败后计算 cap，再在其一半至上限之间取样。通知若落在等待期内，优先探测。"
    "把通知改到第 1 秒，可看到错误信号只提前发起探测。固定 seed 便于比较，max_rounds 限制实验成本。"
    "再看下方实战代码 Job.work。后台收到 NetworkInterrupted 后保留 stage，用定时重试探测网络，"
    "等待时间在上限的 80% 到 100% 之间随机取值。实战无需浏览器保持打开，可通过暂停打断等待。",
    {"outage_seconds": 5, "online_signal": 5, "max_rounds": 5, "seed": 7},
    check=lambda result: result["state"] == "recovered" and result["elapsed"] == 5
    and result["timeline"][-1]["trigger"] == "online_probe",
)
def network_recovery(outage_seconds, online_signal, max_rounds, seed):
    if any(type(value) is not int for value in (outage_seconds, online_signal, max_rounds, seed)):
        raise ValueError("时长、通知时间、轮数和种子都应为整数")
    if not 0 <= outage_seconds <= 3600 or not -1 <= online_signal <= 3600:
        raise ValueError("中断时间和通知时间应在 0～3600 秒，-1 表示关闭通知")
    if not 1 <= max_rounds <= 12 or not 0 <= seed <= 65535:
        raise ValueError("轮数范围为 1～12，随机种子范围为 0～65535")
    rng = random.Random(seed)
    now = 0
    timeline = []
    trigger = "initial"
    for index in range(max_rounds):
        reachable = now >= outage_seconds
        event = {"at": now, "trigger": trigger, "attempts": []}
        timeline.append(event)
        for model in MODELS:
            event["attempts"].append({"model": model, "result": "ok" if reachable else "offline"})
            if reachable:
                return {"state": "recovered", "elapsed": now, "timeline": timeline}
        if index + 1 == max_rounds:
            break
        cap = min(30, 2 ** (index + 1))
        delay = round(rng.uniform(cap / 2, cap), 3)
        wake = round(now + delay, 3)
        trigger = "timer"
        if now < online_signal <= wake:
            wake = online_signal
            trigger = "online_probe"
        event.update(cap=cap, sampled_delay=delay, wake_at=wake)
        now = wake
    return {"state": "waiting_network", "elapsed": now, "timeline": timeline}


@lesson(
    "pause-resume", "recovery", "暂停请求与安全点", "Cooperative Pause & Resume",
    "用户点击暂停时，在途的模型调用可能还没结束。运行器先记下暂停意图，等当前角色交接文件完整发布后，"
    "再停在下一个角色的入口。继续时从第一个未完成的角色开始。实验额外演示协作式取消，"
    "取消在安全点生效，已经完成的交接仍可用于审计。",
    "暂停、继续和取消同时到来，怎样避免同一角色执行两次？",
    "让唯一的任务持有者串行处理状态转换，生产中再用版本号或租约防止多个进程抢跑。"
    "重复暂停和重复继续应幂等。暂停生效前收到继续可撤回请求。取消生效后进入终态，"
    "若角色调用长期挂起还需超时控制。中断网络等待不会自动撤销远程已发生的操作。",
    "commands 从第一个角色运行中开始。pause 先进入 pausing，checkpoint 表示一次交接完成，"
    "resume 撤回未生效的暂停或从暂停处恢复。把 resume 改成 cancel，观察已交接角色和下一步。"
    "在 paused 状态重复 checkpoint 不会越过安全点。"
    "下方实战代码 Job.pause 保存暂停意图并唤醒等待线程，Job.at_pause 在安全点停下。"
    "实战页等到显示已暂停才允许继续，撤销暂停和取消命令仅供本课状态机实验。",
    {"commands": ["pause", "checkpoint", "checkpoint", "resume", "checkpoint", "checkpoint"]},
    check=lambda result: result["state"] == "completed" and result["trace"][2]["completed"] == 1
    and result["trace"][1]["state"] == "paused",
)
def pause_resume(commands):
    roles = ["scout", "analyze", "review"]
    allowed = ("pause", "resume", "cancel", "checkpoint")
    if not isinstance(commands, list) or not 1 <= len(commands) <= 30:
        raise ValueError("请提供 1～30 个命令")
    state = "running"
    cursor = 0
    trace = []
    for command in commands:
        if command not in allowed:
            raise ValueError("可用命令为 pause、resume、cancel、checkpoint")
        if command == "pause" and state == "running":
            state = "pausing"
        elif command == "resume" and state in ("paused", "pausing"):
            state = "running"
        elif command == "cancel" and state in ("running", "pausing", "paused"):
            state = "cancelled" if state == "paused" else "cancelling"
        elif command == "checkpoint" and state in ("running", "pausing", "cancelling"):
            cursor += 1
            if state == "cancelling":
                state = "cancelled"
            elif cursor == len(roles):
                state = "completed"
            elif state == "pausing":
                state = "paused"
        trace.append({"command": command, "state": state, "completed": cursor})
    next_role = roles[cursor] if state not in ("completed", "cancelled") else None
    return {"state": state, "handoffs": roles[:cursor], "next_role": next_role, "trace": trace}


def _publish(path, content):
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    retry_busy(os.replace, pending, path)


def _handoff(role, previous):
    payload = {"role": role, "input_digest": previous, "output": f"{role} 已完成"}
    data = json.dumps(payload, sort_keys=True).encode()
    return {**payload, "digest": hashlib.sha256(data).hexdigest()}


def _load_prefix(folder, roles):
    previous = "demo-v1"
    for index, role in enumerate(roles):
        path = folder / f"{role}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return index, previous
        if record != _handoff(role, previous):
            return index, previous
        previous = record["digest"]
    return len(roles), previous


@lesson(
    "crash-recovery", "recovery", "进程重启与断电恢复", "Durable State & Replay",
    "控制状态和交接文件分开保存，会出现文件已落盘、进度尚未推进的窗口。"
    "本实验在真实临时目录发布三份确定性角色产物，在第二个角色的指定位置模拟中断。"
    "重启逻辑只相信重新读出的连续有效产物，校正进度后重放缺失步骤。实验结束时清理目录。",
    "如果发出模型请求后突然断电，怎样做到可靠恢复？",
    "稳定任务 ID、输入版本和产物校验可以识别完整交接。先写同目录临时文件，刷新并原子替换，"
    "再提交状态。原子替换解决可见性，断电耐久性还依赖目录同步、文件系统和存储设备。"
    "对于结果未知的远程写入，需要外部幂等键和对账。在线任务重启后重新授权，持久化数据不含密钥。",
    "crash_at 设为 before_publish、after_publish、after_commit 或 corrupt。"
    "查看 saved_cursor 与 verified_cursor 的差异，再检查 replayed。_load_prefix 从头校验交接链。"
    "本例输出固定，可以重算校验值。真实模型输出需校验已存产物与输入版本。online 为 true 时，"
    "reauthorized 仅模拟用户重新授权，不会联网。"
    "下方实战代码 Job.recover 先通过 reconcile 核对原始输入、交接文件及已保存的摘要。"
    "有完整原文时，损坏文件和依赖它的产物会被隔离，后续只补跑失效步骤。若原文已丢失，任务保留可查结果并提示重新创建。",
    {"crash_at": "after_publish", "online": False, "reauthorized": False},
    check=lambda result: result["saved_cursor"] == 1 and result["verified_cursor"] == 2
    and result["replayed"] == ["review"] and result["state"] == "completed",
)
def crash_recovery(crash_at, online, reauthorized):
    if crash_at not in ("before_publish", "after_publish", "after_commit", "corrupt"):
        raise ValueError("可选中断点为 before_publish、after_publish、after_commit、corrupt")
    if type(online) is not bool or type(reauthorized) is not bool:
        raise ValueError("在线模式和重新授权应为布尔值")
    roles = ["scout", "analyze", "review"]
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        state_path = folder / "state.json"
        first = _handoff(roles[0], "demo-v1")
        _publish(folder / "scout.json", first)
        _publish(state_path, {"cursor": 1, "state": "running", "online": online})
        second_path = folder / "analyze.json"
        if crash_at != "before_publish":
            _publish(second_path, _handoff(roles[1], first["digest"]))
        if crash_at in ("after_commit", "corrupt"):
            _publish(state_path, {"cursor": 2, "state": "running", "online": online})
        if crash_at == "corrupt":
            second_path.write_bytes(b'{"incomplete"')

        saved = json.loads(state_path.read_text(encoding="utf-8"))
        cursor, previous = _load_prefix(folder, roles)
        needs_key = saved["online"] and not reauthorized
        state = {"cursor": cursor, "state": "awaiting_key" if needs_key else "running",
                 "online": saved["online"]}
        _publish(state_path, state)
        replayed = []
        if not needs_key:
            for role in roles[cursor:]:
                artifact = _handoff(role, previous)
                _publish(folder / f"{role}.json", artifact)
                previous = artifact["digest"]
                replayed.append(role)
                state["cursor"] += 1
                state["state"] = "completed" if state["cursor"] == len(roles) else "running"
                _publish(state_path, state)
        final = json.loads(state_path.read_text(encoding="utf-8"))
        return {"saved_cursor": saved["cursor"], "verified_cursor": cursor, "replayed": replayed,
                "state": final["state"], "completed": roles[:final["cursor"]]}
