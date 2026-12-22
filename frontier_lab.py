"""Offline replays for role-specific tool responses and cross-instance prefix reuse."""
import json
import math
from io import StringIO

from registry import lesson
import team


def project_block(token, position):
    # One token per block. Tiny fixed K/V projections with absolute position.
    x = ord(token) / 128
    return ((math.sin(x + position), math.cos(2*x - position)), x * (position + 1))


def attend(blocks):
    query = blocks[-1][0]
    weights = [math.exp(query[0]*key[0] + query[1]*key[1]) for key, _ in blocks]
    return sum(w * row[1] for w, row in zip(weights, blocks)) / sum(weights)


def replay_cache(requests, capacity, share):
    # Insertion-ordered maps provide local LRU. Keys include every prior block.
    pools = [{}, {}]
    steps, outputs = [], []
    for worker, tokens in requests:
        local, peer = pools[worker], pools[1 - worker]
        prefixes = [tokens[:i + 1] for i in range(len(tokens))]
        pin = set(prefixes)
        blocks = []
        local_hits = transfers = evicted_duplicates = 0
        for key in prefixes:
            if key in local:
                blocks.append(local[key])
                local_hits += 1
            elif share and key in peer:
                blocks.append(peer[key])
                transfers += 1
            else:
                break
        reused = len(blocks)
        for i in range(reused, len(tokens)):
            blocks.append(project_block(tokens[i], i))
        for key, block in zip(prefixes, blocks):
            local.pop(key, None)
            if len(local) == capacity:
                candidates = [candidate for candidate in local if candidate not in pin]
                victim = next((c for c in candidates if share and c in peer), candidates[0])
                evicted_duplicates += int(victim in peer)
                del local[victim]
            local[key] = block
        outputs.append(attend(blocks))
        steps.append({"instance": worker, "prefix": tokens, "local": local_hits, "peer": transfers,
                      "recompute": len(tokens) - reused, "duplicate_evictions": evicted_duplicates})
    return {"recomputed": sum(s["recompute"] for s in steps),
            "transfers": sum(s["peer"] for s in steps), "steps": steps, "outputs": outputs}


@lesson(
    "peer-kv", "frontier", "跨实例前缀缓存与去重", "CoRE · Distributed Prefix Caching",
    "一次多轮会话可能在两台实例间切换。用两个有容量上限的本地缓存模拟调度，实际计算标量注意力，"
    "对照独立 LRU 与跨实例读取加重复副本优先回收。按完整前缀匹配，遇到第一个缺口就停止。",
    "增加跨机命中一定能降低首 Token 延迟吗？",
    "只有获得连续前缀且传输、排队和目录查询比重新计算更便宜时才值得。"
    "副本能加速本地复用，也挤占独有块的容量。还应按租户、模型、分词器、适配器和位置配置隔离。"
    "本课借鉴 2026 年 CoRE 预印本的共享和副本回收策略，未实现跨机传输、主机层或 APP 预测器。",
    "每个字符表示一个 Token 块，0 和 1 为调度实例。先对照每轮 local、peer 和 recompute，"
    "再看重写 ABCD 为 ABXD 时，末尾相同的 D 为什么不能单独命中。将所有实例设为 0，再把传输代价设为 2。"
    "代价单位由你假设，未计运行时开销，真实首 Token 延迟需要部署后测量。",
    {"requests": [[0,"ABC"],[1,"ABCD"],[0,"ABXD"],[1,"ABXDE"],[0,"ABCD"]],
     "capacity": 5, "transfer_cost": 0.25},
    check=lambda r: r["shared"]["recomputed"] < r["local"]["recomputed"] and r["max_error"] < 1e-12,
)
def peer_cache(requests, capacity, transfer_cost):
    if (type(capacity) is not int or not 1 <= capacity <= 64
            or not isinstance(requests, list) or not 1 <= len(requests) <= 32):
        raise ValueError("容量为 1–64，每组 1–32 个请求")
    if type(transfer_cost) not in (int, float) or not 0 <= transfer_cost <= 100:
        raise ValueError("传输代价应在 0–100 之间")
    for row in requests:
        if (not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
                or row[0] not in (0, 1) or not isinstance(row[1], str)
                or not 1 <= len(row[1]) <= capacity or not row[1].isascii()):
            raise ValueError("每行应为 [0 或 1, 非空 ASCII 字符串]，每个请求必须放得进单实例")
    local = replay_cache(requests, capacity, False)
    shared = replay_cache(requests, capacity, True)
    reference = [attend([project_block(t, i) for i, t in enumerate(text)]) for _, text in requests]
    for mode in (local, shared):
        mode["estimated_cost"] = mode["recomputed"] + transfer_cost * mode["transfers"]
    return {"local": local, "shared": shared, "max_error": max(abs(x-y) for mode in (local, shared)
            for x, y in zip(reference, mode["outputs"]))}


@lesson(
    "role-context", "frontier", "按角色裁剪工具结果", "Agent Context Engineering · Tool Result Filtering",
    "侦查员只负责选择分组方式，可以先在本机将请求 ID 转为组号，不必把原始片段发给模型三次。"
    "分析员仍能阅读每类样本，复核员能核对引用。对照旧版直接截断与新版结构化输入。",
    "如何证明少传上下文仍能完成任务？",
    "先定义每个动作需要的字段，再用固定动作回放，逐项核对请求分组、候选类别和最终报告。"
    "还需用未见请求实测真实模型的选择准确率和用量。这里仅比较证据 JSON 的 UTF-8 字节，"
    "无法用字符或字节直接得出线上费用变化。",
    "从 log 构建原始索引。侦查员看到行号和组号，分析员保留可追溯的样本。"
    "临时文件中仍保存完整脱敏证据。将两行的 trace_id 改成一样，再比较侦查员拿到的组号。"
    "如果转义让文本超过预算，model_evidence 逐步缩短文本，保留结构和行号。",
    {"log": team.SAMPLE_LOG},
    check=lambda r: r["equivalent"] and r["after_bytes"] < r["before_bytes"] and len(r["roles"]) == 3,
)
def context_replay(log):
    if not log.strip() or len(log.encode()) > 8192 or len(log.splitlines()) > 80:
        raise ValueError("输入非空日志，最多 80 行、8 KiB")
    prompts = {}

    def replay(role, instruction, evidence, options):
        prompts[role] = evidence
        return json.dumps({"action": options[0], "note": "固定动作回放"})

    report = team.run_team(log, replay, lambda _: None)
    files = report["files"]
    index = json.loads(files[team.EVIDENCE])
    hypothesis = json.loads(files[team.HYPOTHESIS])
    selected = {s["line"]: s["text"] for s in index["samples"] if s["line"] in hypothesis["lines"]}
    verified = [f"L{i}  {selected[i]}" for i in sorted(selected)]
    baseline = {team.SCOUT: team.scan(StringIO(log, newline=None)), team.ANALYST: index,
                team.REVIEWER: {"hypothesis": hypothesis, "verified": verified}}
    rows = []
    for role, value in baseline.items():
        old = json.dumps(value, ensure_ascii=False)[:5000]
        rows.append({"role": role, "before": len(old.encode()), "after": len(prompts[role].encode())})
    reference = team.run_team(log, None, lambda _: None)["report"]
    same = report["report"].split("\n\n模型复核意见（待验证）：")[0] == reference
    return {"before_bytes": sum(r["before"] for r in rows), "after_bytes": sum(r["after"] for r in rows),
            "roles": rows, "scout": json.loads(prompts[team.SCOUT]), "equivalent": same,
            "report": reference, "mode": "固定首选动作，仅比较报告正文，未调用在线模型"}
