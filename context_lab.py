"""可独立调用的上下文与算法实验。所有样例离线运行。"""

import math
import tempfile
from pathlib import Path

from registry import lesson


def _integer(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"请输入 {lower} 到 {upper} 的整数")


def _number(value, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError(f"请输入 {lower} 到 {upper} 之间的有限数值")


def _text(value, limit=4096):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"请输入 1 至 {limit} 个字符的非空文本")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError("文本包含无效的 Unicode 字符") from None


@lesson(
    "context-engineering", "context", "上下文工程", "Context Engineering",
    "排查订单接口的 500 时，模型需要知道用户要解决什么、有哪些可靠证据、下一步能做什么。"
    "先固定任务和约束，再按相关性挑选证据，让每一条入选记录都能追溯到原文。"
    "本实验给日志留出独立的字符预算，演示如何在同一请求的异常、表面症状和无关告警之间做选择。",
    "日志太长，只把最近的几行发给模型会怎样？你会怎样改进并验证？",
    "最近的日志可能只有重试和 HTTP 500，最初的异常已经被挤出窗口。"
    "我会先以请求 ID 缩小范围，再保留异常栈、前置事件和响应，按时间排序并附行号。"
    "截不下的内容保留外部引用。固定同一批故障和相同 token 预算，比较按时间截取与按证据选择的根因命中率、引用准确率和耗时。"
    "相关性打分只是启发式，最早发生的错误也要用代码和请求链路验证。",
    "events 里每条记录有行号、请求 ID、优先级和原文。先按 trace_id 过滤，再按优先级从高到低尝试装入 max_chars，最后按行号还原时间线。"
    "默认保留连接池及其超时证据。把 max_chars 改成 22，查看丢掉的行号，思考还缺哪些证据。字符数只度量证据文本，生产环境按目标模型分词计算完整请求。",
    {"trace_id": "A17", "max_chars": 46},
    check=lambda result: result["入选行号"] == [12, 14, 18] and result["已用字符"] <= 46,
)
def assemble_context(trace_id, max_chars):
    _text(trace_id, 32)
    _integer(max_chars, 1, 10000)
    events = [
        (11, "B02", 3, "支付服务连接失败"),
        (12, "A17", 3, "连接池已满，100/100"),
        (14, "A17", 2, "获取数据库连接超时"),
        (18, "A17", 1, "创建订单失败，HTTP 500"),
        (19, "A17", 0, "记录访问日志，准备上报统计数据"),
    ]
    candidates = [row for row in events if row[1] == trace_id]
    selected, skipped = [], []
    used = 0
    for line, _, priority, message in sorted(candidates, key=lambda row: -row[2]):
        if used + len(message) <= max_chars:
            selected.append((line, message))
            used += len(message)
        else:
            skipped.append(line)
    selected.sort()
    return {
        "任务": f"定位请求 {trace_id} 的故障，仅根据可引用的记录判断。",
        "入选行号": [line for line, message in selected],
        "证据": [f"L{line}  {message}" for line, message in selected],
        "已用字符": used,
        "预算不足跳过": skipped,
        "过滤的其他请求": len(events) - len(candidates),
    }


@lesson(
    "context-offloading", "context", "上下文卸载", "Context Offloading",
    "把长日志、构建输出等原文保存在工作区，只给模型一个小型引用。模型能按需回读证据，避免每轮带着整份内容。"
    "本实验在受控临时目录创建真实文件，使用行号定位片段，退出时自动清理。",
    "模型读到摘要后发现证据不足，怎样确保它能找回同一份原始日志？",
    "按任务保存不可变快照，引用中记录文件 ID、版本或内容摘要和行号范围。工具把 ID 映射到授权目录，校验版本后返回有限片段。"
    "文件过期应明确报告，不能偷偷改读新版。频繁随机访问时可额外建字节偏移索引，让定位开销从每次全表扫描降到一次索引加局部读取。",
    "临时目录和文件名由程序创建，调用者只传行数、定位行和半径。写完后重新打开文件，枚举行号到窗口末端就停止。"
    "调整 radius 查看回传量变化。引用只在这次调用内有效，多轮 Agent 需将快照生命周期延长到整个任务。",
    {"rows": 1000, "target_line": 527, "radius": 1},
    check=lambda result: result["回传行数"] == 3 and "ERROR" in result["片段"][1] and result["已清理"],
)
def offload_log(rows, target_line, radius):
    _integer(rows, 1, 20000)
    _integer(target_line, 1, rows)
    _integer(radius, 0, 10)
    start = max(1, target_line - radius)
    end = min(rows, target_line + radius)
    with tempfile.TemporaryDirectory(prefix="lesson-") as folder:
        path = Path(folder) / "events.log"
        with path.open("w", encoding="utf-8") as stream:
            for line in range(1, rows + 1):
                status = "ERROR pool exhausted" if line == target_line else "INFO ok"
                stream.write(f"L{line} {status}\n")
        excerpt = []
        with path.open(encoding="utf-8") as stream:
            for line, text in enumerate(stream, 1):
                if line >= start:
                    excerpt.append(text.rstrip())
                if line == end:
                    break
    return {
        "引用": f"events.log#L{start}-L{end}",
        "原始行数": rows,
        "扫描行数": end,
        "回传行数": len(excerpt),
        "片段": excerpt,
        "已清理": not path.exists(),
    }


@lesson(
    "context-compaction", "context", "上下文压缩", "Context Compaction",
    "长任务中的旧消息会积累大量重复结果。压缩时可以将早期观测变成结构化状态，保留用户约束、可回查的证据和待证假设，近期对话则原样留下。"
    "这里用确定性的分类与去重演示信息保留策略，实际系统也可使用模型生成摘要。",
    "如何发现一次压缩破坏了 Agent 后续的推理？",
    "先约定必须保留的字段，例如用户禁止修改生产库、故障请求 ID、未完成的验证和工具调用关系。"
    "自动对比压缩前后这些字段，再从压缩点恢复同一任务，比较最终测试通过率和证据引用准确率。"
    "假设与事实要分开，丢失或冲突时回读原始事件。非常短的历史加上摘要结构后反而会变长，需要比较实际 token 数再决定是否采用。",
    "history 每行以类别和竖线开头。早期记录按类别去重，普通调试信息只计数，最近 keep_recent 行保留原文。"
    "把 keep_recent 改成 0，检查最后的待办是否仍在状态里。这里即使日志中出现重复行也只删完全相同的记录。",
    {"history": "约束|只读排查\n事实|L12 连接池已满\n调试|已读取 500 行\n事实|L12 连接池已满\n假设|连接泄漏\n待办|复现异常分支", "keep_recent": 1},
    check=lambda result: result["历史状态"]["事实"] == ["L12 连接池已满"] and result["省略记录数"] == 2,
)
def compact_history(history, keep_recent):
    _text(history, 12000)
    _integer(keep_recent, 0, 100)
    lines = history.splitlines()
    cut = max(0, len(lines) - keep_recent)
    state = {name: [] for name in ("约束", "事实", "假设", "待办")}
    omitted = 0
    for line in lines[:cut]:
        kind, separator, content = line.partition("|")
        if not separator or not content.strip() or kind not in (*state, "调试"):
            raise ValueError("历史行格式应为 类别|内容，类别可选约束、事实、假设、待办、调试")
        if kind == "调试" or content in state[kind]:
            omitted += 1
        else:
            state[kind].append(content)
    return {"历史状态": state, "近期原文": lines[cut:], "省略记录数": omitted}


@lesson(
    "token-budget", "context", "Token 预算", "Token Budget",
    "窗口是一次模型请求可用的总容量。系统指令、工具描述、用户问题和历史都占用输入空间，还要预留模型输出和下一轮工具结果。"
    "给每一类内容设置预算后，系统能在发起请求前选择直传、检索或压缩。",
    "为什么同样大小的中文说明和日志可能走不同的输入路径？",
    "文件字节数、字符数和 token 数是三种度量。UUID、地址和数字的分词方式取决于 tokenizer。"
    "我会先用字节数快速筛掉明显超大的输入，再用目标模型的分词器或供应商计数接口计算完整消息，包括包装与工具定义。"
    "模型降级后也要重算窗口与输出限制。历史本身已经超额时，单纯缩小日志片段仍可能溢出。",
    "这里参数单位均为事先统计好的 token。fixed 表示指令、工具和问题之和，reserve 包含输出与后续工具预算。"
    "试着把 log_tokens 改为 42000 和 42001，观察边界。把 history 提高到 100000 触发先压缩的分支。",
    {"window": 128000, "fixed": 14000, "history": 16000, "reserve": 56000, "log_tokens": 2500000},
    check=lambda result: result["日志预算"] == 42000 and result["策略"] == "外部存储，按需检索",
)
def allocate_tokens(window, fixed, history, reserve, log_tokens):
    _integer(window, 1, 1000000000)
    for amount in (fixed, history, reserve, log_tokens):
        _integer(amount, 0, 1000000000)
    remaining = window - fixed - history - reserve
    if fixed + reserve > window:
        strategy = "缩减固定输入或预留，或更换窗口"
    elif remaining < 0 or (remaining == 0 and log_tokens > 0 and history > 0):
        strategy = "先压缩历史"
    elif remaining == 0 and log_tokens > 0:
        strategy = "先为证据腾出空间"
    elif log_tokens <= remaining:
        strategy = "直接放入上下文"
    else:
        strategy = "外部存储，按需检索"
    return {"日志预算": max(remaining, 0), "直传超出": max(0, log_tokens - remaining), "策略": strategy}


@lesson(
    "progressive-disclosure", "context", "渐进式加载", "Progressive Disclosure",
    "先把工具目录或文档索引展示给模型，命中某个主题后再展开详细步骤。这样可以把大量低频的规则和参数留在当前请求之外。"
    "这一过程要同时关注节约的输入量和额外工具往返的延迟。",
    "如果系统有 500 个工具，是否应该把所有 schema 都给模型？",
    "先提供领域目录和少量关键入口，再根据任务召回候选工具，按需加载完整参数、例子与权限说明。"
    "对高频工具可以直接预载，低频工具用搜索补齐。若第一轮目录召回失败，要能扩大检索范围。"
    "对比工具选择准确率、参数错误率、轮次和总延迟，避免省下输入 token 却多走好几次网络请求。",
    "catalog 保存摘要和完整操作说明。第一级只返回索引，第二级附上所选主题的说明，第三级补充样例。"
    "把 level 依次改成 1、2、3，观察实际暴露的字符数。所有资料预置在内存，本实验模拟模型可见范围。",
    {"topic": "数据库", "level": 2},
    check=lambda result: "说明" in result["可见内容"] and "示例" not in result["可见内容"],
)
def disclose_topic(topic, level):
    _integer(level, 1, 3)
    _text(topic, 32)
    catalog = {
        "数据库": ("分析连接池", "按请求查借出与归还次数，对照池容量。", "借出 100 次、归还 95 次，检查未归还的 5 次。"),
        "缓存": ("排查命中率", "比较同一时段的命中数和总请求数。", "80 次命中 / 100 次请求 = 80%。"),
        "网关": ("检查接口耗时", "关联上游超时与下游处理时间。", "网关等待 2 秒，数据库用时 3 秒。"),
    }
    if topic not in catalog:
        raise ValueError("topic 可选数据库、缓存、网关")
    visible = {"索引": [f"{name} · {info[0]}" for name, info in catalog.items()]}
    if level >= 2:
        visible["说明"] = catalog[topic][1]
    if level >= 3:
        visible["示例"] = catalog[topic][2]
    return {"可见内容": visible, "展示字符数（含结构）": len(str(visible))}


@lesson(
    "lost-in-the-middle", "context", "长上下文中的位置效应", "Lost in the Middle",
    "在某些长上下文任务中，答案所在位置会影响模型利用证据的能力。验证时要控制文本长度和干扰内容，把同一证据移到开头、中间和末尾。"
    "本实验生成三份配对输入，并用只读首尾的检索器演示漏检。原文完整送入真实模型后才能测出该模型的位置效应。",
    "中间位置的正确率低，就能断言模型有位置偏差吗？",
    "先检查原文是否在客户端、工具输出或请求构建阶段被截断。然后固定问题、干扰项、模型参数和文本总长度，只改变证据位置。"
    "对多组样本随机排列干扰项并重复推理，比较各位置的准确率及不确定性。若有差距，可尝试按问题重新检索、重排或单独列出证据，再检查收益和成本。",
    "cases 用同一批记录构建三种位置。edge_width 表示模拟检索器从两端各看几条。默认中间证据在原文里，却不在首尾片段里。"
    "把 edge_width 调到 5 观察差异。这里只测可见性，不产生虚构的 LLM 准确率。",
    {"count": 9, "edge_width": 2},
    check=lambda result: [case["首尾检索命中"] for case in result["位置对照"]] == [True, False, True],
)
def position_probe(count, edge_width):
    _integer(count, 3, 101)
    _integer(edge_width, 1, count)
    evidence = "A17:503"
    distractors = [f"B{index:02}:200" for index in range(count - 1)]
    cases = []
    for label, index in [("开头", 0), ("中间", count // 2), ("末尾", count - 1)]:
        records = distractors.copy()
        records.insert(index, evidence)
        visible = records[:edge_width] + records[-edge_width:]
        cases.append({
            "位置": label,
            "第几条": index + 1,
            "完整输入": " ".join(records),
            "首尾检索命中": evidence in visible,
        })
    return {"问题": "请求 A17 的状态码是多少？", "位置对照": cases, "测量对象": "首尾检索器，未调用 LLM"}


@lesson(
    "prompt-caching", "context", "提示词前缀缓存", "Prompt Caching",
    "相邻请求若有完全相同的前缀，某些推理服务可以复用前缀的计算结果。通常把稳定的指令和工具定义放在前面，时间戳与用户问题放在后面。"
    "命中部分仍占用上下文窗口。真实命中还取决于模型、分词、服务路由、缓存有效期及最小块等条件。",
    "为什么复用上一轮提示词后，费用可能下降但仍发生上下文超限？",
    "前缀缓存优化了重复输入的计算成本，模型仍需在这次推理中关注整段输入。"
    "想腾出上下文空间，需要压缩历史、缩短工具输出或按需检索。上线后应看供应商返回的缓存命中 token、首字延迟和总费用，"
    "并确保租户隔离。不能把相似文本的回答直接当作当前问题的缓存答案。",
    "把空格分隔的词当作教学用 token。zip 逐个比较两段前缀，一遇差异立即停止；共同长度按 block_size 向下取整。"
    "修改 current 的第一个词会使命中归零。这里只模拟块匹配，结果与真实服务的 tokenizer 和计费无关。",
    {"previous": "只读 日志 助手 搜索 关联 验证 查询 A17", "current": "只读 日志 助手 搜索 关联 验证 查询 B02", "block_size": 2},
    check=lambda result: result["模拟复用词数"] == 6 and result["仍占窗口词数"] == 8,
)
def prefix_cache(previous, current, block_size):
    _text(previous)
    _text(current)
    _integer(block_size, 1, 1024)
    old, new = previous.split(), current.split()
    common = 0
    for before, after in zip(old, new):
        if before != after:
            break
        common += 1
    reused = common // block_size * block_size
    return {
        "相同前缀词数": common,
        "模拟复用词数": reused,
        "需新计算词数": len(new) - reused,
        "仍占窗口词数": len(new),
        "复用部分": " ".join(new[:reused]),
    }


@lesson(
    "tool-output-truncation", "context", "工具输出截断", "Tool Output Truncation",
    "工具一次可能返回上万行。给每次观测设置上限，并明确告诉模型哪里被省略，才能继续定位证据。"
    "命令开头常有测试名称和环境，末尾常有失败摘要，首尾截取可以作为基线。",
    "如果真正的根因在中间，怎么兼顾输出限制和证据完整性？",
    "把完整输出保存在任务目录，返回行数、文件引用、截断标志及可继续读取的游标。"
    "结构化命令可优先返回失败用例和异常栈，模型再用行号回读。若上游进程已丢掉原文，模型无法从截断标记恢复遗漏信息，"
    "因此完整产物应在截断前写入，且对超长单行也要设置资源限制。",
    "结果预留一个字符给省略号，剩余空间由开头和末尾分摊。返回的区间从 0 开始，左闭右开，可用 text[start:end] 回查。"
    "调整 max_chars 到原文长度以上，观察截断标志。本例按字符切片，真实执行器应同时约束字节和 token。",
    {"text": "运行订单测试 → 环境准备完成 → SQL 超时 → 自动重试 → 失败 1 项", "max_chars": 20},
    check=lambda result: result["已截断"] and len(result["可见片段"]) == 20 and result["可见片段"].endswith("失败 1 项"),
)
def truncate_observation(text, max_chars):
    _text(text, 16000)
    _integer(max_chars, 3, 16000)
    if len(text) <= max_chars:
        return {"可见片段": text, "已截断": False, "省略区间": None}
    head_size = max_chars // 2
    tail_size = max_chars - 1 - head_size
    end = len(text) - tail_size
    return {
        "可见片段": text[:head_size] + "…" + text[end:],
        "已截断": True,
        "省略区间": [head_size, end],
        "省略字符数": end - head_size,
    }


@lesson(
    "attention", "algorithm", "缩放点积注意力", "Scaled Dot-Product Attention",
    "单个查询向量 Q 与各个键 K 做点积，除以键维度的平方根，再用 softmax 得到总和为 1 的权重。"
    "对值 V 加权求和得到当前位置的表示。这里用二维 Q、K 和标量 V 展示单头、单个查询的计算。",
    "点积为什么要除以 √d？因果掩码应该在什么位置加入？",
    "若 Q、K 各维独立、均值为 0、方差为 1，d 项乘积之和的方差约为 d。"
    "除以 √d 能让分数尺度更稳定，减轻 softmax 饱和。自回归模型在 softmax 之前屏蔽未来位置，"
    "等价于给对应分数加负无穷。先归一化再简单清零会使剩余权重之和小于 1。",
    "query 是二维向量，position 从 1 开始。切片只保留当前及过去的键，scores 减去最大值后取指数避免溢出。"
    "换成 [0, 0] 时所有可见位置等权。把 position 从 3 改到 2，观察未来位置权重归零。",
    {"query": [2, 0], "position": 3},
    check=lambda result: result["注意力权重"][0] > result["注意力权重"][1] > result["注意力权重"][2],
)
def scaled_attention(query, position):
    if not isinstance(query, list) or len(query) != 2:
        raise ValueError("query 需要两个数字")
    for coordinate in query:
        _number(coordinate, -1000, 1000)
    keys = [(1, 0), (0, 1), (-1, 0)]
    values = [10, 20, 30]
    _integer(position, 1, len(keys))
    scores = [
        sum(left * right for left, right in zip(query, key)) / math.sqrt(len(key))
        for key in keys[:position]
    ]
    peak = max(scores)
    unnormalized = [math.exp(score - peak) for score in scores]
    total = sum(unnormalized)
    weights = [weight / total for weight in unnormalized] + [0.0] * (len(keys) - position)
    output = sum(value * weight for value, weight in zip(values, weights))
    return {
        "可见分数": [round(score, 5) for score in scores],
        "注意力权重": [round(weight, 6) for weight in weights],
        "加权结果": round(output, 6),
    }


@lesson(
    "top-p", "algorithm", "核采样", "Top-p Sampling",
    "给定下一个 token 的概率分布，按概率降序选取累计概率达到 p 的最短前缀，再把保留的概率归一化并采样。"
    "候选数会随分布的集中程度变化，同样的 p 在高置信度位置可能只留下一个词。",
    "Temperature、Top-k 和 Top-p 会如何改变生成结果？",
    "温度通常通过 logits 除以正数 T 后再 softmax 改变分布，温度越低分布越尖锐。Top-k 固定候选数量，"
    "Top-p 固定需要覆盖的最小概率质量。先改温度再做核采样会改变保留集合。"
    "要求稳定的工具参数时可以降低随机性，但仍需在执行层做 schema 和权限校验。",
    "candidates 已按概率排序，达到阈值时包含让累计概率越过阈值的那一项。draw 代表固定的均匀随机数，使实验可复现。"
    "把 top_p 从 0.8 改成 0.5，观察候选集合；固定 top_p 改 draw，则只改变采样结果。",
    {"top_p": 0.8, "draw": 0.75},
    check=lambda result: result["选中"] == "查源码" and len(result["归一化概率"]) == 2,
)
def nucleus_sampling(top_p, draw):
    _number(top_p, 0, 1)
    _number(draw, 0, 1)
    if top_p == 0 or draw == 1:
        raise ValueError("要求 0 < top_p ≤ 1，0 ≤ draw < 1")
    candidates = [("查日志", 0.5), ("查源码", 0.3), ("跑测试", 0.15), ("完成", 0.05)]
    kept = {}
    mass = 0.0
    for token, probability in candidates:
        kept[token] = probability
        mass += probability
        if mass >= top_p:
            break
    probabilities = {token: weight / mass for token, weight in kept.items()}
    cumulative = 0.0
    chosen = next(reversed(kept))
    for token, probability in probabilities.items():
        cumulative += probability
        if draw < cumulative:
            chosen = token
            break
    return {
        "保留概率质量": round(mass, 6),
        "归一化概率": {token: round(prob, 6) for token, prob in probabilities.items()},
        "选中": chosen,
    }


@lesson(
    "lora", "algorithm", "低秩微调", "LoRA",
    "冻结已有线性层 W，用两个瘦矩阵 A、B 表示增量 ΔW = (α/r)BA。"
    "模型对输入 x 的输出由原来的 Wx 加上 (α/r)B(Ax) 得到。这里手算一次秩为 1 的前向传播，展示参数增量如何改变结果。",
    "LoRA 为什么能减少训练成本？推理时一定会增加延迟吗？",
    "形状为 m×n 的权重若全量更新，需要训练 mn 个参数。LoRA 训练 r(m+n) 个参数，低秩时显著降低梯度和优化器状态的显存。"
    "基础权重和前向激活仍占空间，不能按参数比例推算整体显存。部署单个适配器时可以预先将增量合并进 W；"
    "需要动态切换适配器时，保留低秩分支会产生额外计算。",
    "base 是 3×4 的冻结权重，down 是 1×4，up 是 3×1。先将输入投影成一个标量，再恢复成三维增量。"
    "调整 alpha 到 0，确认适配器不再改变输出。此处只演示给定参数的前向运算，不执行梯度更新。",
    {"vector": [1, 2, 3, 4], "alpha": 0.5},
    check=lambda result: result["适配后输出"] == [0.0, 2.0, 4.0] and result["可训练参数"] == 7,
)
def lora_forward(vector, alpha):
    if not isinstance(vector, list) or len(vector) != 4:
        raise ValueError("vector 需要四个数字")
    for value in vector:
        _number(value, -1000, 1000)
    _number(alpha, 0, 128)
    base = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    down = [1, 0, -1, 0]
    up = [1, 0, -1]
    original = [sum(weight * item for weight, item in zip(row, vector)) for row in base]
    projection = sum(weight * item for weight, item in zip(down, vector))
    delta = [alpha * weight * projection for weight in up]
    return {
        "冻结层输出": original,
        "低秩增量": delta,
        "适配后输出": [value + change for value, change in zip(original, delta)],
        "全量参数": len(base) * len(base[0]),
        "可训练参数": len(up) + len(down),
    }
