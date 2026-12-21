"""Executable retrieval experiments with a small, transparent incident corpus."""

import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from registry import lesson


def _texts(items, limit=80):
    if not isinstance(items, list) or not 1 <= len(items) <= limit:
        raise ValueError(f"请提供 1 到 {limit} 个文本组成的数组")
    if any(not isinstance(item, str) or not item.strip() or len(item) > 500 for item in items):
        raise ValueError("每个文本须包含有效内容，长度不超过 500 个字符")
    return items


def _integer(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"参数应为 {lower} 至 {upper} 之间的整数")
    return value


def _number(value, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError(f"数值应落在 [{lower}, {upper}] 内")
    return value


@lesson(
    "chunking", "rag", "保留完整异常栈", "Chunking",
    "一条异常常跨多行。若固定每三行切块，异常类型、调用位置和最深层原因可能被拆开。"
    "先识别带时间戳的事件起点，续行并入同一事件。只有单个事件超过上限时，才拆成带重叠的连续片段。",
    "切块越细，检索效果就越好吗？",
    "小块容易精确命中错误码，却可能丢失服务名与上游原因。大块保留上下文，也会把别的请求带进来。"
    "我会在相同上下文预算下测量完整证据召回率，按事件或调用栈设边界，回读时扩展相邻行。"
    "该实验按行数控长，生产中还要处理单行超长并用目标模型的分词器校验。",
    "starts 记录事件在 lines 中的零基起点。stop 是右开边界，输出行号从 1 开始且包含末行。"
    "把 max_lines 改成 2，可观察同一 event 的相邻片段共享一行，同时不会跨入下一条请求。",
    {"lines": ["14:31:59 INFO checkout", "14:32:00 ERROR save failed",
               "  at checkout.py:42", "Caused by: pool exhausted", "14:32:01 WARN retry"],
     "max_lines": 3},
    check=lambda result: result["chunks"][1]["range"] == [2, 4] and len(result["chunks"]) == 3,
)
def chunk_events(lines, max_lines):
    _texts(lines)
    _integer(max_lines, 2, 50)
    starts = [0] + [index for index, line in enumerate(lines) if index and re.match(r"^\d\d:\d\d:\d\d\b", line)]
    chunks = []
    for event, (start, stop) in enumerate(zip(starts, starts[1:] + [len(lines)]), 1):
        while start < stop:
            end = min(start + max_lines, stop)
            chunks.append({"event": event, "range": [start + 1, end], "lines": lines[start:end]})
            if end == stop:
                break
            start = end - 1
    return {"events": len(starts), "chunks": chunks}


@lesson(
    "drain3", "rag", "在线提取日志模板", "Drain3",
    "Drain3 在固定深度的解析树中寻找候选簇，按相同位置的词匹配消息。新事件加入簇后，"
    "变化的位置逐步泛化为通配符。这里每次运行启动一个新的内存模型，逐条喂入去掉时间戳的日志正文。",
    "十万条异常压缩成几个模板后，怎样避免把真正的根因压掉？",
    "保存每个模板的首次位置、出现次数和代表样本。低频模板单独保留，按请求和时间线回查。"
    "阈值过低会把不同故障合成一个簇，过高会把不同用户 ID 分成许多簇。"
    "可用已标注的同类和异类消息对衡量误合并、误拆分，回放不同顺序检查稳定性。",
    "config.drain_sim_th 决定相似度门槛。add_log_message 返回本次分配的 cluster_id 和更新后的模板。"
    "比较 updates 的前两项，再将 threshold 调到 0.95，观察簇的数量如何变化。sample_line 可以回查输入。",
    {"messages": ["user 1042 cannot acquire connection", "user 2851 cannot acquire connection",
                  "pool exhausted", "user 9653 cannot acquire connection"], "threshold": 0.5},
    check=lambda result: sorted(group["count"] for group in result["clusters"]) == [1, 3],
)
def mine_templates(messages, threshold):
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    _texts(messages)
    config = TemplateMinerConfig()
    config.drain_sim_th = _number(threshold, 0, 1)
    miner = TemplateMiner(config=config)
    clusters = {}
    updates = []
    for line, message in enumerate(messages, 1):
        update = miner.add_log_message(message)
        cluster_id = update["cluster_id"]
        group = clusters.setdefault(cluster_id, {"id": cluster_id, "sample_line": line})
        group.update(count=update["cluster_size"], template=update["template_mined"])
        updates.append({"line": line, "id": cluster_id, "template": group["template"]})
    return {"clusters": list(clusters.values()), "updates": updates}


def _tokens(text):
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text.lower())


@lesson(
    "bm25", "rag", "精确检索与词频饱和", "BM25",
    "BM25 按词项匹配打分。罕见词的 IDF 较高，重复出现同一个词会增加分数，但边际收益逐渐变小。"
    "长度归一化能减轻长文档仅因词更多而占优的现象。示例将英文标识符作为整词，汉字按单字切分。",
    "BM25 怎样处理日志中的罕见错误码和重复堆栈？",
    "包含少数文档才出现的错误码会获得较大 IDF 权重。k1 越小，词频越快饱和。"
    "b 越大，越强调相对长度的影响。若堆栈很长又有关键行，可试较低的 b，"
    "并按错误码、语义查询分别统计召回。没有共同词项时需要其他召回通道。",
    "df 统计包含该词的文档数，每篇对一个词只贡献一次。norm 将文档长度除以平均长度。"
    "parts 拆开展示每个查询词对 score 的贡献。把 b 设为 0 可以关闭长度归一化，再比较排名。",
    {"query": "pool E42", "documents": ["pool pool pool timeout", "pool E42", "pool ready", "request failed"],
     "k1": 1.2, "b": 0.75},
    check=lambda result: result["ranking"][0]["id"] == 2 and result["df"]["e42"] == 1,
)
def bm25(query, documents, k1, b):
    _texts([query])
    _texts(documents)
    _number(k1, 0.01, 10)
    _number(b, 0, 1)
    terms = sorted(set(_tokens(query)))
    counts = [Counter(_tokens(document)) for document in documents]
    average = sum(words.total() for words in counts) / len(counts) or 1
    df = {term: sum(term in words for words in counts) for term in terms}
    ranking = []
    for doc_id, words in enumerate(counts, 1):
        norm = 1 - b + b * words.total() / average
        parts = {}
        for term in terms:
            frequency = words[term]
            if frequency:
                idf = math.log1p((len(counts) - df[term] + 0.5) / (df[term] + 0.5))
                parts[term] = idf * frequency * (k1 + 1) / (frequency + k1 * norm)
        ranking.append({"id": doc_id, "score": sum(parts.values()), "parts": parts})
    return {"df": df, "ranking": sorted(ranking, key=lambda row: -row["score"])}


@lesson(
    "cosine", "rag", "比较向量方向", "Cosine Similarity",
    "将文本编码成相同维度的向量后，余弦相似度用点积除以两个向量的长度乘积，范围为 −1 到 1。"
    "这里直接传入向量，方便隔离几何计算与编码器质量。相似度的绝对值不能直接解释为正确概率。",
    "向量检索什么时候可以用内积代替余弦？",
    "若查询向量与候选向量都做过 L2 归一化，内积就是余弦值。只对候选归一化时，"
    "给定同一个非零查询，二者的排序相同但分数尺度不同。零向量没有方向，应明确拒绝或另行兜底。"
    "选择距离函数时还要考虑编码器训练目标。",
    "zip 将相同维度配对，dot 累加逐维乘积，hypot 计算 L2 范数。把 right 改为 [3,4] 或 [-3,-4]，"
    "验证放缩不影响方向、反向得到 −1。维数不匹配会在 zip 截断之前被拦截。",
    {"left": [3, 4], "right": [6, 8]},
    check=lambda result: math.isclose(result["cosine"], 1),
)
def cosine_similarity(left, right):
    for vector in (left, right):
        if not isinstance(vector, list) or not 1 <= len(vector) <= 128:
            raise ValueError("请提供 1 到 128 维的数组")
        for component in vector:
            _number(component, -1_000_000, 1_000_000)
    if len(left) != len(right):
        raise ValueError("向量维数必须相同")
    lengths = [math.hypot(*left), math.hypot(*right)]
    if min(lengths) < 1e-12:
        raise ValueError("向量范数过小，无法稳定计算方向")
    dot = sum(first * second for first, second in zip(left, right))
    score = dot / (lengths[0] * lengths[1])
    return {"dot": dot, "lengths": lengths, "cosine": max(-1, min(1, score))}


def _encode(text):
    concepts = [
        ("pool", "connection", "database", "连接", "数据库"),
        ("exhausted", "timeout", "耗尽", "超时"),
        ("checkout", "order", "订单", "下单"),
        ("authentication", "login", "登录"),
    ]
    return [float(sum(term in text.lower() for term in group)) for group in concepts]


@lesson(
    "hybrid-search", "rag", "融合词项与语义排名", "Hybrid Search · RRF",
    "稀疏通道用 BM25 命中错误码，稠密通道用同义概念向量理解中英文近义表达。"
    "教学编码器将连接、耗尽、订单和认证映射到四个固定维度，方便观察每个分量。"
    "真实应用可替换为训练过的文本编码器，先在同一查询集上验证增益。",
    "为什么两路检索不能直接把相似度分数相加？",
    "BM25 和余弦分数的数值范围及分布不同。RRF 把各路第 r 名映射为 1/(k+r)，"
    "再按文档求和，缺席的一路贡献 0。它牺牲分差，换取对量纲的鲁棒性。"
    "有标注时可以校准分数或学习融合权重，针对只出现于单路的稀有证据做回归测试。",
    "查看 documents 中第 2 条和第 3 条。sparse 能找到 E42，dense 还会识别“连接耗尽”。"
    "分别检查两路排名和 fused 的累积分。把 query 改成“登录”，观察仅靠概念通道召回第 5 条。",
    {"query": "E42 连接耗尽", "k": 60},
    check=lambda result: result["fused"][0]["id"] == 2 and len(result["sparse"]) == 2,
)
def hybrid_search(query, k):
    _integer(k, 1, 1000)
    documents = [
        "pool monitoring dashboard",
        "E42 database connection exhausted",
        "pool E42 retry started",
        "checkout HTTP 500",
        "authentication rejected",
    ]
    ranking = bm25(query, documents, 1.2, 0.75)["ranking"]
    sparse = [row["id"] for row in ranking if row["score"] > 0]
    vector = _encode(query)
    similarities = {}
    if any(vector):
        for doc_id, text in enumerate(documents, 1):
            candidate = _encode(text)
            if any(candidate):
                score = cosine_similarity(vector, candidate)["cosine"]
                if score > 0:
                    similarities[doc_id] = score
    dense = sorted(similarities, key=similarities.get, reverse=True)
    scores = Counter()
    for channel in (sparse, dense):
        for rank, doc_id in enumerate(channel, 1):
            scores[doc_id] += 1 / (k + rank)
    return {"documents": documents, "sparse": sparse, "query_vector": vector, "dense": dense,
            "fused": [{"id": key, "score": score} for key, score in scores.most_common()]}


@lesson(
    "reranker", "rag", "让关键证据排到前面", "Reranker",
    "检索先缩小候选范围，再用代价更高的规则或模型逐对比较查询与候选。"
    "这个实验用可解释的规则模拟精排，给同一请求和底层异常加分，展示排序与召回的边界。",
    "精排和向量召回分别优化什么？",
    "双塔召回可预先编码文档，适合从全库快速找候选。交叉编码器把查询和候选拼在一起计算相关性，"
    "能利用词间交互，推理成本随候选数增加。先量召回覆盖，再量精排后的 MRR 或 nDCG，"
    "并记录延迟。候选集漏掉的证据需要回到召回环节解决。",
    "overlap 计算查询词命中数，same_trace 精确比较 trace 字段，has_cause 识别底层异常。"
    "score 中的 3 和 2 是教学权重。将 trace 改为 B，观察另一请求的证据如何上移，思考为何生产中应先做请求过滤。",
    {"query": "pool timeout", "trace": "A",
     "candidates": ["trace=B pool timeout", "trace=A HTTP 500", "trace=A Caused by: pool exhausted"]},
    check=lambda result: result["ranking"][0]["id"] == 3,
)
def rerank(query, trace, candidates):
    _texts([query, trace])
    _texts(candidates)
    terms = set(_tokens(query))
    ranking = []
    for doc_id, text in enumerate(candidates, 1):
        overlap = len(terms.intersection(_tokens(text)))
        same_trace = f"trace={trace}" in text.split()
        has_cause = "caused by:" in text.lower()
        score = overlap + 3 * same_trace + 2 * has_cause
        ranking.append({"id": doc_id, "text": text, "overlap": overlap,
                        "same_trace": same_trace, "has_cause": has_cause, "score": score})
    return {"ranking": sorted(ranking, key=lambda row: -row["score"])}


@lesson(
    "agentic-rag", "rag", "从症状追查到证据", "Agentic RAG",
    "初始查询只有订单号。检索器读到第一条记录后提取 trace，再根据 trace 查具体任务，"
    "最终追踪异常。每一跳的查询都由上一跳的观测生成。这里使用可复现的规则策略，"
    "把“选择查询”和“执行受限检索”分开，便于观察何时因证据不足停止。",
    "如何评估多跳检索比一次 Top-K 更有用？",
    "构造最终证据与问题几乎没有共同词的样本，标注中间实体与最终证据。"
    "在同一总成本下比较检索覆盖、答案正确率和延迟。检查跳转实体是否唯一，避免串入其他请求。"
    "遇到重复查询、预算耗尽和缺少证据时应给出明确的停止原因。",
    "key 是当前精确检索条件。每轮读取一行，next= 字段提供新线索，seen 防止循环。"
    "将 max_steps 改成 2，返回 budget，表明还缺最后一跳。将 order 改成 8，观察缺少跟踪记录时的行为。",
    {"order": "7", "max_steps": 4},
    check=lambda result: result["stop"] == "evidence" and result["lines"] == [1, 3, 4],
)
def trace_evidence(order, max_steps):
    _texts([order])
    _integer(max_steps, 1, 12)
    records = [
        "order=7 HTTP 500 next=trace:T22",
        "order=8 HTTP 500 next=trace:T90",
        "trace:T22 checkout failed next=task:Q4",
        "task:Q4 cause=pool_exhausted",
        "order=9 retry next=order=9",
    ]
    key = f"order={order}"
    path = []
    seen = set()
    stop = "budget"
    for _ in range(max_steps):
        if key in seen:
            stop = "cycle"
            break
        seen.add(key)
        match = next(((line, record) for line, record in enumerate(records, 1)
                      if record.split()[0] == key), None)
        if match is None:
            stop = "missing"
            break
        line, record = match
        path.append({"query": key, "line": line, "observed": record})
        if "cause=" in record:
            stop = "evidence"
            break
        key = record.split("next=", 1)[1]
    return {"stop": stop, "lines": [step["line"] for step in path], "path": path}


@lesson(
    "retrieval-eval", "rag", "检验召回与排序", "Recall@K · Precision@K · MRR",
    "同一查询的相关证据可以有多条。Recall@K 衡量前 K 位找全了多少，Precision@K 计算其中相关的比例，"
    "倒数排名 RR 只关心首条相关证据的位置。多条查询的 RR 取均值得到 MRR。",
    "两个检索器的 MRR 相同，哪一个更适合做根因分析？",
    "先确认是否需要多条证据。若一条指出超时、另一条解释连接泄漏，两个系统都把超时排第一，"
    "MRR 可能完全相同。此时要看证据集的召回率、全部必要证据命中率和最终诊断准确率。"
    "无答案问题可单独评估拒答率，避免把空标注误当成召回失败。",
    "输入的 rankings 与 relevant 按查询逐一对应。hit_ranks 从 1 开始，未命中时 RR@K 为 0。"
    "本例缺失的候选位置按不相关处理，重复候选会被拒绝。把 k 改成 3，比较召回率与精确率的变化。",
    {"rankings": [["a", "b", "c"], ["d", "e", "f"]], "relevant": [["b", "c"], ["d"]], "k": 2},
    check=lambda result: result["recall_at_k"] == 0.75 and result["mrr_at_k"] == 0.75,
)
def retrieval_quality(rankings, relevant, k):
    _integer(k, 1, 80)
    if not isinstance(rankings, list) or not isinstance(relevant, list):
        raise ValueError("请按查询提供候选列表和相关证据列表")
    if not 1 <= len(rankings) <= 20 or len(rankings) != len(relevant):
        raise ValueError("请提供 1 至 20 组一一对应的查询结果与标注")
    rows = []
    for candidates, expected in zip(rankings, relevant):
        if candidates != []:
            _texts(candidates)
        gold = set(_texts(expected))
        if len(set(candidates)) != len(candidates):
            raise ValueError("同一查询不能重复返回相同证据")
        hit_ranks = [rank for rank, item in enumerate(candidates[:k], 1) if item in gold]
        rows.append({"hit_ranks": hit_ranks, "recall": len(hit_ranks) / len(gold),
                     "precision": len(hit_ranks) / k, "rr": 1 / hit_ranks[0] if hit_ranks else 0})
    return {"queries": rows, "recall_at_k": sum(row["recall"] for row in rows) / len(rows),
            "precision_at_k": sum(row["precision"] for row in rows) / len(rows),
            "mrr_at_k": sum(row["rr"] for row in rows) / len(rows)}


@lesson(
    "hierarchical-summary", "rag", "从故障概览回到原文", "Hierarchical Summarization",
    "分层摘要在不同粒度保留可展开的视图。这里按服务生成抽取式摘要，按故障类型统计事件，"
    "顶层仅展示各服务的代表性异常。每层都记录源行位置，便于核对摘要。输入按时间升序排列。",
    "分层压缩如何处理低频但致命的错误？",
    "为首次错误、关键标识符和严重事件保留独立字段。上层合并时沿用原始行号，"
    "根据用户问题回读相关节点。若每层只保留最频繁的事件，低频异常一旦被滤掉，"
    "最上层很难恢复它。可以用分层证据覆盖率评估每一轮压缩损失。",
    "输入格式为“服务名|事件”。groups 先把同类事件聚成叶子，services 提取各服务的首条和最常见事件，"
    "overview 汇总每个服务的首个信号。比较 db 的 first 与 frequent，回到原文验证哪条可能处于上游。",
    {"events": ["db|pool exhausted", "db|timeout", "checkout|HTTP 500", "db|timeout", "checkout|HTTP 500"]},
    check=lambda result: result["services"]["db"]["first"]["line"] == 1
    and result["services"]["db"]["frequent"] == "timeout",
)
def summarize_hierarchy(events):
    _texts(events)
    groups = defaultdict(lambda: defaultdict(list))
    for line, item in enumerate(events, 1):
        service, _, event = item.partition("|")
        if not service.strip() or not event.strip():
            raise ValueError("每条记录需要包含 服务名|事件")
        groups[service.strip()][event.strip()].append(line)
    services = {}
    for service, signals in groups.items():
        first = min(signals, key=lambda signal: signals[signal][0])
        services[service] = {
            "first": {"event": first, "line": signals[first][0]},
            "frequent": max(signals, key=lambda signal: len(signals[signal])),
            "count": sum(map(len, signals.values())),
        }
    overview = [f"{name} 首次出现 {item['first']['event']}（行 {item['first']['line']}）"
                for name, item in services.items()]
    return {"overview": overview, "services": services, "source_lines": dict(groups)}


def _map_events(block):
    offset, events = block
    counts = Counter(events)
    first = {}
    for line, event in enumerate(events, offset + 1):
        first.setdefault(event, line)
    return {"counts": dict(counts), "first_line": first}


@lesson(
    "map-reduce", "rag", "并行生成可合并摘要", "Map-Reduce Summarization",
    "Map 将独立分片转换为同一格式的局部摘要，Reduce 合并所有摘要。实验用线程池并行执行确定性统计摘要，"
    "不发出模型请求。真实模型调用可受限并发，纯 Python 的小型计算通常会因线程调度而更慢。",
    "为什么不能直接让每个分片只返回最高频异常？",
    "一类错误可能在每片都排第二，汇总后却是全局第一。先按事件类型合并计数，再取全局排名。"
    "同一事件的首次位置需要取全局最小值。对存在重叠的分片应按稳定事件 ID 去重，"
    "否则重试或滑窗会放大次数。跨片异常栈还需要提前按事件划界。",
    "blocks 使用互不重叠的偏移量和分片。_map_events 产出局部次数及全局行号，"
    "reduce 阶段用 Counter.update 相加、min 合并首现行。修改 block_size，比较局部摘要和最终结果是否一致。",
    {"events": ["pool exhausted", "timeout", "HTTP 500", "timeout", "HTTP 500", "timeout"], "block_size": 2},
    check=lambda result: result["counts"]["timeout"] == 3 and result["first_line"]["HTTP 500"] == 3,
)
def map_reduce_summary(events, block_size):
    _texts(events)
    _integer(block_size, 1, 80)
    blocks = [(start, events[start:start + block_size]) for start in range(0, len(events), block_size)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        partials = list(pool.map(_map_events, blocks))
    counts = Counter()
    first = {}
    for partial in partials:
        counts.update(partial["counts"])
        for event, line in partial["first_line"].items():
            first[event] = min(first.get(event, line), line)
    return {"partials": partials, "counts": dict(counts), "first_line": first,
            "summary": [f"{event} 出现 {count} 次，首见第 {first[event]} 行"
                        for event, count in counts.most_common()]}
