"""CPU demonstrations of attention and decoding, using small user-editable tensors."""

import math
import random

from registry import lesson


def _vector(row, width, name):
    if not isinstance(row, list) or len(row) != width or not 1 <= width <= 32:
        raise ValueError(f"{name} 的向量维度需一致且在 1 至 32 之间")
    if any(type(x) not in (int, float) or not -10000 <= x <= 10000 for x in row):
        raise ValueError(f"{name} 元素需为 −10000 至 10000 之间的有限数值")


def _kv(keys, values, width):
    if not isinstance(keys, list) or not isinstance(values, list) or not 1 <= len(keys) == len(values) <= 128:
        raise ValueError("每个 KV 头需要 1 至 128 对键和值")
    for key, value in zip(keys, values):
        _vector(key, width, "K")
        _vector(value, width, "V")


def _score(query, key):
    return math.fsum(q * k for q, k in zip(query, key)) / math.sqrt(len(query))


def _attention(query, keys, values):
    scores = [_score(query, key) for key in keys]
    peak = max(scores)
    shifted = [math.exp(s - peak) for s in scores]
    norm = math.fsum(shifted)
    weights = [a / norm for a in shifted]
    output = [math.fsum(w * x for w, x in zip(weights, column)) for column in zip(*values)]
    return weights, output


def _rounded(row):
    return [round(x, 8) for x in row]


@lesson(
    "online-attention", "algorithm", "分块注意力与在线归一化", "FlashAttention · Online Softmax",
    "解码时，当前 token 的一个查询头要读取可见前缀的 K 和 V。如何只保留一小块分数，仍得到与整行 softmax 相同的结果？"
    "这里实现 FlashAttention 的分块归一化原理，用普通 Python 对照两种算法。实验只处理一条查询，不测 GPU 性能。",
    "为什么不能对每一块分别做 softmax 再取平均？FlashAttention 能把稠密自注意力的计算量降为线性吗？",
    "各块分数的总权重不同。若两块各一个分数 0 和 10，分别归一化后权重都是 1，直接平均会把两个位置看成同等重要。"
    "合并时要统一减去新的最大值，按比例调整旧分子和分母，再加入新块。"
    "对长度 N 的整段稠密自注意力，仍有约 N² 对查询和键。分块与算子融合主要减少读写显存和存放完整分数矩阵的开销。",
    "从 block_size=2 开始。先算 s=Q·K/√d，每块更新最大值 m。分母累加 exp(s−m)，分子累加 exp(s−m)×V。"
    "第二块出现更大的 m，旧两项都乘 exp(旧 m−新 m)。最后一块只有一个位置，也要计入。"
    "把块长改成 1 或 5，比较每块分数个数和舍入前的最大绝对误差。统计的分数个数不含教学轨迹和对照计算。",
    {"query": [1, 1], "keys": [[0, 0], [1, 1], [2, 2], [0, 0], [1, 0]],
     "values": [[1, 0], [0, 1], [2, 3], [0, 1], [1, 1]], "block_size": 2},
    check=lambda r: r["最大绝对误差"] < 1e-12 and r["单块最多分数"] == 2 and len(r["分块轨迹"]) == 3,
)
def online_attention(query, keys, values, block_size):
    width = len(query) if isinstance(query, list) else 0
    _vector(query, width, "Q")
    _kv(keys, values, width)
    if type(block_size) is not int or not 1 <= block_size <= 128:
        raise ValueError("block_size 需为 1 至 128 的整数")

    peak = -math.inf
    norm = 0.0
    numerator = [0.0] * width
    trace = []
    for start in range(0, len(keys), block_size):
        scores = [_score(query, key) for key in keys[start:start + block_size]]
        next_peak = max(peak, max(scores))
        scale = math.exp(peak - next_peak)
        norm *= scale
        numerator = [x * scale for x in numerator]
        peak = next_peak
        for index, score in enumerate(scores, start):
            weight = math.exp(score - peak)
            norm += weight
            for j, value in enumerate(values[index]):
                numerator[j] += weight * value
        trace.append({"已读位置数": start + len(scores), "最大值 m": round(peak, 8),
                      "旧项缩放": round(scale, 8), "分母": round(norm, 8)})
    output = [x / norm for x in numerator]
    _, reference = _attention(query, keys, values)
    return {
        "分块输出": _rounded(output),
        "整行输出": _rounded(reference),
        "最大绝对误差": max(abs(a - b) for a, b in zip(output, reference)),
        "单块最多分数": min(block_size, len(keys)),
        "整行分数个数": len(keys),
        "分块轨迹": trace,
    }


@lesson(
    "gqa-forward", "algorithm", "分组查询注意力前向计算", "Grouped Query Attention · GQA",
    "在 KV 缓存课估算过字节数，这里真正计算一次解码。当前 token 有多个查询头，每组共享一个历史 KV 头。"
    "每个查询头用自己的 Q 算权重，按权重混合本组的 V，最后拼接各头结果。输入已完成投影，实验省略输出投影。",
    "两头共用同一组 K 和 V，输出一定相同吗？如何验证分组索引没有写错？",
    "Q 不同，点积分数与 softmax 权重就可能不同。按连续分组时，每组 g 个查询头，编号 h 读取第 h//g 个 KV 头。"
    "可把每个 KV 头连续复制 g 份，用逐头注意力做单元测试对照。真实推理若长期存储这些副本会抵消缓存节省。"
    "该对照只验证共享映射，独立训练的 MHA 通常有不同的 K、V 投影，不能据此推断模型质量相同。",
    "queries 的形状为 [查询头数, 维度]，keys 和 values 为 [KV 头数, 可见位置数, 维度]。"
    "默认映射是 [0, 0, 1, 1]，先比较头 0 和头 1 的位置权重。把 values[0][0] 改成 [9, 0]，"
    "观察哪两个头受影响。再只保留第一组 K、V，观察 MQA 下的映射和缓存元素个数。",
    {"queries": [[1, 0], [0, 1], [1, 1], [-1, -1]],
     "keys": [[[1, 0], [0, 1]], [[1, 0], [0, -1]]],
     "values": [[[1, 0], [0, 1]], [[2, 0], [0, 2]]]},
    check=lambda r: r["查询头到 KV 头"] == [0, 0, 1, 1] and r["拼接输出"][0] == 0.66976155
                    and r["缓存元素数"] == 16 and r["展开后元素数"] == 32,
)
def gqa_forward(queries, keys, values):
    if not isinstance(queries, list) or not 1 <= len(queries) <= 16:
        raise ValueError("查询头数需在 1 至 16 之间")
    if (not isinstance(keys, list) or not isinstance(values, list) or not keys
            or len(keys) != len(values) or len(queries) % len(keys)):
        raise ValueError("K 和 V 的头数需相等，且能整除查询头数")
    width = len(queries[0]) if isinstance(queries[0], list) else 0
    for query in queries:
        _vector(query, width, "Q")
    for k_head, v_head in zip(keys, values):
        _kv(k_head, v_head, width)
        if len(k_head) != len(keys[0]):
            raise ValueError("各 KV 头的可见位置数需一致")

    group_size = len(queries) // len(keys)
    mapping = [h // group_size for h in range(len(queries))]
    heads = []
    combined = []
    for h, group in enumerate(mapping):
        weights, output = _attention(queries[h], keys[group], values[group])
        heads.append({"查询头": h, "KV 头": group, "位置权重": _rounded(weights), "输出": _rounded(output)})
        combined.extend(output)
    elements = 2 * len(keys[0]) * width
    return {
        "查询头到 KV 头": mapping,
        "拼接输出": _rounded(combined),
        "缓存元素数": elements * len(keys),
        "展开后元素数": elements * len(queries),
        "逐头计算": heads,
    }


def _transitions(matrix, size):
    if not isinstance(matrix, list) or len(matrix) != size or not 2 <= size <= 8:
        raise ValueError("两个模型需使用同一词表，大小为 2 至 8")
    rows = []
    for row in matrix:
        if not isinstance(row, list) or len(row) != size:
            raise ValueError("转移表必须是方阵，每行对应一个前序 token")
        if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in row):
            raise ValueError("概率必须是 0 至 1 之间的有限数值")
        total = math.fsum(row)
        if abs(total - 1) > 1e-9:
            raise ValueError("每行概率之和必须为 1")
        rows.append([p / total for p in row])
    return rows


def _draw(probabilities, rng):
    u = rng.random()
    cumulative = 0.0
    for token, p in enumerate(probabilities):
        cumulative += p
        if u < cumulative:
            return token
    # Floating-point summation may stop just short of 1.
    return max(i for i, p in enumerate(probabilities) if p > 0)


@lesson(
    "speculative-decoding", "algorithm", "投机解码与拒绝采样", "Speculative Decoding · Rejection Sampling",
    "草稿模型连续提出多个 token，目标模型可以一次前向计算出各个草稿前缀下的分布。"
    "本实验用两张转移表替代模型，每行表示给定上一个 token 时的下一步概率。运行一轮提议、验证和补采样，"
    "用固定种子重放决策。这里的查表次数不能用来推算实际模型的加速比。",
    "拒绝草稿后，为什么不能直接从目标分布重新抽一个 token？什么时候投机解码会变慢？",
    "设目标分布为 p，草稿为 q。对从 q 抽到的 x 以 min(1, p(x)/q(x)) 的概率接受，已保留的概率质量就是 min(p,q)。"
    "剩余缺口为 max(p−q,0)，拒绝后从归一化的缺口分布补采样，两部分相加恰好还原 p。直接从 p 重抽会重复分配已经覆盖的质量。"
    "拒绝后丢弃依赖旧前缀的后续提议。若接受率低、草稿过贵或验证占满算力，新增开销可能超过收益。",
    "draft 和 target 的行列从 0 编号。默认从 token 0 出发，草稿为 [1, 2, 0]。第二步提议 2 的接受概率只有 0.1/0.7，"
    "本次拒绝，从 [2/3, 1/3, 0] 抽到 0。查看轨迹中的接受概率和随机数。"
    "将 draft 整张表复制给 target，验证全接受后能从目标模型再抽一个 token。更换 seed 可比较同一分布下的其他路径。",
    {"draft": [[0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.7, 0.2, 0.1]],
     "target": [[0.1, 0.8, 0.1], [0.5, 0.4, 0.1], [0.4, 0.3, 0.3]],
     "previous": 0, "lookahead": 3, "seed": 0},
    check=lambda r: r["草稿"] == [1, 2, 0] and r["接受数"] == 1 and r["本轮输出"] == [1, 0]
                    and r["末次采样分布"] == [0.66666667, 0.33333333, 0],
)
def speculative_decoding(draft, target, previous, lookahead, seed):
    size = len(draft) if isinstance(draft, list) else 0
    draft = _transitions(draft, size)
    target = _transitions(target, size)
    if type(previous) is not int or not 0 <= previous < size:
        raise ValueError("previous 需为词表中的整数编号")
    if type(lookahead) is not int or not 1 <= lookahead <= 16:
        raise ValueError("lookahead 需为 1 至 16 的整数")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed 需为 0 至 4294967295 的整数")

    rng = random.Random(seed)
    path = [previous]
    for _ in range(lookahead):
        path.append(_draw(draft[path[-1]], rng))
    proposals = path[1:]
    target_rows = [target[token] for token in path]
    trace = []
    accepted = 0
    for i, token in enumerate(proposals):
        p, q = target_rows[i], draft[path[i]]
        threshold = min(1.0, p[token] / q[token])
        coin = rng.random()
        trace.append({"前序": path[i], "提议": token, "目标概率": p[token], "草稿概率": q[token],
                      "接受概率": round(threshold, 8), "随机数": round(coin, 8), "接受": coin < threshold})
        if coin >= threshold:
            residual = [max(a - b, 0.0) for a, b in zip(p, q)]
            total = math.fsum(residual)
            final = [x / total for x in residual]
            break
        accepted += 1
    else:
        final = target_rows[-1]
    return {
        "草稿": proposals,
        "接受数": accepted,
        "末次采样来源": "拒绝后校正" if accepted < lookahead else "全接受后额外采样",
        "末次采样分布": _rounded(final),
        "本轮输出": proposals[:accepted] + [_draw(final, rng)],
        "验证轨迹": trace,
    }
