"""Single-layer CPU references for MLA absorption and DSA token selection."""
from heapq import nlargest
import math
from random import Random

from registry import lesson


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _project(matrix, x):
    return [_dot(row, x) for row in matrix]


def _compose(left, right):
    columns = list(zip(*right))
    return [[_dot(row, col) for col in columns] for row in left]


def _rotate(pair, position):
    a, b = pair
    c, s = math.cos(position), math.sin(position)
    return [c*a - s*b, s*a + c*b]


def _softmax(scores):
    high = max(scores)
    raw = [math.exp(s - high) for s in scores]
    total = math.fsum(raw)
    return [x / total for x in raw]


def _layer(seed):
    """Three content heads, shared latent and positional keys. Each head is 2D."""
    rng = Random(seed)

    def matrix(out_dim, in_dim):
        return [[rng.uniform(-1, 1) for _ in range(in_dim)] for _ in range(out_dim)]

    heads = []
    for _ in range(3):
        q, k, v, out, qr = matrix(2, 4), matrix(2, 2), matrix(2, 2), matrix(4, 2), matrix(2, 4)
        heads.append(dict(q=q, k=k, v=v, out=out, qr=qr,
                          q_abs=_compose(list(zip(*k)), q), out_abs=_compose(out, v)))
    return dict(down=matrix(2, 4), kr=matrix(2, 4), heads=heads)


def _cache(layer, hidden, offset):
    return [(_project(layer["down"], x), _rotate(_project(layer["kr"], x), i + offset))
            for i, x in enumerate(hidden)]


def _decode(layer, query, position, cache, absorbed):
    outputs, distributions = [], []
    for head in layer["heads"]:
        q_rot = _rotate(_project(head["qr"], query), position)
        if absorbed:
            # K^T Q and O V were composed once in _layer.
            q = _project(head["q_abs"], query)
            logits = [_dot(q, c) + _dot(q_rot, kr) for c, kr in cache]
            values = (c for c, _ in cache)
            out = head["out_abs"]
        else:
            q = _project(head["q"], query) + q_rot
            keys = [_project(head["k"], c) + kr for c, kr in cache]
            logits = [_dot(q, k) for k in keys]
            values = [_project(head["v"], c) for c, _ in cache]
            out = head["out"]
        # Scale by sqrt(content width + rotary width), even after absorption.
        weights = _softmax([s / math.sqrt(2 + 2) for s in logits])
        mixed = [_dot(weights, component) for component in zip(*values)]
        outputs.append(_project(out, mixed))
        distributions.append(weights)
    return [math.fsum(column) for column in zip(*outputs)], distributions


def _max_error(x, y):
    return max(abs(a - b) for a, b in zip(x, y, strict=True))


@lesson(
    "mla-absorption", "frontier", "MLA 权重吸收与缓存", "DeepSeek · Multi-head Latent Attention · RoPE",
    "历史 Token 共用一个低维向量来表示三头的内容键和值，另存一份旋转位置键。"
    "在同一层上运行显式展开和权重吸收两条路径，比较末位置的输出、各头权重及缓存元素数。",
    "MLA 为什么把位置编码单独提出来？缓存变小能直接推算吞吐提升吗？",
    "若先展开内容键再按位置旋转，位置相关矩阵就夹在查询和键投影之间，无法提前合成一份固定投影。"
    "把旋转放在独立支路后，内容分数可以改写为 (KᵀQx)ᵀc。值的展开可与输出投影合并。"
    "二者对同一组低秩权重等价。实际耗时还取决于潜向量维度、访存、批大小和内核实现。",
    "hidden 每行是一个四维隐藏状态，末行也是当前查询。三个头各自使用二维内容键和值，二维位置键跨头共享。"
    "显式缓存每位置 3×(2+2)+2 个元素，压缩缓存只需 2+2 个。"
    "把 offset 改成 20，所有位置同时平移应基本不影响输出。交换前两行再运行，观察位置对分数的影响。"
    "本课合并了查询侧线性投影，省略归一化和残差，固定种子只生成演示权重。",
    {"hidden": [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [0, 1, 0, 1]], "offset": 0},
    check=lambda r: r["输出最大误差"] < 1e-12 and r["注意力最大误差"] < 1e-12
    and r["显式缓存元素"] == 56 and r["潜向量缓存元素"] == 16,
)
def mla_compare(hidden, offset):
    if type(offset) is not int or not 0 <= offset <= 100000:
        raise ValueError("offset 为 0 到 100000 的整数")
    if (not isinstance(hidden, list) or not 1 <= len(hidden) <= 128
            or any(not isinstance(row, list) or len(row) != 4
                   or any(type(x) not in (int, float) or not -10 <= x <= 10 for x in row)
                   for row in hidden)):
        raise ValueError("请输入 1–128 行四维向量，每个元素在 −10 到 10 之间")
    layer = _layer(17)
    cache = _cache(layer, hidden, offset)
    n = len(cache)
    args = (layer, hidden[-1], n - 1 + offset, cache)
    reference, before = _decode(*args, absorbed=False)
    result, after = _decode(*args, absorbed=True)
    return {"显式缓存元素": n * (3 * (2 + 2) + 2), "潜向量缓存元素": n * (2 + 2),
            "显式输出": reference, "吸收后输出": result, "输出最大误差": _max_error(reference, result),
            "注意力最大误差": max(_max_error(a, b) for a, b in zip(before, after)),
            "末位置压缩缓存": {"内容向量": cache[-1][0], "共享位置键": cache[-1][1]},
            "各头注意力": after}


def _mean_heads(weights):
    return [math.fsum(column) / len(weights) for column in zip(*weights)]


def _features(query, prefix):
    # Two fixed index-query projections and one shared index-key projection.
    q1, q2 = query[:2], query[2:]
    features = []
    for row in prefix:
        key = [(row[0] + row[2]) / 2, (row[1] + row[3]) / 2]
        activations = [max(0.0, _dot(q, key)) for q in (q1, q2)]
        # w_j = W_j x. Flatten the outer product so the logit is linear in W.
        features.append([a * x for a in activations for x in query])
    return features


def _fit_indexer(samples, steps):
    # The main MLA layer and the index Q/K projections stay frozen.
    gate = [0.0] * 8
    for step in range(steps + 1):
        loss = 0.0
        grad = [0.0] * len(gate)
        for features, teacher in samples:
            probs = _softmax(_project(features, gate))
            for row, p, q in zip(features, teacher, probs):
                loss += p * math.log(p / q)
                for j, x in enumerate(row):
                    grad[j] += (q - p) * x
        if step == 0:
            initial = loss / len(samples)
        if step < steps:
            gate = [w - g / len(samples) for w, g in zip(gate, grad)]
    return gate, initial, loss / len(samples)


@lesson(
    "dsa-indexer", "frontier", "DSA 稀疏选取与索引训练", "DeepSeek Sparse Attention · Lightning Indexer",
    "用前缀的稠密 MLA 分布训练两头索引器的门控权重。最后一个查询留作测试，先扫描轻量索引再取 Top-k，"
    "只对选中的位置运行主注意力。对比全量输出、遗漏的注意力质量和索引开销。",
    "稀疏选取保留四分之一的位置，是否意味着推理快四倍？",
    "索引器仍要扫描所有可见位置，还会引入 Top-k、离散读取和额外索引存储。"
    "同样的选中率未必保留相同的注意力质量。遗漏高权重位置可能改变输出，保留的权重还要重新归一化。"
    "应在独立长上下文任务上同时测准确率、延迟和显存。",
    "固定种子生成同一段隐藏状态。前缀从长度 2 到 length−1，教师分布取三头 softmax 的均值。"
    "仅更新索引门控矩阵，优化 KL 散度。最后一行不参与训练。将 steps 设为 0 观察并列分数，再令 k 等于 length 检查误差。"
    "教师最优覆盖率使用稠密分数作事后对照。此处仅演示预热和选取，未训练完整模型或复现 FP8 内核。",
    {"length": 16, "k": 4, "steps": 40, "seed": 17},
    check=lambda r: r["训练后 KL"] < r["训练前 KL"] and r["选中率"] == .25
    and len(r["选中位置"]) == 4 and r["覆盖质量"] <= r["教师最优覆盖率"] + 1e-12,
)
def dsa_compare(length, k, steps, seed):
    if (not all(type(v) is int for v in (length, k, steps, seed))
            or not 3 <= length <= 64 or not 1 <= k <= length
            or not 0 <= steps <= 100 or not 0 <= seed < 2**32):
        raise ValueError("需整数 3≤length≤64，1≤k≤length，0≤steps≤100，0≤seed<2³²")
    rng = Random(seed)
    hidden = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(length)]
    layer = _layer(17)
    cache = _cache(layer, hidden, 0)
    samples = []
    for t in range(1, length - 1):
        _, weights = _decode(layer, hidden[t], t, cache[:t+1], True)
        samples.append((_features(hidden[t], hidden[:t+1]), _mean_heads(weights)))
    gate, initial, final = _fit_indexer(samples, steps)
    query = hidden[-1]
    scores = _project(_features(query, hidden), gate)
    selected = sorted(nlargest(k, range(length), key=scores.__getitem__))
    sparse, _ = _decode(layer, query, length - 1, [cache[i] for i in selected], True)
    dense, weights = _decode(layer, query, length - 1, cache, True)
    teacher = _mean_heads(weights)
    mass = math.fsum(teacher[i] for i in selected)
    return {"选中位置": selected, "选中率": k / length, "覆盖质量": mass,
            "教师最优覆盖率": math.fsum(nlargest(k, teacher)),
            "输出最大误差": _max_error(sparse, dense), "稠密输出": dense, "稀疏输出": sparse,
            "训练前 KL": initial, "训练后 KL": final, "门控参数": gate,
            "索引扫描位置数": length, "主注意力读取位置数": k, "索引分数": scores, "教师分布": teacher}
