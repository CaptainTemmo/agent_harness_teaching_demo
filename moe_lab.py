"""Two offline labs. Optional two-process and GPU runners live in separate modules."""
import math
from random import Random

from registry import lesson


def _route(tokens, top_k, bias):
    # Sigmoid gates. The load correction only affects membership.
    loads = [0] * 4
    plans = []
    for x, y in tokens:
        gates = [1 / (1 + math.exp(-v)) for v in (x, y, -x, -y)]
        chosen = sorted(range(4), key=lambda e: -(gates[e] + bias[e]))[:top_k]
        total = math.fsum(gates[e] for e in chosen)
        plans.append([(e, gates[e] / total) for e in chosen])
        for e in chosen:
            loads[e] += 1
    return plans, loads


def _balance(tokens, top_k, rounds, rate):
    bias, history = [0.] * 4, []
    target = len(tokens) * top_k / 4
    for step in range(rounds + 1):
        plans, loads = _route(tokens, top_k, bias)
        history.append({"round": step, "loads": loads, "bias": bias, "peak_ratio": max(loads) / target})
        if step < rounds:
            # Only the *next* batch can see the updated biases.
            bias = [b + rate * ((n < target) - (n > target)) for b, n in zip(bias, loads)]
    return plans, history


def _expert(expert, vector):
    # Fixed two-layer MLP. Different 2 x 2 weights for each expert.
    x, y = vector
    a = (expert + 1) / 4
    u, v = math.tanh(a*x + y), math.tanh(x - a*y)
    return [a*u + v, u - a*v]


def _dispatch(tokens, plans):
    # Even and odd token IDs start on ranks 0 and 1. Expert e belongs to rank e // 2.
    groups = [[] for _ in range(4)]
    matrix = [[0, 0], [0, 0]]
    for i, plan in enumerate(plans):
        for expert, weight in plan:
            groups[expert].append((i, weight))
            matrix[i % 2][expert // 2] += 1
    outputs = [[0., 0.] for _ in tokens]
    for expert, group in enumerate(groups):
        for i, weight in group:
            value = _expert(expert, tokens[i])
            for d in range(2):
                outputs[i][d] += weight * value[d]
    loads = [len(group) for group in groups]
    return {"loads": loads, "peak_ratio": 4 * max(loads) / sum(loads),
            "dispatch": matrix, "remote": matrix[0][1] + matrix[1][0],
            "routes": plans, "outputs": outputs}


def _direct(tokens, plans):
    outputs = []
    for token, plan in zip(tokens, plans):
        pairs = [(weight, _expert(e, token)) for e, weight in plan]
        outputs.append([math.fsum(w * v[d] for w, v in pairs) for d in range(2)])
    return outputs


def _max_error(left, right):
    return max(abs(a - b) for row, ref in zip(left, right, strict=True)
               for a, b in zip(row, ref, strict=True))


@lesson(
    "moe-routing", "advanced", "MoE 路由、专家并行与负载均衡", "Mixture of Experts · Loss-Free Balancing",
    "让每个二维 Token 选出 Top-k 个专家。按专家打包，执行四个固定的小型前馈网络，再依权重合并回原顺序。"
    "网页用两个逻辑设备展示派发，命令行可以启动两个真实 Gloo 进程。观察负载均衡对通信和输出的影响。",
    "把每个专家的任务数拉平就能使 MoE 变快吗？校正偏置会不会改变模型输出？",
    "峰均比只看最忙专家和平均任务量。还应检查跨设备流量、每个设备上的总量、传输与计算重叠和任务质量。"
    "只在选择专家时加偏置。入选专家的混合权重由原始亲和度重新归一化。即使不改变权重公式，改变入选集合也会改变输出。",
    "输入是八个二维向量，偶数位置来自设备 0，奇数位置来自设备 1。设备 0 持有专家 0、1，另两个在设备 1。"
    "同一批数据反复路由，每轮结束时给欠载专家加 rate，给过载专家减 rate。检查 history、dispatch 和 remote。"
    "比较 max_error 与 output_delta，前者检验同一路由的并行合并，后者是换路由的真实输出变化。"
    "将 rate 设为 0 或 1，观察停滞和振荡。真实多进程验证见 MOE_GPU.md。",
    {"tokens": [[0.3, 0.3], [1.2, 1.2], [0.6, 0.6], [1.6, 1.6],
                [0.3, 1.2], [1.2, 0.3], [1.6, 0.6], [0.6, 1.6]],
     "top_k": 2, "rounds": 4, "rate": 0.05},
    check=lambda r: r["before"]["loads"] == [8, 8, 0, 0] and r["after"]["loads"] == [4] * 4
    and r["max_error"] < 1e-12 and r["after"]["remote"] > r["before"]["remote"],
)
def moe_routing(tokens, top_k, rounds, rate):
    if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 64
            or any(not isinstance(row, list) or len(row) != 2
                   or any(type(x) not in (int, float) or not -10 <= x <= 10 for x in row) for row in tokens)):
        raise ValueError("提供 1–64 个二维向量，元素为 −10 到 10 之间的有限实数")
    if (type(top_k) is not int or not 1 <= top_k <= 4 or type(rounds) is not int or not 0 <= rounds <= 32
            or type(rate) not in (float, int) or not 0 <= rate <= 1):
        raise ValueError("top_k 为 1–4 的整数，rounds 为 0–32 的整数，rate 为 0–1")
    initial, _ = _route(tokens, top_k, [0.] * 4)
    plans, history = _balance(tokens, top_k, rounds, rate)
    before, after = _dispatch(tokens, initial), _dispatch(tokens, plans)
    return {"before": before, "after": after, "history": history,
            "max_error": _max_error(after["outputs"], _direct(tokens, plans)),
            "output_delta": _max_error(before["outputs"], after["outputs"])}


def _inputs(length, width, seed):
    rng = Random(seed)
    return [[[rng.uniform(-1, 1) for _ in range(width)] for _ in range(length)] for _ in range(3)]


def _logit(query, key):
    return math.fsum(x * y for x, y in zip(query, key)) / math.sqrt(len(query))


def _dense(q, k, v):
    # Materialize the causal triangle for comparison. Row i includes token i.
    scores = [[_logit(row, key) for key in k[:i + 1]] for i, row in enumerate(q)]
    result = []
    for row in scores:
        high = max(row)
        weights = [math.exp(s - high) for s in row]
        denom = math.fsum(weights)
        result.append([math.fsum(w * a for w, a in zip(weights, col)) / denom
                       for col in zip(*v[:len(row)])])
    return result


def _tiled(q, k, v, block):
    length, width = len(q), len(q[0])
    output, trace = [], []
    peak_scores = tiles = valid = 0
    for m in range(0, length, block):
        rows = q[m:m + block]
        high = [-math.inf] * len(rows)
        norm = [0.] * len(rows)
        acc = [[0.] * width for _ in rows]
        # No entirely future tiles. Only diagonal tiles need a causal predicate.
        for n in range(0, m + 1, block):
            scores = [[_logit(row, key) if n + j <= m + i else -math.inf
                       for j, key in enumerate(k[n:n + block])] for i, row in enumerate(rows)]
            tiles += 1
            peak_scores = max(peak_scores, len(rows) * len(scores[0]))
            for i, logits in enumerate(scores):
                new_high = max(high[i], max(logits))
                scale = math.exp(high[i] - new_high)
                probs = [math.exp(s - new_high) for s in logits]
                norm[i] = norm[i] * scale + math.fsum(probs)
                for d, column in enumerate(zip(*v[n:n + block])):
                    acc[i][d] = acc[i][d] * scale + math.fsum(p * value for p, value in zip(probs, column))
                high[i] = new_high
                valid += sum(s != -math.inf for s in logits)
            if m + len(rows) == length:
                trace.append({"kv_start": n, "last_row_max": high[-1], "last_row_sum": norm[-1]})
            del scores
        output.extend([[value / norm[i] for value in row] for i, row in enumerate(acc)])
    return output, {"tiles": tiles, "skipped": math.ceil(length / block)**2 - tiles,
                    "tile_scores": peak_scores, "valid_scores": valid, "trace": trace}


@lesson(
    "flash-kernel", "advanced", "因果 FlashAttention 内核与校验", "Triton · CUDA C++ · Fused Attention",
    "一次处理整个序列的因果预填充。按二维块计算 QK，跳过全在未来的块，在对角块屏蔽未来位置。"
    "在线更新每行峰值、分母和加权值，最后才除法。用显式存储下三角分数的参考实现逐元素核对。",
    "输出误差接近零、分数块更小，能直接证明 GPU 推理更快吗？",
    "分块可以避免把完整分数矩阵反复写回显存，计算量仍随序列长度平方增长。块越大，占用的寄存器和片上存储也可能越多。"
    "要在同一设备和精度下验证因果掩码、非整块尾部和数值误差，再预热并同步计时。还应分开评估预填充和逐步解码。",
    "默认长度 49，块长 16，最后一个块只有一行。查看 trace 里末行在四次合并后的峰值和分母。"
    "将 block 改为 49 或 1，比较 tile_scores 与 dense_scores。前者只计单个分数矩阵的最大元素个数，排除累加器和教学轨迹。"
    "网页运行 CPU 参考。真实 GPU 前向校验入口为 python -m gpu_kernels --backend triton 或 --backend cuda，详见 MOE_GPU.md。",
    {"length": 49, "width": 8, "block": 16, "seed": 17},
    check=lambda r: r["tiles"] == 10 and r["skipped"] == 6 and r["max_error"] < 1e-12
    and r["dense_scores"] == r["valid_scores"] == 1225 and r["tile_scores"] == 256,
)
def flash_kernel(length, width, block, seed):
    if (any(type(x) is not int for x in (length, width, block, seed)) or not 1 <= length <= 128
            or not 1 <= width <= 32 or not 1 <= block <= 64 or not 0 <= seed < 2**32):
        raise ValueError("参数须为整数，长度 1–128，维度 1–32，块长 1–64，种子为 32 位无符号整数")
    q, k, v = _inputs(length, width, seed)
    reference = _dense(q, k, v)
    result, stats = _tiled(q, k, v, block)
    return {**stats, "dense_scores": length * (length + 1) // 2, "max_error": _max_error(result, reference),
            "first_row": result[0], "last_row": result[-1], "reference_last": reference[-1]}
