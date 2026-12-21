"""Small, deterministic training and inference calculations for the algorithm labs."""

import math

from registry import lesson


def _number(value, low, high, name):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} 需为 {low} 至 {high} 之间的有限数值")


@lesson(
    "sft-loss-mask", "algorithm", "监督微调与损失掩码", "SFT Loss Mask",
    "给模型一条「用户提问 → 助手回答」的轨迹，模型每个位置都预测下一个 token。"
    "若训练目标是学习助手如何回答，可仅在助手目标位置计算交叉熵，让用户文本提供上下文。"
    "本实验直接输入每一步对正确目标的预测概率，计算一次前向损失，不依赖模型权重。",
    "把用户输入的标签设为 -100 后，模型还能学会根据用户问题作答吗？角色边界为什么容易错一位？",
    "可以。常见交叉熵实现用 ignore_index=-100 忽略该目标的损失，用户 token 仍在输入里，助手位置可通过因果注意力读取问题。"
    "预测第一个回答 token 的 logits 位于最后一个提示 token 处，因此移位后应按目标角色决定掩码。"
    "实践中先用聊天模板标注助手区间，再与有效非填充位置取交集，按有效 token 数归一化。"
    "若一个样本的回答全部被截断，应跳过或重新切分，避免空分母。",
    "roles 标出每个 token 的角色。target_probs 比它少一项，第 i 项是给定截至 i 的前缀后，对第 i+1 个真实 token 分配的概率。"
    "将它与 roles[1:] 对齐后，默认掩码为 [0, 1, 1, 0]，平均损失是 −(ln 0.8 + ln 0.5)/2 ≈ 0.458145。"
    "把第一个概率从 0.1 改为 0.9，核对损失是否变化，再修改第二个概率作对照。",
    {"roles": ["user", "user", "assistant", "assistant", "padding"],
     "target_probs": [0.1, 0.8, 0.5, 0.99]},
    check=lambda result: result["目标掩码"] == [0, 1, 1, 0] and result["平均损失"] == 0.458145,
)
def sft_loss(roles, target_probs):
    if not isinstance(roles, list) or not 2 <= len(roles) <= 512:
        raise ValueError("roles 需要 2 至 512 个角色标签")
    allowed = ("system", "user", "assistant", "tool", "padding")
    if any(role not in allowed for role in roles):
        raise ValueError("角色可选 system、user、assistant、tool、padding")
    if not isinstance(target_probs, list) or len(target_probs) != len(roles) - 1:
        raise ValueError("target_probs 的长度应比 roles 少 1")
    mask = [int(role == "assistant") for role in roles[1:]]
    count = sum(mask)
    if not count:
        raise ValueError("移位后没有助手目标，请补充回答 token")
    losses = []
    for probability, active in zip(target_probs, mask):
        _number(probability, 0, 1, "目标概率")
        if active and probability == 0:
            raise ValueError("参与损失的目标概率必须大于 0，实际训练建议使用 log_softmax")
        losses.append(-math.log(probability) if active else 0.0)
    return {
        "目标掩码": mask,
        "逐步损失": [round(value, 6) for value in losses],
        "监督位置数": count,
        "平均损失": round(math.fsum(losses) / count, 6),
    }


@lesson(
    "dpo", "algorithm", "偏好对齐损失", "Direct Preference Optimization · DPO",
    "同一个排障请求有两个答案，一份给出证据行号，另一份只猜测原因。把前者标成 chosen，后者标成 rejected。"
    "DPO 用当前策略和固定参考策略各自对这两个答案的对数概率差，衡量当前策略相对基线更偏好哪一个。"
    "实验计算一对回答的标准 sigmoid DPO 损失。",
    "当前策略已经认为优选回答更可能，为什么 DPO 损失还可能大于 ln 2？",
    "决定损失的是相对参考策略的偏好变化。当前策略的优劣对数概率差若是 1，参考策略的差是 3，则相对变化为 −2，"
    "乘以正的 β 后仍为负，损失就超过 ln 2。标准 DPO 训练可使用离线偏好对，无需独立训练奖励模型。"
    "实现时在相同提示和分词约定下只累加回答部分的对数概率，冻结参考策略，并检查长度偏差和标注噪声。"
    "即使损失下降，也应另用可执行任务检查答案质量。",
    "四个 logp 参数都是整条回答的自然对数概率。先算策略差 3 和参考差 1，再乘 beta=0.5 得到 z=1。"
    "损失 −log σ(z) 等价于 max(0, −z) + log1p(exp(−|z|))，极端差值下也能保持稳定。"
    "默认损失约 0.313262。把策略的两个值改成与参考相同，检查损失是否回到 ln 2。",
    {"chosen_logp": -2.0, "rejected_logp": -5.0, "ref_chosen_logp": -3.0,
     "ref_rejected_logp": -4.0, "beta": 0.5},
    check=lambda result: result["偏好分数"] == 1 and result["DPO 损失"] == 0.313262,
)
def dpo_loss(chosen_logp, rejected_logp, ref_chosen_logp, ref_rejected_logp, beta):
    for logp in (chosen_logp, rejected_logp, ref_chosen_logp, ref_rejected_logp):
        _number(logp, -1000000, 0, "对数概率")
    _number(beta, 0, 100, "beta")
    if beta == 0:
        raise ValueError("beta 必须为正数")
    policy_gap = chosen_logp - rejected_logp
    reference_gap = ref_chosen_logp - ref_rejected_logp
    score = beta * (policy_gap - reference_gap)
    loss = max(0.0, -score) + math.log1p(math.exp(-abs(score)))
    return {
        "当前策略差": round(policy_gap, 6),
        "参考策略差": round(reference_gap, 6),
        "偏好分数": round(score, 6),
        "优选概率 σ(z)": round(math.exp(-loss), 6),
        "DPO 损失": round(loss, 6),
    }


@lesson(
    "grpo", "algorithm", "组内相对优势", "Group Relative Policy Optimization · GRPO",
    "让模型对同一任务采样多条轨迹，用测试通过情况、证据质量等信号给每条轨迹打分。"
    "本实验使用同一问题下的奖励均值作为基线，并按组内总体标准差缩放。高于均值的轨迹获得正优势，低于均值则为负。"
    "这里只计算序列级优势，完整训练还需要策略概率比、裁剪等环节。",
    "GRPO 如何省去独立价值网络？一组回答全部通过测试时会发生什么？",
    "组内样本为同一个问题提供相对基线，可用其他候选的反馈比较回答质量，无需单独训练价值模型。代价是每个问题要生成多份候选。"
    "若奖励只看测试是否通过，全部通过或全部失败时奖励相同，组内相对优势都为零。"
    "可调整任务难度或增加可信的细粒度奖励，例如隐藏用例通过比例。还应监控零方差组占比，防止采样成本很高却缺少有效学习信号。",
    "先算均值 mean，再以组大小为分母计算总体方差。每条优势为 (reward − mean)/(std + epsilon)。"
    "默认两条失败和两条成功，均值与标准差都是 0.5，优势分别约为 −1 和 +1。"
    "将 rewards 改成 [1, 1, 1, 1] 查看零方差分支。不同训练框架对标准差和稳定项的约定可能不同。",
    {"rewards": [0, 0, 1, 1], "epsilon": 0.000001},
    check=lambda result: result["平均奖励"] == 0.5 and result["组内优势"] == [-0.999998, -0.999998, 0.999998, 0.999998],
)
def group_advantages(rewards, epsilon):
    if not isinstance(rewards, list) or not 2 <= len(rewards) <= 512:
        raise ValueError("同一问题应提供 2 到 512 个奖励")
    for reward in rewards:
        _number(reward, -1000000, 1000000, "奖励")
    _number(epsilon, 1e-12, 1, "epsilon")
    size = len(rewards)
    equal = min(rewards) == max(rewards)
    mean = rewards[0] if equal else math.fsum(rewards) / size
    centered = [reward - mean for reward in rewards]
    std = math.sqrt(math.fsum(value * value for value in centered) / size)
    return {
        "平均奖励": round(mean, 8),
        "总体标准差": round(std, 8),
        "组内优势": [round(value / (std + epsilon), 6) for value in centered],
        "有相对奖励差异": not equal,
    }


@lesson(
    "kv-cache", "algorithm", "KV 缓存显存估算", "KV Cache · GQA",
    "自回归解码可复用历史 token 在各层的键 K 和值 V。多头注意力 MHA 每个查询头有一组 K/V，"
    "分组查询注意力 GQA 让多个查询头共享一组 K/V，MQA 则所有查询头共用一组。"
    "在每头维度相同的稠密解码器中，缓存大小随 KV 头数、缓存长度、层数和并发序列数线性增长。",
    "32 个查询头、8 个 KV 头时，为什么缓存缩到四分之一，整张显卡的占用却未必同步下降？",
    "每层每个历史位置只保留 8 组 K/V，32 个查询头分成 8 组，每 4 个共享一组。"
    "与同维度的 32 个 KV 头相比，理想缓存字节数降到四分之一。总显存还包括模型权重、临时激活和分配器开销。"
    "真实容量规划要看各请求当前长度之和、分页碎片、共享前缀、滑动窗口和并行切分。"
    "继续生成时仍需读取历史 K/V，缓存主要省去了重复计算和存储新副本的开销。",
    "单条序列每个位置占用 2 × layers × kv_heads × head_dim × bytes_per_value 字节，2 表示 K 与 V。"
    "默认每 token 占 128 KiB，4 条等长序列各缓存 4096 个位置，共 2 GiB。把 kv_heads 改为 32 得到 MHA 的 8 GiB，"
    "改为 1 得到 MQA 的 0.25 GiB。此函数仅做整数运算，无需显卡或实际分配缓存。",
    {"layers": 32, "query_heads": 32, "kv_heads": 8, "head_dim": 128,
     "batch": 4, "tokens": 4096, "bytes_per_value": 2},
    check=lambda result: result["KV 缓存 GiB"] == 2 and result["MHA 对照 GiB"] == 8 and result["节约百分比"] == 75,
)
def kv_cache_size(layers, query_heads, kv_heads, head_dim, batch, tokens, bytes_per_value):
    for value in (layers, query_heads, kv_heads, head_dim, batch, tokens, bytes_per_value):
        if type(value) is not int or not 1 <= value <= 10000000:
            raise ValueError("参数必须为 1 至 10000000 的整数")
    if query_heads % kv_heads != 0:
        raise ValueError("查询头数必须是 KV 头数的整数倍")
    if bytes_per_value not in (1, 2, 4):
        raise ValueError("本实验支持每个元素占用 1、2 或 4 字节")
    per_head = 2 * layers * head_dim * bytes_per_value
    cache = batch * tokens * per_head * kv_heads
    baseline = batch * tokens * per_head * query_heads
    mode = "GQA"
    if query_heads == kv_heads:
        mode = "MHA"
    elif kv_heads == 1:
        mode = "MQA"
    return {
        "注意力类型": mode,
        "每组查询头数": query_heads // kv_heads,
        "单序列每 token KiB": per_head * kv_heads / 1024,
        "KV 缓存 GiB": cache / (1024 ** 3),
        "MHA 对照 GiB": baseline / (1024 ** 3),
        "节约百分比": round(100 * (baseline - cache) / baseline, 4),
    }
