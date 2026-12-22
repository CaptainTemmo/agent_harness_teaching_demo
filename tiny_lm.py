"""Train a local causal GRU, then adapt its output projection with SFT and DPO."""
import argparse
from copy import deepcopy
import io
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


CASES = [("池满", "连接池", "L5"), ("域名异常", "DNS", "L7"),
         ("权限不足", "授权", "L9"), ("磁盘告警", "磁盘", "L12")]
VOCAB = ["<pad>", "<bos>", "<eos>", "告警", "紧急", "操作", "检查", "证据"]
VOCAB += [word for case in CASES for word in case]
IDS = {word: i for i, word in enumerate(VOCAB)}
RANK = 4


def examples():
    preferred, brief = [], []
    for symptom, tool, line in CASES:
        for prefix in ([], ["紧急"]):
            prompt = ["<bos>", *prefix, "告警", symptom, line, "操作"]
            preferred.append((prompt, ["检查", tool, "证据", line, "<eos>"]))
            brief.append((prompt, ["检查", tool, "<eos>"]))
    return preferred, brief


def batch(pairs, completion_only=True):
    """Shift before masking. The final prompt position predicts the first response token."""
    tokens, masks = [], []
    for prompt, answer in pairs:
        tokens.append(torch.tensor([IDS[w] for w in prompt + answer]))
        start = len(prompt) - 1 if completion_only else 0
        masks.append(torch.arange(len(prompt) + len(answer) - 1) >= start)
    padded = nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=IDS["<pad>"])
    mask = nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=False)
    return padded[:, :-1], padded[:, 1:], mask


class TinyLM(nn.Module):
    """One unidirectional recurrent layer, followed by a vocabulary projection."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), 16, padding_idx=IDS["<pad>"])
        self.gru = nn.GRU(16, 24, batch_first=True)
        self.head = nn.Linear(24, len(VOCAB))

    def forward(self, x):
        state, _ = self.gru(self.embedding(x))
        return self.head(state)


class LoRAHead(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(RANK, base.in_features) * .05)
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK))

    def forward(self, state):
        return self.base(state) + F.linear(F.linear(state, self.a), self.b)


def sequence_logp(model, data):
    x, target, mask = data
    scores = F.log_softmax(model(x), dim=-1)
    logp = scores.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(dim=1)


def fit(params, objective, steps, lr):
    optimizer = torch.optim.Adam(params, lr=lr)
    for step in range(steps):
        optimizer.zero_grad()
        loss = objective()
        if step == 0:
            initial = loss.item()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return {"初始": initial, "最终": objective().item(), "步数": steps}


@torch.no_grad()
def generate(model, prompt):
    ids = [IDS[word] for word in prompt]
    response = []
    for _ in range(8):
        next_id = model(torch.tensor([ids]))[0, -1].argmax().item()
        if next_id == IDS["<eos>"]:
            break
        response.append(VOCAB[next_id])
        ids.append(next_id)
    return " ".join(response)


def verify_reload(model, preferred, path):
    # Only the adapter tensors are stored. Reload on a copy of the same frozen backbone.
    payload = io.BytesIO()
    torch.save({"a": model.head.a.detach(), "b": model.head.b.detach()}, payload)
    if path is not None:
        with Path(path).open("xb") as output:
            output.write(payload.getvalue())
        payload = io.BytesIO(Path(path).read_bytes())
    payload.seek(0)
    weights = torch.load(payload, weights_only=True, map_location="cpu")
    restored = deepcopy(model)
    restored.head = LoRAHead(restored.head.base)
    with torch.no_grad():
        restored.head.a.copy_(weights["a"])
        restored.head.b.copy_(weights["b"])
        expected = model(preferred[0])
        actual = restored(preferred[0])
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    return {"存储": str(path) if path else "内存", "张量": sorted(weights), "重载输出一致": True}


def run(save_adapter=None, dpo_steps=30):
    torch.manual_seed(17)
    model = TinyLM()
    chosen, rejected = examples()
    corpus = batch(chosen + rejected, completion_only=False)
    good, bad = batch(chosen), batch(rejected)

    def language_loss(data):
        return -sequence_logp(model, data).sum() / data[2].sum()

    pretrain = fit(model.parameters(), lambda: language_loss(corpus), 25, .03)
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    model.head = LoRAHead(model.head)
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = [(param, param.detach().clone()) for param in model.parameters() if not param.requires_grad]
    sft = fit(trainable, lambda: language_loss(bad), 8, .03)
    prompt = chosen[0][0]
    before = generate(model, prompt)
    # Cache the frozen post-SFT policy margins on these fixed pairs.
    with torch.no_grad():
        anchor = sequence_logp(model, good) - sequence_logp(model, bad)

    def dpo_loss():
        gap = sequence_logp(model, good) - sequence_logp(model, bad)
        return -F.logsigmoid(.1 * (gap - anchor)).mean()

    dpo = fit(trainable, dpo_loss, dpo_steps, .025)
    with torch.no_grad():
        margin = sequence_logp(model, good) - sequence_logp(model, bad)
    base_ok = all(param.grad is None and torch.equal(param, original) for param, original in frozen)
    if not base_ok:
        raise RuntimeError("冻结参数意外发生变化")
    return {
        "后端": "PyTorch CPU · GRU · LoRA",
        "训练偏好对": len(chosen), "LoRA 参数数": sum(p.numel() for p in trainable),
        "主干冻结": base_ok, "预训练交叉熵": pretrain, "SFT 交叉熵": sft, "DPO 损失": dpo,
        "回答平均对数概率差": {"参考": anchor.mean().item(), "优化后": margin.mean().item()},
        "样例": {"提示": " ".join(prompt[1:]), "SFT 生成": before, "DPO 生成": generate(model, prompt)},
        "适配器": verify_reload(model, good, save_adapter),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本机小语言模型预训练、LoRA 监督微调与 DPO 偏好训练")
    parser.add_argument("--save-adapter", type=Path, help="可选，保存两个适配器张量到新文件")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.save_adapter), indent=2, ensure_ascii=False))
