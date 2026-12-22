"""Train a small contrastive image/digit model. Run locally with python -m vision_train."""
import json
import math
from functools import lru_cache
from random import Random

from vision_lab import FONT, computer_use, draw


def sample_pixels(rng):
    rows = []
    for template in FONT:
        values = []
        for bit in template:
            pixels = [int(bit)] * 4
            # One corrupt subpixel at most per cell. Splits share a font, not a noise stream.
            if rng.random() < .35:
                pixels[rng.randrange(4)] ^= 1
            values.extend(pixels)
        rows.append(values)
    return rows


def digit_pixels(frame, x, y):
    return [int(frame[y+2*j+dy][x+2*i+dx] == "2")
            for j in range(5) for i in range(3) for dy in range(2) for dx in range(2)]


def fit(steps=120):
    import torch
    from torch import nn
    from torch.nn import functional as F

    if type(steps) is not int or not 0 <= steps <= 500:
        raise ValueError("训练步数应为 0–500")
    image = nn.Sequential(nn.Linear(60, 48), nn.GELU(), nn.Linear(48, 16))
    text = nn.Embedding(10, 16)
    ids = torch.arange(10)
    optimizer = torch.optim.AdamW([*image.parameters(), *text.parameters()], lr=.012)

    def scores(batch):
        visual = F.normalize(image(torch.tensor(batch, dtype=torch.float32) * 2 - 1))
        labels = F.normalize(text(ids))
        return 10 * visual @ labels.T

    def evaluate():
        test_rng = Random(711)
        with torch.inference_mode():
            examples = [row for _ in range(50) for row in sample_pixels(test_rng)]
            return int((scores(examples).argmax(-1) == ids.repeat(50)).sum())

    before = evaluate()
    rng = Random(17)
    history = []
    for i in range(steps):
        logits = scores(sample_pixels(rng))
        loss = (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids)) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i in (0, steps - 1) or (i+1) % 20 == 0:
            history.append({"step": i+1, "loss": round(loss.item(), 6)})

    image.eval()
    text.eval()

    @torch.inference_mode()
    def read(frame, x, y):
        pixels = digit_pixels(frame, x, y)
        if not any(pixels):
            return "?"
        probs = scores([pixels])[0].softmax(0)
        return str(probs.argmax().item()) if probs.max().item() >= .65 else "?"

    result = {"steps": steps, "before": before, "after": evaluate(), "total": 500, "history": history}
    weights = {key: t.tolist() for key, t in image.state_dict().items()}
    weights["labels"] = F.normalize(text.weight.detach()).tolist()
    return read, result, weights


def frozen_reader(weights):
    """Use exported weights for low-volume CPU inference without loading torch into the server."""
    def project(vector, layer):
        return [b + sum(x*w for x, w in zip(vector, row))
                for row, b in zip(weights[layer+".weight"], weights[layer+".bias"])]

    def read(frame, x, y):
        raw = digit_pixels(frame, x, y)
        if not any(raw):
            return "?"
        hidden = project([2*v-1 for v in raw], "0")
        gelu = [v*.5*(1+math.erf(v/math.sqrt(2))) for v in hidden]
        features = project(gelu, "2")
        scale = 10 / max(math.hypot(*features), 1e-12)
        logits = [scale*sum(a*b for a, b in zip(features, row)) for row in weights["labels"]]
        peak = max(logits)
        probability = 1 / sum(math.exp(s-peak) for s in logits)
        return str(logits.index(peak)) if probability >= .65 else "?"

    return read


@lru_cache(maxsize=1)
def web_model():
    # Only the fixed public synthetic font is trained. Never send user observations to this worker.
    import neural_lab
    payload = neural_lab._torch_worker("vision", [])
    return frozen_reader(payload["weights"]), payload["metrics"]


def benchmark(steps=120):
    import torch

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            read, result, weights = fit(steps)
            frozen = frozen_reader(weights)
            for code in ("012", "345", "678", "909"):
                frame = draw([code])
                for j in range(len(code)):
                    if read(frame, 49 + j*8, 31) != frozen(frame, 49 + j*8, 31):
                        raise AssertionError("导出后的识别结果与 PyTorch 不一致")
            trials = [computer_use(f"ord-{order}", seed, fault, reader=read)
                      for order in (801, 802, 803) for seed in range(5) for fault in ("none", "reorder")]
            result["completed"] = sum(r["status"] == "done" for r in trials)
            result["tasks"] = len(trials)
            result["example"] = trials[1]
            return result
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, ensure_ascii=False))
