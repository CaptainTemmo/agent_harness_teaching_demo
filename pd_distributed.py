"""Two Gloo ranks pass real KV frames. Run directly or with torchrun -m pd_distributed."""
from datetime import timedelta
from io import BytesIO
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pd_lab as pd
from registry import LESSONS


def send(data, peer):
    import torch
    import torch.distributed as dist

    dist.send(torch.tensor([len(data)], dtype=torch.int32), dst=peer)
    dist.send(torch.frombuffer(bytearray(data), dtype=torch.uint8), dst=peer)


def receive(peer):
    import torch
    import torch.distributed as dist

    size = torch.empty(1, dtype=torch.int32)
    dist.recv(size, src=peer)
    if not 0 < size.item() <= 8192 + pd._HEADER.size:
        raise ValueError("Gloo 消息长度越界")
    data = torch.empty(size.item(), dtype=torch.uint8)
    dist.recv(data, src=peer)
    return bytes(data.tolist())


def serve(sample):
    cache = pd.PrefixCache(sample["prefill_capacity"])
    for index, (tenant, tokens) in enumerate(sample["requests"]):
        identity = json.loads(receive(0))
        if (not isinstance(identity, list) or len(identity) != 5
                or identity[:4] != [index, pd._MODEL, tenant, tokens]
                or type(identity[4]) is not int or not 0 <= identity[4] <= len(tokens)):
            raise ValueError("仅接受固定样例和有效前缀")
        send(pd.encode_frame(identity, cache, "none"), 0)


def generate(sample):
    cache = pd.PrefixCache(sample["capacity"])
    rows = []
    for index, (tenant, tokens) in enumerate(sample["requests"]):
        prefix, _ = cache.lookup(tenant, tokens)
        identity = [index, pd._MODEL, tenant, tokens, len(prefix)]
        send(json.dumps(identity).encode(), 1)
        packet = BytesIO(receive(1))
        suffix, meta = pd.read_frame(packet, identity)
        if packet.read(1):
            raise ValueError("帧尾存在多余数据")
        history = prefix + suffix
        for end, row in enumerate(history, 1):
            cache.put(tenant, tokens, end, row)
        generated, steps = pd.decode(history, meta["logits"], sample["count"])
        expected, targets = pd.reference(tokens, sample["count"])
        error = max(abs(x-y) for a, b in zip(steps, targets) for x, y in zip(a, b))
        if generated != expected or error >= 1e-9:
            raise AssertionError("Gloo 解码与本机逐词重算结果不一致")
        rows.append({"tenant": tenant, "prefill_hits": meta["prefill_hits"], "reused_tokens": len(prefix),
                     "kv_bytes": len(suffix)*pd._KV.size, "frame_bytes": meta["frame_bytes"],
                     "generated": generated, "max_error": error})
    return {"backend": "gloo", "decode_rank": 0, "prefill_rank": 1, "equivalent": True,
            "full_kv_bytes": sum(len(tokens)*pd._KV.size for _, tokens in sample["requests"]),
            "sent_kv_bytes": sum(r["kv_bytes"] for r in rows),
            "max_error": max(r["max_error"] for r in rows), "rows": rows}


def worker(rank, path=None):
    import torch.distributed as dist

    store = dist.FileStore(path, 2) if path else None  # torchrun supplies env:// rendezvous.
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        sample = LESSONS["pd-split"].meta["sample"]
        return generate(sample) if rank == 0 else serve(sample)
    finally:
        dist.destroy_process_group()


def run():
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("需要含 Gloo 后端的 PyTorch")
    if "RANK" in os.environ:
        if os.getenv("WORLD_SIZE") != "2" or os.environ["RANK"] not in ("0", "1"):
            raise ValueError("torchrun 需要恰好两个 rank")
        return worker(int(os.environ["RANK"]))
    with TemporaryDirectory() as root:
        path = str(Path(root) / "rendezvous")
        peer = get_context("spawn").Process(target=worker, args=(1, path))
        peer.start()
        try:
            report = worker(0, path)
            peer.join(timeout=30)
            if peer.exitcode != 0:
                raise RuntimeError("Gloo 预填充进程失败或超时")
            return report
        finally:
            if peer.is_alive():
                peer.terminate()
                peer.join()


if __name__ == "__main__":
    try:
        result = run()
    except (ImportError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    if result is not None:
        print(json.dumps(result, indent=2))
