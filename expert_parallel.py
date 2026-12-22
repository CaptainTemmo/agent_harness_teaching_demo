"""Real two-process CPU expert parallelism with PyTorch Gloo. Run as a module."""
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from moe_lab import _expert, _max_error, _route, moe_routing
from registry import LESSONS


def _worker(rank, directory, tokens, top_k, rounds, rate):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    directory = Path(directory)
    store = dist.FileStore(str(directory / "rendezvous"), 2)
    dist.init_process_group("gloo", rank=rank, world_size=2, store=store, timeout=timedelta(seconds=30))
    try:
        bias = [0.] * 4
        for step in range(rounds + 1):
            plans, local = _route(tokens, top_k, bias)
            loads = torch.tensor(local, dtype=torch.int64)
            dist.all_reduce(loads)
            total = loads.sum().item() / 4
            if step < rounds:
                bias = [b + rate * ((n < total) - (n > total)) for b, n in zip(bias, loads.tolist())]

        # Each destination must occupy a contiguous section of the send buffer.
        buckets = [[], []]
        for i, plan in enumerate(plans):
            for expert, _ in plan:
                buckets[expert // 2].append([i, expert, *tokens[i]])
        send_sizes = [len(bucket) for bucket in buckets]
        counts = torch.empty(2, dtype=torch.int64)
        dist.all_to_all_single(counts, torch.tensor(send_sizes, dtype=torch.int64))
        recv_sizes = counts.tolist()
        payload = torch.tensor(buckets[0] + buckets[1], dtype=torch.float64).reshape(-1, 4)
        incoming = torch.empty((sum(recv_sizes), 4), dtype=payload.dtype)
        dist.all_to_all_single(incoming, payload, recv_sizes, send_sizes)
        for i, (_, expert, x, y) in enumerate(incoming.tolist()):
            if int(expert) // 2 != rank:
                raise RuntimeError("派发目的与专家归属不一致")
            incoming[i, 2:] = torch.tensor(_expert(int(expert), (x, y)), dtype=payload.dtype)

        # Reverse the split sizes. We kept each sender's packet order.
        returned = torch.empty_like(payload)
        dist.all_to_all_single(returned, incoming, send_sizes, recv_sizes)
        if not torch.equal(returned[:, :2], payload[:, :2]):
            raise RuntimeError("返回包丢失或错序")
        result = [[0., 0.] for _ in tokens]
        for token, expert, x, y in returned.tolist():
            i = int(token)
            weight = dict(plans[i])[int(expert)]
            result[i][0] += weight * x
            result[i][1] += weight * y
        row = {"rank": rank, "sent": send_sizes, "received": recv_sizes, "outputs": result}
        (directory / f"rank{rank}.json").write_text(json.dumps(row), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def run(rounds=4):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("请使用含 Gloo 后端的 PyTorch")
    sample = {**LESSONS["moe-routing"].meta["sample"], "rounds": rounds}
    reference = moe_routing(**sample)["after"]
    tokens = sample.pop("tokens")
    with TemporaryDirectory() as root:
        context = mp.get_context("spawn")
        workers = [context.Process(target=_worker, args=(r, root, tokens[r::2]), kwargs=sample)
                   for r in (0, 1)]
        try:
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=70)
                if worker.exitcode != 0:
                    raise RuntimeError(f"Gloo 进程 {worker.pid} 失败或超时，退出码 {worker.exitcode}")
            rows = [json.loads((Path(root) / f"rank{r}.json").read_text(encoding="utf-8")) for r in (0, 1)]
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
    merged = [rows[i % 2]["outputs"][i // 2] for i in range(len(tokens))]
    error = _max_error(merged, reference["outputs"])
    if error > 1e-12 or [r["sent"] for r in rows] != reference["dispatch"]:
        raise AssertionError("双进程派发或合并结果与单进程不一致")
    return {"backend": "gloo", "rounds": rounds, "ranks": rows, "max_error": error}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="用两进程和 Gloo 校验默认 MoE 批次")
    parser.add_argument("--rounds", type=int, default=4)
    print(json.dumps(run(parser.parse_args().rounds), indent=2))
