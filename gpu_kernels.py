"""Causal attention forward checks. GPU code is optional and never run by HTTP."""
import argparse
from array import array
import json
import math
from pathlib import Path

from moe_lab import _dense, _inputs, _max_error, _tiled


def _triton(tensors):
    import torch
    import triton
    from triton_causal import causal32

    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("需要 NVIDIA GPU 和 CUDA 版 PyTorch")
    q, k, v = (torch.tensor(t, device="cuda", dtype=torch.float32) for t in tensors)
    output = torch.full_like(q, float("nan"))
    causal32[(triton.cdiv(len(q), 32),)](q, k, v, output, len(q), BLOCK=32, num_warps=4)
    return output.cpu().tolist()


def _cuda(tensors):
    import cupy as cp

    source = Path(__file__).with_name("causal32.cu").read_text(encoding="utf-8")
    kernel = cp.RawKernel(source, "causal32", backend="nvrtc")
    q, k, v = (cp.asarray(t, dtype=cp.float32, order="C") for t in tensors)
    output = cp.full_like(q, cp.nan)
    kernel((len(q),), (32,), (q, k, v, output))
    return cp.asnumpy(output).tolist()


def check(backend, length, seed=17):
    if backend not in ("cpu", "cuda", "triton") or type(length) is not int or not 1 <= length <= 256:
        raise ValueError("backend 选 cpu、cuda 或 triton，长度为 1–256 的整数")
    # Feed identical FP32-rounded inputs to the Python reference and the chosen kernel.
    tensors = [[array("f", row).tolist() for row in tensor] for tensor in _inputs(length, 32, seed)]
    reference = _dense(*tensors)
    if backend == "cpu":
        result, _ = _tiled(*tensors, 32)
    elif backend == "triton":
        result = _triton(tensors)
    else:
        result = _cuda(tensors)
    if any(not math.isfinite(x) for row in result for x in row):
        raise AssertionError("输出含非有限数值或某些位置未写入")
    error = _max_error(result, reference)
    limit = 1e-12 if backend == "cpu" else 2e-5
    if error > limit:
        raise AssertionError(f"{backend} 最大误差 {error} 超过容差 {limit}")
    return {"backend": backend, "length": length, "width": 32, "seed": seed,
            "max_error": error, "atol": limit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单头 FP32 因果注意力前向校验，固定头维 32")
    parser.add_argument("--backend", choices=("cpu", "triton", "cuda"), default="cpu")
    parser.add_argument("--length", type=int, nargs="+", default=[1, 31, 32, 33, 97])
    args = parser.parse_args()
    try:
        for length in args.length:
            print(json.dumps(check(args.backend, length)))
    except (ValueError, ImportError, RuntimeError) as exc:
        parser.error(f"{exc}。请查看 MOE_GPU.md 的运行条件。")
