"""Causal prefill microbenchmark. No optional dependencies at import time."""
import argparse
import json
import math
from statistics import median
from time import perf_counter_ns


def explicit_attention(q, k, v, blocked):
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    scores.masked_fill_(blocked, -math.inf)
    return scores.softmax(dim=-1) @ v


def _operators(torch, call, sync):
    # ATen dispatch events are CPU-side even when kernels execute on CUDA.
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            call()
            sync()
        return sorted(event.key for event in profile.key_averages()
                      if "scaled_dot_product" in event.key or "flash_attention" in event.key)
    except (RuntimeError, AssertionError, NotImplementedError):
        return []


def benchmark(device="cpu", length=512, heads=4, width=64, threads=1,
              warmup=5, repeats=21, profile=True):
    limits = [(length, 2048), (heads, 16), (width, 256),
              (threads, 64), (warmup, 100), (repeats, 500)]
    if any(type(n) is not int or not 1 <= n <= limit for n, limit in limits):
        raise ValueError("尺寸、线程数、预热次数和重复次数须为范围内正整数")
    if device not in ("cpu", "cuda"):
        raise ValueError("device 只支持 cpu 或 cuda")
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请检查驱动、设备与 PyTorch 构建，或使用 --device cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16
    atol, rtol = (1e-5, 1e-4) if device == "cpu" else (5e-3, 5e-3)
    saved_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with torch.inference_mode():
            generator = torch.Generator(device=device).manual_seed(17)
            shape = (1, heads, length, width)
            q, k, v = [torch.randn(shape, device=device, generator=generator, dtype=dtype)
                       for _ in range(3)]
            mask = torch.ones(length, length, device=device, dtype=torch.bool).triu_(1)

            def sync():
                if device == "cuda":
                    torch.cuda.synchronize(device)

            def reference():
                return explicit_attention(q, k, v, mask)

            def sdpa():
                return scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)

            expected, actual = reference(), sdpa()
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            error = (actual.float() - expected.float()).abs().max().item()
            for _ in range(warmup):
                reference()
                sdpa()
            sync()

            samples = {"explicit": [], "sdpa": []}
            methods = (("explicit", reference), ("sdpa", sdpa))
            for step in range(repeats):
                for name, call in (methods if step % 2 == 0 else methods[::-1]):
                    sync()
                    begin = perf_counter_ns()
                    output = call()
                    sync()
                    samples[name].append((perf_counter_ns() - begin) / 1e6)
                    del output
            times = {name: median(values) for name, values in samples.items()}
            operators = _operators(torch, sdpa, sync) if profile else []
            return {"torch": str(torch.__version__), "device": device, "dtype": str(dtype),
                    "shape": list(shape), "threads": torch.get_num_threads(), "seed": 17,
                    "warmup": warmup, "repeats": repeats, "causal": True, "dropout": 0,
                    "atol": atol, "rtol": rtol, "max_abs_error": error,
                    "median_ms": times, "explicit_over_sdpa": times["explicit"] / times["sdpa"],
                    "aten_operators": operators, "samples_ms": samples}
    finally:
        torch.set_num_threads(saved_threads)


def main():
    parser = argparse.ArgumentParser(description="PyTorch 因果预填充，显式注意力与 SDPA")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name, default in (("length", 512), ("heads", 4), ("width", 64),
                          ("threads", 1), ("warmup", 5), ("repeats", 21)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--no-profile", action="store_false", dest="profile")
    try:
        result = benchmark(**vars(parser.parse_args()))
    except (ImportError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
