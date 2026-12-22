"""Paired seed sweep for the DSA and TurboQuant teaching implementations."""
import argparse
import json
import math
from statistics import fmean

from attention_lab import dsa_compare
from quant_lab import turboquant


def sweep(count=32, start=0):
    """Keep the same query/key draw at every budget. Publish per-seed rows for audit."""
    if (type(count) is not int or type(start) is not int or not 1 <= count <= 256
            or start < 0 or start + count > 2**32):
        raise ValueError("使用 1–256 个连续无符号 32 位种子")
    runs = []
    for seed in range(start, start + count):
        row = {"seed": seed, "dsa": {}, "quant": {}}
        for k in (4, 8, 16):
            result = dsa_compare(16, k, 40, seed)
            row["dsa"][str(k)] = {"mass": result["覆盖质量"], "error": result["输出最大误差"]}
        for bits in (2, 3, 4):
            result = turboquant(64, bits, 32, seed)
            for method in ("mse", "ip"):
                row["quant"][f"{method}-{bits}"] = {key: result[method][key]
                                                      for key in ("bytes", "rmse", "same_top1")}
        runs.append(row)

    dsa, quant = {}, {}
    for k in runs[0]["dsa"]:
        rows = [r["dsa"][k] for r in runs]
        dsa[k] = {"mean_mass": fmean(r["mass"] for r in rows),
                  "mean_max_error": fmean(r["error"] for r in rows),
                  "worst_seed": max(runs, key=lambda r: r["dsa"][k]["error"])["seed"]}
    for key in runs[0]["quant"]:
        rows = [r["quant"][key] for r in runs]
        # Every seed has the same number of keys. Inputs are per-seed RMSE rounded to 6 places.
        quant[key] = {"bytes": rows[0]["bytes"],
                      "top1_matches": sum(r["same_top1"] for r in rows),
                      "pooled_rmse": math.sqrt(fmean(r["rmse"] ** 2 for r in rows))}
    return {"seeds": count, "start": start, "dsa": dsa, "quant": quant, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="固定每个种子的输入，再对比稀疏率和量化位宽")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--raw", action="store_true", help="包含每个种子的指标")
    args = parser.parse_args()
    try:
        report = sweep(args.count, args.start)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.raw:
        report.pop("runs")
    print(json.dumps(report, indent=2, allow_nan=False))
