"""Small, executable TurboQuant MSE and residual QJL reference. No GPU required."""
from bisect import bisect_right
from functools import lru_cache
import math
from random import Random
import struct

from registry import lesson


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y))


def unit(x):
    scale = math.sqrt(dot(x, x))
    return [v / scale for v in x] if scale else [0.] * len(x)


def random_bases(dim, seed):
    rng = Random(seed)
    rotation = []
    # Orthonormalize independent Gaussian rows. The QJL sketch uses fresh rows.
    for _ in range(dim):
        row = [rng.gauss(0, 1) for _ in range(dim)]
        for axis in rotation:
            coefficient = dot(row, axis)
            row = [x - coefficient * y for x, y in zip(row, axis)]
        rotation.append(unit(row))
    sketch = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(dim)]
    return rotation, sketch


@lru_cache(maxsize=16)
def codebook(dim, bits):
    # Midpoint quadrature of one coordinate's density on the unit sphere.
    levels = 1 << bits
    grid = [(i + .5) / 512 - 1 for i in range(1024)]
    weights = [(1 - x*x) ** ((dim - 3) / 2) for x in grid]
    centers = [((2*i + 1) / levels - 1) * 3 / math.sqrt(dim) for i in range(levels)]
    for _ in range(60):
        edges = [(a + b) / 2 for a, b in zip(centers, centers[1:])]
        mass, moment = [0.] * levels, [0.] * levels
        for x, w in zip(grid, weights):
            j = bisect_right(edges, x)
            mass[j] += w
            moment[j] += w * x
        updated = [moment[i] / mass[i] for i in range(levels)]
        if max(abs(a - b) for a, b in zip(centers, updated)) < 1e-10:
            break
        centers = updated
    return tuple(centers)


def pack(codes, bits):
    word = sum(value << (index * bits) for index, value in enumerate(codes))
    return word.to_bytes((len(codes) * bits + 7) // 8, "little")


def unpack(blob, bits, count):
    word = int.from_bytes(blob, "little")
    return [(word >> (i * bits)) & ((1 << bits) - 1) for i in range(count)]


def encode(key, bits, rotation, sketch=None):
    dim = len(key)
    centers = codebook(dim, bits)
    edges = [(a + b) / 2 for a, b in zip(centers, centers[1:])]
    norm = math.sqrt(dot(key, key))
    rotated = [dot(axis, key) for axis in rotation]
    codes = [bisect_right(edges, value / norm if norm else 0.) for value in rotated]
    blob = struct.pack("<f", norm) + pack(codes, bits)
    if sketch is not None:
        # The residual and query both live in the rotated basis here.
        scale = struct.unpack_from("<f", blob)[0]
        residual = [value - scale * centers[i] for value, i in zip(rotated, codes)]
        signs = [int(dot(axis, residual) >= 0) for axis in sketch]
        blob += struct.pack("<f", math.sqrt(dot(residual, residual))) + pack(signs, 1)
    return blob


def score(blob, bits, rotated_query, projected_query=None):
    dim = len(rotated_query)
    centers = codebook(dim, bits)
    end = 4 + (dim * bits + 7) // 8
    norm = struct.unpack_from("<f", blob)[0]
    codes = unpack(blob[4:end], bits, dim)
    approx = norm * dot(rotated_query, [centers[i] for i in codes])
    if projected_query is not None:
        residual_norm = struct.unpack_from("<f", blob, end)[0]
        signs = [2 * b - 1 for b in unpack(blob[end + 4:], 1, dim)]
        approx += math.sqrt(math.pi / 2) * residual_norm * dot(projected_query, signs) / dim
    return approx


@lesson(
    "turboquant", "frontier", "TurboQuant 低比特键缓存", "TurboQuant · Lloyd–Max · QJL",
    "从同一批键向量计算注意力分数。对比全位宽标量量化和给残差留一位的内积估计。"
    "程序实际打包字节，统计范数开销，测量点积分差。只压缩 K，不统计 V、运行时对象或 GPU 显存。",
    "为什么压缩后的向量重建误差很小，仍不一定能保留注意力排序？",
    "注意力使用查询方向上的投影。以均方误差为目标的码本可能让内积系统性偏低。"
    "QJL 用独立高斯矩阵投影残差，只保留符号和范数。校正项在对随机投影取期望时抵消偏差，"
    "单次会引入方差，还要额外存一个范数。应同时比较误差、排序、元数据和真实硬件延迟。",
    "先将高斯矩阵正交化，旋转后用球面坐标密度做数值积分，Lloyd–Max 交替更新区间边界和质心。"
    "默认 3 bit，MSE 全用 3 位，IP 使用 2 位加 1 位残差。query 只旋转和投影一次，逐个读取压缩键。"
    "将 bits 调为 2 或 4，换 seed，观察实际字节和 top-1 是否变化。原始对照按 FP16 打包，误差参照未量化浮点输入。",
    {"dim": 64, "bits": 3, "count": 32, "seed": 11},
    check=lambda r: r["fp16_bytes"] == 4096 and r["mse"]["bytes"] == 896
    and r["ip"]["bytes"] == 1024 and r["ip"]["rmse"] < .25,
)
def turboquant(dim, bits, count, seed):
    if (any(type(n) is not int for n in (dim, bits, count, seed)) or dim not in (16, 32, 64, 128)
            or not 2 <= bits <= 4 or not 2 <= count <= 128 or not 0 <= seed < 2**32):
        raise ValueError("维度选 16/32/64/128，位数 2–4，键数 2–128，种子为无符号 32 位整数")
    rotation, sketch = random_bases(dim, seed)
    rng = Random(seed + 1)
    query = unit([rng.gauss(0, 1) for _ in range(dim)])
    keys = [unit([rng.gauss(0, 1) + .8 * query[i] for i in range(dim)]) for _ in range(count)]
    reference = [dot(query, key) for key in keys]
    rotated = [dot(axis, query) for axis in rotation]
    projected = [dot(axis, rotated) for axis in sketch]
    best = reference.index(max(reference))
    result = {"fp16_bytes": sum(len(struct.pack(f"<{dim}e", *key)) for key in keys),
              "reference_top1": best, "code_bits": bits, "count": count}
    for mode, width, matrix in (("mse", bits, None), ("ip", bits - 1, sketch)):
        payloads = [encode(key, width, rotation, matrix) for key in keys]
        estimates = [score(blob, width, rotated, projected if matrix else None) for blob in payloads]
        errors = [est - real for est, real in zip(estimates, reference)]
        winner = estimates.index(max(estimates))
        size = sum(map(len, payloads))
        result[mode] = {"bytes": size, "bytes_per_key": len(payloads[0]),
                        "ratio": round(result["fp16_bytes"] / size, 3),
                        "rmse": round(math.sqrt(dot(errors, errors) / count), 6),
                        "mean_error": round(sum(errors) / count, 6),
                        "top1": winner, "same_top1": winner == best,
                        "first_key_hex": payloads[0].hex()}
    return result
