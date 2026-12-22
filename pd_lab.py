"""Parent decodes. An isolated CPU prefill process owns the other bounded KV cache."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from threading import BoundedSemaphore, Timer
from time import perf_counter
from zlib import crc32

from registry import LESSONS, lesson


_MODEL = "toy-v1/two-layers/absolute-pos/fp32-kv"
_KV = struct.Struct("<16f")  # Two layers × (K,V) × four coordinates.
_HEADER = struct.Struct("<II")
_SLOTS = BoundedSemaphore(2)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def forward(token, history):
    """One causal step. Each history row is [K0, V0, K1, V1] in FP32."""
    position = len(history)
    x = [math.sin((token+1)*(j+1)) + .3*math.cos(position/(j+1)) for j in range(4)]
    row = []
    for layer in range(2):
        q = [x[j] + .3*x[j-1] for j in range(4)]
        k = [x[j] - .2*x[j-2] for j in range(4)]
        v = [x[j-1] + .5*x[j] for j in range(4)]
        # Round before attention so local and transferred histories have identical precision.
        kv = struct.unpack("<8f", struct.pack("<8f", *k, *v))
        row.extend(kv)
        blocks = [r[layer*8:layer*8+8] for r in history] + [kv]
        scores = [dot(q, b[:4]) / 2 for b in blocks]
        peak = max(scores)
        weights = [math.exp(s - peak) for s in scores]
        norm = sum(weights)
        x = [math.tanh(x[j] + sum(w*b[j+4] for w, b in zip(weights, blocks))/norm)
             for j in range(4)]
    logits = [sum(math.cos((i+1)*(j+1)) * x[j] for j in range(4)) for i in range(16)]
    return tuple(row), logits


class PrefixCache:
    """LRU, one token per block. A full prefix key avoids matching rewritten suffixes."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = {}

    def lookup(self, tenant, tokens):
        rows = []
        logits = None
        for end in range(1, len(tokens)+1):
            key = (_MODEL, tenant, tuple(tokens[:end]))
            if key not in self.entries:
                break
            self.entries[key] = self.entries.pop(key)
            row, logits = self.entries[key]
            rows.append(row)
        return rows, logits

    def put(self, tenant, tokens, end, row, logits=None):
        key = (_MODEL, tenant, tuple(tokens[:end]))
        self.entries.pop(key, None)
        self.entries[key] = (row, logits)
        if len(self.entries) > self.capacity:
            del self.entries[next(iter(self.entries))]


def prefill(cache, tenant, tokens):
    history, logits = cache.lookup(tenant, tokens)
    hits = len(history)
    # Cache the next-token logits too, so exact prompt hits need no last-token replay.
    for token in tokens[hits:]:
        row, logits = forward(token, history)
        history.append(row)
        cache.put(tenant, tokens, len(history), row, logits)
    return history, logits, hits


def encode_frame(identity, cache, fault):
    request_id, model, tenant, tokens, offset = identity
    if model != _MODEL:
        raise ValueError("预填充与解码端模型配置不一致")
    begin = perf_counter()
    history, logits, hits = prefill(cache, tenant, tokens)
    elapsed = (perf_counter() - begin) * 1000
    if fault == "stale":
        identity = [request_id + 1, model, tenant, tokens, offset]
    meta = dict(identity=identity, pid=os.getpid(), logits=logits, prefill_hits=hits, prefill_ms=elapsed)
    raw = json.dumps(meta, separators=(",", ":")).encode() + b"\n"
    raw += b"".join(_KV.pack(*row) for row in history[offset:])
    header = _HEADER.pack(len(raw), crc32(raw))
    if fault == "corrupt":
        raw = raw[:-1] + bytes([raw[-1] ^ 1])
    return header + raw


def serve_prefill():
    """Private stdio endpoint. No socket, pickle, external files or model downloads."""
    cache = None
    for line in sys.stdin.buffer:
        identity, capacity, fault = json.loads(line)
        if fault == "exit":
            return
        if cache is None:
            cache = PrefixCache(capacity)
        frame = encode_frame(identity, cache, fault)
        sys.stdout.buffer.write(frame)
        sys.stdout.buffer.flush()


def read_frame(stream, identity):
    header = stream.read(_HEADER.size)
    if len(header) != _HEADER.size:
        raise ValueError("预填充进程无响应")
    size, checksum = _HEADER.unpack(header)
    if not 0 < size <= 8192:
        raise ValueError("传输帧长度越界")
    raw = stream.read(size)
    if len(raw) != size or crc32(raw) != checksum:
        raise ValueError("校验失败")
    metadata, separator, payload = raw.partition(b"\n")
    meta = json.loads(metadata)
    if not isinstance(meta, dict) or not separator or meta.get("identity") != identity:
        raise ValueError("请求标识或前缀不一致")
    expected = len(identity[3]) - identity[4]
    if len(payload) != expected * _KV.size:
        raise ValueError("KV 行数不匹配")
    rows = list(_KV.iter_unpack(payload))
    logits = meta.get("logits")
    if (not isinstance(logits, list) or len(logits) != 16
            or any(type(v) is not float or not math.isfinite(v) for v in logits)
            or any(not all(map(math.isfinite, row)) for row in rows)):
        raise ValueError("非法数值")
    if (type(meta.get("pid")) is not int or type(meta.get("prefill_ms")) is not float
            or not math.isfinite(meta["prefill_ms"]) or meta["prefill_ms"] < 0
            or type(meta.get("prefill_hits")) is not int or not 0 <= meta["prefill_hits"] <= len(identity[3])):
        raise ValueError("预填充元数据不完整")
    meta["frame_bytes"] = _HEADER.size + size
    return rows, meta


def decode(history, logits, count):
    generated, steps = [], []
    for i in range(count):
        token = max(range(len(logits)), key=logits.__getitem__)
        generated.append(token)
        steps.append(logits)
        if i + 1 < count:
            row, logits = forward(token, history)
            history.append(row)
    return generated, steps


def reference(tokens, count):
    """Single-process baseline, recomputing every visible prefix for every output."""
    generated, steps = [], []
    for _ in range(count):
        history = []
        for token in tokens + generated:
            row, logits = forward(token, history)
            history.append(row)
        generated.append(max(range(len(logits)), key=logits.__getitem__))
        steps.append(logits)
    return generated, steps


def transfer(child, identity, capacity, fault):
    if child is None or child.poll() is not None:
        raise ValueError("预填充进程已关闭")
    wire = json.dumps([identity, capacity, fault]).encode() + b"\n"
    child.stdin.write(wire)
    child.stdin.flush()
    return read_frame(child.stdout, identity)


def investigate(requests, capacity, count, fault, child, prefill_capacity):
    local = PrefixCache(capacity)
    rows = []
    for i, (tenant, tokens) in enumerate(requests):
        prefix, _ = local.lookup(tenant, tokens)
        identity = [i, _MODEL, tenant, tokens, len(prefix)]
        begin = perf_counter()
        error = ""
        try:
            suffix, meta = transfer(child, identity, prefill_capacity, fault if i == 0 else "none")
            history, logits = prefix + suffix, meta["logits"]
        except (OSError, ValueError) as exc:
            error = str(exc) if isinstance(exc, ValueError) else "管道中断"
            history, logits, _ = prefill(PrefixCache(capacity), tenant, tokens)
            meta = {}
        ready = perf_counter()
        for end, row in enumerate(history, 1):
            local.put(tenant, tokens, end, row)
        generated, steps = decode(history, logits, count)
        done = perf_counter()
        baseline, target = reference(tokens, count)
        maximum = max(abs(x-y) for a, b in zip(steps, target) for x, y in zip(a, b))
        rows.append(dict(tenant=tenant, prompt_tokens=len(tokens), generated=generated,
                         reference=baseline, max_error=maximum,
                         separate_process=bool(meta) and meta["pid"] != os.getpid(),
                         prefill_hits=meta.get("prefill_hits"), reused_tokens=len(prefix) if not error else 0,
                         frame_bytes=meta.get("frame_bytes"),
                         accepted_kv_bytes=(len(tokens)-len(prefix))*_KV.size if not error else 0,
                         prefill_ms=round(meta["prefill_ms"], 4) if meta else None,
                         ready_ms=round((ready - begin)*1000, 4),
                         decode_ms=round((done - ready)*1000, 4), fallback=error))
    return {"equivalent": all(r["generated"] == r["reference"] and r["max_error"] < 1e-9 for r in rows),
            "max_error": max(r["max_error"] for r in rows),
            "full_kv_bytes": sum(r["prompt_tokens"] for r in rows)*_KV.size,
            "sent_kv_bytes": sum(r["accepted_kv_bytes"] for r in rows) if not any(r["fallback"] for r in rows) else None,
            "reused_tokens": sum(r["reused_tokens"] for r in rows),
            "fallbacks": sum(bool(r["fallback"]) for r in rows), "rows": rows}


@lesson(
    "pd-split", "advanced", "预填充与解码分离", "Disaggregated Prefill · Distributed KV Cache",
    "子进程用两层因果注意力计算提示词缓存，通过二进制管道发送 FP32 键值与首步分数。"
    "父进程复用已有前缀，逐词解码，再与每步重算完整前缀的基线核对。两端的有界缓存各自独立。",
    "如何判断跨进程复用值得做？接到旧请求的缓存时会怎样？",
    "把预填充与解码的排队、计算、传输分开测量。校验请求序号、模型配置、租户和完整提示词。"
    "不可信的块不能进入缓存，失败时用原提示词重算。计量实际 KV 数据和控制信息，结合首词延迟及输出间隔评估。",
    "每行是租户标识和 Token ID 数组。第二行与第一行共享前三个位置，第三行换租户应完全重传。"
    "将 fault 改为 corrupt、stale 或 exit，在首个请求注入帧损坏、旧序号或进程退出。"
    "查看 fallback、generated、reference 和 max_error。capacity 控制解码端，prefill_capacity 控制预填充端。"
    "在尾部再加一次第二行，观察两端的命中数。容量单位为 Token，输入须能在两端完整存放。"
    "这里只测 CPU 进程间通信。计时范围及论文背景见 PD_SERVING.md。",
    {"requests": [["A", [1, 2, 3, 4]], ["A", [1, 2, 3, 8, 9]], ["B", [1, 2, 3, 8, 9]]],
     "capacity": 12, "prefill_capacity": 8, "count": 4, "fault": "none"},
    check=lambda r: r["equivalent"] and not r["fallbacks"] and r["sent_kv_bytes"] == 704
    and [x["reused_tokens"] for x in r["rows"]] == [0, 3, 0] and all(x["separate_process"] for x in r["rows"]),
)
def pd_split(requests, capacity, count, fault, prefill_capacity=None):
    if prefill_capacity is None:
        prefill_capacity = capacity
    if (any(type(n) is not int or not 1 <= n <= 128 for n in (capacity, prefill_capacity))
            or type(count) is not int or not 1 <= count <= 8):
        raise ValueError("容量应为 1–128，生成词数为 1–8")
    if fault not in ("none", "corrupt", "stale", "exit"):
        raise ValueError("fault 只支持 none、corrupt、stale、exit")
    if not isinstance(requests, list) or not 1 <= len(requests) <= 8:
        raise ValueError("需要 1–8 个请求")
    for pair in requests:
        if (not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str)
                or not pair[0].isascii() or not pair[0].isalnum() or len(pair[0]) > 12
                or not isinstance(pair[1], list) or not 1 <= len(pair[1]) <= min(32, capacity, prefill_capacity)
                or any(type(t) is not int or not 0 <= t < 16 for t in pair[1])):
            raise ValueError("每行需包含 1–12 位 ASCII 字母或数字租户名，以及 1–32 个 0–15 的整数且不超过容量")
    if not _SLOTS.acquire(blocking=False):
        raise ValueError("分离解码实验繁忙，请稍后重试")
    try:
        try:
            child = subprocess.Popen([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--prefill"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError:
            return investigate(requests, capacity, count, fault, None, prefill_capacity)
        with child:
            deadline = Timer(8, child.kill)
            deadline.daemon = True
            deadline.start()
            try:
                return investigate(requests, capacity, count, fault, child, prefill_capacity)
            finally:
                deadline.cancel()
                if child.poll() is None:
                    child.kill()
    finally:
        _SLOTS.release()


if __name__ == "__main__":
    if sys.argv[1:] == ["--prefill"]:
        serve_prefill()
    else:
        print(json.dumps(pd_split(**LESSONS["pd-split"].meta["sample"]), ensure_ascii=False, indent=2))
