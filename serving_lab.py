"""CPU numerical experiments plus a loopback client for a separately running vLLM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from statistics import median
import time

from registry import lesson


@lesson(
    "paged-attention", "platform", "分页 KV 与注意力计算", "vLLM · PagedAttention",
    "把一个请求的 K、V 按块分散到不连续的物理页，再通过块表读取并计算单头注意力。"
    "本课用 CPU 标量验证地址映射，未调用 GPU 内核。最后一页的空位故意填入极大值，便于发现越界读取。",
    "分页会改变注意力结果吗？它能消除所有缓存浪费吗？",
    "只要逻辑位置、可见范围和 K、V 对应关系保持一致，结果就应与连续布局相同。"
    "页内的尾部空位仍会占空间。小页减少尾部浪费，也会增加块表项和访问开销。"
    "真实实现还要处理多头、并发分配、引用计数、前缀共享和写时复制。",
    "逻辑位置 i 经 divmod 得到逻辑块号和页内偏移，table 把逻辑块号变成物理块号。"
    "默认把 5 个位置分配在第 2、0、3 页。交换表中的两项后再放置数据，比较物理地址和输出。"
    "改变页长时同时调整表项数。完整注意力用稳定 softmax 作对照。",
    {"query": 1.0, "keys": [1, 0, 2, -1, 3], "values": [2, 3, 1, 5, 4],
     "page_size": 2, "table": [2, 0, 3]},
    check=lambda r: r["addresses"] == [4, 5, 0, 1, 6] and r["tail_slots"] == 1 and r["error"] < 1e-12,
)
def paged_attention(query, keys, values, page_size, table):
    if type(page_size) is not int or not 1 <= page_size <= 32 or not 1 <= len(keys) == len(values) <= 128:
        raise ValueError("页长应为 1–32，K 与 V 长度相同且为 1–128")
    if any(type(x) not in (float, int) or not -1000 <= x <= 1000 for x in [query, *keys, *values]):
        raise ValueError("请使用 −1000 至 1000 之间的有限标量")
    if (len(table) != math.ceil(len(keys) / page_size)
            or any(type(x) is not int or not 0 <= x < 128 for x in table)
            or len(set(table)) != len(table)):
        raise ValueError("每个逻辑块对应一个不同物理页，编号为 0–127")
    memory = [(1000000, 1000000)] * ((max(table) + 1) * page_size)
    for i, pair in enumerate(zip(keys, values)):
        memory[table[i // page_size] * page_size + i % page_size] = pair
    addresses = []
    peak, norm, numerator = -math.inf, 0, 0
    for block, physical in enumerate(table):
        valid = min(page_size, len(keys) - block * page_size)
        for offset in range(valid):
            address = physical * page_size + offset
            addresses.append(address)
            k, v = memory[address]
            score = k * query
            new_peak = max(peak, score)
            scale = math.exp(peak - new_peak)
            weight = math.exp(score - new_peak)
            numerator = scale * numerator + weight * v
            norm = scale * norm + weight
            peak = new_peak
    scores = [query * k for k in keys]
    maximum = max(scores)
    weights = [math.exp(s - maximum) for s in scores]
    reference = sum(w * v for w, v in zip(weights, values)) / sum(weights)
    return {"addresses": addresses, "tail_slots": len(table) * page_size - len(keys),
            "paged": numerator / norm, "contiguous": reference, "error": abs(numerator / norm - reference)}


def schedule(lengths, capacity, continuous):
    remaining = lengths.copy()
    queue = list(range(len(lengths)))
    active, ticks, completed = [], [], {}
    while queue or active:
        if continuous or not active:
            while queue and len(active) < capacity:
                active.append(queue.pop(0))
        ticks.append(list(active))
        for request in active:
            remaining[request] -= 1
            if remaining[request] == 0:
                completed[request] = len(ticks)
        active = [i for i in active if remaining[i]]
    return {"steps": len(ticks), "slot_usage": sum(lengths) / (capacity * len(ticks)),
            "finish_step": completed, "active_per_step": ticks}


@lesson(
    "continuous-batching", "platform", "连续批处理调度", "vLLM · Continuous Batching",
    "固定批次等整批生成结束再接下一批，连续批处理在每轮解码后补入等待请求。"
    "这里假设请求同时到达，一轮给每个活跃请求生成一个 Token。输出是离散调度步，不能换算为实测吞吐。",
    "连续批处理一定改善每个用户的延迟吗？",
    "复用空出的槽位可以减少排队。真实引擎中不同的批大小、预填充、KV 容量和抢占都会影响单步开销。"
    "压测需分别看首 Token、相邻 Token 延迟、端到端分位数和吞吐，并明确到达分布。",
    "active_per_step 用下标代表请求。默认第 1 号只生成一个 Token，连续批处理第二步补入第 2 号。"
    "把所有长度改成 4 比较结果，再把 capacity 改成 1。真实 vLLM 客户端入口见 serving_lab.py。",
    {"lengths": [5, 1, 2, 2], "capacity": 2},
    check=lambda r: r["fixed"]["steps"] == 7 and r["continuous"]["steps"] == 5,
)
def continuous_batching(lengths, capacity):
    if not 1 <= len(lengths) <= 24 or any(type(n) is not int or not 1 <= n <= 64 for n in lengths):
        raise ValueError("需要 1–24 个请求，每个生成 1–64 个 Token")
    if type(capacity) is not int or not 1 <= capacity <= 16:
        raise ValueError("并发槽位数为 1–16")
    return {"fixed": schedule(lengths, capacity, False), "continuous": schedule(lengths, capacity, True)}


def _headers():
    headers = {"Content-Type": "application/json"}
    if os.getenv("LAB_VLLM_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LAB_VLLM_KEY"]
    return headers


def chat(port, model, instruction, prompt, limit):
    request = {"model": model, "temperature": 0, "max_tokens": limit,
               "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": prompt}]}
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    begin = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(request).encode(), _headers())
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"vLLM HTTP {response.status}")
        body = json.loads(response.read(512000))
        content = body["choices"][0]["message"]["content"]
        tokens = body.get("usage", {}).get("completion_tokens")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型未返回文本")
        return {"seconds": time.perf_counter() - begin, "tokens": tokens, "text": content}
    finally:
        conn.close()


def benchmark(port, model, parallel):
    def request(i):
        return chat(port, model, "简明回答。", "说明 KV Cache 的作用，示例编号 " + str(i), 64)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        results = list(pool.map(request, range(8)))
    elapsed = time.perf_counter() - start
    tokens = [row["tokens"] for row in results]
    valid = all(type(n) is int and n >= 0 for n in tokens)
    return {"parallel": parallel, "requests": len(results), "seconds": elapsed,
            "end_to_end_seconds": [row["seconds"] for row in results],
            "output_tokens_per_second": sum(tokens) / elapsed if valid else None}


def _events(response, deadline):
    """Decode bounded SSE data events, independent of HTTP chunk boundaries."""
    remaining = 512000
    data = []
    while True:
        line = response.readline(remaining + 1)
        if time.perf_counter() >= deadline:
            raise TimeoutError("等待流式响应超时")
        if not line:
            raise ValueError("流提前结束，缺少完整 [DONE] 事件")
        remaining -= len(line)
        if remaining < 0:
            raise ValueError("流式响应过大")
        line = line.rstrip(b"\r\n")
        if not line and data:
            yield b"\n".join(data).decode("utf-8")
            data.clear()
        elif line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))


def stream_chat(port, model, prompt, limit=64, timeout=60):
    body = {"model": model, "temperature": 0, "max_tokens": limit, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": "简明回答。"}, {"role": "user", "content": prompt}]}
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    first = tokens = None
    chunks = 0
    start = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                     {**_headers(), "Accept": "text/event-stream"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"vLLM HTTP {response.status}")
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("需要 SSE 流式响应")
            for event in _events(response, start + timeout):
                if event.strip() == "[DONE]":
                    break
                frame = json.loads(event)
                if not isinstance(frame, dict) or frame.get("error"):
                    raise ValueError("流式服务返回错误")
                usage = frame.get("usage")
                if isinstance(usage, dict):
                    count = usage.get("completion_tokens")
                    tokens = count if type(count) is int and count > 0 else None
                choices = frame.get("choices")
                if not choices:
                    continue  # The final usage frame normally has no choices.
                delta = choices[0].get("delta") or {}
                text = delta.get("content")
                if isinstance(text, str) and text.strip():
                    if first is None:
                        first = time.perf_counter() - start
                    chunks += 1
            elapsed = time.perf_counter() - start
    finally:
        conn.close()
    if first is None:
        raise ValueError("流结束时仍无可见文本")
    return {"first_visible_ms": first * 1000, "e2e_ms": elapsed * 1000,
            "visible_chunks": chunks, "tokens": tokens,
            "tpot_ms": (elapsed - first) * 1000 / (tokens - 1) if tokens and tokens > 1 else None}


def _percentiles(values):
    valid = sorted(x for x in values if x is not None)
    return {"count": len(valid), "p50": median(valid) if valid else None,
            "p95": valid[math.ceil(.95 * len(valid)) - 1] if valid else None}


def stream_benchmark(port, model, parallel, requests=8, timeout=60):
    if type(parallel) is not int or not 1 <= parallel <= 16 or type(requests) is not int or not 1 <= requests <= 256:
        raise ValueError("并发范围为 1–16，请求数范围为 1–256")

    def run(index):
        try:
            return stream_chat(port, model, "说明 KV Cache 的作用，示例编号 " + str(index), timeout=timeout)
        except TimeoutError:
            return {"error": "timeout"}
        except (HTTPException, OSError, RuntimeError, ValueError, AttributeError, KeyError, TypeError,
                IndexError, RecursionError) as exc:
            return {"error": type(exc).__name__}

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        rows = list(pool.map(run, range(requests)))
    elapsed = time.perf_counter() - start
    ok = [r for r in rows if "error" not in r]
    complete = len(ok) == requests and all(r["tokens"] is not None for r in ok)
    return {"parallel": parallel, "requests": requests, "successful": len(ok), "seconds": elapsed,
            "output_tokens_per_second": sum(r["tokens"] for r in ok) / elapsed if complete else None,
            **{key: _percentiles(r[key] for r in ok) for key in ("first_visible_ms", "e2e_ms", "tpot_ms")},
            "samples": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅连接已在回环地址启动的 vLLM，使用内置样例")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--team", action="store_true")
    mode.add_argument("--stream-bench", action="store_true", help="SSE 首次可见内容、端到端延迟及输出吞吐")
    parser.add_argument("--requests", type=int, default=8, help="流式模式每档请求数，1–256")
    args = parser.parse_args()
    if args.stream_bench:
        if not 1 <= args.requests <= 256:
            parser.error("--requests 必须为 1–256")
        try:
            stream_chat(args.port, args.model, "你好", limit=16)
        except (HTTPException, OSError, RuntimeError, ValueError, AttributeError, KeyError,
                TypeError, IndexError, RecursionError) as exc:
            parser.error("预热失败，请检查 vLLM 地址、模型与流式支持，错误类型 " + type(exc).__name__)
        failed = False
        for concurrency in (1, 4):
            result = stream_benchmark(args.port, args.model, concurrency, args.requests)
            print(json.dumps(result))
            failed |= result["successful"] != result["requests"]
        raise SystemExit(int(failed))
    elif args.team:
        import team

        def ask(role, instruction, evidence, options):
            return chat(args.port, args.model, instruction, evidence, 512)["text"]

        result = team.run_team(team.SAMPLE_LOG, ask, lambda event: print(event["message"]))
        print(result["mode"], result["report"])
    else:
        chat(args.port, args.model, "简明回答。", "你好", 16)
        for concurrency in (1, 4):
            print(json.dumps(benchmark(args.port, args.model, concurrency)))
