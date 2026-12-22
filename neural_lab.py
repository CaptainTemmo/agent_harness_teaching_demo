"""Small CPU learners. No models are downloaded by a lesson or its training worker."""
import argparse
import atexit
from functools import lru_cache
from importlib.util import find_spec
import json
import math
from pathlib import Path
from random import Random
import subprocess
import sys
from threading import BoundedSemaphore, Lock, Timer
from time import perf_counter

from registry import lesson


_TRAINING = BoundedSemaphore(1)


def _data():
    # Each pair of documents shares a topic. Queries are annotated by document ID.
    docs = [
        "连接池 请求 超时 等待 检查 容量",
        "连接池 借出 未还 检查 连接 泄漏",
        "网络 域名 解析 失败 检查 DNS",
        "网络 连接 拒绝 检查 端口 监听",
        "身份 令牌 过期 检查 登录 认证",
        "身份 权限 不足 检查 角色 授权",
    ]
    queries = [
        ["连接池 等待 超时", "请求 等待 容量"],
        ["连接池 泄漏 未还", "借出 未还"],
        ["网络 域名 解析", "DNS 解析 失败"],
        ["网络 拒绝 连接", "端口 监听 拒绝"],
        ["身份 令牌 登录", "令牌 过期"],
        ["角色 权限 不足", "身份 授权 权限"],
    ]
    return docs, [(q, i) for i, examples in enumerate(queries) for q in examples]


def _tokens(text):
    return text.lower().split()


@lru_cache(maxsize=1)
def _training_data():
    docs, pairs = _data()
    train = list(zip(docs, range(len(docs)))) + pairs
    vocab = sorted({t for text, _ in train for t in _tokens(text)})
    rows = [[float(word in _tokens(text)) for word in vocab] for text, _ in train]
    return rows, [i // 2 for _, i in train], vocab


def _vectors(query):
    rows, topics, vocab = _training_data()
    tokens = set(_tokens(query))
    q = [float(word in tokens) for word in vocab]
    if not any(q):
        raise ValueError("未命中词表，请用空格分词，例如 网络 域名 解析")
    return rows + [q], topics, vocab


def _report(backend, docs, recalled, scores, info):
    reranked = sorted(zip((i for i, _ in recalled), scores), key=lambda pair: -pair[1])

    def show(rows):
        return [{"id": i + 1, "文档": docs[i], "分数": round(float(score), 5)} for i, score in rows]

    return {"后端": backend, "召回": show(recalled), "重排": show(reranked), "训练": info}


def _reference_retrieval(query, top_k):
    docs, _ = _data()
    rows, topics, vocab = _vectors(query)
    # Each word gets a vector of its observed frequencies across topics.
    table = [[sum(row[j] for row, topic in zip(rows, topics) if topic == k)
              for k in range(3)] for j in range(len(vocab))]

    def embed(row):
        counts = [sum(a * b for a, b in zip(row, column)) for column in zip(*table)]
        norm = math.hypot(*counts)
        return [x / norm for x in counts]

    q = embed(rows[-1])
    sims = [sum(a * b for a, b in zip(q, embed(row))) for row in rows[:len(docs)]]
    recalled = sorted(enumerate(sims), key=lambda p: -p[1])[:top_k]
    scores = [len(set(_tokens(query)) & set(_tokens(docs[i]))) for i, _ in recalled]
    return _report("Python 词频向量 + 穷举余弦 + 交集词数", docs, recalled, scores,
                   {"主题数": 3, "词表大小": len(vocab), "维度": len(q)})


def _qdrant_index(vectors, docs):
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    try:
        client.create_collection("logs", vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE))
        points = [models.PointStruct(id=i, vector=vectors[i], payload={"text": doc})
                  for i, doc in enumerate(docs)]
        client.upsert(collection_name="logs", points=points, wait=True)
        return client
    except BaseException:
        client.close()
        raise


def _qdrant(vectors, docs, top_k):
    client = _qdrant_index(vectors, docs)
    try:
        hits = client.query_points(collection_name="logs", query=vectors[-1], limit=top_k).points
        return [(hit.id, hit.score) for hit in hits]
    finally:
        client.close()


def _milvus(vectors, docs, top_k):
    """Run Milvus Lite on an isolated database for this invocation only."""
    from tempfile import TemporaryDirectory
    from milvus_lite.server_manager import server_manager_instance
    from pymilvus import MilvusClient

    with TemporaryDirectory(prefix="harness-milvus-") as folder:
        uri = str(Path(folder) / "lab.db")
        client = MilvusClient(uri=uri, timeout=15)
        try:
            client.create_collection(collection_name="logs", dimension=len(vectors[0]),
                                     metric_type="COSINE", consistency_level="Strong")
            client.insert(collection_name="logs",
                          data=[{"id": i, "vector": vectors[i]} for i in range(len(docs))])
            hits = client.search(collection_name="logs", data=[vectors[-1]], limit=top_k,
                                 consistency_level="Strong")[0]
            return [(int(hit["id"]), float(hit["distance"])) for hit in hits]
        finally:
            client.close()
            # Closing the client alone leaves Lite's gRPC server holding the WAL on Windows.
            server_manager_instance.release_server(uri)


def _build_retriever(store="qdrant"):
    """Train a topic encoder and a joint Transformer ranker, including nonmatching pairs."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    started = perf_counter()
    docs, pairs = _data()
    rows, topics, vocab = _training_data()
    features = torch.tensor(rows)
    target = torch.tensor(topics)
    encoder = nn.Linear(len(vocab), 3, bias=False)
    opt = torch.optim.Adam(encoder.parameters(), lr=0.04)
    for _ in range(45):
        loss = F.cross_entropy(encoder(features), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    # 0 = padding, 1 = CLS, 2 = separator. The two segments attend to each other.
    ids = {token: i + 3 for i, token in enumerate(vocab)}

    def batch(examples):
        rows, segments = [], []
        for text, doc in examples:
            q = [1] + [ids[t] for t in _tokens(text) if t in ids][:12] + [2]
            d = [ids[t] for t in _tokens(doc)]
            rows.append(q + d)
            segments.append([0] * len(q) + [1] * len(d))
        size = max(map(len, rows))
        return tuple(torch.tensor([row + [0] * (size - len(row)) for row in group])
                     for group in (rows, segments))

    class PairEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.word = nn.Embedding(len(ids) + 3, 16, padding_idx=0)
            self.segment = nn.Embedding(2, 16)
            self.layer = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)
            self.head = nn.Linear(16, 1)

        def forward(self, tokens, segments):
            features = self.word(tokens) + self.segment(segments)
            hidden = self.layer(features, src_key_padding_mask=tokens == 0)
            return self.head(hidden[:, 0]).squeeze(-1)

    ranker = PairEncoder()
    opt = torch.optim.Adam(ranker.parameters(), lr=0.01)
    training = batch([(q, doc) for q, _ in pairs for doc in docs])
    labels = torch.tensor([float(i == y) for _, y in pairs for i in range(len(docs))])
    for _ in range(100):
        logits = ranker(*training)
        pair_loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=torch.tensor(5.))
        opt.zero_grad()
        pair_loss.backward()
        opt.step()
    encoder.eval()
    ranker.eval()
    info = {"维度": 3, "分类训练损失": round(loss.item(), 6),
            "配对训练损失": round(pair_loss.item(), 6), "训练对数": len(labels)}
    trained = perf_counter()
    with torch.inference_mode():
        vectors = encoder(features[:len(docs)]).tolist()
    client = _qdrant_index(vectors, docs) if store == "qdrant" else None
    indexed = perf_counter()
    database = "Qdrant 内存库" if store == "qdrant" else "Milvus Lite 临时库"

    @torch.inference_mode()
    def search(query, top_k):
        begin = perf_counter()
        tokens = set(_tokens(query))
        q = encoder(torch.tensor([[float(word in tokens) for word in vocab]])).tolist()[0]
        if client is None:
            recalled = _milvus(vectors + [q], docs, top_k)
        else:
            hits = client.query_points(collection_name="logs", query=q, limit=top_k).points
            recalled = [(hit.id, hit.score) for hit in hits]
        scores = ranker(*batch([(query, docs[i]) for i, _ in recalled])).sigmoid().tolist()
        result = _report(f"PyTorch + {database} + Transformer Cross-Encoder", docs, recalled, scores, info)
        result["服务"] = {"训练毫秒": round(1000 * (trained - started), 3),
                          "建库毫秒": round(1000 * (indexed - trained), 3) if client else None,
                          "查询毫秒": round(1000 * (perf_counter() - begin), 3)}
        return result

    return search, client.close if client else lambda: None


def _torch_retrieval(query, top_k, store="qdrant"):
    search, close = _build_retriever(store)
    try:
        return search(query, top_k)
    finally:
        close()


def _serve_retrieval():
    """Child owns one immutable model/index pair. EOF releases resources."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(17)
    search, close = _build_retriever()
    try:
        for n, line in enumerate(sys.stdin):
            query, k = json.loads(line)
            result = search(query, k)
            timings = result["服务"]
            timings["本次复用"] = n > 0
            if n:
                timings.update(训练毫秒=0, 建库毫秒=0)
            print(json.dumps(result), flush=True)
    finally:
        close()


class RetrievalWorker:
    """One bounded, serialized CPU worker. The parent never imports PyTorch."""

    def __init__(self):
        self.process = None
        self.lock = Lock()
        self.slots = BoundedSemaphore(4)

    def _stop(self):
        child, self.process = self.process, None
        if child is None:
            return
        try:
            child.stdin.close()
        except OSError:
            pass
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()

    def close(self):
        with self.lock:
            self._stop()

    def request(self, query, k):
        if not self.slots.acquire(blocking=False):
            raise ValueError("检索队列已满，请稍后再试")
        try:
            if not self.lock.acquire(timeout=15):
                raise ValueError("等待检索超时，请稍后再试")
            try:
                return self._exchange(query, k)
            finally:
                self.lock.release()
        finally:
            self.slots.release()

    def _exchange(self, query, k):
        cold = self.process is None or self.process.poll() is not None
        if cold:
            self._stop()
            if not find_spec("torch") or not find_spec("qdrant_client"):
                raise ValueError("请按 NEURAL.md 安装 PyTorch 和 qdrant-client")
            if not _TRAINING.acquire(blocking=False):
                raise ValueError("另一个 CPU 训练正在运行，稍后重试")
        try:
            if cold:
                self.process = subprocess.Popen(
                    [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "_serve"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, encoding="utf-8")
            child = self.process
            timer = Timer(60 if cold else 10, child.kill)
            timer.daemon = True
            timer.start()
            try:
                child.stdin.write(json.dumps([query, k]) + "\n")
                child.stdin.flush()
                return json.loads(child.stdout.readline())
            finally:
                timer.cancel()
        except (OSError, ValueError) as exc:
            self._stop()
            raise ValueError("检索进程超时或执行失败，下次查询将重启。可运行 python -m neural_lab retrieve 排查") from exc
        finally:
            if cold:
                _TRAINING.release()


_retrieval = RetrievalWorker()
close_retrieval = _retrieval.close
atexit.register(close_retrieval)


def pretrained(query, top_k, download=False):
    """CLI only. Model IDs are fixed and remote Python code is disabled."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    docs, _ = _data()
    options = dict(local_files_only=not download, trust_remote_code=False, device="cpu")
    encoder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", **options)
    ranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", **options)
    vectors = encoder.encode([*docs, query], normalize_embeddings=True, show_progress_bar=False).tolist()
    recalled = _qdrant(vectors, docs, top_k)
    scores = ranker.predict([(query, docs[i]) for i, _ in recalled], show_progress_bar=False).tolist()
    return _report("Sentence Transformers + Qdrant 内存库 + 预训练 Cross-Encoder", docs,
                   recalled, scores, {"维度": len(vectors[0]), "本次训练": False})


def _torch_worker(task, params):
    # A short-lived child isolates CPU thread count, RNG state and optional imports.
    if not find_spec("torch") or (task == "retrieve" and not find_spec("qdrant_client")):
        raise ValueError("请按 NEURAL.md 安装 PyTorch，向量检索还需要 qdrant-client")
    if not _TRAINING.acquire(blocking=False):
        raise ValueError("另一个 CPU 训练正在运行，稍后重试")
    try:
        worker = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "_worker"],
                                input=json.dumps([task, params]), capture_output=True,
                                text=True, encoding="utf-8", timeout=60)
        if worker.returncode:
            command = "vision_train" if task == "vision" else "neural_lab " + task
            raise ValueError("PyTorch 子进程执行失败，请在终端运行 python -m " + command + " 检查依赖")
        return json.loads(worker.stdout)
    except subprocess.TimeoutExpired:
        raise ValueError("训练超过 60 秒，已停止子进程") from None
    finally:
        _TRAINING.release()


@lesson(
    "neural-retrieval", "neural", "向量召回与交叉编码器", "Embedding · Qdrant · Cross-Encoder",
    "六篇文档分成三个主题，每个主题含两种相近故障。先独立编码查询与文档，取余弦最接近的 K 篇，再对每一对细分相关性。"
    "默认用词频向量和交集词数。切换到 PyTorch，首次训练两个网络并建立 Qdrant 索引，后续查询复用同一个服务。",
    "只有六篇文档，为什么还要分两阶段？精排能修复所有漏召回吗？",
    "小语料可以穷举。大语料适合预计算文档向量，召回少量候选后再让查询与文档 token 跨段注意。"
    "精排看不到已被截断的文档。应先在未见过的标注问题上测召回覆盖率，再比较重排后的前排质量和耗时。"
    "这里使用内存库和训练样例，只验证流程，不能推断大规模索引性能。",
    "用空格分词，试试 网络 连接 拒绝 和 身份 令牌 过期。把 top_k 调为 1，观察精排还能改变什么。"
    "torch 版本用主题监督学习三维投影，再以 12 个查询与 6 篇文档交叉组成 72 对，训练带分段标记的 Transformer。"
    "连续运行两次，观察服务字段中的训练、建库和查询耗时。换查询也能复用模型，每次都会重新做召回和精排。"
    "终端使用 python -m neural_lab retrieve --store milvus 对照 Milvus Lite。"
    "可用 python -m neural_lab pretrained 测试已缓存的多语模型。",
    {"backend": "python", "query": "连接池 借出 未还", "top_k": 3},
    check=lambda r: len(r["召回"]) == 3 and r["重排"][0]["id"] == 2,
)
def neural_search(backend, query, top_k):
    if type(top_k) is not int or not 1 <= top_k <= 6:
        raise ValueError("top_k 需为 1 至 6 的整数")
    if not isinstance(query, str) or not query.strip() or len(query) > 160 or len(_tokens(query)) > 12:
        raise ValueError("查询需要 1 至 12 个用空格分隔的词，最多 160 字符")
    if backend == "python":
        return _reference_retrieval(query, top_k)
    if backend == "torch":
        _vectors(query)
        return _retrieval.request(query, top_k)
    raise ValueError("backend 可选 python 或 torch")


def _adapter_data(rank, flip):
    # Predict a single tool token from a 12-dimensional sparse incident vector.
    # Training uses two variants per signal. The third variant is reserved for evaluation.
    actions = ["查连接", "查域名", "查权限", "查磁盘", "继续观察", "重试"]
    prompts = [[int(i == kind or i == 4 + variant) for i in range(12)]
               for variant in range(3) for kind in range(4)]
    chosen = [i % 4 for i in range(8)]
    rejected = [4 + i // 4 for i in range(8)]
    if flip:
        chosen, rejected = rejected, chosen
    rng = Random(17)
    base = [[rng.uniform(-.08, .08) + (.15 if j >= 4 else 0.) for _ in range(12)] for j in range(6)]
    a = [[rng.uniform(-.4, .4) for _ in range(12)] for _ in range(rank)]
    b = [[0.] * rank for _ in range(6)]
    return prompts, chosen, rejected, actions, base, a, b


def _dot(x, y):
    return sum(i * j for i, j in zip(x, y))


def _python_adapter(task, rank, steps, beta, flip):
    prompts, chosen, rejected, actions, base, a, b = _adapter_data(rank, flip)
    original = [row[:] for row in base]
    ref = [[_dot(w, x) for w in base] for x in prompts]
    scale = 2 / rank
    history = []
    for step in range(steps + 1):
        da = [[0.] * 12 for _ in a]
        db = [[0.] * rank for _ in b]
        loss = 0.
        logits = []
        for n, x in enumerate(prompts):
            low = [_dot(row, x) for row in a]
            scores = [v + scale * _dot(row, low) for v, row in zip(ref[n], b)]
            logits.append(scores)
            if n >= len(chosen):
                continue
            good, bad = chosen[n], rejected[n]
            if task == "lora":
                exps = [math.exp(s - max(scores)) for s in scores]
                probs = [v / sum(exps) for v in exps]
                loss -= math.log(probs[good])
                grad = [p - (j == good) for j, p in enumerate(probs)]
            else:
                # For one token after a common prompt the log-softmax normalizer cancels.
                z = beta * (scores[good] - scores[bad] - ref[n][good] + ref[n][bad])
                loss += math.log1p(math.exp(-z))
                grad = [0.] * len(actions)
                grad[bad] = beta / (1 + math.exp(z))
                grad[good] = -grad[bad]
            for k in range(rank):
                hidden_grad = sum(g * row[k] for row, g in zip(b, grad))
                for i, value in enumerate(x):
                    da[k][i] += scale * hidden_grad * value
                for j, g in enumerate(grad):
                    db[j][k] += scale * g * low[k]
        history.append(loss / len(chosen))
        if step < steps:
            for param, gradient in ((a, da), (b, db)):
                for row, gradients in zip(param, gradient):
                    for i, g in enumerate(gradients):
                        row[i] -= .6 * g / len(chosen)
    return _metrics("Python 手写梯度", actions, ref, logits, history, rank, original == base)


def _torch_adapter(task, rank, steps, beta, flip):
    import torch
    from torch.nn import functional as F

    prompts, chosen, rejected, actions, base, a, b = _adapter_data(rank, flip)
    x = torch.tensor(prompts, dtype=torch.float64)
    weight = torch.nn.Parameter(torch.tensor(base, dtype=x.dtype), requires_grad=False)
    original = weight.detach().clone()
    a = torch.nn.Parameter(torch.tensor(a, dtype=x.dtype))
    b = torch.nn.Parameter(torch.tensor(b, dtype=x.dtype))
    optimizer = torch.optim.SGD([a, b], lr=.6)
    positives, negatives = torch.tensor(chosen), torch.tensor(rejected)
    batch = torch.arange(len(chosen))

    def margin(scores):
        logp = F.log_softmax(scores, dim=1)
        return logp[batch, positives] - logp[batch, negatives]

    with torch.no_grad():
        reference = F.linear(x, weight)
        anchor = margin(reference)
    history = []
    for step in range(steps + 1):
        logits = F.linear(x, weight) + (2 / rank) * F.linear(F.linear(x, a), b)
        if task == "lora":
            loss = F.cross_entropy(logits[:len(chosen)], positives)
        else:
            loss = -F.logsigmoid(beta * (margin(logits) - anchor)).mean()
        history.append(loss.item())
        if step < steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    frozen = weight.grad is None and torch.equal(weight, original)
    return _metrics("PyTorch autograd + SGD", actions, reference.tolist(),
                    logits.detach().tolist(), history, rank, frozen)


def _metrics(engine, actions, ref, logits, history, rank, frozen):
    # Evaluation labels remain fixed, including the label-noise counterexample.
    def evaluate(rows):
        held_out = rows[-4:]
        predictions = [row.index(max(row)) for row in held_out]
        margins = [row[i] - max(row[4:]) for i, row in enumerate(held_out)]
        return {"预测": [actions[i] for i in predictions],
                "正确数": sum(i == j for i, j in enumerate(predictions)),
                "目标相对通用动作的平均分差": round(sum(margins) / 4, 7)}

    last = len(history) - 1
    return {"后端": engine, "主干冻结": frozen, "主干参数": 72, "训练参数": rank * 18,
            "初始损失": round(history[0], 8), "最终损失": round(history[-1], 8),
            "损失轨迹": [{"步": i, "损失": round(history[i], 8)}
                         for i in sorted({0, 1, last // 2, last})],
            "验证目标": actions[:4], "训练前验证": evaluate(ref), "训练后验证": evaluate(logits)}


def _train(backend, task, rank, steps, beta, flip):
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("steps 应为 1 到 100 的整数")
    if backend == "python":
        return _python_adapter(task, rank, steps, beta, flip)
    if backend == "torch":
        return _torch_worker(task, [rank, steps, beta, flip])
    raise ValueError("backend 可选 python 或 torch")


@lesson(
    "lora-train", "neural", "LoRA 冻结主干微调", "LoRA Fine-tuning · PyTorch",
    "训练一个从 12 维故障特征预测 6 种工具动作的小策略。保留原始权重 W，只学习两个小矩阵，"
    "比较 8 条训练样本上的交叉熵与 4 条留出样本上的动作。默认手算反向传播，backend 改为 torch 可用 PyTorch 自动求导。",
    "B 全零初始化为什么能训练？怎么检查冻结和效果？",
    "初始 B 为零，模型输出与原策略相同。A 有非零随机初值，第一步 B 可以得到梯度，随后 A 也能更新。"
    "两个矩阵都初始化成零会令更新停滞。torch 路径只把 A 和 B 交给优化器，比较训练前后的 W 并检查其梯度。"
    "训练损失降低后还要在留出集检查工具选择。",
    "logits = Wx + (2/r)BAx，rank 为 r，A 的形状为 r×12，B 为 6×r。"
    "依次尝试 steps=1 和 60，观察损失与验证预测。rank 从 2 降到 1 时参数量减半，也改变了缩放系数。"
    "验证只改变附加特征，仍与训练共享故障类型，不能外推到真实日志。",
    {"backend": "python", "rank": 2, "steps": 60},
    check=lambda r: r["主干冻结"] and r["训练参数"] == 36 and r["最终损失"] < r["初始损失"],
)
def train_lora(backend, rank, steps):
    if type(rank) is not int or not 1 <= rank <= 3:
        raise ValueError("rank 可选 1、2、3")
    return _train(backend, "lora", rank, steps, 1., False)


@lesson(
    "dpo-train", "neural", "DPO 偏好训练与反例", "DPO Training · Frozen Reference",
    "每个故障输入搭配一个针对性工具和一个通用动作。两者都是单 token 回答。冻结初始策略作为参考，"
    "对 LoRA 分支反向传播 DPO 损失。默认手写梯度，backend 改为 torch 可用 PyTorch 训练。试试反转偏好标签。",
    "若偏好损失下降，为什么验证工具仍会选错？",
    "DPO 比较两项动作相对于参考策略的对数概率差。一个负例的概率下降，第三个动作仍可能排在目标之前。"
    "偏好标错也会把策略推向错误方向。保留独立的目标标签，同时观察验证集正确数和目标动作相对通用动作的分差。"
    "多 token 回答还需对各自前缀下的回答对数概率求和。",
    "margin 是目标与负例的 logp 差。第零步策略与参考重合，损失为 ln 2。SGD 只更新 rank=2 的适配器。"
    "改 flip 为 true，训练标签互换，验证目标固定。再次检查损失、分差与正确数。"
    "将 beta 从 0.5 调到 1，观察同样步数下不同的学习轨迹。",
    {"backend": "python", "steps": 60, "beta": 0.5, "flip": False},
    check=lambda r: r["初始损失"] == 0.69314718 and r["最终损失"] < r["初始损失"]
    and r["训练后验证"]["目标相对通用动作的平均分差"] > 0,
)
def train_dpo(backend, steps, beta, flip):
    if type(beta) not in (int, float) or not .05 <= beta <= 2 or type(flip) is not bool:
        raise ValueError("beta 应在 0.05 至 2 之间，flip 是布尔值")
    return _train(backend, "dpo", 2, steps, beta, flip)


@lesson(
    "tiny-lm", "neural", "小语言模型端到端训练", "Causal LM · SFT · LoRA · DPO",
    "用一个小型 GRU 生成排查指令。默认计算输出头、LoRA 参数预算和回答掩码。"
    "切换到 PyTorch 后实际预训练，冻结主干，用简短回答做 SFT，再用 8 对偏好样例让回答附上证据行号。",
    "怎样验证只更新了适配器？偏好训练为什么需要固定参考策略？",
    "比较冻结参数的梯度和训练前后逐元素值，再把两个适配器张量序列化，重载到同一主干并比较 logits。"
    "参考策略给出优化起点，这里缓存固定 SFT 模型在每个偏好对上的回答对数概率差。"
    "只对回答和 EOS 求和。训练样例的生成变化无法说明未见问题的正确率。",
    "Python 对照组按 rank × (输入维度 + 词表大小) 计算预算。查看 prompt 的最后一个位置如何预测回答首词。"
    "切到 PyTorch 运行后对比样例中的两段生成以及参考和优化后的分差。把 dpo_steps 从 30 改成 1，观察偏好差距。"
    "完整网络和训练代码见下方 tiny_lm.py。命令行可另存适配器。",
    {"backend": "python", "dpo_steps": 30},
    check=lambda r: r["LoRA 参数数"] == 176 and r["回答损失掩码"] == [0, 0, 0, 0, 1, 1, 1, 1, 1],
)
def language_model(backend, dpo_steps):
    if type(dpo_steps) is not int or not 1 <= dpo_steps <= 60:
        raise ValueError("DPO 步数应在 1 至 60 之间")
    if backend == "torch":
        return _torch_worker("lm", [dpo_steps])
    if backend != "python":
        raise ValueError("backend 可选 python 或 torch")
    prompt = ["<bos>", "告警", "池满", "L5", "操作"]
    answer = ["检查", "连接池", "证据", "L5", "<eos>"]
    return {"后端": "Python 参数与掩码对照，切换到 PyTorch 后执行训练",
            "输出头权重数": 24 * 20, "LoRA 参数数": 4 * (24 + 20),
            "预测目标": (prompt + answer)[1:],
            "回答损失掩码": [0] * (len(prompt) - 1) + [1] * len(answer),
            "计划优化步数": 25 + 8 + dpo_steps}


def _run_torch(task, params):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(17)
    if task == "retrieve":
        return _torch_retrieval(*params)
    if task == "lm":
        import tiny_lm
        return tiny_lm.run(dpo_steps=params[0])
    if task == "vision":
        from vision_train import fit
        _, metrics, weights = fit()
        return {"metrics": metrics, "weights": weights}
    return _torch_adapter(task, *params)


def benchmark_retrieval():
    """Compare the same three queries. Import/startup is charged only to cold start."""
    queries = ["连接池 借出 未还", "网络 连接 拒绝", "身份 令牌 过期"]
    close_retrieval()
    try:
        begin = perf_counter()
        first = neural_search("torch", queries[0], 3)
        cold_ms = 1000 * (perf_counter() - begin)
        hot, samples = [], []
        for query in queries * 10:
            start = perf_counter()
            hot.append(neural_search("torch", query, 3))
            samples.append(1000 * (perf_counter() - start))
    finally:
        close_retrieval()
    import torch
    torch.set_num_threads(1)
    # Warm the framework before measuring per-query retraining.
    _run_torch("retrieve", [queries[0], 3])
    base, rebuild_ms = [], []
    for query in queries:
        start = perf_counter()
        base.append(_run_torch("retrieve", [query, 3]))
        rebuild_ms.append(1000 * (perf_counter() - start))
    for result, control in zip([first] + hot, [base[0]] + base * 10):
        for key in ("召回", "重排"):
            if result[key] != control[key]:
                raise RuntimeError("召回或精排结果不一致")
    samples.sort()
    return {"queries": queries, "top_k": 3, "torch": torch.__version__, "cold_ms": round(cold_ms, 3),
            "cold_breakdown": first["服务"], "rebuild_ms": [round(x, 3) for x in rebuild_ms],
            "hot_requests": len(samples), "hot_p50_ms": round(samples[14], 3),
            "hot_p95_ms": round(samples[28], 3), "matched": len(hot) + 1}


def main():
    parser = argparse.ArgumentParser(description="本地 CPU 检索和微调")
    parser.add_argument("task", choices=["retrieve", "lora", "dpo", "pretrained", "benchmark"])
    parser.add_argument("--query", default="连接池 借出 未还")
    parser.add_argument("--store", choices=["qdrant", "milvus"], default="qdrant", help="仅用于 retrieve")
    parser.add_argument("--top-k", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--download", action="store_true", help="仅用于 pretrained，允许下载模型到缓存")
    parser.add_argument("--flip", action="store_true", help="仅用于 dpo，反转偏好标签")
    args = parser.parse_args()
    if args.store == "milvus" and args.task != "retrieve":
        parser.error("--store milvus 只支持 retrieve")
    if args.task == "benchmark":
        result = benchmark_retrieval()
    elif args.task == "pretrained":
        result = pretrained(args.query, args.top_k, args.download)
    elif args.task == "retrieve":
        _vectors(args.query)
        result = _run_torch("retrieve", [args.query, args.top_k, args.store])
    else:
        result = _run_torch(args.task, [2, 60, .5, args.flip and args.task == "dpo"])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["_serve"]:
        _serve_retrieval()
    elif sys.argv[1:] == ["_worker"]:
        print(json.dumps(_run_torch(*json.load(sys.stdin))))
    else:
        main()
