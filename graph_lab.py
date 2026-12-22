"""Small, inspectable graph index with citation-preserving local and global search."""
from collections import Counter, defaultdict
import re

from registry import lesson
import retrieval


DOCUMENTS = [
    "ord-801 触发 连接池耗尽。", "ord-802 触发 网关超时。", "ord-803 触发 令牌过期。",
    "连接池耗尽 涉及 订单数据库。", "网关超时 涉及 边缘网关。", "令牌过期 涉及 身份服务。",
    "订单数据库 参阅 RB-105。", "边缘网关 参阅 RB-207。", "身份服务 参阅 RB-309。",
    "订单数据库 依赖 身份服务。", "边缘网关 依赖 身份服务。",
    "RB-105 建议 检查长事务与连接归还。", "RB-207 建议 追踪上游超时。", "RB-309 建议 核对令牌过期时间。",
]


def extract(documents):
    """Closed relation vocabulary. Repeated statements retain every citation."""
    if not isinstance(documents, list) or not 1 <= len(documents) <= 48:
        raise ValueError("需要 1–48 篇短文档")
    sources = defaultdict(list)
    for i, text in enumerate(documents, 1):
        if not isinstance(text, str) or not text.strip() or len(text) > 240:
            raise ValueError(f"D{i} 应为 1–240 字的非空文档")
        parts = text.strip().removesuffix("。").split("。")
        if len(parts) > 4:
            raise ValueError("每篇最多 4 条事实")
        for part in parts:
            match = re.fullmatch(r"([\w.-]{1,36})\s+(触发|涉及|参阅|依赖|建议)\s+([\w.-]{1,36})", part.strip())
            if not match or match[1] == match[3]:
                raise ValueError(f"D{i} 必须按「实体 关系 实体」书写，实体不同，关系限触发、涉及、参阅、依赖、建议")
            if i not in sources[match.groups()]:
                sources[match.groups()].append(i)
    return [dict(src=a, relation=rel, dst=b, docs=ids) for (a, rel, b), ids in sources.items()]


def community_reports(edges):
    # Greedy modularity gains on a simple undirected projection. Keep citations directed.
    pairs = {tuple(sorted((e["src"], e["dst"]))) for e in edges}
    degree = Counter(node for pair in pairs for node in pair)
    membership = {node: node for node in degree}
    m = len(pairs)
    while True:
        links = Counter(tuple(sorted((membership[u], membership[v]))) for u, v in pairs
                        if membership[u] != membership[v])
        volume = Counter()
        for node, group in membership.items():
            volume[group] += degree[node]
        # Numerator of ΔQ with the common denominator 2*m² removed.
        gains = [(2*m*n - volume[a]*volume[b], a, b) for (a, b), n in links.items()]
        if not gains:
            break
        gain, a, b = max(gains)
        if gain <= 0:
            break
        membership = {node: a if group == b else group for node, group in membership.items()}

    reports = []
    for group in sorted(set(membership.values())):
        members = sorted(node for node, owner in membership.items() if owner == group)
        facts = [e for e in edges if e["src"] in members and e["dst"] in members]
        reports.append({"members": members, "summary": "。".join(
            f"{e['src']}{e['relation']}{e['dst']} [D{e['docs'][0]}]" for e in facts),
            "citations": sorted({doc for e in facts for doc in e["docs"]})})
    bridges = [e for e in edges if membership[e["src"]] != membership[e["dst"]]]
    return reports, bridges


def walk(edges, seed, hops):
    index = defaultdict(list)
    for edge in edges:
        index[edge["src"], edge["relation"]].append(edge)
    paths = {seed: []}
    layers = []
    for relation in ("触发", "涉及", "参阅")[:hops]:
        reached = {}
        for entity, path in paths.items():
            for edge in index[entity, relation]:
                if edge["dst"] not in {seed, *(e["dst"] for e in path)}:
                    reached.setdefault(edge["dst"], path + [edge])
        layers.append({"relation": relation, "entities": sorted(reached)})
        paths = reached
        if not paths:
            break
    matches = {node: path for node, path in paths.items() if len(path) == 3 and re.fullmatch(r"RB-[0-9]{3}", node)}
    return matches, layers


@lesson(
    "graph-rag", "advanced", "GraphRAG 多跳证据检索", "Knowledge Graph · GraphRAG · Multi-hop Retrieval",
    "从工单、服务目录和手册中抽取有来源的三元组。对照 BM25 和带关系约束的三跳图检索。"
    "局部检索给出逐跳引文，全局检索按模块度聚合实体，生成可回读的社区摘要。",
    "图上找到了从订单到手册的路径，为什么还需要验证每条边？",
    "图上的依赖关系不代表事故原因。关系方向、实体合并和来源时效都可能改变答案。"
    "本例只允许沿触发、涉及、参阅前进。手册不唯一时暂停，保留候选。生产中还应沿路径应用文档权限与版本过滤。",
    "extract 从受控短句抽取关系并保留文档序号。walk 逐层扩展，同层同实体只保留首条见证路径。"
    "将 hops 改为 2，再删除第七篇文档，观察两种断链。添加「订单数据库 参阅 RB-207。」测试冲突。"
    "mode 改为 global，观察 community_reports 如何按正模块度增益合并社区，并单列跨社区关系。"
    "演示使用规则抽取及模板摘要，完整微软 GraphRAG 还包括模型抽取、分层社区与生成式综合。",
    {"question": "ord-801 应该参阅哪份手册？", "documents": DOCUMENTS, "hops": 3, "mode": "local"},
    check=lambda r: r["status"] == "verified" and r["target"] == "RB-105"
    and r["citations"] == [1, 4, 7] and not r["bm25_complete"],
)
def graph_search(question, documents, hops, mode):
    if type(hops) is not int or not 1 <= hops <= 3 or mode not in ("local", "global"):
        raise ValueError("hops 取 1–3，mode 取 local 或 global")
    if not isinstance(question, str) or not question.strip() or len(question) > 160:
        raise ValueError("请输入 1–160 字的问题")
    edges = extract(documents)
    communities, bridges = community_reports(edges)
    if mode == "global":
        return {"status": "summary", "communities": communities, "bridges": bridges,
                "answer": "\n".join(f"社区 {i} · {c['summary']}" for i, c in enumerate(communities, 1))}
    seeds = set(re.findall(r"(?<![a-z0-9_-])ord-[0-9]{3}(?![a-z0-9_-])", question.lower()))
    if len(seeds) != 1:
        raise ValueError("局部检索请指定一个 ord- 加三位数字的订单")
    seed = seeds.pop()
    matches, layers = walk(edges, seed, hops)
    target = next(iter(matches)) if len(matches) == 1 else None
    path = matches.get(target, [])
    docs = [edge["docs"][0] for edge in path]
    ranking = retrieval.bm25(question, documents, 1.2, .75)["ranking"]
    top = [r["id"] for r in ranking[:3] if r["score"] > 0]
    baseline, _ = walk([e for e in edges if set(top).intersection(e["docs"])], seed, hops)
    status = "verified" if target else "ambiguous" if matches else "insufficient"
    answer = (" → ".join([seed] + [f"{e['dst']} [D{e['docs'][0]}]" for e in path]) if target else
              "存在多份候选手册，需人工确认" if matches else "缺少完整的三跳证据，暂不选择手册")
    return {"status": status, "target": target, "answer": answer, "citations": docs,
            "evidence": [documents[i - 1] for i in docs], "path": path, "layers": layers,
            "candidates": sorted(matches), "bm25_top3": top,
            "bm25_complete": bool(target and set(baseline) == {target}),
            "entities": sum(len(c["members"]) for c in communities), "relations": len(edges),
            "community_count": len(communities)}
