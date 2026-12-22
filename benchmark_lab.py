"""Deterministic retrieval ablations and a CI gate. Run python -m benchmark_lab."""

import argparse
import json
import re

from registry import lesson
from retrieval import hybrid_search


def _cases():
    # Values are (query, all required document IDs). An empty list requires abstention.
    return {
        "retry": ('E42 "retry" 连接耗尽', [3]),
        "status": ("checkout HTTP 500", [4]),
        "bundle": ("E42", [2, 3]),
        "db": ("连接耗尽", [2]),
        "auth": ("登录", [5]),
        "order": ("订单", [4]),
        "dashboard": ("pool dashboard", [1]),
        "missing_status": ("订单 HTTP 404", []),
        "missing_code": ("连接耗尽 E99", []),
        "unrelated": ("磁盘告警", []),
    }


def _rank(query, rrf_k):
    result = hybrid_search(query, rrf_k)
    documents = result["documents"]
    fused = [row["id"] for row in result["fused"]]
    # The query grammar treats error codes, status codes and quoted words as mandatory.
    literals = re.findall(r'\b(?:e\d+|[1-5]\d\d)\b|"[a-z0-9_]+"', query.lower(), re.ASCII)
    required = {word.strip('"') for word in literals}
    guarded = []
    for doc_id in fused:
        words = set(re.findall(r"[a-z0-9_]+", documents[doc_id - 1].lower()))
        if required <= words:
            guarded.append(doc_id)
    return {
        "documents": dict(enumerate(documents, 1)),
        "required": sorted(required),
        "rankings": {"sparse": result["sparse"], "dense": result["dense"],
                     "fused": fused, "guarded": guarded},
    }


def _failure(ranking, gold, top_k):
    if not gold:
        return "无答案却返回证据" if ranking else None
    if not set(gold) <= set(ranking):
        return "候选缺失"
    if not set(gold) <= set(ranking[:top_k]):
        return "超过截断位置"
    return None


def _evaluate(top_k, rrf_k):
    if type(top_k) is not int or not 1 <= top_k <= 5:
        raise ValueError("top_k 应为 1 到 5 的整数")
    cases = _cases()
    runs = {name: _rank(query, rrf_k) for name, (query, _) in cases.items()}
    scores = {}
    for policy in ("sparse", "dense", "fused", "guarded"):
        failures = {}
        false_positives = []
        for name, (_, gold) in cases.items():
            reason = _failure(runs[name]["rankings"][policy], gold, top_k)
            if reason:
                failures[name] = reason
                if not gold:
                    false_positives.append(name)
        passed = len(cases) - len(failures)
        scores[policy] = {"success": passed / len(cases), "passed": passed,
                          "false_positives": false_positives, "failures": failures}
    return scores, runs


@lesson(
    "rag-ablation", "ops", "检索消融与错例定位", "RAG Ablation · Error Analysis",
    "固定 5 条文档和 10 个手工标注的问题，分别保留 BM25、四维概念向量、两路 RRF 融合，再尝试融合后加精确约束。"
    "有答案时要求前 K 条包含全部必要证据，无答案时要求返回空列表。这里衡量检索任务成功率，未评测生成质量或运行时延。",
    "混合检索的平均分提高了，为什么仍需要按问题看错例？",
    "概念向量可以召回中文同义词，也可能把语义相近但错误码不同的文档推到首位。"
    "先看完整候选里有没有证据，再看是否被截断。前者要查召回和过滤，后者要查排序和预算。"
    "本例把 E 加数字、100 到 599 的三位数和英文双引号内的单词当成必选词。"
    "真实查询中的数字也可能表示数量，需另外验证约束是否误杀有效证据。",
    "先看 summary，再看 focus 中各策略截断前的排名。retry 要求证据包含 retry，guarded 在截断前逐词匹配。"
    "把 focus 改为 bundle 并将 top_k 从 1 改为 2，观察哪些策略补齐了两条 E42 证据。"
    "再切换到 missing_code，检查谁对不存在的错误码返回了结果。rrf_k 是融合平滑常数，具体公式见混合检索课。",
    {"top_k": 1, "rrf_k": 60, "focus": "retry"},
    check=lambda result: result["summary"]["guarded"]["passed"] == 9
    and result["focus"]["rankings"]["fused"][0] == 2
    and result["focus"]["rankings"]["guarded"] == [3],
)
def retrieval_ablation(top_k, rrf_k, focus):
    cases = _cases()
    if not isinstance(focus, str) or focus not in cases:
        raise ValueError("focus 可选 " + ", ".join(cases))
    scores, runs = _evaluate(top_k, rrf_k)
    query, gold = cases[focus]
    summary = {name: {"success": row["success"], "passed": row["passed"],
                      "false_positives": len(row["false_positives"])}
               for name, row in scores.items()}
    return {
        "total": len(cases), "top_k": top_k, "summary": summary,
        "focus": {"case": focus, "query": query, "gold": gold, **runs[focus]},
        "failures": {name: row["failures"] for name, row in scores.items()},
        "case_ids": list(cases),
    }


@lesson(
    "rag-gate", "ops", "检索回归门禁", "RAG Regression Gate · CI",
    "把消融实验改成可自动判定的回归测试。以同批问题上的 BM25 为基线，逐题比较成败，"
    "同时要求候选达标、没有新增失败、所有无答案题均正确拒答。通过门禁仅代表通过这套教学样例。",
    "线下平均分更高的版本要直接上线吗？",
    "先确认改进来自哪些样本，有没有把已解决的高优先级问题做错。这里每个新增失败都阻断发布。"
    "若两版共享代码都有问题，相对比较可能看不出来，所以还需要绝对下限。"
    "真实项目应冻结基线输出和独立测试集，分场景设置阈值，评估延迟与费用，再灰度监控线上指标。"
    "十道手工题适合查已知回归，无法估计线上提升。",
    "把 candidate 从 guarded 改成 fused，再把 min_success 降到 0.5。"
    "观察 improved 和 regressed，平均分过线仍会因旧题退化和无答案误召回而被拦截。"
    "改回 guarded 并将 min_success 调至 1，比较 top_k 取 1 和 2 的结果。"
    "命令行运行 python -m benchmark_lab 使用同一函数，通过时退出码为 0，未通过时为 1。",
    {"candidate": "guarded", "top_k": 1, "min_success": 0.9},
    check=lambda result: result["passed"] and result["candidate_success"] == 0.9
    and not result["regressed"] and not result["false_positives"],
)
def regression_gate(candidate, top_k, min_success):
    if candidate not in ("sparse", "dense", "fused", "guarded"):
        raise ValueError("candidate 可选 sparse、dense、fused、guarded")
    if type(min_success) not in (int, float) or not 0 <= min_success <= 1:
        raise ValueError("min_success 应为 0 到 1 的数值")
    scores, _ = _evaluate(top_k, 60)
    baseline, current = scores["sparse"], scores[candidate]
    before, after = set(baseline["failures"]), set(current["failures"])
    checks = {"minimum_success": current["success"] >= min_success,
              "no_regressions": not (after - before),
              "abstained_when_unanswerable": not current["false_positives"]}
    return {
        "passed": all(checks.values()), "checks": checks,
        "baseline": "sparse", "candidate": candidate, "top_k": top_k,
        "total": len(_cases()), "min_success": min_success,
        "baseline_success": baseline["success"], "candidate_success": current["success"],
        "improved": sorted(before - after), "regressed": sorted(after - before),
        "false_positives": current["false_positives"], "failures": current["failures"],
    }


def main():
    parser = argparse.ArgumentParser(description="Run the offline RAG regression gate.")
    parser.add_argument("--candidate", default="guarded", choices=("sparse", "dense", "fused", "guarded"))
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--min-success", type=float, default=0.9)
    try:
        result = regression_gate(**vars(parser.parse_args()))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
