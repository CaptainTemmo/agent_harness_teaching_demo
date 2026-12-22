"""Offline tool-use GRPO and feedback-guided plan repair on the same incident simulator."""
import math
from random import Random

from registry import lesson


def tickets(split):
    # Independent fixture annotations: request, observed event, required source, current record.
    train = [
        ("ord-301", "wait", "pool", "active=20/20"),
        ("ord-315", "restart", "release", "version=1.2"),
        ("ord-325", "wait", "pool", None),
        ("ord-328", "restart", "release", None),
        ("ord-369", "wait", "pool", "active=13/16"),
        ("ord-385", "restart", "release", "version=1.3"),
    ]
    test = [
        ("ord-419", "restart", "release", None),
        ("ord-426", "wait", "pool", "active=32/48"),
        ("ord-433", "restart", "release", "version=2.1"),
        ("ord-450", "wait", "pool", None),
        ("ord-463", "wait", "pool", "active=16/16"),
        ("ord-488", "restart", "release", "version=2.3"),
        ("ord-491", "restart", "release", None),
        ("ord-508", "wait", "pool", None),
    ]
    cases = []
    for ticket, event, source, value in {"train": train, "test": test}[split]:
        # Keep unrelated evidence even for a request with no matching record.
        db = {"trace": {ticket: event}, "pool": {"ord-007": "active=1/1"},
              "release": {"ord-007": "version=0.1"}}
        if value is not None:
            db[source][ticket] = value
        cases.append({"ticket": ticket, "db": db, "gold": (source, value)})
    return cases


def tools():
    return {"pool": "wait", "release": "restart"}


def actions():
    return ("trace", "pool", "release", "cite", "abstain")


def run_episode(ticket, db, choose):
    """Only the visible state and step number reach the actor. No labels here."""
    state, event, evidence = "start", None, None
    log = []
    for i in range(4):
        action = choose(state, i)
        step = {"state": state, "action": action}
        log.append(step)
        if action in ("cite", "abstain"):
            return {"log": log, "decision": action, "evidence": evidence, "calls": i}
        if action == "trace":
            event = db["trace"][ticket]
            state, evidence = event, None
            step["observation"] = {"event": event, "ticket": ticket}
        elif action in tools():
            if not event or tools()[action] != event:
                step["observation"] = {"error": "missing_trace" if not event else "wrong_source"}
                state, evidence = event or "start", None
            else:
                value = db[action].get(ticket)
                state = "found" if value is not None else "empty"
                evidence = {"ticket": ticket, "source": action, "value": value}
                step["observation"] = evidence
        else:
            raise ValueError("动作必须来自工具和终止动作白名单")
    return {"log": log, "decision": "timeout", "evidence": evidence, "calls": len(log)}


def score(case, episode, tool_cost):
    source, value = case["gold"]
    ticket = case["ticket"]
    event = case["db"]["trace"][ticket]
    traced = any(s["action"] == "trace" and s["observation"] == {"ticket": ticket, "event": event}
                 for s in episode["log"])
    expected = {"ticket": ticket, "source": source, "value": value}
    matched = (traced and episode["evidence"] == expected and case["db"][source].get(ticket) == value
               and any(s["action"] == source and s["observation"] == expected for s in episode["log"]))
    passed = matched and episode["decision"] == ("cite" if value is not None else "abstain")
    reward = float(passed) + .15 * traced + .25 * matched - tool_cost * episode["calls"]
    return {"passed": passed, "reward": reward}


def summarize(cases, episodes):
    passed = [case["ticket"] for case, row in zip(cases, episodes) if score(case, row, 0)["passed"]]
    return {"passed": len(passed), "ids": passed,
            "avg_calls": sum(r["calls"] for r in episodes) / len(cases),
            "unsupported_cites": sum(r["decision"] == "cite" and c["ticket"] not in passed
                                     for c, r in zip(cases, episodes)),
            "correct_abstentions": sum(r["decision"] == "abstain" and c["ticket"] in passed
                                       for c, r in zip(cases, episodes)),
            "timeouts": sum(r["decision"] == "timeout" for r in episodes)}


def compare(cases, first, last):
    before = summarize(cases, first)
    after = summarize(cases, last)
    return {"total": len(cases), "before": before, "after": after,
            "improved": sorted(set(after["ids"]) - set(before["ids"])),
            "regressed": sorted(set(before["ids"]) - set(after["ids"]))}


def play(case, plan):
    return run_episode(case["ticket"], case["db"], lambda state, i: plan[i])


def reflect(log):
    """The critic sees past actions, tool outputs and the tool contracts only."""
    plan = [s["action"] for s in log]
    event = None
    for i, step in enumerate(log):
        obs = step.get("observation", {})
        if step["action"] == "trace":
            event = obs["event"]
        if obs.get("error") == "wrong_source":
            replacement = next(tool for tool, kind in tools().items() if kind == event)
            return {"reason": f"事件 {event} 超出 {plan[i]} 的范围，改查 {replacement}。",
                    "plan": plan[:i] + [replacement] + plan[i + 1:]}
        if "source" in obs:
            correct = "abstain" if obs["value"] is None else "cite"
            if correct != plan[-1]:
                return {"reason": f"{obs['source']} 的同请求记录与结论不符，改用 {correct}。",
                        "plan": plan[:-1] + [correct]}
    return None


def prune(case, plan, outcome):
    """Try dropping one read at a time. Only replay on a read-only snapshot."""
    trials = []
    i = 0
    while i < len(plan) - 1:
        shorter = plan[:i] + plan[i + 1:]
        result = play(case, shorter)
        accepted = (outcome["evidence"] is not None
                    and result["evidence"] == outcome["evidence"]
                    and result["decision"] == outcome["decision"]
                    and not any("error" in s.get("observation", {}) for s in result["log"]))
        trials.append({"plan": shorter, "calls": result["calls"], "accepted": accepted})
        if accepted:
            plan, outcome = shorter, result
        else:
            i += 1
    return outcome, trials


def repair(case, revisions, compress):
    plan = ["trace", "trace", "pool", "cite"]
    first = play(case, plan)
    current = first
    feedback = []
    for _ in range(revisions):
        change = reflect(current["log"])
        if not change:
            break
        current = play(case, change["plan"])
        feedback.append({**change, "replay": current})
        plan = change["plan"]
    final, trials = prune(case, plan, current) if compress else (current, [])
    return {"ticket": case["ticket"], "first": first, "feedback": feedback,
            "deletions": trials, "final": final}


@lesson(
    "trajectory-reflection", "advanced", "Agent 自动反思与轨迹优化", "Reflexion · Trajectory Repair · Evaluation",
    "同一批工单分别运行初始计划、原样重试和带反馈的修订。规则复核器只查看工具返回值与能力说明，"
    "对来源不符和无依据引用提出结构化修改。随后在只读快照逐步删除冗余动作，重新执行核对引用。",
    "怎样区分反思提升、重试收益和评测答案泄漏？",
    "复核器不能查看隐藏标签，保留原样重试作为对照，按工单配对统计修复和退化。"
    "要一起核算取得最终计划前的修订和试删开销。带副作用的操作不能这样试删重放。"
    "本例把反馈保存在当前工单，使用规则修订计划，不依赖语言模型生成解释。",
    "看 example 的 first、feedback 与 final。默认样例先查错来源，再尝试引用缺失记录，两轮修改后能给出有依据的拒答。"
    "把 revisions 设为 1 观察剩余错例。切换 compress 比较最终平均工具次数和试删成本，focus 可选 0 至 7。",
    {"revisions": 2, "compress": True, "focus": 0},
    check=lambda r: r["after"]["passed"] == r["total"] and not r["regressed"]
    and r["blind_retry"] == r["before"] and r["after"]["avg_calls"] < r["before"]["avg_calls"],
)
def trajectory_reflection(revisions, compress, focus):
    cases = tickets("test")
    if (type(revisions) is not int or not 0 <= revisions <= 3 or type(compress) is not bool
            or type(focus) is not int or not 0 <= focus < len(cases)):
        raise ValueError("修订轮数为 0–3，compress 为布尔值，工单下标为 0–7")
    runs = [repair(case, revisions, compress) for case in cases]
    first = [r["first"] for r in runs]
    final = [r["final"] for r in runs]
    # Match the actual number of feedback retries per ticket.
    blind = list(first)
    for i, r in enumerate(runs):
        for _ in r["feedback"]:
            blind[i] = play(cases[i], [s["action"] for s in first[i]["log"]])
    base_calls = sum(r["calls"] for r in first)
    retry_calls = sum(f["replay"]["calls"] for r in runs for f in r["feedback"])
    prune_calls = sum(d["calls"] for r in runs for d in r["deletions"])
    return {**compare(cases, first, final), "blind_retry": summarize(cases, blind),
            "feedback": sum(len(r["feedback"]) for r in runs), "initial_calls": base_calls,
            "blind_retry_calls": sum(r["first"]["calls"] * len(r["feedback"]) for r in runs),
            "retry_calls": retry_calls, "prune_calls": prune_calls,
            "optimization_calls": base_calls + retry_calls + prune_calls, "example": runs[focus]}


def softmax(logits):
    maximum = max(logits)
    values = [math.exp(x - maximum) for x in logits]
    total = sum(values)
    return [v / total for v in values]


def normalize(rewards):
    mean = sum(rewards) / len(rewards)
    spread = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    if spread <= 1e-12:
        return [0.] * len(rewards)
    return [(r - mean) / spread for r in rewards]


def objective(logits, reference, action, old_prob, advantage, clip, beta):
    """Return the clipped objective and exact gradient for one sampled action."""
    p = softmax(logits)
    ratio = p[action] / old_prob
    bounded = min(1 + clip, max(1 - clip, ratio))
    clipped = ratio * advantage > bounded * advantage
    slope = 0.0 if clipped else ratio * advantage
    log_ratios = [math.log(v / q) for v, q in zip(p, reference)]
    kl = sum(v * u for v, u in zip(p, log_ratios))
    gradient = [slope * ((i == action) - v) - beta * v * (log_ratios[i] - kl)
                for i, v in enumerate(p)]
    return min(ratio * advantage, bounded * advantage) - beta * kl, gradient, clipped


def initial_policy():
    # Weak prior for one imperfect deterministic policy. No event-specific routing yet.
    preferred = {"start": "trace", "wait": "pool", "restart": "pool", "found": "cite", "empty": "cite"}
    return {state: [.35 * (a == choice) for a in actions()] for state, choice in preferred.items()}


def probabilities(weights):
    return {state: softmax(row) for state, row in weights.items()}


def greedy(cases, weights):
    policy = {state: actions()[row.index(max(row))] for state, row in weights.items()}
    return [run_episode(c["ticket"], c["db"], lambda state, i: policy[state]) for c in cases]


def sample_group(case, policy, rng, size, tool_cost):
    def sample(state, _):
        return rng.choices(actions(), weights=policy[state])[0]

    episodes = [run_episode(case["ticket"], case["db"], sample) for _ in range(size)]
    rewards = [score(case, e, tool_cost)["reward"] for e in episodes]
    advantages = normalize(rewards)
    batch = []
    for episode, advantage in zip(episodes, advantages):
        for step in episode["log"]:
            state = step["state"]
            a = actions().index(step["action"])
            batch.append((state, a, policy[state][a], advantage, 1 / len(episode["log"])))
    return batch, rewards, advantages


def train(steps, group_size, clip, beta, tool_cost, seed):
    weights = initial_policy()
    reference = probabilities(weights)
    cases = tickets("train")
    rng = Random(seed)
    first_group, history = {}, []
    clipped = updates = flat = 0
    for step in range(steps):
        old = probabilities(weights)
        batch, rewards = [], []
        for case in cases:
            samples, scores, advantages = sample_group(case, old, rng, group_size, tool_cost)
            if not first_group:
                first_group = {"ticket": case["ticket"], "rewards": scores, "advantages": advantages}
            flat += int(not any(advantages))
            batch.extend(samples)
            rewards.extend(scores)
        # Hold denominator probabilities and group advantages fixed over four passes.
        for _ in range(4):
            grad = {state: [0.] * len(actions()) for state in weights}
            cache = {}
            for state, a, old_prob, advantage, length_weight in batch:
                key = (state, a, advantage)
                if key not in cache:
                    cache[key] = objective(weights[state], reference[state], a, old_prob, advantage, clip, beta)
                _, g, cut = cache[key]
                clipped += int(cut)
                updates += 1
                for i, delta in enumerate(g):
                    grad[state][i] += length_weight * delta
            for state, row in weights.items():
                for i, delta in enumerate(grad[state]):
                    row[i] += 2.0 * delta / len(rewards)
        if step == 0 or step + 1 == steps or (step + 1) % 10 == 0:
            history.append({"step": step + 1, "mean_sampled_reward": sum(rewards) / len(rewards),
                            "train_passed": summarize(cases, greedy(cases, weights))["passed"]})
    return weights, {"history": history, "first_group": first_group, "zero_variance_groups": flat,
                     "groups": steps * len(cases), "clip_fraction": clipped / max(updates, 1)}


@lesson(
    "tool-grpo", "advanced", "工具调用强化学习与 GRPO", "Agentic RL · GRPO · Tool Use",
    "在只读工单环境中训练 5 个状态、5 个动作的分类策略。每张训练工单采样一组轨迹，"
    "用相对奖励更新工具选择、引用和拒答概率。最后固定策略，在另外八张工单上按证据和决策严格打分。",
    "组内奖励完全相同会发生什么？为什么训练奖励升高仍可能降低任务成功率？",
    "零方差组没有相对优势信号，KL 正则仍可更新权重。工具成本太高时，提前结束可能比完整取证得分高。"
    "需将奖励与独立的任务通过数、错误引用和调用开销一起检查。此处训练离散策略，未微调语言模型。",
    "观察 first_group 的奖励和优势。old 在每轮采样后固定四次更新，reference 始终等于初始策略。"
    "改变 clip 观察裁剪比例，steps 设为 0 查看基线，tool_cost 调到 0.9 观察高成本导致的提前停止。"
    "评测输入只共享事件类型，编号、数值与训练工单分开。详见 AGENT_RL.md。",
    {"steps": 40, "group_size": 12, "clip": 0.2, "beta": 0.02, "tool_cost": 0.05, "seed": 17},
    check=lambda r: r["after"]["passed"] == r["total"] and r["after"]["passed"] > r["before"]["passed"]
    and not r["regressed"] and r["clip_fraction"] > 0,
)
def tool_grpo(steps, group_size, clip, beta, tool_cost, seed):
    if (type(steps) is not int or not 0 <= steps <= 100 or type(group_size) is not int
            or not 2 <= group_size <= 32 or type(seed) is not int or not 0 <= seed < 2**32
            or type(clip) not in (int, float) or not .01 <= clip <= .5
            or type(beta) not in (int, float) or not 0 <= beta <= .5
            or type(tool_cost) not in (int, float) or not 0 <= tool_cost <= 1):
        raise ValueError("步数 0–100，组大小 2–32，种子为无符号 32 位整数，clip 0.01–0.5，beta 0–0.5，工具成本 0–1")
    weights, stats = train(steps, group_size, clip, beta, tool_cost, seed)
    cases = tickets("test")
    first = greedy(cases, initial_policy())
    last = greedy(cases, weights)
    policy = {s: {a: round(p, 6) for a, p in zip(actions(), row)} for s, row in probabilities(weights).items()}
    return {**compare(cases, first, last), **stats, "policy": policy,
            "example": {"ticket": cases[0]["ticket"], "first": first[0], "final": last[0]}}
