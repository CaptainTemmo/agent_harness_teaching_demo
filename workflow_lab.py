"""Incident routing, resumable human review and user-scoped SQLite memory."""
from contextlib import closing
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import time
from typing import TypedDict
from uuid import uuid4

import a2a_lab
from observability_lab import trace_step
from registry import lesson
from team import SAMPLE_LOG


class Review(TypedDict):
    status: str
    trace: str
    topic: str
    prior: int
    verdict: str
    evidence: list[dict]
    question: str
    steps: list[str]


def investigate(log, trace, fault):
    """Keep matched lines only. Neither the full log nor RPC envelopes enter the graph."""
    with trace_step("workflow.a2a") as attrs:
        result = a2a_lab.parallel_investigation(log, trace, fault)
        attrs["evidence.count"] = len(result["evidence"])
    evidence = result["evidence"]
    topic = ""
    if result["status"] == "verified":
        branch = next(b for b in result["branches"] if b["skill"] == "signals")
        topic = next(hit["kind"] for hit in branch["data"]["hits"] if hit["line"] == evidence[0]["line"])
    return Review(status=result["status"], trace=trace, topic=topic, prior=0,
                  verdict=result["verdict"], evidence=evidence, question="", steps=["A2A 并行取证"])


def supervisor(state):
    if state["status"] != "verified" or not state["evidence"]:
        return "stop"
    return "repeat" if state["prior"] else "first"


def first_review(state):
    return {"steps": state["steps"] + ["首次信号核验"],
            "question": f"尚无同类批准记录。是否保存 {state['trace']} 的「{state['topic']}」摘要？"}


def repeat_review(state):
    return {"steps": state["steps"] + ["同类历史对照"],
            "question": f"已有 {state['prior']} 条「{state['topic']}」记录。请核对本次证据，是否保存 {state['trace']} 的新摘要？"}


def route(state):
    return {"steps": state["steps"] + ["Supervisor 路由"]}


def stop(state):
    return {"steps": state["steps"] + ["暂停判断，不写记忆"]}


def await_review(state):
    return {"status": "pending", "steps": state["steps"] + ["等待人工审批"]}


def decide(state, approve):
    return {"status": "approved" if approve else "rejected", "question": "", "evidence": [],
            "steps": state["steps"] + ["人工批准，保存摘要" if approve else "人工拒绝，不写记忆"]}


def human(state):
    from langgraph.types import interrupt
    # The node restarts on resume. No side effects before interrupt.
    return decide(state, interrupt(state["question"]))


def compile_graph(saver):
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(Review)
    graph.add_node("supervisor", route)
    graph.add_node("first", first_review)
    graph.add_node("repeat", repeat_review)
    graph.add_node("stop", stop)
    graph.add_node("prepare", await_review)
    graph.add_node("human", human)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", supervisor,
                                {"first": "first", "repeat": "repeat", "stop": "stop"})
    graph.add_edge("first", "prepare")
    graph.add_edge("repeat", "prepare")
    graph.add_edge("prepare", "human")
    graph.add_edge("human", END)
    graph.add_edge("stop", END)
    return graph.compile(checkpointer=saver)


def langgraph_available():
    try:
        return (hasattr(sqlite3.Connection, "serialize") and hasattr(sqlite3.Connection, "deserialize")
                and all(importlib.util.find_spec(module) is not None
                        for module in ("langgraph.graph", "langgraph.checkpoint.sqlite")))
    except ModuleNotFoundError:
        return False


def run_graph(ident, state, checkpoint, approve):
    """Isolate a SqliteSaver per thread and commit its SQLite image with the review row."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command
    from langsmith import tracing_context

    config = {"configurable": {"thread_id": ident}}
    # A developer's global LangSmith configuration must not export the supplied log.
    with (trace_step("workflow.langgraph", resume=approve is not None),
          tracing_context(enabled=False),
          closing(sqlite3.connect(":memory:", check_same_thread=False)) as conn):
        if approve is not None:
            if not checkpoint:
                raise ValueError("审批检查点缺失，无法恢复")
            conn.deserialize(checkpoint)
        graph = compile_graph(SqliteSaver(conn))
        graph.invoke(state if approve is None else Command(resume=approve), config)
        snapshot = graph.get_state(config)
        if snapshot.values["status"] == "pending":
            if approve is not None or snapshot.next != ("human",):
                raise ValueError("审批检查点不一致")
            return snapshot.values, conn.serialize()
        return snapshot.values, None


def run_python(state, approve):
    """The dependency-free exercise calls the same policy functions without LangGraph."""
    with trace_step("workflow.python", resume=approve is not None):
        if approve is not None:
            return {**state, **decide(state, approve)}
        state.update(route(state))
        branch = supervisor(state)
        if branch == "stop":
            return {**state, **stop(state)}
        state.update(repeat_review(state) if branch == "repeat" else first_review(state))
        return {**state, **await_review(state)}


def memory_view(db, user, query):
    # The user profile is derived every time so deletion and expiry also remove its influence.
    counts = db.execute("""
        SELECT topic, count(*) AS n FROM reviews WHERE user=? AND status='approved'
        GROUP BY topic ORDER BY n DESC, topic
    """, (user,)).fetchall()
    profile = {"total": sum(row["n"] for row in counts), "top": counts[0]["topic"] if counts else ""}
    rows = db.execute("""
        SELECT id, trace, summary, expires FROM reviews WHERE user=? AND status='approved'
        AND instr(lower(trace || ' ' || summary), lower(?)) > 0
        ORDER BY created DESC, rowid DESC LIMIT 50
    """, (user, query))
    memories = [{**dict(row), "expires": datetime.fromtimestamp(row["expires"], timezone.utc).isoformat()}
                for row in rows]
    pending = [dict(row) for row in db.execute("""
        SELECT id, trace FROM reviews WHERE user=? AND status='pending' ORDER BY created DESC, rowid DESC
    """, (user,))]
    return {"profile": profile, "memories": memories, "pending": pending}


class WorkflowStore:
    """One SQLite transaction couples approval, deduplication and memory visibility."""

    def __init__(self, root: Path, clock=time.time):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "workflow.sqlite3"
        self.clock = clock
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY, user TEXT NOT NULL, engine TEXT NOT NULL,
                    created REAL NOT NULL, expires REAL NOT NULL, status TEXT NOT NULL,
                    trace TEXT NOT NULL, topic TEXT NOT NULL, summary TEXT NOT NULL,
                    state TEXT NOT NULL, checkpoint BLOB
                );
                CREATE INDEX IF NOT EXISTS by_user ON reviews(user, status, topic);
                CREATE INDEX IF NOT EXISTS expiry ON reviews(expires);
            """)

    def command(self, data):
        user = data.get("user", "demo")
        action = data.get("action")
        query = data.get("query", "")
        if not isinstance(user, str) or not re.fullmatch(r"[\w-]{1,40}", user):
            raise ValueError("用户名为 1 至 40 个字母、数字、下划线或短横线")
        if not isinstance(query, str) or len(query) > 120:
            raise ValueError("检索词应为 120 字以内的字符串")
        if action not in ("start", "resume", "status", "forget", "memory", "clear"):
            raise ValueError("未知工作流操作")

        available = langgraph_available()
        engine = "LangGraph" if available else "Python"
        ident = ""
        state = dict(status="idle", steps=[], question="", verdict="", evidence=[])
        if action == "start":
            days = data.get("ttl_days", 30)
            if type(days) is not int or not 1 <= days <= 365:
                raise ValueError("保留时间为 1 至 365 个整天")
            ident = uuid4().hex
            # Perform HTTP calls outside the write transaction.
            state = investigate(data.get("log"), data.get("trace"), data.get("fault", "none"))

        with trace_step("workflow.sqlite"), closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            now = self.clock()
            db.execute("DELETE FROM reviews WHERE expires <= ?", (now,))
            # An expired ID can cause the following lookup to fail. Keep the purge committed.
            db.commit()
            db.execute("BEGIN IMMEDIATE")
            if action in ("status", "resume", "forget"):
                ident = data.get("id")
                if not isinstance(ident, str) or not re.fullmatch(r"[0-9a-f]{32}", ident):
                    raise ValueError("缺少有效的审批编号")
                row = db.execute("SELECT * FROM reviews WHERE user=? AND id=?", (user, ident)).fetchone()
                if row is None:
                    raise ValueError("找不到该用户的任务，可能已到期")
                if action == "forget":
                    db.execute("DELETE FROM reviews WHERE user=? AND id=?", (user, ident))
                    ident = ""
                else:
                    engine = row["engine"]
                    state = json.loads(row["state"])
            elif action == "clear":
                db.execute("DELETE FROM reviews WHERE user=?", (user,))

            if action == "start":
                state["prior"] = db.execute("""
                    SELECT count(*) FROM reviews WHERE user=? AND status='approved' AND topic=?
                """, (user, state["topic"])).fetchone()[0]
                if available:
                    state, checkpoint = run_graph(ident, state, None, None)
                else:
                    state, checkpoint = run_python(state, None), None
                db.execute("""
                    INSERT INTO reviews (id,user,engine,created,expires,status,trace,topic,summary,state,checkpoint)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """, (ident, user, engine, now, now + days * 86400, state["status"], state["trace"],
                      state["topic"], "", json.dumps(state, ensure_ascii=False), checkpoint))

            if action == "resume":
                approve = data.get("approve")
                if type(approve) is not bool:
                    raise ValueError("审批决定必须是布尔值")
                if state["status"] == "pending":
                    if engine == "LangGraph":
                        if not available:
                            raise ValueError("请恢复 LangGraph 和 SQLite 检查点依赖后再继续")
                        state, _ = run_graph(ident, state, row["checkpoint"], approve)
                    else:
                        state = run_python(state, approve)
                    if state["status"] != ("approved" if approve else "rejected"):
                        raise ValueError("审批状态不一致")
                    summary = state["verdict"] if approve else ""
                    db.execute("""
                        UPDATE reviews SET status=?, summary=?, state=?, checkpoint=NULL
                        WHERE user=? AND id=?
                    """, (state["status"], summary, json.dumps(state, ensure_ascii=False), user, ident))
                elif state["status"] != ("approved" if approve else "rejected"):
                    raise ValueError("当前任务不可审批或已有相反决定")

            return {**state, "available": available, "engine": engine, "id": ident,
                    **memory_view(db, user, query.strip())}


@lesson(
    "supervisor-routing", "workflow", "Supervisor 动态路由", "LangGraph · Conditional Edges",
    "先让两个 A2A 专家核对请求。Supervisor 依据证据和同类历史数量选择首次核验、历史对照或停止。"
    "本课单独运行图使用的 Python 路由函数，prior 是可控的历史条数。",
    "为什么先检查证据，再检查历史？",
    "历史可用于安排复核顺序，不能用来证明本次请求也发生了同样的故障。"
    "专家失败或交集为空时，即使历史很多也要停止判断。"
    "把这些条件放在可测试的路由函数中，审批和状态写入就能与取证分开演进。",
    "把 prior 从 2 改成 0，查看是否走首次核验。把 trace 改成 ord-999，或将 fault 改成 timeline 来模拟请求失败。"
    "在工作流实战中，prior 会从当前用户名下未到期的已批准记录计算。",
    {"trace": "ord-801", "prior": 2, "fault": "none"},
    check=lambda result: result["route"] == "repeat" and result["lines"] == [5, 6, 7, 8],
)
def supervisor_demo(trace, prior, fault):
    if type(prior) is not int or not 0 <= prior <= 10000:
        raise ValueError("历史条数应为 0 到 10000 的整数")
    state = investigate(SAMPLE_LOG, trace, fault)
    state["prior"] = prior
    return {"route": supervisor(state), "lines": [row["line"] for row in state["evidence"]],
            "verdict": state["verdict"]}


@lesson(
    "human-approval", "workflow", "人工审批与断点续跑", "Human-in-the-loop · LangGraph Interrupt",
    "审批前先保存检查点，再用新的工作流实例恢复。批准才会让摘要进入长期记忆。"
    "安装 LangGraph 及 SQLite 扩展时使用 interrupt 和 Command，基础环境使用同一策略的 Python 状态机，结果会指明引擎。",
    "恢复时节点会重新执行，如何避免重复写入？",
    "把外部读取放在审批前，把 interrupt 所在节点设计为可重入。用相同 thread_id 恢复检查点。"
    "服务在同一事务里检查待审状态并更新记录，重复提交同一决定会读到相同结果。外部系统的写入仍需单独的幂等键。",
    "比较 before 与 after 中的记录数，观察新的实例如何用同一个任务编号恢复。"
    "把 approve 设为 false，日志片段和检查点都会从任务行中清除，摘要也不会进入可检索记忆。"
    "本节课在临时目录内运行，不影响工作流实战数据。",
    {"approve": True},
    check=lambda r: r["before"] == {"status": "pending", "total": 0}
    and r["after"] == {"status": "approved", "total": 1} and r["retry_total"] == 1,
)
def approval_demo(approve):
    with TemporaryDirectory() as folder:
        start = WorkflowStore(Path(folder)).command(
            {"action": "start", "trace": "ord-801", "log": SAMPLE_LOG})
        fresh = WorkflowStore(Path(folder))
        reply = {"action": "resume", "id": start["id"], "approve": approve}
        final = fresh.command(reply)
        retry = fresh.command(reply)
        return {"engine": start["engine"], "question": start["question"],
                "before": {"status": start["status"], "total": start["profile"]["total"]},
                "after": {"status": final["status"], "total": final["profile"]["total"]},
                "retry_total": retry["profile"]["total"], "steps": final["steps"]}


@lesson(
    "long-term-memory", "workflow", "长期记忆与用户画像", "SQLite · User Memory · TTL",
    "把审批通过的摘要按用户隔离，用文本检索召回相关记录，用有效记录的数量和高频异常构建画像。"
    "本课在临时 SQLite 库中推进时钟，观察到期与主动删除如何改变检索结果。",
    "用户删除一条记忆时，为什么还要考虑画像和检查点？",
    "保留缓存的标签或旧检查点可能让已删数据继续影响系统。"
    "这里审批终态释放检查点，画像和下一次路由都从仍有效的记录计算。"
    "教学用户名只用于分区，生产环境还需鉴权、租户绑定和独立的备份清理策略。",
    "两位用户各有自己的审批记录。day=2 时甲的第一条记录到期。修改 user 为乙，或把 query 改为 HTTP。"
    "检索只影响返回的记忆列表，画像统计当前用户的所有有效记录。"
    "将 forget 设为 true 可删除匹配项中的第一条。每次运行从同一批示例重新开始。",
    {"user": "甲", "day": 2, "query": "", "forget": False},
    check=lambda r: r["initial"] == 2 and r["profile"]["total"] == 1
    and [row["trace"] for row in r["memories"]] == ["ord-802"],
)
def memory_demo(user, day, query, forget):
    if type(day) is not int or not 0 <= day <= 365 or user not in ("甲", "乙"):
        raise ValueError("user 请选择甲或乙，day 请选择 0 至 365 的整数")
    with TemporaryDirectory() as folder:
        now = 1767225600  # 2026-01-01 UTC
        store = WorkflowStore(Path(folder), clock=lambda: now)
        for owner, trace, ttl in [("甲", "ord-801", 2), ("甲", "ord-802", 30), ("乙", "ord-803", 30)]:
            task = store.command({"action": "start", "user": owner, "trace": trace, "log": SAMPLE_LOG,
                                  "ttl_days": ttl})
            store.command({"action": "resume", "user": owner, "id": task["id"], "approve": True})
        lookup = {"action": "memory", "user": user, "query": query}
        initial = store.command(lookup)["profile"]["total"]
        now += day * 86400
        current = store.command(lookup)
        if forget and current["memories"]:
            current = store.command({**lookup, "action": "forget", "id": current["memories"][0]["id"]})
        rows = [{key: row[key] for key in ("trace", "summary", "expires")} for row in current["memories"]]
        return {"initial": initial, "profile": current["profile"], "memories": rows}
