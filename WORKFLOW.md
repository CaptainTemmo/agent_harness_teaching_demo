# 从 A2A 证据到可撤回的长期记忆

哪些信息值得影响 Agent 下一次决策？这组实验由两个本地 A2A 服务核对订单日志，监督节点选择后续步骤，人工决定是否允许系统记住摘要。模型密钥留空即可运行。

## 先选择运行环境

- 基础环境使用 Python 状态机执行路由和审批策略，并用 SQLite 存储状态。返回的 `engine` 是 `Python`。
- 完整环境使用 LangGraph 的 `StateGraph`、条件边、`interrupt` 和 `Command`。SQLite 检查点支持在新进程继续审批。返回的 `engine` 是 `LangGraph`。

在项目虚拟环境中安装完整依赖可用 `python -m pip install -r requirements-lab.txt`。只需要这组实验时，以下命令也可单独安装。Python 的 SQLite 扩展需要支持数据库序列化和反序列化。

```powershell
python -m pip install -r requirements.txt "langgraph>=1,<2" "langgraph-checkpoint-sqlite>=3,<4"
python -m unittest test_workflow_lab -v
python server.py
```

## 先做三个小实验

在课程目录搜索以下课程名。每次单课运行都会建立独立临时环境，不改动实战数据。

| 课程 | 修改 | 可核验结果 |
| --- | --- | --- |
| Supervisor 动态路由 | 把 prior 从 2 改为 0，再把 trace 改为 ord-999 | 有历史记录走 repeat，零记录走 first，缺证据走 stop。 |
| 人工审批与断点续跑 | 将 approve 改成 false | 新建工作流实例后仍可拒绝，重复提交不会增加记忆条数。 |
| 长期记忆与用户画像 | 将 day 从 0 改到 2，再切换 user 或启用 forget | 甲的第一条记录在两天整时到期，乙的数据不变。 |

## 再演示跨任务记忆

在工作流实战用一个新用户名运行 `ord-801` 样例。按顺序做以下对照。

1. 查看 L5 至 L8 的脱敏证据。首次核验停在等待人工审批，画像中的记录数为 0。
2. 刷新页面，或关闭服务后用原启动命令和原存储目录重启。选择同一用户的待审任务并批准。画像增加一条「连接池耗尽」。
3. 用同一用户再次发起 `ord-801`，监督节点进入「同类历史对照」。历史不会替你批准。拒绝本次任务，已批准记录总数仍为 1。
4. 换成另一个用户名，查询应为空。换回原用户，搜索「连接池」并删除第一条记忆。再发起同类请求，会重新走「首次信号核验」。
5. 把请求改为 `ord-999`。即使已有历史，缺乏本次证据时也应停止。重复排查相同请求只代表多次观察，无法凭此计算独立事故数量。

## 从代码看执行顺序

```text
A2A 双专家核验
      ↓
Supervisor 读取本用户同类批准记录数
      ├─ 证据不足或分支失败 ──→ 停止，不进入审批
      ├─ 首次信号核验 ───────┐
      └─ 同类历史对照 ───────┘
                             ↓
                prepare → human → interrupt
                             ↓
            相同 thread_id + Command(resume=布尔值)
                             ↓
          批准后摘要可检索，拒绝后移除待审证据
```

- `investigate` 复用 A2A 客户端，提取匹配行和最早匹配的异常类别。完整日志和 HTTP 报文留在本次取证调用内。
- `supervisor` 是确定性的路由策略。规则只查询本次任务所属用户名下、未过期、同类别的批准次数，按首次或重复调整审核提示。
- `compile_graph` 将策略接入真实的条件边。审批节点从头重新执行，因此把 A2A 调用安排在中断之前，将审批写入放在图返回之后。参考 [LangGraph 中断语义](https://reference.langchain.com/python/langgraph/types/interrupt)。
- `run_graph` 为每次审批创建独立 [SqliteSaver](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver)。中断时把整个临时检查点数据库序列化到待审行，恢复时反序列化并用同一任务编号继续。这使工作流状态和检查点能在一个本地事务中一并保存。大规模任务应评估序列化成本和并发写入限制。
- `WorkflowStore.command` 在 SQLite 写事务内核对用户和当前状态。重复提交相同决定只返回已保存的结果，相反的决定会被拒绝。新建请求每次生成独立编号。终态清除检查点和日志片段。
- `memory_view` 用文本子串检索用户的批准摘要和请求编号，返回最新的 50 条匹配。画像基于全部有效批准记录，按类别频次排序，同频按类别名排序。调整搜索词只改变列表，删除或到期才会改变画像。

观察工作流调用链时，首次任务会产生 `workflow.a2a`、`workflow.sqlite` 和 `workflow.langgraph`（或 `workflow.python`）跨度。审批恢复时跳过 A2A。图执行发生在 SQLite 事务中，这两个跨度的耗时存在包含关系，不宜直接相加。跨度中省略用户名、日志正文、搜索词和任务编号。

## 用本机 API 复现

下列 PowerShell 示例使用独立实验用户名。按终端显示调整端口。审批前可中途重启服务，保留当前 PowerShell 窗口里的任务编号。

```powershell
$base = 'http://127.0.0.1:8765'
$actor = 'practice-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
function Invoke-LabReview([hashtable]$request) {
    $request.user = $actor
    $payload = [Text.Encoding]::UTF8.GetBytes(($request | ConvertTo-Json -Depth 5))
    Invoke-RestMethod -Uri "$base/api/workflow" -Method Post -ContentType 'application/json' -Body $payload
}
$sample = (Invoke-RestMethod -Uri "$base/api/catalog").log
$task = Invoke-LabReview @{action='start'; log=$sample; trace='ord-801'; ttl_days=7}
$task | Select-Object engine, id, status, question
Invoke-LabReview @{action='status'; id=$task.id}
Invoke-LabReview @{action='resume'; id=$task.id; approve=$true}
Invoke-LabReview @{action='memory'; query='ord-801'}
Invoke-LabReview @{action='forget'; id=$task.id}
```

## 数据边界和面试追问

- 这是本机单用户教学系统。用户名是数据分区键，任何能访问本机接口的人都能填写该字段。生产环境需在服务端依据已验证身份确定租户和权限。
- 待审记录含脱敏后匹配的日志行。已批准和已拒绝的记录仍保留任务元数据与诊断结论，用于状态查询及防止重复审批。只有批准摘要进入检索与画像。请只输入可本地保存的样例。
- 保留期从创建时开始，默认 30 天，可选 1 至 365 天，按每 86400 秒一天计算。下一次有效访问时清理过期行。删除操作会移除对应任务、检查点和记忆的数据库记录，无法撤销已经展示给用户的内容或抹除外部备份。
- 同一用户名下的历史数量在任务开始时读取。删除旧条目会影响后续新任务，已经暂停的任务仍按审批前的快照恢复。需要让历史删除立即影响待审决策时，可在恢复前重新核验历史版本。
- 去重范围是本地审批记录。若批准还会触发邮件、工单或支付，应为外部写入增加幂等键、投递记录和独立对账。
