# 把 A2A 排查封装成异步任务

在网页中搜索「异步队列与任务租约」，先跑逻辑时钟实验。试着将 `retry_at` 设成 2、5 和 10。前两次分别由 A 和 B 发布，第三次超时。这节课复用 Redis 队列的 `advance` 状态转移函数，网页本身无需 Redis。

下面的独立服务使用真实 FastAPI、Redis 和 Python worker。它与网页的三角色任务记录分开运行。worker 在子进程中调用本机 A2A 双专家，返回联合判断和行号。服务不调用模型。

## 运行服务

### 单机快速体验

若没有 Docker 和 Redis，可以显式选择演示模式。这里实际运行 FastAPI、Uvicorn、后台消费者线程与 A2A 子进程。队列使用 fakeredis 进程内模拟，退出即清空，不能用来测量真实 Redis 性能。

```powershell
python -m pip install -r requirements-service.txt "fakeredis>=2.26,<3"
python -m worker --demo
```

打开 [健康检查](http://127.0.0.1:8780/health)，确认 backend 是 FakeRedis，worker_seen 为 true。在另一个终端执行下文的端到端检查。切换后端前先按 Ctrl+C 停止当前实例。

### Docker Compose 启动真实 Redis

在仓库根目录执行以下命令。

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:8780/health
```

如果需要两个消费者，可执行 `docker compose up -d --scale worker=2`。Compose 等待 Redis 健康检查通过，再启动 API 与 worker。API 只发布到宿主机回环地址，Redis 只在容器网络中使用。构建上下文使用文件白名单，不会复制本地任务、虚拟环境或密钥配置。停止实验使用 `docker compose down`，示例关闭 Redis 落盘持久化，Redis 重启时实验数据会丢失。

### 连接已有 Redis

如果已有本机 Redis 7，也可以在两个终端中分别启动 API 和 worker。每个终端都使用同一个虚拟环境和 Redis 地址。以下第一条命令只需执行一次。

```powershell
python -m pip install -r requirements-service.txt
python -m uvicorn service_lab:create_app --factory --host 127.0.0.1 --port 8780 --no-proxy-headers
python -m worker
```

默认连接 `redis://127.0.0.1:6379/0`。可在两个进程中用环境变量 `REDIS_URL` 指向专用实验库。服务面向单用户本机教学，没有账户认证。请使用虚构或脱敏日志。

## 跑一次端到端检查

```powershell
$base = 'http://127.0.0.1:8780'
$headers = @{'Idempotency-Key' = [guid]::NewGuid().ToString()}
$body = @{trace='ord-802'; log="ERROR trace_id=ord-801 Connection pool exhausted`nERROR trace_id=ord-802 HTTP 500"} | ConvertTo-Json
$job = Invoke-RestMethod "$base/jobs" -Method Post -Headers $headers -Body $body -ContentType application/json
$job
for ($i=0; $i -lt 55; $i++) {
    $state = Invoke-RestMethod "$base/jobs/$($job.id)"
    if ($state.status -in 'completed','failed') { break }
    Start-Sleep -Seconds 1
}
$state | ConvertTo-Json -Depth 6
```

期望看到 `completed`、`result.status = verified` 和 `lines = [2]`。第一行属于另一订单。若没有匹配证据，任务仍可成功执行并返回 `insufficient`。专家异常、子进程超时或任务超过总时限才进入 `failed`。

| 操作 | 观察指标 |
| --- | --- |
| 保持请求头和请求体，重发同一个 POST | HTTP 202，返回相同任务 ID |
| 保持幂等键，将 trace 改为 ord-801 | HTTP 409，防止不同请求错用旧结果 |
| 使用新键，暂停所有 worker 后提交 | 任务保持 queued，45 秒后查询可见 deadline_exceeded |
| 查询 `GET /health` | Redis 连通性、过去 30 秒是否有 worker 心跳及未清理的队列成员数 |
| 查询未知或已过期的 ID | HTTP 404 |
| Redis 断开，或 128 个队列名额已满 | HTTP 503，稍后使用相同幂等键重试 |

## 代码走读

1. `service_lab.create_app` 解析请求。API 在成功入队后返回 202 和 Location。令牌、完整日志和协议报文不会出现在查询响应中。输入只做有限的常见凭证脱敏。
2. `RedisQueue.submit` 用请求摘要比对幂等键。用 WATCH 监控幂等记录和队列，再用 MULTI/EXEC 一起写入任务、幂等映射和有序集合。成员是任务 ID，分值是下次可领取时间。
3. `RedisQueue.claim` 获取已到期成员，在事务中核对对应任务。领取令 attempt 加一，并将下次可领取时间推迟 15 秒。其他 worker 同时竞争时，只有获得有效租约的 worker 会收到输入。
4. `worker.run_once` 把脱敏日志经标准输入交给独立子进程，预留一秒用于发布结果。调用的跨度名为 `worker.triage`，只附带尝试编号等运行信息。普通失败立即结束。若整个 worker 崩溃，租约到期后其他 worker 可以接手。
5. `advance` 要求回写者持有当前且未过期的 attempt。终态删除输入，并从有序集合移除成员。任务与幂等键从入队起保留一小时。没有 worker 且无人查询时，总时限到达不会主动唤醒任务，后续领取或查询时才会结算超时。

面试时可以讨论进程崩溃前已执行的外部操作。这里保护的是任务结果的发布。真实扣款或通知还要在下游按业务键去重。多机部署还应使用统一时钟，管理身份、网络隔离、告警、持久化和数据保留。

## 测试

```powershell
python -m pip install -r requirements-service.txt "fakeredis>=2.26,<3" "httpx>=0.27,<1"
python -m unittest test_service_lab -v
```

测试通过 fakeredis 在内存中验证事务竞争、重领、迟到提交、截止时间、错误响应和 HTTP 链路。子进程会实际启动两个回环 HTTP 专家。未安装可选依赖时仍可运行状态转移与子进程测试。Redis 服务器和容器网络请用上方端到端命令另行验证。

参考 [Redis Python 事务](https://redis.io/docs/latest/develop/clients/redis-py/transpipe/)、[FastAPI 后台处理](https://fastapi.tiangolo.com/tutorial/background-tasks/) 与 [Compose 依赖启动顺序](https://docs.docker.com/compose/how-tos/startup-order/)。
