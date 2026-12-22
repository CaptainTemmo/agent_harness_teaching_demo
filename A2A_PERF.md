# A2A 专家服务复用实验

同一份订单日志，两个本地专家，每个专家仍然接收一次能力发现 GET 和一次 SendMessage POST。这个实验只改变服务和线程的生命周期。两条路径都保留脱敏、协议校验、原文复核和调用链记录。

## 动手测量

在网页搜索「A2A 专家服务复用」。也可以在项目虚拟环境执行下面的命令。Windows 可将 python 换成 `.\.venv\Scripts\python.exe`。

```powershell
python -m a2a_lab --benchmark 20
python -m a2a_lab --benchmark 6 --trace ord-802
python -m a2a_lab --benchmark 6 --trace ord-999
python -m a2a_lab --benchmark 6 --fault timeline
python -m unittest test_a2a -v
```

先看 equivalent，再看耗时。默认订单的证据是 L5 至 L8，ord-802 只应返回 L9，ord-999 应返回 insufficient。时间线请求失败时应返回 degraded 且不下联合结论。

### 一次实测

在本机 Windows、Python 3.13、OpenTelemetry 本地追踪下，默认样例交替执行 20 组。常驻组首次调用为 24.426 ms，单独记录。其余 40 次测量与首次调用的业务结果一致。

| 模式 | 中位数 | P95 | 每轮 HTTP 请求 |
| --- | ---: | ---: | ---: |
| 每次新建、退出两个服务 | 64.845 ms | 90.894 ms | 4 |
| 复用两个常驻服务 | 10.674 ms | 32.565 ms | 4 |

这组数据的中位耗时比为 6.08。硬件、系统负载和启动方式都会影响结果。每轮工作量很小，临时服务退出时会等待 [Python socketserver 的轮询循环](https://docs.python.org/3/library/socketserver.html#socketserver.BaseServer.serve_forever) 结束，因此数值不能外推到真实模型的生成速度。对于本来就独立常驻的远程服务，应重新测量。

- **计时范围** 从进入 parallel_investigation 到收到完整结果。临时组计入启动和销毁，常驻组只支付一次启动开销，关停随应用发生，不计入热请求。网页整体执行时间还包括实验池最终关闭。
- **测量顺序** 第 1 轮先临时后常驻，第 2 轮相反，后续交替。samples_ms 是各组按时间排列的原始值。中位数取中间两值均值或中间单值，P95 取升序第 ceil(0.95 × 轮数) 项。少量样本下的 P95 接近最大值，只作教学观察。
- **一致性** 对比两条路径的状态、判断、证据和逐专家的错误与产物，排除每次变化的耗时、UUID 和端口。每个分支还要实际收到 GET 和 POST 响应。若通信缺失，实验会中止。一致性仅说明本轮行为相同，正确性另由已知答案、故障注入和隔离测试检查。

## 复用哪些对象

参照 [AWS Lambda 官方执行环境复用建议](https://docs.aws.amazon.com/lambda/latest/dg/best-practices.html)，把可复用的基础资源与易变的请求状态分开。本项目在单机用 Python 标准库实现这一原则。

1. 每个网页服务拥有一个 [ExpertPool](a2a_lab.py)。首次排查时启动两个回环监听器和一个共享线程池。最多 4 组排查同时在途，两个专家各占一个执行槽。等待超过 3 秒会返回繁忙提示。
2. 每组排查重新读取能力卡，使用新的 HTTP 连接、消息标识、任务标识和 contextId。只有监听端口与执行线程会复用，没有缓存订单答案或跳过 RPC。
3. 协调器生成仅本轮使用的随机凭据。内部 POST 将其放在 X-Lab-Scope 请求头，[专家服务](a2a_peer.py) 按凭据与技能选择独立 TaskBook。浏览器展示请求和响应体，不展示该头。凭据是教学服务的隔离手段，生产环境仍需身份认证、租户授权和加密传输。
4. 无论成功、降级或抛出异常，退出 lease 都会使该凭据失效并移除本轮账本。正在处理的网络请求可能短暂持有原对象。工作流保存的审批状态遵循独立的[记忆保留规则](WORKFLOW.md)。
5. 网页服务关闭时停止接受新租用，等待已有请求完成，再回收线程与监听器。多轮任务课程继续用独立临时服务，以便在一轮课内演示 GetTask 和重试。命令行外部双进程模式维持原协议。

### 面试追问

如果速度提升来自少做了一次证据检查，怎样发现？同时检查每个分支的 HTTP 调用序列、结果字段和异常路径，再加入故意混用上下文的测试。可以阅读 [test_a2a.py](test_a2a.py) 的 ExpertPoolTest，重点观察相同 messageId 在两个隔离账本里的处理，以及关闭期间如何拒绝新租用。
