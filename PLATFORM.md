# 从一次调用看到服务成本和推理开销

使用项目虚拟环境运行 `python -m pip install -r requirements-lab.txt`，再启动 `python server.py --preview`。默认地址为 http://127.0.0.1:8766/ 。不配置外部服务也能完成前两部分。日志应先脱敏。

## 一次故障，两种时间

1. 在「工作流」启动默认订单，打开页底「调用链与用量」。选择刚完成的 workflow。展开后的时间条共用一个时间原点。看两个 A2A 分支何时开始和结束。分支重叠时，总时长通常小于各段耗时相加。
2. 将故障注入设为「时间线失败」。重跑后，时间线跨度显示 degraded，其他分支仍能成功。这里捕获错误并返回降级结果，根跨度不一定标记异常。
3. 搜索「调用链与故障定位」，运行默认用例。回到「工作流」，选择 lesson.otel-tracing。第一次尝试产生 TimeoutError，第二次成功。对照父子关系，说明「任务成功率」与「单次请求失败率」为什么要分别统计。
4. 再打开「A2A 与 MCP 联合排查」，运行后按需刷新调用链。只有达到阈值时才会出现 team.review。耗时含启动子进程和调度开销。第一次加载 LangGraph 的开销也可能很大。

[observability_lab.py](observability_lab.py) 使用独立的 [OpenTelemetry TracerProvider](https://opentelemetry.io/docs/languages/python/instrumentation/)，线程池每个分支单独复制上下文。跨度记录客户端调用，未对远端进程做 W3C Trace Context 传播。工作流审批前后是两个独立请求。模型在线任务由后台线程执行，在 team.run 下查看角色与模型调用。内存仅保留最近 64 条已结束的根调用，重启后消失。独立 worker 的追踪在自己的进程中。

### Token 和费用

搜索「Token 用量与成本」手算 1200 个输入、300 个输出的例子。两边每百万 Token 分别按 2 和 8 元，费用共 0.0048 元。下列环境变量使用相同的**练习费率**，与供应商实际报价无关。启动服务前按本人的真实计费标准修改。

```powershell
$env:LAB_MODEL_RATES='{"glm-4.7-flash":[2,8]}'
python server.py --preview
```

三角色在线模式从模型响应 usage 中读取 prompt_tokens、completion_tokens。只有返回有效用量时才记录 generation.usage，配置对应模型费率才会写入 lab.cost_cny。每次模型调用的总耗时看 model.call。这个估算只覆盖输入输出的线性价格，未算缓存折扣、分档、税费及没有收到 usage 的请求。请勿用它替代账单。

### 可选的 Langfuse 导出

默认关闭。只有明确允许将运行元数据发往所选项目时才开启。使用可信的 Langfuse 实例，在启动进程的环境中注入以下变量。密钥应由本地密钥管理工具提供，不写入仓库。

| 变量 | 用途 |
| --- | --- |
| LAB_LANGFUSE_EXPORT | 值设为 1 才允许导出 |
| LANGFUSE_BASE_URL | 项目所属区域的 HTTPS 根地址，或本机自托管实例，例如 http://127.0.0.1:3000 |
| LANGFUSE_PUBLIC_KEY、LANGFUSE_SECRET_KEY | 支持项目密钥 Basic 认证的 Langfuse 项目公钥和密钥 |

按 [Langfuse OTLP 接入说明](https://langfuse.com/integrations/native/opentelemetry) 通过 HTTP/protobuf 批量发送到 `/api/public/otel/v1/traces`。界面的「已配置 OTLP」仅确认导出器创建成功，需在目标项目按 Trace ID 核对实际入库。只有固定名称、模型名、步骤、状态、时长、错误类别、用量和费用等运行信息进入埋点，未采集原文、提示、回复或异常文本。可在 [test_platform.py](test_platform.py) 查看本地接收器如何校验请求路径、认证头和有效载荷。

## 分页与连续批处理

在网页搜索「分页 KV」与「连续批处理」。两节课的输入都可以改。先预测结果，再运行检查。

- 5 个逻辑位置，页长 2，块表 [2, 0, 3]。逻辑位置 4 对应物理位置 6，最后一页只用一个槽位。程序将未写槽填成大值，用连续布局做数值对照。试着置换块表，再将页长改成 3 并同步缩短块表。
- 请求长度 [5, 1, 2, 2]，两槽并发。固定批的步数为 5 + 2，连续补位只需 5 步。把长度都改成 5，或者并发改成 1，两种调度结果趋同。这个实验假设同时到达、每步开销相同，未模拟预填充、显存压力和抢占。
- 这两项是 CPU 原理实验，不包含 GPU 内核。参考 [PagedAttention 原论文](https://arxiv.org/abs/2309.06180)。同一套调度在不同硬件上的表现要重新测量。

## 接入真实 vLLM

要测首次可见文本、单次输出 Token 平均耗时与 P95，请按本节启动模型后运行[流式压测](STREAM_BENCH.md)。压测客户端记录每次的完成状态，服务未返回有效用量时不推算吞吐。

在支持 vLLM 的独立环境准备已获使用权、含聊天模板的指令模型。根据 [vLLM 服务命令](https://docs.vllm.ai/en/stable/cli/serve/) 启动实例。把示例路径替换成本地模型目录。推理服务与本项目的训练依赖建议分别安装，避免 PyTorch 版本互相影响。

```bash
vllm serve /path/to/local-chat-model --host 127.0.0.1 --port 8000 --served-model-name lab-chat
```

在同机项目目录运行：

```powershell
python -m serving_lab --model lab-chat --port 8000
python -m serving_lab --model lab-chat --port 8000 --team
```

第一个命令通过 [OpenAI 兼容聊天接口](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) 预热，然后以并发 1 和 4 分别发送 8 个固定样例，报告总耗时、单次端到端耗时和实际输出 Token 每秒。若缺少用量则不计算吞吐。第二个命令让三角色使用该模型处理内置订单，沿用动作校验和本地规则兜底。若服务要求认证，在客户端环境单独设置 LAB_VLLM_KEY。

客户端只访问回环地址，不从网页接收端点。压测使用非流式响应，不能测首 Token 延迟。两档并发对比不等于关闭和开启连续批处理的对照实验。要报告稳定吞吐，还应固定模型版本、设备、长度分布和采样设置，多轮测试，结合服务端排队和缓存占用指标分析。
