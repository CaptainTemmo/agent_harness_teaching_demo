# 观察第一次可见输出和完整响应时间

在支持 vLLM 的环境按 [推理服务手册](PLATFORM.md) 启动带聊天模板的模型。客户端只连接本机回环地址，使用内置提示。鉴权可设置 LAB_VLLM_KEY。原有非流式压测和三角色入口保持可用。

```powershell
python -m serving_lab --model lab-chat --port 8000 --stream-bench --requests 20
```

先发一个不计入指标的预热请求，再以并发上限 1 和 4 各发 20 个请求，每档输出一行 JSON。省略 --requests 时每档 8 个，范围 1 至 256。每次通过聊天接口发送 stream=true 和 stream_options.include_usage=true，期望服务按 SSE 返回内容、用量和 [DONE]。每个请求使用单独 HTTP 连接。

## 读懂测量点

| 字段 | 计算方式 | 如何解释 |
| --- | --- | --- |
| first_visible_ms | 请求发出前到第一次非空白 delta.content | 跳过只有角色、推理字段或空白的事件。与模型服务器内部首次解码时间可能不同。 |
| e2e_ms | 请求发出前到收到 [DONE] | 包含连接建立、服务等待、解码和尾部用量帧。单次延迟从客户端线程开始执行请求时计算。 |
| tpot_ms | (e2e_ms − first_visible_ms) / (completion_tokens − 1) | 每个成功请求先计算，再汇总。只有服务报告的输出 Token 数大于 1 时才计算。 |
| output_tokens_per_second | 所有输出 Token 之和除以这档压测的墙钟秒数 | 包含客户端调度和线程池开销。若出现失败或缺少有效用量，返回 null。 |
| samples | 逐请求耗时、visible_chunks、tokens 或错误类别 | visible_chunks 统计包含可见文本的 SSE 事件，一个事件可携带多个 Token。 |

前三项的 count 表示有效样本数，p50 取中位数，p95 取升序第 ceil(0.95 × count) 项。先查看 successful 是否等于 requests。超时、错误事件、无可见文本、流中断或缺失 [DONE] 会使请求失败，失败样本不进入延迟分位数，两档运行后返回非零退出码。预热失败会直接退出。默认套接字等待超时 60 秒，每读完一行也会检查总时长；这不是严格逐字节的绝对截止时间。

**如何做对照。** 先看 [vLLM 官方指标说明](https://docs.vllm.ai/en/stable/benchmarking/cli/)。本实验以首次可见内容近似首次输出，按客户端视角计算 TPOT。若模型先生成隐藏推理 Token，或者服务聚合多 Token 后才刷新内容，TPOT 会受影响。不要用分片间隔直接推断逐 Token 延迟。固定输入可能命中前缀缓存，第二档也可能受预热影响。严谨比较需控制缓存、输入输出长度、到达分布、硬件和模型版本，并扩大样本量。

## 没有模型时先验证协议

```powershell
python -m unittest test_stream_bench test_platform -v
```

测试启动本机 SSE 假服务，检查角色帧、两段中文内容、末尾 usage、多行 data、超时和不完整响应。用两段文本报告六个 Token，验证吞吐按六个 Token 计。这个过程不加载模型，耗时仅用于检查客户端。
