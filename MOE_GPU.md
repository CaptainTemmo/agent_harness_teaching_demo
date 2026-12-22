# MoE 专家并行与融合注意力

浏览器搜索「MoE 路由」或「因果 FlashAttention」。两课都用 [Python 参考实现](moe_lab.py)运行。真实双进程和 GPU 入口独立于网页。命令在项目虚拟环境执行，Windows 可将 `python` 换成 `.\.venv\Scripts\python.exe`。

## 一分钟看懂路由

输入是 8 个二维向量。四个固定的前馈网络各有独立权重，每个 Token 只选两个专家。参考 [Loss-Free Balancing](https://arxiv.org/abs/2408.15664)，把选择专家和混合输出分成两步。

1. 对向量 (x, y)，四个亲和度是 (x, y, −x, −y) 的逐项 sigmoid。加上四项负载偏置，按降序选 Top-k。同分时优先小编号。
2. 只对入选专家的**原始亲和度**做归一化。权重乘各专家的输出，按原位置累加。
3. 每轮统计派发数。每个专家的目标是 Token 数 × k ÷ 4。低于目标则下一轮加 rate，高于目标则减 rate，刚好命中则不变。实验重复同一批数据，训练模型时应使用先前批次的负载更新后续路由。
4. 打开 history 看峰均比，即最忙专家的任务数除以平均任务数。把 rate 改为 0，再改为 1。前者保持不变，后者让本例在两组专家之间振荡。

| 默认 8 个 Token，k=2 | 初始路由 | 4 轮更新后 |
| --- | --- | --- |
| 各专家任务数 | 8, 8, 0, 0 | 4, 4, 4, 4 |
| 峰均比 | 2 | 1 |
| 跨设备派发条数 | 8 | 12 |
| 从设备 0 派到设备 0、1 | 8, 0 | 2, 6 |
| 从设备 1 派到设备 0、1 | 8, 0 | 6, 2 |

偶数位置在设备 0，奇数位置在设备 1。专家 0、1 归设备 0，专家 2、3 归设备 1。remote 仅统计单向跨设备的专家任务。权重聚合结果还要回传。平衡专家个数并不会同时压低跨设备流量。

结果中的 max_error 是**相同路由**按专家分组执行与按 Token 直接执行的最大绝对误差。output_delta 则比较改变路由前后的输出，约 0.20174。没有任务标签时无法判断变化对准确率的影响。这个实验没有训练专家权重、容量截断、共享专家或多机带宽模型。

## 用两个真实进程复核

先按 [README](README.md) 配置含 PyTorch 的环境。确认 [torch.distributed](https://docs.pytorch.org/docs/stable/distributed.html) 的 Gloo 后端可用。

```powershell
python -m expert_parallel --rounds 0
python -m expert_parallel --rounds 4
python -m unittest test_moe_lab -v
```

[expert_parallel.py](expert_parallel.py) 为两个本机 CPU 进程各传入一半 Token。通过 all_reduce 汇总负载，按目标设备打包。第一次 all_to_all_single 交换条数，第二次按不同长度交换数据，各进程只执行分配给自己的专家。第三次交换反向传回结果，再检查 Token、专家编号和顺序。这里显式保存编号以便审计，真实服务会考虑紧凑的索引和批量矩阵乘法。

本机 PyTorch 2.16.0+cpu 下两种命令都得到 max_error=0。对照为单进程的相同路由。rounds=0 时进程 1 收到零个专家任务，它依然必须参加所有集合通信，否则其他进程会等待。本例只说明结果一致和通信路径正确，多机 NCCL 延迟需要单独测量。

## 从标量 softmax 到二维分块

[FlashAttention-2](https://arxiv.org/abs/2307.08691) 的重要思路包括查询块间并行和延迟归一化。网页用 49 个位置演示单头因果预填充。块长 16 时共有 4 × 4 个候选块，其中上三角 6 块可整块跳过。剩余 10 块的对角线内部仍要屏蔽未来位置。最后一个查询块只有一行。

对每一行保留历史最大值 m、分母 l 和未归一化的加权和 a。读新块后取 m′ = max(m, max(新分数))，把旧 l 和旧 a 同乘 exp(m − m′)。新权重采用 exp(新分数 − m′)，再加到分母和加权和中。最后一个块结束后才计算 a/l。首个有效位置为当前行提供至少一个可见键，避免整行掩码导致未定义的归一化。

- **dense_scores** 是显式下三角参考存储的 49 × 50 ÷ 2 = 1225 项。
- **tile_scores** 是最大单个分数块的 16 × 16 = 256 个槽位，包含对角块内部被屏蔽的槽位。它排除了 Q、K、V、累加器、其他临时数组、教学输出与并发程序，不能换算为显存节省比例。
- **valid_scores** 应和 dense_scores 相同。分块没有改变有效配对数量。本机默认误差约 8.33 × 10⁻¹⁷。

## 两个独立 GPU 前向实现

[验证脚本](gpu_kernels.py) 固定单序列、单头、维度 32、连续 FP32、因果掩码和零 dropout。使用相同的 FP32 输入和高精度 CPU 参考，逐元素检查有限性和最大绝对误差。默认长度 1、31、32、33、97，覆盖不足一块、恰好一块和非整块尾部。

```powershell
python -m gpu_kernels --backend cpu
python -m gpu_kernels --backend triton
python -m gpu_kernels --backend cuda --length 1 31 32 33 97
```

| 路径 | 运行条件 | 重点读什么 |
| --- | --- | --- |
| cpu | 标准库 | 以 32 × 32 为块的标量参考，最大绝对误差容差 1e−12 |
| triton | 在支持的 Linux NVIDIA GPU 环境中使用匹配的 CUDA 版 PyTorch 和 Triton | [triton_causal.py](triton_causal.py) 中 program_id 负责一个查询块，两个 tl.dot 均选择 IEEE 输入精度，运行时屏蔽尾部读写 |
| cuda | NVIDIA GPU、兼容驱动、匹配 CUDA 的 CuPy 与 NVRTC | [causal32.cu](causal32.cu) 每个线程块只用一个 warp，一个线程持有一个通道，通过五次异或交换归约点积，再在线更新每行状态 |

Triton 可参考[官方融合注意力教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)及 [tl.dot](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)。CUDA C++ 由 [CuPy RawKernel](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html) 运行时编译。CUDA 启动参数必须是每块 32 个线程、每行一个块，使所有 warp 通道共同参与归约。

GPU 路径容差为 2e−5。依赖缺失时命令会报错，禁止把 CPU 结果当作 GPU 校验。本次只有 CPU 环境，默认五组长度最大误差约 5.55 × 10⁻¹⁷。两份自定义 GPU 内核尚未在显卡上编译或执行。这里仅实现前向，未实现自动求导、反向内核或多头调度。

若要测性能，先验证同精度结果，再分开记录首次编译与热路径。可用 [SDPA 基准](ATTENTION.md) 学习预热、同步和交替计时。在输入与输出已经驻留设备的前提下计时，避免把 Python 构造数据和主机传输混入内核时间。
