# 神经检索与微调实战

这四节课共用 [neural_lab.py](neural_lab.py)。搜索「向量召回与交叉编码器」「LoRA 冻结主干微调」「DPO 偏好训练与反例」「小语言模型端到端训练」。每次运行从相同的初始条件开始。网页结果的「后端」字段可以用来核对实际执行路径。

| 运行方式 | 检索 | 训练 |
| --- | --- | --- |
| 默认 `"backend": "python"` | 三维词频向量、穷举余弦、交集词数重排 | Python 手写梯度，实际更新适配器 |
| `"backend": "torch"` | 现场训练文本投影和 Transformer 交叉编码器，Qdrant 本机内存库 | PyTorch 自动求导、SGD、冻结权重校验 |
| CLI 的 `pretrained` | 已缓存的多语 Sentence Transformers 向量模型和交叉编码器，Qdrant 本机内存库 | 仅推理 |

## 准备和运行

在项目根目录进入虚拟环境。Windows PowerShell 可执行 `.\.venv\Scripts\Activate.ps1`，或将以下命令中的 `python` 换为 `.\.venv\Scripts\python.exe`。基础版保持原有依赖。要运行 PyTorch 实验，使用下面的命令。

```powershell
python -m pip install -r requirements-lab.txt
python -m neural_lab retrieve
python -m neural_lab retrieve --query "网络 域名 解析" --top-k 2
python -m neural_lab benchmark
python -m neural_lab lora
python -m neural_lab dpo
python -m neural_lab dpo --flip
python -m unittest test_neural_lab -v
```

这些命令使用 CPU，训练数据内置，无需模型下载。安装后也可以在课程输入中将 backend 从 python 改成 torch。网页中的训练任务共享一个训练槽位，使用单个 PyTorch 计算线程和 60 秒超时。检索模型和索引在独立子进程中按需创建并常驻，其他训练继续使用短生命周期子进程。结果和内存索引不落盘，网页无法指定下载地址、模型目录或保存路径。

### 实测模型复用前后的延迟

在「向量召回与交叉编码器」切换到 PyTorch，依次查询「连接池 借出 未还」「网络 连接 拒绝」「身份 令牌 过期」。查看输出的「服务」字段，首次请求需要导入框架、训练和建库。后续请求的训练和建库时间应为零，每次都会对新问题编码、查 Qdrant、用 Transformer 重排。这里没有缓存问题或答案。

运行 `python -m neural_lab benchmark`。本机一次实测使用 PyTorch 2.16.0+cpu、一个计算线程、六篇文档、K=3，结果如下。

| 路径 | 本机测量值 | 统计口径 |
| --- | --- | --- |
| 常驻进程的首次请求 | 14760.027 ms | 包括启动子进程、导入框架、训练、建库、第一次查询和进程间通信 |
| 每条查询重新训练并建库 | 1066.378、958.761、912.907 ms | 同一进程内先预热框架，再按上述顺序分别测一次，省去原版每次新建进程的额外成本 |
| 复用模型与索引 | P50 为 1.499 ms，P95 为 1.894 ms | 3 个问题顺序循环 10 次，共 30 次，含进程间通信，按最近秩取分位数 |

三组数据均不含网页和 HTTP 传输。第一轮的训练约 4102 ms，建库约 1943 ms，两项包含各自阶段的首次依赖加载。命令会对每次返回的召回、重排列表逐项比较，包括四舍五入到五位小数的分数。首次加 30 次复用共 31 次结果均匹配。不同机器、系统缓存和后台负载会改变耗时。样本很小，不能据此估算生产吞吐或检索质量。

**关键实现。** 在 [neural_lab.py](neural_lab.py) 中，`_build_retriever` 训练一次并建立索引，返回推理函数和释放资源的函数。按 [PyTorch inference_mode 文档](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)，单独执行 `eval()` 切换层的行为，使用 `inference_mode()` 避免为推理记录梯度和视图跟踪信息。子进程将线程数和随机种子与其他课程隔离。索引使用 [Qdrant 本地模式](https://github.com/qdrant/qdrant-client#local-mode)。

**冷启动与并发。** 服务延迟初始化，不运行本课就不加载 PyTorch。每个服务进程最多保留一个检索子进程，同时接纳 4 个请求并串行执行，等待锁超过 15 秒或队列满会返回繁忙。冷启动执行超过 60 秒、热查询执行超过 10 秒会停止子进程，下一次请求重建。服务退出或显式调用 `neural_lab.close_retrieval()` 时关闭管道并释放索引。更新语料或模型后需重启。实际部署也可参考 [NVIDIA Triton 的模型预热](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html#model-warmup)，在接收流量前执行预热请求，并把首个用户等待时间与部署准备时间分别计量。

### 可选的 Milvus Lite 对照

PyMilvus 和 Drain3 的 cachetools 版本要求不同，因此这个实验在独立环境运行，不要将下列依赖装到主环境。Windows 下在项目目录执行：

```powershell
python -m venv .venv-milvus
.\.venv-milvus\Scripts\python.exe -m pip install -r requirements-milvus.txt
.\.venv-milvus\Scripts\python.exe -X utf8 -m neural_lab retrieve --store milvus
.\.venv\Scripts\python.exe -X utf8 -m neural_lab retrieve --store qdrant
```

两个命令使用相同的种子、编码器、六篇文档和重排器。先比较召回 ID，再看余弦分数及重排结果。小样例用于检查接口与排序，不足以比较大规模索引性能。[Milvus Lite](https://milvus.io/docs/quickstart.md) 使用独立临时目录，Qdrant 使用内存库。要严格复现实验，请在两个环境中固定同一 PyTorch 版本。

### 可选的预训练检索

在可联网、允许下载模型的环境中，首次运行可用下列命令。只在主动传入 `--download` 时允许模型加载器查找远端权重。

```powershell
python -m pip install -r requirements-pretrained.txt
python -m neural_lab pretrained --download
python -m neural_lab pretrained --query "数据库连接使用后没有归还" --top-k 3
```

本实验加载 [多语 MiniLM 向量模型](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) 和 [多语 mMARCO 交叉编码器](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)。会占用本机模型缓存。无下载参数时只从本地加载，未缓存会报错。两种模型都禁用远程代码加载。参考 [SentenceTransformer](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html) 与 [CrossEncoder](https://www.sbert.net/docs/package_reference/cross_encoder/model.html) 的加载参数。

## 实验一：把召回和精排分开诊断

1. 默认查询为「连接池 借出 未还」。观察第 1 篇和第 2 篇的顺序。默认词频向量把两者都归到连接池主题，交集词数将更具体的「未还」推到首位。将 top_k 从 3 减到 1，目标文档被提前丢弃。
2. 切换到 torch，检查 3 维投影、训练对数和两个损失。文本特征为词表上的多热向量。模型以 6 篇文档和 12 个查询的主题标签训练共享投影，得到可独立计算的查询和文档向量。调用 [Qdrant 客户端](https://github.com/qdrant/qdrant-client) 在内存建库、写入文档、执行余弦检索。
3. 交叉编码器训练时，12 个查询分别与 6 篇文档配对，共 12 个正例和 60 个负例。正例损失权重为 5。查询和文档的词嵌入加上分段向量，在同一层 Transformer 内共同参与注意力。分类头用首位隐藏状态预测配对分数。教学模型省略位置编码，无法可靠区分词序。推理时只给已召回候选打分。
4. 切换到预训练 CLI，用自然语言查询。前两种实验使用空格分词和固定词表。训练损失只能说明训练对的拟合程度。要判断哪种方案值得部署，应在独立查询集分别测 Recall@K、重排后的 MRR、P95 耗时和内存。

## 实验二：读懂一次真正的 LoRA 更新

小策略输入 12 维特征，输出 6 个工具动作的 logits。主干是固定种子的随机矩阵，略偏向两个通用动作。8 条训练输入覆盖 4 种故障，各有两种附加特征。4 条验证输入采用第三种附加特征。实验训练的是一个微型工具选择策略，未载入大语言模型权重。

- **参数量**。W 为 6×12，共 72 个参数。增量为 (2/r)BA，A 为 r×12，B 为 6×r。默认 r=2，仅更新 36 个参数。
- **第一步**。B 从全零开始，因此初始输出与主干相同，A 的第一步梯度为零。随机初始化的 A 使 B 得以更新。可比较 steps 为 1、30、60 的轨迹。
- **验证**。默认手写梯度实验 60 步的交叉熵约从 1.9257 降到 0.1383，验证正确数由 0/4 变为 3/4。单测在 PyTorch 可用时逐项比对两种实现，并检查前后主干数值。参考 [LoRA 原文](https://arxiv.org/abs/2106.09685) 与 [PyTorch 自动求导](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)。

## 实验三：训练损失一样，策略为什么不同

DPO 课重新从固定主干开始，冻结参考策略。在同一个故障提示下，选择工具的动作只占一个 token。计算策略的优选与负例对数概率差，再减去参考策略的差值，乘以 β 得到 z。优化目标为 −log σ(z)。此处单步动作共享同一归一化项，手算时可以直接做 logits 差。若一次回答有多个 token，则要按各自的历史前缀累积回答的对数概率。参考 [DPO 原文](https://arxiv.org/abs/2305.18290)。

先运行默认参数，再将 flip 改成 true。两次都能把损失从 ln 2 降至约 0.0197。固定验证集上，目标动作相对于较强通用动作的平均分差由正转负。反转偏好标签让模型同样有效地学到了错误目标。即使标签正确，训练只比较指定的一对动作，另一个未参与配对的动作也可能排在第一位。面试时可以用这个例子解释为何还要单独监控工具选择准确率和端到端任务成功率。

## 实验四：在因果语言模型上生成多 token 回答

网页打开「小语言模型端到端训练」。先用默认参数核对预测目标和回答损失掩码。再点「切换到 PyTorch」和「运行测试」，将 dpo_steps 从 30 改成 1，观察生成与偏好对数概率差的变化。

安装 CPU 依赖后，在命令行运行 [tiny_lm.py](tiny_lm.py)。代码使用 20 个词的词表、16 维嵌入和 24 维单向 GRU，从头训练一个小语言模型。所有数据均由四种告警及其行号合成。没有调用外部模型，也没有把生成结果解释为真实大模型的表现。

```powershell
python -m tiny_lm
python -m tiny_lm --save-adapter demo-adapter.pt
python -m unittest test_tiny_lm -v
```

1. **预训练**。用 16 条序列做 25 步下一词预测，忽略填充。单向 GRU 的每个位置只能使用当前位置和此前的输入。单测修改未来 token，检查先前 logits 是否保持一致。
2. **监督微调**。冻结嵌入、GRU 和原输出投影，给输出头加 rank=4 的 LoRA，共 176 个可训练参数。用简短回答做 8 步 SFT。把标签向左移位后，提示末位预测回答首词，损失仅统计回答及结束符。
3. **偏好训练**。保留 SFT 策略对 8 组固定回答的对数概率差作参考。每对都含一条带行号的回答和一条简短回答。逐词取真实目标的对数概率，屏蔽提示和填充，再按回答求和。用 β=0.1 做 30 步 DPO。固定种子的 CPU 样例中，提示「告警 池满 L5 操作」原先生成「检查 连接池」，随后生成「检查 连接池 证据 L5」。这是训练样例的贪心解码，不能证明模型能正确引用未见日志。
4. **验证**。比较冻结参数的数值与梯度。只序列化 A、B 两个张量，默认在内存中完成，传入保存路径后只允许新建文件。用同一冻结主干重建适配器并逐元素核验输出。保存文件不含主干，单独使用时需要相同版本的主干权重。
