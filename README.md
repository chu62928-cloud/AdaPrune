# AdaPrune · 大模型数学推理的在线动态剪枝

一道数学题可以同时尝试 32 种解法，但有些路径在推导中会变得越来越不确定。AdaPrune 用 **vLLM** 在单卡上运行 **Qwen3-8B**，跟踪这种变化，在答案生成前筛选路径，最终保留 8 路投票。

[时序熵与剪枝](#entropy) · [AIMO 策略对比](#results) · [Qwen3-8B 实现](#method) · [快速开始](#start) · [运行评测](#run)

## 框架设计

![AdaPrune 框架设计。并行生成 32 条路径，时序熵初筛保留 16 条，沙箱验证后保留 8 条，按平均熵的倒数加权投票。](docs/adaprune-pipeline.png)

<a id="entropy"></a>
## 为什么计算时序熵

完整答案还没生成时，无法直接判分。可以先看模型预测下一个词元时，概率是集中在少数选项上，还是分散在多个选项上。分布越分散，熵越高。一次升高可能只是遇到了新的推导分支，因此 AdaPrune 同时跟踪**熵的变化趋势**和**整段前缀的平均熵**，无需额外训练过程奖励模型。

**计算方法**　每步取概率最高的 5 个候选词元，将其对数概率 $\ell_{t,i}$ 转回概率并重新归一化，得到条件分布 $q_{t,i}$。用自然对数计算条件熵。

$$
q_{t,i}=\frac{\exp(\ell_{t,i})}{\sum_{j=1}^{5}\exp(\ell_{t,j})},
\qquad H_t=-\sum_{i=1}^{5}q_{t,i}\ln q_{t,i}
$$

**筛选规则**　每 32 个词元为一窗，计算窗口内的平均熵。若任意三个相邻窗口的均熵连续两次上升，且每次增量均超过 0.08 纳特（nat），则降低该路径的保留优先级。相同优先级下，前缀平均熵较低的路径优先保留。

例如，三个窗口的均熵依次为 0.20、0.30、0.40 时，两次增量均为 0.10，会触发降级。若顺序反过来，三个窗口的总体均值仍为 0.30，但趋势向下，不触发降级。

<a id="results"></a>
## AIMO 策略对比

采用有状态沙箱验证与熵加权投票的动态剪枝方案答对 **38–40 题**。最高成绩为 **40 题**，比 Best-of-32 的最高成绩多 **3 题**，比表现最好的静态策略 Best-of-16 多 **1 题**。

| 策略 | 并发路径数 | 答对题数 |
|---|:---:|---:|
| Best-of-8 | 8 | 35–38 |
| Best-of-16 | 16 | 37–39 |
| Best-of-32 | 32 | 34–37 |
| **动态剪枝** | **32 → 16 → 8** | **38–40** |

<a id="method"></a>
## Qwen3-8B 实现

**在线调度**　仓库的固定策略在第 128 和 256 个词元处按时序熵筛选，最终用多数票选出答案。与静态 8 路相比，初始搜索宽度扩大至 **4 倍**。与静态 32 路相比，末轮候选数减少 **75%**。

**工具与投票**　开发版单独验证了受限 Python 算术沙箱与熵加权投票。沙箱使用抽象语法树（AST）白名单，每条路径独立保存数值变量，每次调用在受限子进程中完成。加权投票按路径平均熵的倒数分配票重，再对给出同一答案的路径累加权重。

<details>
<summary><b>查看在线调度流程与筛选规则</b></summary>

![Qwen3-8B 的时序熵策略。在 128 和 256 词元处分别保留 16 路与 8 路，汇总有效答案。](docs/adaprune-online.png)

1. **并发采样**　通过 asyncio 和 aiohttp 为每条路径独立发起流式请求，在生成过程中持续接收词元与对数概率。
2. **在线剪枝**　初次排序保留 16 路，随后用更长的前缀重新排序，保留 8 路。两轮均实时取消仍在生成的落选请求。
3. **答案聚合**　从正常结束的路径提取 0–999 的整数答案，按票数选出结果。平票时选最先出现在保留列表中的答案。自适应策略允许两轮分别保留 8–24、4–12 路。当领先票数超过第二名票数与未完成路径数之和时，提前结束生成。

[流式调度与资源监控](scripts/phase4_counted.py) · [熵窗口](dp/entropy.py) · [判分与投票](dp/answers.py)

</details>

### 运行数据集

评测脚本读取 [AI-MO/aimo-validation-aime](https://huggingface.co/datasets/AI-MO/aimo-validation-aime) 的 90 道竞赛题。2022–2023 年 60 题用于开发，2024 年 30 题中排除前期使用的 12 题，余下 18 题用于留出评测。[题单与种子](scripts/phase4_schedule.py)

默认关闭思考模式，每路最多生成 3,072 个词元，采样温度 0.7，`top_p=0.8`，`top_k=20`。

<a id="start"></a>
## 快速开始

在 Linux 和 Python 3.12 环境中运行。以下命令可以在无 GPU 的机器上验证判分、筛选及计数逻辑。

```bash
git clone https://github.com/chu62928-cloud/AdaPrune.git
cd AdaPrune
source scripts/phase4_env.sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'pytest>=8,<10'
python -m pytest -q
```

<a id="run"></a>
## 在线评测

**终端一**　在上面的环境中安装[推理依赖](requirements-online.txt)，将 [Qwen3-8B 模型文件](https://modelscope.cn/models/Qwen/Qwen3-8B) 放入 `models/Qwen3-8B/`。核对[文件清单](docs/model.sha256)后准备题集并启动服务。

```bash
set -e
python -m pip install -r requirements-online.txt
sha256sum -c docs/model.sha256
python -m dp.prepare_data
bash scripts/serve_qwen3_online.sh
```

**终端二**　进入同一仓库根目录，等本机 8001 端口的服务就绪。先检查排程和显存容量，再运行 7 组开发验收。

```bash
set -e
source scripts/phase4_env.sh
source .venv/bin/activate
python -m scripts.phase4_schedule > outputs/phase4/formal_schedule.csv
python -m scripts.phase4_resume check
python -m scripts.phase4_preflight3072
python -m scripts.phase4_gate3072
```

默认配置使用单张约 32 GiB 显存的 GPU，BF16 精度，上下文长度 4,096。预检和结果校验均要求 KV 缓存容量为 **52,880 个词元**。其他硬件若容量不同，会在预检处停止。可先运行上面的单元测试和排程检查。

<details>
<summary><b>正式运行、结果导出与断点续跑</b></summary>

首次运行时在终端二冻结配置，然后执行在线评测、逐条复核和开发集消融。

```bash
python -m scripts.phase4_resume freeze
python -m scripts.phase4_resume run
python -m scripts.phase4_review
python -m scripts.phase4_devcheck
python -m scripts.phase4_tables3072
python -m scripts.phase4_diagnosis
```

`outputs/phase4/formal_3072_v2/` 保存运行记录与校验标记，`outputs/phase4/delivery3072/` 保存结果表。冻结后续跑从 `run` 开始，已校验的组合会跳过。若发现 `.pending` 标记，先核对该组记录和服务状态。

</details>
