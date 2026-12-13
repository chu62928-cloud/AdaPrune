# AdaPrune · 大模型数学推理的在线动态剪枝

AdaPrune 用 **Qwen3-8B** 和 **vLLM** 并行探索 32 条解题路径，在生成过程中实时筛选并取消落选请求，最终保留 8 条路径参与投票。整个过程无需额外训练。

[AIMO 基准成绩](#results) · [Qwen3-8B 实现](#method) · [快速开始](#start) · [运行评测](#run)

## 框架设计

![AdaPrune 框架设计。并行生成 32 条路径，时序熵初筛保留 16 条，沙箱验证后保留 8 条，按平均熵的倒数加权投票。](docs/adaprune-pipeline.png)

<a id="results"></a>
## AIMO 基准成绩

在原海报的 AIMO 评测中，**动态剪枝答对 38–40 题**，最高成绩比静态策略中表现最好的 Best-of-16 多 1 题。

| 策略 | 并发路径数 | 答对题数 |
|---|:---:|---:|
| Best-of-8 | 8 | 35–38 |
| Best-of-16 | 16 | 37–39 |
| Best-of-32 | 32 | 34–37 |
| **动态剪枝** | **32 → 16 → 8** | **38–40** |

来源　Weihang Ding，*Is Dynamic Pruning More Effective than Best-of-N in LLM Mathematical Reasoning?*，2026 年 6 月课程海报，表 1。

<a id="method"></a>
## Qwen3-8B 实现

仓库使用两轮时序熵筛选和多数投票。第一轮根据短前缀筛掉一半候选，第二轮用更长的前缀重新排序。数学工具验证和熵加权投票属于框架的扩展设计。

<details>
<summary><b>查看在线调度流程与筛选规则</b></summary>

![Qwen3-8B 的时序熵策略。在 128 和 256 词元处分别保留 16 路与 8 路，汇总有效答案。](docs/adaprune-online.png)

1. **并发采样**　每条路径独立发起流式请求。对每个位置返回的前 5 个候选词元重新归一化，计算条件熵，按 32 个词元一窗取均值。
2. **在线剪枝**　在第 128、256 个词元处分别保留 16、8 路。若三个相邻窗口的均熵连续两次上升且每次增量均超过 0.08，该路径的优先级降低。同类路径优先保留前缀平均熵较低的路径，落选请求立即取消。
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
