# AdaPrune · 大模型数学推理的在线动态剪枝

同一道数学题，先让 **Qwen3-8B** 并行尝试 32 种解法，再把生成预算集中到 8 条路径。AdaPrune 在 vLLM 返回词元时实时筛选和取消请求，无需额外训练模型。

**单卡实测**　AIME 2024 留出题上，固定剪枝与静态 16 路均答对 **18/54** 题次，平均每题耗时从 **132.99 秒降至 65.49 秒**。与分批静态 32 路相比，生成词元减少 **68.84%**，少答对 1 题次。

[评测结果](#results) · [快速开始](#start) · [在线评测](#run) · [逐次记录](docs/adaprune_q3_formal_trials.csv)

## 框架设计

![AdaPrune 框架设计。并行展开 32 路，按时序熵筛至 16 路，设想通过有状态沙箱验证保留 8 路，再按平均熵的倒数加权投票。](docs/adaprune-pipeline.png)

上图展示完整设计。**正式评测**在两个检查点都用时序熵筛选，最后按多数票作答。沙箱验证和加权投票的开发进展见下文。

<details>
<summary><b>查看正式评测流程图与剪枝规则</b></summary>

![正式评测的时序熵策略。在 128 和 256 词元处分别保留 16 路与 8 路，汇总有效答案。](docs/adaprune-online.png)

1. **并发采样**　每条路径独立发起流式请求。对每个位置返回的前 5 个候选词元重新归一化，计算条件熵，按 32 个词元一窗取均值。
2. **在线剪枝**　在第 128、256 个词元处分别保留 16、8 路。若三个相邻窗口的均熵连续两次上升且每次增量均超过 0.08，该路径的优先级降低。同类路径优先保留前缀平均熵较低的路径，落选请求立即取消。
3. **答案聚合**　从正常结束的路径提取 0–999 的整数答案，按票数选出结果。平票时选最先出现在保留列表中的答案。自适应策略允许两轮分别保留 8–24、4–12 路。当领先票数超过第二名票数与未完成路径数之和时，提前结束生成。

[流式调度与资源监控](scripts/phase4_counted.py) · [熵窗口](dp/entropy.py) · [判分与投票](dp/answers.py)

</details>

<a id="results"></a>
## AIME 评测结果

使用 [AI-MO/aimo-validation-aime](https://huggingface.co/datasets/AI-MO/aimo-validation-aime) 的 90 道竞赛题。2022–2023 年 60 题用于开发。2024 年 30 题中排除前期已使用的 12 题，余下 18 题按 3 组种子重复评测。每种策略共 54 题次，6 种策略共 **324 组实验、8,208 条初始路径**。[题单与种子](scripts/phase4_schedule.py)

| 策略 | 路径调度 | 答对题次 | 准确率 | 平均秒/题 | 总生成词元 | KV 缓存峰值占用率 |
|---|---|---:|---:|---:|---:|---:|
| 静态 8 路 | 8 | 15/54 | 27.78% | 66.45 | 862,280 | 48.4% |
| 静态 16 路 | 8 + 8 | 18/54 | 33.33% | 132.99 | 1,693,812 | 48.4% |
| 静态 32 路 | 12 + 12 + 8 | 19/54 | 35.19% | 207.02 | 3,401,855 | 73.2% |
| 随机剪枝 | 32 → 16 → 8 | 18/54 | 33.33% | 68.39 | 1,084,687 | 46.5% |
| **时序熵剪枝** | **32 → 16 → 8** | **18/54** | **33.33%** | **65.49** | **1,060,116** | **42.4%** |
| 自适应剪枝与早停 | 动态名额 | 16/54 | 29.63% | 63.10 | 1,355,968 | 67.2% |

- **速度与得分**　静态 32 路分三批执行，得分最高。固定时序熵剪枝相对它加速 **3.16 倍**。自适应策略耗时最短，加速 **3.28 倍**，少答对 3 题次。
- **筛选信号**　固定名额下，时序熵与随机剪枝得分相同。按题配对重采样 10,000 次，准确率差的 95% 区间为 −7.41 至 +7.41 个百分点，尚未观察到熵排序的准确率优势。

时间从发起首批请求计至投票完成，包含分批等待和取消请求的时间。生成量取自 vLLM 服务端计数。模型关闭思考模式，每路最多生成 3,072 个词元，采样温度 0.7，`top_p=0.8`，`top_k=20`。

[六组汇总](docs/adaprune_q3_formal_summary.csv) · [配对区间](docs/q3_intervals.csv) · [分批耗时](docs/q3_batches.csv) · [逐题得分](docs/q3_question.csv)

<details>
<summary><b>开发实验 · 思考预算、数学工具与加权投票</b></summary>

- **思考预算**　另取 2022–2023 年 12 道开发题，每题 4 路。单路上限同为 16,384 个词元，关闭与开启思考分别答对 2/12、10/12 题，平均耗时分别为 220.6、639.0 秒。
- **数学工具**　开发版使用受限 Python 算术解释器，隔离路径状态，支持精确分数与失败回滚。4 题 8 路中有 1 路调用工具 2 次，均执行成功。正式评测未采用按沙箱报错淘汰路径的规则。
- **熵加权投票**　在三个开启思考的预算档，按平均熵倒数加权与多数票的最终预测一致。

</details>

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

原实验用单张约 32 GiB 显存的 GPU，BF16，服务上下文 4,096。预检和结果校验均要求 KV 缓存容量为 **52,880 个词元**。其他硬件若容量不同，会在预检处停止。可先运行上面的单元测试和排程检查。

<details>
<summary><b>正式运行、结果导出与断点续跑</b></summary>

首次运行时在终端二冻结配置，然后执行 324 组评测、逐条复核和开发集消融。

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

框架设计参考 Weihang Ding 的课程海报 *Is Dynamic Pruning More Effective than Best-of-N in LLM Mathematical Reasoning?*。表中结果来自本项目的 Qwen3-8B 在线实验。
