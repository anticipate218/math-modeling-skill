[![数学建模竞赛助手 · 从赛题拆解、模型求解到可视化与论文检验](assets/overview/poster.png)](assets/overview/poster.png)

# 数学建模竞赛助手 · math-modeling-skill

[![CI](https://github.com/anticipate218/math-modeling-skill/actions/workflows/ci.yml/badge.svg)](https://github.com/anticipate218/math-modeling-skill/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](examples/)
[![License MIT](https://img.shields.io/badge/License-MIT-147D64.svg)](LICENSE)

我把自己备赛和复盘时用的建模方法、Python 代码和论文工具整理成了一套 [Agent Skill](SKILL.md)，供参加**国赛 CUMCM、华为杯研赛和美赛 MCM/ICM** 的队伍使用。

把它装进 AI 助手后，可以从读题开始，逐问比较建模方案、编程求解、检验结果，再把关键证据写进论文。如果你已经有了初稿，可以直接让助手对照代码核查摘要里的数字。算法、绘图脚本和 LaTeX 模板也能单独使用。

**[下载完整技能](https://github.com/anticipate218/math-modeling-skill/releases/download/v1.12.0/math-modeling-skill-v1.12.0.zip) · [安装](#安装) · [试跑选址案例](#试跑选址案例) · [算法索引](references/algorithm-implementations.md) · [E 题原图](#论文配图与案例) · [论文模板](#论文模板与自查) · [更新记录](CHANGELOG.md)**

## 从赛题到论文

| 阶段 | 我会先问什么 | 资料与工具 |
| --- | --- | --- |
| 审题选题 | 每问求什么，数据够不够？ | [题型判断](references/model-library.md)和[拆题提示词](references/prompt-templates.md) |
| 建模选型 | 先做哪个基线？改进要验证什么？ | [候选模型与基线](references/model-implementations.md)、[改进方法](references/innovation-playbook.md) |
| 编程求解 | 能否用小算例核对程序？ | [Python 实现](examples/algorithms/)、[算法步骤与复杂度](references/algorithm-details.md) |
| 检验绘图 | 换样本或改参数后，结论还成立吗？ | [灵敏度分析](examples/algorithms/sensitivity.py)、[选图和图注](references/figure-workflow.md) |
| 写作排版 | 摘要中每个结论的依据在哪里？ | [论文结构](references/paper-structure.md)、[摘要模板](assets/abstract-template.md)、[评阅标准](references/scoring-rubric.md) |
| 提交自查 | 哪些地方还需要人工复核？ | [赛事规则](references/contests.md)、[草稿自检](scripts/check_paper.py)、[提交清单](references/checklists.md) |

## 安装

如果你的助手支持 Agent Skills 并能访问 GitHub，可以直接把这段话发给它。

> 请阅读 <https://raw.githubusercontent.com/anticipate218/math-modeling-skill/main/INSTALL.md>，把 `math-modeling-skill` 安装到当前助手的技能目录。装好后告诉我安装路径、版本和校验结果。

也可以从 [Releases](https://github.com/anticipate218/math-modeling-skill/releases/latest) 下载 `math-modeling-skill-v*.zip`，解压后将整个 `math-modeling-skill/` 放入助手的技能目录。检查路径为 `<技能根>/math-modeling-skill/SKILL.md`。完整包已包含绘图功能，只需要配图时可选 [独立绘图包](https://github.com/anticipate218/math-modeling-skill/releases/download/v1.12.0/modeling-figures-v1.12.0.zip)。

<details>
<summary>本地安装、更新与运行环境</summary>

以下命令在完整包或仓库根目录执行。只想看示例时，可以直接运行 `python examples/modeling_patterns.py`，仅需 Python 3.9+。

```bash
python scripts/validate_skill.py . --strict
python scripts/install_skill.py --list-targets
```

根据助手选择一条安装命令。安装器默认保留已有版本，更新前请先备份本地改动。目标目录和更新参数见 [INSTALL.md](INSTALL.md)。

| 使用环境 | 安装到用户目录 |
| --- | --- |
| Claude Code | `python scripts/install_skill.py --target claude-user` |
| 使用 `~/.agents/skills` 的助手 | `python scripts/install_skill.py --target agents-user` |
| DSH | `python scripts/install_skill.py --target dsh-user` |

| 用途 | 本地依赖 |
| --- | --- |
| 安装、校验、检查 Markdown / TXT / LaTeX 草稿 | Python 3.9+ 标准库，读取 PDF 另需 `pypdf` |
| 运行算法模块和数值诊断 | NumPy |
| 绘图、拼版 | NumPy、Matplotlib 3.6+、Pillow 9.1+、中文字体 |
| 编译模板 | TeX Live 或 MiKTeX，按模板选 XeLaTeX 或 pdfLaTeX |

</details>

## 试跑选址案例

下面是一道虚构的社区服务站选址题。你可以把任务和表格一起发给助手，也可以直接运行示例代码。

> 用 math-modeling-skill 帮我从三个候选点中选一个建服务站。先判断指标方向，按表格列顺序给三个指标分配 40%、40%、20% 的权重，再用 TOPSIS 排序。请检验第一名对权重变化是否敏感，给出代码，并写清推荐条件。

| 候选点 | 月租金（万元） | 平均到达时间（分钟） | 覆盖人口（千人） |
| :---: | ---: | ---: | ---: |
| A | 8 | 13 | 16 |
| B | 10 | 10 | 20 |
| C | 12 | 8 | 21 |

A 的租金最低，C 的平均到达时间最短、覆盖人口最多。假设三个点都满足预算和服务半径要求，我会把租金和时间当作成本型指标，把覆盖人口当作效益型指标。

<details>
<summary>展开运行 Python 示例，复现排序与 2,000 次权重扰动</summary>

在仓库根目录启动 Python，安装 NumPy 后执行下列代码。[这里的 TOPSIS 实现](examples/algorithms/evaluation.py)先将成本型指标按“列最大值减原值”转成正向指标，再做向量归一化。每次扰动给三个权重分别乘以独立的均匀随机系数，范围为 0.8 到 1.2，随后重新归一化。

```python
from examples.algorithms.evaluation import topsis_rank_sensitivity

result = topsis_rank_sensitivity(
    [[8, 13, 16], [10, 10, 20], [12, 8, 21]],
    weights=[0.4, 0.4, 0.2],
    benefit=[False, False, True],
    delta=0.2, n_samples=2000, seed=42,
)
print(result["base_closeness"].round(4))       # A、B、C 的贴近度
print((result["rank_matrix"] == 1).sum(axis=0))  # 各点排第一的次数
```

</details>

**在这组权重下，我推荐 B。** 它的贴近度为 0.5483，高于 A 的 0.5096 和 C 的 0.4904。在 2,000 次权重扰动中，B 有 1,478 次排第一（73.9%），其余 442 次是 A、80 次是 C。

但如果月租金上限是 9 万元呢？这时 B 和 C 都超预算，只有 A 可行。所以我会先把硬约束写进模型，再对可行方案排序。

## 算法与结果检验

我在 [17 个算法模块](examples/algorithms/) 中整理了 **260 个公开函数**，用于理解方法、验证小算例和建立对照。处理大规模问题时，先查[复杂度与求解工具](references/algorithm-implementations.md)，再决定是否换用专用求解器。

| 要解决的问题 | 可以从哪里开始 | 怎样检验 |
| --- | --- | --- |
| 预测下一期销量 | [移动平均、指数平滑](examples/algorithms/forecasting.py)、[ARIMA](examples/algorithms/timeseries.py) | 按时间滚动回测，与上一期值比较，检查残差 |
| 在成本与时效间取舍 | [规划与选址](examples/algorithms/optimization.py)、[Pareto 前沿](examples/algorithms/multiobjective.py) | 回代约束，核对解是否可行，再比较相同预算下的结果 |
| 评价方案或分析风险 | [AHP、熵权、TOPSIS](examples/algorithms/evaluation.py)、[灵敏度分析](examples/algorithms/sensitivity.py) | 改变权重或参数，报告结论在哪些条件下改变 |
| 解释系统如何演化 | [微分方程](examples/algorithms/differential.py)、[随机过程与仿真](examples/algorithms/stochastic.py) | 检查初值、极限情况、步长和随机误差 |

如果需要引入外部代码，我会先查[模型库来源与许可](references/github-resources.md)。要验证仓库自带的实现，可以运行 `python examples/run_algorithms.py`，将各模块的自测结果与[数值基准](examples/algorithms_golden.json)比对。

## 论文配图与案例

### 华为杯 2026 E 题 · 缺失哪些信息最影响情感识别？

我从这道多模态情感识别题中挑了六张原图，把预测误差、消融实验和模态归因放在一起看。点击图片能放大，也可以打开对应的 PDF 查看细节。

**同样缺失 30%，结果差多少？**　[查看原版 PDF](assets/cases/hwcup-2026-e/q2_grid_models.pdf)

[![测试集四模型对比。左列是输入掩码，中间是预测与真实强度的联合分布，右列是六项指标。](assets/cases/hwcup-2026-e/q2_grid_models.png)](assets/cases/hwcup-2026-e/q2_grid_models.png)

沿着 ORCA-Net 这一列看，727 条测试样本的平均绝对误差（MAE）在输入完整时为 **0.577**，语音和视觉各缺失 30% 时为 **0.579**。当文本也缺失 30% 时，误差升至 **0.664**。横向对比四个模型时，红框放大了中性区域，蓝框展示三分类混淆矩阵。

**缺失率升高时，哪些组件更重要？**　[查看原版 PDF](assets/cases/hwcup-2026-e/q2_grid_ablation.pdf)

[![测试集消融实验。四种模型配置在完整输入和三模态各缺失 10%、20%、30% 时的预测分布与指标。](assets/cases/hwcup-2026-e/q2_grid_ablation.png)](assets/cases/hwcup-2026-e/q2_grid_ablation.png)

我比较了四种配置，分别是只用文本、去掉缺失增强、把零膨胀头换成回归头，以及完整模型。每组上排看预测值偏离对角线的程度，下排看四个指标的相对表现。圆环由内向外依次对应这四种配置，弧长只适合在同一缺失条件、同一指标内比较。

**模型主要依赖哪种信息？**　[查看原版 PDF](assets/cases/hwcup-2026-e/q3_modality.pdf)

[![验证集模态贡献。按文本份额排序的堆叠图、分组箱线图、Möbius 交互分解、证据集中度和小提琴图。](assets/cases/hwcup-2026-e/q3_modality.png)](assets/cases/hwcup-2026-e/q3_modality.png)

图 (a)–(d) 汇总了 728 条验证样本。按每条样本的 Shapley 绝对值占比计算，文本、语音和视觉的平均贡献份额分别为 **73.3%、8.4% 和 18.3%**。这说明贡献有多大，不能据此判断情感的正负。我再从中分层抽取 240 条，用图 (e)–(g) 展示关键证据集中在哪些片段。

<details>
<summary>解释检验 · 删掉模型最看重的片段，预测会怎样变化？</summary>

我从验证集中分层抽取 240 条样本，按重要性排序做两组实验。图 (a) 从完整输入依次删除片段，观察原预测类别的对数几率下降了多少。图 (b) 从空输入逐步加回片段，看分数能恢复多少。

[![层次 Owen 值等方法的删除与插入曲线、最小充分证据集及级联参数随机化](assets/cases/hwcup-2026-e/q3_faith.png)](assets/cases/hwcup-2026-e/q3_faith.png)

图 (e) 展示了我用 40 条样本做的参数随机化检验。仅重置输出头后，解释排序与原排序的 Spearman 相关系数就降至 0.04。[查看原版 PDF](assets/cases/hwcup-2026-e/q3_faith.pdf)

</details>

<details>
<summary>两项灵敏度实验 · 缺失率曲线与时间对齐误差</summary>

**哪些模态对随机遮挡更敏感？**　[查看原版 PDF](assets/cases/hwcup-2026-e/q2_dose.pdf)

[![六种模态组合在 0 到 90% 随机缺失率下的 MAE 曲线](assets/cases/hwcup-2026-e/q2_dose.png)](assets/cases/hwcup-2026-e/q2_dose.png)

我为每个模型固定一个训练检查点。验证集上每个非零缺失率都做三次随机遮罩，曲线表示平均误差，阴影表示均值 ± 1 个样本标准差。各小图的纵轴范围不同，跨图比较时要看刻度。

**词边界移动 50 毫秒，特征会变多少？**　[查看原版 PDF](assets/cases/hwcup-2026-e/q1_perturb.pdf)

[![词边界平移 25 至 200 毫秒时，最近帧与区间投影两种对齐方式的特征变化](assets/cases/hwcup-2026-e/q1_perturb.png)](assets/cases/hwcup-2026-e/q1_perturb.png)

我把词边界平移相同的时长，比较最近帧和区间投影两种对齐方法。平移 50 毫秒时，区间投影的语音和视觉特征变化量分别为最近帧方法的 29% 和 57%。这张图的阴影是样本间的四分位区间。

</details>

### 如何复用这些画法

上面六张是我的实验原图。要换成自己的数据，可以从[验证集汇总表和复现步骤](references/missing-modalities.md)开始。脚本会重画[缺失率、连续块热图和消融组图](assets/missing-modalities/missing-modalities.png)，保留误差差值的正负号。原图里的逐样本预测与归因结果需要另行计算。

[绘图指南](references/figure-workflow.md) · [16 张通用合成图](assets/gallery/README.md) · [缺失实验 CSV](assets/missing-modalities/robustness.csv) · [消融 CSV](assets/missing-modalities/comparison.csv) · [贡献与校准的数学原理](references/modality-diagnostics.md)

<details>
<summary>运行绘图、拼版与诊断脚本</summary>

```bash
python scripts/make_figures.py --only optimization --pdf --out build/figures
python scripts/compose_figures.py build/figures/optimization_pareto.png build/figures/optimization_convergence.png --cols 2 --out build/optimization.png
python scripts/plot_missing.py --pdf --diagnostics --out build/missing
```

第一条命令生成优化类样图，第二条把两张 PNG 等比拼版。最后一条重画验证集组图，另用合成数据演示模态贡献、交互、可靠性曲线与表征相似性。方法和出处见[诊断说明](references/modality-diagnostics.md)。

</details>

## 论文模板与自查

我准备了 **3 套轻量模板**和 **4 套完整文档类模板**。想先搭章节，可以用[轻量模板](assets/latex/README.md)。要调整封面、标题和页码，可以从下表下载完整工程。

| 赛事 | 完整模板与示例 | 编译入口 |
| --- | --- | --- |
| 国赛 CUMCM | [说明](assets/latex/full/cumcm/) · [下载 ZIP](https://github.com/anticipate218/math-modeling-skill/releases/latest/download/cumcm-template.zip) | XeLaTeX · `example.tex` |
| 华为杯 2026 | [按当年附件 3 制作](assets/latex/full/hwcup2026/) · [下载 ZIP](https://github.com/anticipate218/math-modeling-skill/releases/latest/download/hwcup2026-template.zip) | XeLaTeX · `main.tex` |
| 华为杯通用版 | [说明](assets/latex/full/gmcm/) · [下载 ZIP](https://github.com/anticipate218/math-modeling-skill/releases/latest/download/gmcm-template.zip) | XeLaTeX · `MathModel.tex` |
| 美赛 MCM/ICM | [说明](assets/latex/full/mcm/) · [下载 ZIP](https://github.com/anticipate218/math-modeling-skill/releases/latest/download/mcm-template.zip) | pdfLaTeX · `mcmthesis-demo.tex` |

下面以国赛为例。`--contest` 可选 `cumcm`、`yjs` 或 `mcm`。前两条命令分别生成 Markdown 骨架和轻量 LaTeX 工程。已有草稿时，只需运行最后一条命令并换成自己的文件名。

```bash
python scripts/check_paper.py --init --contest cumcm -o draft.md
python scripts/download_templates.py --contest cumcm --out paper
python scripts/check_paper.py draft.md --contest cumcm
```

自检脚本按 `FAIL / WARN / INFO` 列出章节、编号、引用和疑似身份信息等问题。**零报错不代表可以直接提交。** 我还会对照[提交清单](references/checklists.md)逐项核实模型结果、最终 PDF 和支撑材料，并按真实使用情况改写骨架中的 AI 声明。

## 维护与许可

我用这个项目做备赛训练和赛后复盘。查阅历届论文时，可以从[论文与官方资料索引](references/paper-examples.md)开始。项目与各赛事组委会无隶属关系，AI 使用、披露和提交要求请以当届官方文件为准。

[贡献指南](CONTRIBUTING.md) · [行为与触发评测](evals/README.md) · [自动化检查](.github/workflows/ci.yml) · [引用方式](CITATION.cff) · [MIT 许可](LICENSE) © 2026 anticipate218

第三方模板、商业字体和官方素材的授权范围见[来源与许可](assets/latex/full/THIRD-PARTY.md)。v1.12.0 的完整技能包和研赛通用模板 ZIP 均省略了五个商业字体文件，可使用模板的字体回落设置。

*An Agent Skill for CUMCM, the Huawei Cup and MCM/ICM. It connects problem analysis and model selection with runnable Python examples, validation, visualization, LaTeX templates and pre-submission checks.*
