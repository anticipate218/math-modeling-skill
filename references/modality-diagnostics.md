# 我怎样区分模态贡献、概率校准和表征相似性

一张缺失率曲线能告诉我模型在什么条件下容易出错。要判断几个输入是否互补，或者模型报出的 90% 是否可信，我还需要不同的实验。这里我用**同一批合成样本**演示这三个问题，和[华为杯 E 题的实测结果](missing-modalities.md)分开。

![合成数据的 Shapley、Möbius、可靠性曲线与线性 CKA](../assets/missing-modalities/diagnostics.png)

```bash
python examples/modality_diagnostics.py --self-test
python examples/modality_diagnostics.py
python scripts/plot_missing.py --diagnostics --pdf
```

我用固定种子 1729 生成 1,200 个三分类样本。三路输入都来自同一个潜变量，加上强度不同的噪声。每个保留模态贡献一项加权得分，求和后取 softmax。遮挡时对应项置零，空联盟给出均匀概率。`synthetic-calibration.csv` 存下每个联盟的分箱统计和分数。这里的字母表示**保留**的模态，在缺失率曲线里字母表示**遮挡**的模态。

## a 和 b ｜哪些模态提供了额外信息

我先固定同一批样本和评估规则，给所有保留集合 $S$ 定义越大越好的效用 $v(S)$，比如负 Brier 分数或负 MAE。三种模态有八个联盟。我用整数的最低三位依次表示 T、A、V。若没有空联盟或只测了几个缺失率，精确分解所需的信息就不够。部分帧随机缺失也不能直接当成整路移除。

$$
d(S)=\sum_{U\subseteq S}(-1)^{|S|-|U|}v(U),\qquad
\phi_i=\sum_{S\ni i}\frac{d(S)}{|S|}.
$$

我用子集 Möbius 反演提取交互项，再将每项在参与者间平分，得到精确 Shapley 值。$d(TA)=v(TA)-v(T)-v(A)+v(\varnothing)$，正值表示相对这个加性基准有额外收益。改了遮挡基准、重训策略或效用，交互的符号也可能变。它不直接证明因果。$m$ 个模态需要 $2^m$ 个效用，转换耗时 $O(m2^m)$、空间 $O(2^m)$。大规模问题可以抽样排列并报告 Monte Carlo 误差。

```python
from examples.modality_diagnostics import coalition_effects, reliability, linear_cka
import numpy as np

# 手算效用，次序为 ∅, T, A, TA, V, TV, AV, TAV
v = [1, 3, 2, 6, 0, 2, 1, 10]
phi, d = coalition_effects(v)
np.testing.assert_allclose(phi, [14/3, 11/3, 2/3])
np.testing.assert_allclose(phi.sum(), v[-1] - v[0])
np.testing.assert_allclose(d[[3, 5, 6, 7]], [2, 0, 0, 5])
```

对局部解释，我保留正负号，以零为中心画横条。若另画绝对值份额 $|\phi_i|/\sum_j|\phi_j|$，我注明方向已经丢失，分母为零时报未定义。第三问的片段分析还涉及 Owen 值，即先排列模态组，再在每组内部排列片段。组内随机顺序和组间随机顺序都要平均。这里给出的函数只实现模态级精确分解。

## c ｜模型给出的置信度可靠吗

我把最高预测概率记作 $p_i$，按十个等宽区间分箱，首箱包含 0，其余左开右闭。横轴是箱内平均置信度，纵轴是该箱预测正确的比例。在对角线下方，模型对该箱的预测偏自信。空箱留空。若实际类别由阈值规则而非最大概率确定，我会另外报告该决策规则的结果，避免混用两种准确率。

$$
\mathrm{ECE}=\sum_{b:n_b>0}\frac{n_b}{n}|\mathrm{acc}_b-\overline p_b|,\qquad
\mathrm{BS}=\frac1n\sum_i\sum_k(p_{ik}-\mathbf{1}\{y_i=k\})^2 .
$$

`reliability(y_true, probabilities, n_bins=10)` 需要从 0 开始的整数标签和每行和为 1 的概率矩阵。最大概率并列时取第一列匹配项。多分类 Brier 在这里不除以类别数，取值在 0 到 2 之间。只比较最高置信度的 ECE 会受箱宽影响，Brier 还看其余类别分到的概率。图中 AV 的 ECE 约为 0.043，比 TAV 的 0.150 小，但 Brier 约为 0.585，比 TAV 的 0.580 大。AV 最右端的点只有 4 个样本，读这个点时我会把分母一起报出来。

## d ｜两组特征的结构相近吗

我按同一样本顺序对齐 $X,Y$，分别逐列中心化，再计算

$$
\mathrm{CKA}(X,Y)=
\frac{\lVert X^\top Y\rVert_F^2}
{\lVert X^\top X\rVert_F\,\lVert Y^\top Y\rVert_F}.
$$

`linear_cka(x, y)` 允许不同列数。行对应关系要先按样本键核对，全部样本表征相同会导致分母为零。这个有偏估计对正交变换和非零整体缩放不敏感，高维小样本时可能偏高。我会用乱序行作为参照，并结合遮挡后的损失判断是否有增量价值。高相似度本身不足以支持删除某一路输入。

## 我怎样检验时序解释

我固定原预测类别的得分 $f$、替换基线和每次改动的片段数，分别从完整输入删除、从空输入插回片段。删除图如果画剩余分数，下降快说明优先移掉的证据影响大。如果画分数下降量，方向相反。对等步长的 $K$ 次删除，我用 $\mathrm{AOPC}=K^{-1}\sum_{k=1}^{K}[f(x)-f(x_{-1:k})]$，这里不把第零步计入分母。插入图画相对空输入的恢复量。两条曲线都和多次随机顺序对照，并检查替换后的输入是否已经严重偏离训练分布。这个评估需要模型前向推理，无法从 MAE 汇总表恢复。

## 我查阅的方法来源

- [Shapley，A Value for n-Person Games](https://doi.org/10.1515/9781400881970-018)，联盟边际贡献。
- [Rota，On the Foundations of Combinatorial Theory I](https://doi.org/10.1007/BF00531932)，偏序集上的 Möbius 反演。
- [Owen，Values of Games with a Priori Unions](https://doi.org/10.1007/978-3-642-45494-3_7)，组结构下的分配。
- [Guo 等，On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)，可靠性图与 ECE。
- [Brier，Verification of Forecasts Expressed in Terms of Probability](https://doi.org/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2)，概率预测评分。
- [Kornblith 等，Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a.html)，表征相似性。
- [Petsiuk 等，RISE](https://arxiv.org/abs/1806.07421)，删除与插入检验。文中针对图像，移到时序时我会重新定义片段、排序和替换方式。
