---
name: modeling-figures
description: 为数学建模论文、竞赛复盘和实验报告选图、作图、拼版和核对图注。适用于从表格、实验记录或已有图件制作论文图，比较算法、误差与不确定性，或绘制缺模态和消融组图。
license: MIT
metadata:
  author: anticipate218
  version: "1.12.0"
  language: zh-CN
---

# 我的数学建模绘图流程

我先用一句话写清图要支持的判断，再沿着下面的步骤处理用户给的表、代码和已有图件。只请求影响判断且材料里找不到的信息。

1. 先核对数据来源、独立样本单位、训练与测试划分、指标方向和缺失值。批量图片先做缩略总览，识别重复导出，筛掉不宜公开的人脸、身份信息和原始记录。用户已有图例和字号规范时优先沿用。
2. 按 [八类问题的绘图指南](references/figure-workflow.md) 选图。模型对比先统一预算、时间轴和基线。少量重复画原始点。先确认误差线表示什么，再生成图注。只有均值时不推算置信区间。
3. 如需样式参考，查 [16 张通用图](assets/gallery/README.md)。运行 `python scripts/make_figures.py --only pareto --pdf --out build/figures` 可重画 Pareto 范例。示例为合成数据。处理真实项目时，用用户数据重新计算指标，更新坐标、标题与结论，保留改好的脚本。
4. 对缺失率曲线、连续遮挡和消融，查 [CSV 格式与实测例子](references/missing-modalities.md)。自己的数据用 `python scripts/plot_missing.py --input runs.csv --focus Fusion --label "验证集" --out build/report --pdf`，按实际模型名和数据划分替换参数。合并已生成的图片时先看 [拼图工具说明](references/figure-workflow.md)，用 `scripts/compose_figures.py` 等比排版。
5. 需要模态贡献、交互、概率校准或表征相似性时，按[诊断方法](references/modality-diagnostics.md)检查输入是否充分，再调用 `examples/modality_diagnostics.py`。`python scripts/plot_missing.py --diagnostics --out build/demo` 会生成验证集范例及单独标注的合成诊断图。
6. 交付前以最终宽度和灰度查看图，检查标注、字形、图例、负值与裁切。逐个核对基线、极值和一个反例。给出图、图注、来源、脚本和重画命令，区分实测、合成和仅作版式展示的内容。

我在技能根目录运行命令。计算用 Python 3.9+ 和 NumPy，绘图还需要 Matplotlib 3.6+、Pillow 9.1+ 和中文字体。`python scripts/check_palette.py --quiet` 检查通用图库的配色。没有实验数据时只交付明确标明的示意图或绘图方案。
