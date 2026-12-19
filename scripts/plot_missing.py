"""缺模态实验的数值汇总与组图。输入说明见 references/missing-modalities.md。"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1] / "assets" / "missing-modalities"
GROUPS = ("T", "AV", "TAV")
ALL_GROUPS = ("T", "A", "V", "TA", "TV", "AV", "TAV")


def mean_excess(q, mae):
    """对给定网格上的有符号 MAE 增量作分段线性积分，再除以区间宽度。"""
    q, mae = np.asarray(q, float), np.asarray(mae, float)
    if (q.ndim != 1 or q.shape != mae.shape or q.size < 2 or q[0] != 0
            or q[-1] > 1 or not np.isfinite(q).all() or np.any(np.diff(q) <= 0)
            or not np.isfinite(mae).all() or np.any(mae < 0)):
        raise ValueError("q 必须从 0 严格递增至不超过 1，且与非负有限的 MAE 一一对应")
    loss = mae - mae[0]
    return float(np.dot(np.diff(q), (loss[1:] + loss[:-1]) / 2) / q[-1])


def block_bounds(center, length):
    """返回连续区间的实际起止位置，超界时平移，保持长度。"""
    if not (0 <= center <= 1 and 0 < length <= 1):
        raise ValueError("中心应在 [0,1] 内，长度应在 (0,1] 内")
    start = max(0., min(center - length / 2, 1 - length))
    return start, start + length


def _rows(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(fields.split()) <= set(reader.fieldnames or []):
            raise ValueError(f"{path.name} 缺少列，所需列为 {fields}")
        for i, row in enumerate(reader, 2):
            if any(not row[k] or not row[k].strip() for k in fields.split() if k != "center"):
                raise ValueError(f"{path.name} 第 {i} 行有空字段")
            yield i, row


def load_experiment(path, focus=None):
    data = defaultdict(dict)
    baseline = {}
    for i, r in _rows(Path(path), "model pattern missing rate center repeat mae"):
        model, kind, group = r["model"], r["pattern"], r["missing"]
        rate, value = float(r["rate"]), float(r["mae"])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"第 {i} 行 MAE 无效")
        if kind == "complete":
            if model in baseline or rate != 0 or group != "none" or r["center"]:
                raise ValueError(f"第 {i} 行完整输入基线必须唯一，缺失率为 0")
            baseline[model] = value
            continue
        if kind not in ("scatter", "block") or group not in ALL_GROUPS or not 0 < rate <= 1:
            raise ValueError(f"第 {i} 行缺失模式、组合或缺失率无效")
        center = None
        if kind == "block":
            if not r["center"]:
                raise ValueError(f"第 {i} 行缺少块中心")
            center = float(r["center"])
            block_bounds(center, rate)
        elif r["center"]:
            raise ValueError("散点缺失不能指定块中心")
        key = (model, kind, group, rate, center)
        if r["repeat"] in data[key]:
            raise ValueError(f"第 {i} 行重复记录 {key}")
        data[key][r["repeat"]] = value

    focus = focus or next(iter(baseline), None)
    if (len(baseline) != 2 or focus not in baseline
            or any(k[0] not in baseline for k in data)):
        raise ValueError("需要两个模型各自的完整输入 MAE，--focus 指定其中一个模型")
    models = [focus, next(m for m in baseline if m != focus)]
    curves = {}
    for model in models:
        for g in ALL_GROUPS:
            points = sorted((k[3], list(v.values())) for k, v in data.items()
                            if k[:3] == (model, "scatter", g))
            if not points:
                if g in GROUPS:
                    raise ValueError(f"缺少 {model} 的 {g} 散点实验")
                continue
            q = np.array([0.] + [r for r, _ in points])
            means = np.array([baseline[model]] + [np.mean(a) for _, a in points])
            sd = np.array([0.] + [np.std(a, ddof=1) if len(a) > 1 else np.nan
                                  for _, a in points])
            if g in GROUPS and curves and not np.array_equal(q, curves[focus, "T"][0]):
                raise ValueError("主图的三个组合与两个模型必须共用相同的缺失率网格")
            curves[model, g] = q, means, sd, [len(a) for _, a in points]

    blocks = {k[2:]: np.mean(list(v.values())) - baseline[focus]
              for k, v in data.items() if k[:2] == (focus, "block") and k[2] in GROUPS}
    lengths = sorted({k[1] for k in blocks}, reverse=True)
    centers = sorted({k[2] for k in blocks})
    if not blocks or len(blocks) != len(GROUPS) * len(lengths) * len(centers):
        raise ValueError("主模型的 T、AV、TAV 连续块实验须覆盖相同的完整网格，缺值不能补零")
    heat = np.array([[[blocks[g, r, c] for c in centers] for r in lengths] for g in GROUPS])
    return models, curves, lengths, centers, heat


def read_scores(path):
    scores = defaultdict(dict)
    for i, r in _rows(Path(path), "variant seed complete AV TAV"):
        name, seed = r["variant"], r["seed"]
        vals = [float(r[k]) for k in ("complete", "AV", "TAV")]
        if seed in scores[name] or not np.isfinite(vals).all():
            raise ValueError(f"第 {i} 行种子重复或分数无效")
        scores[name][seed] = vals
    if not scores:
        raise ValueError("对比表为空")
    return {k: np.array(list(v.values())) for k, v in scores.items()}


def write_summary(path, curves):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "missing", "max_rate", "mae_0", "mae_end", "mean_excess"])
        for (m, g), (q, y, _, _) in curves.items():
            w.writerow([m, g, q[-1], y[0], round(y[-1], 8), round(mean_excess(q, y), 8)])


def self_test():
    close = np.testing.assert_allclose
    close(mean_excess([0, .2, .8], [1, 1.2, 1.8]), .4)
    close(mean_excess([0, .4], [.5, .3]), -.1)
    close(block_bounds(.1, .7), (0., .7))
    close(block_bounds(.9, .7), (.3, 1.))
    for rates in ([.1, .3], [0, 0], [0, np.nan], [0, 1.2]):
        with np.testing.assert_raises(ValueError):
            mean_excess(rates, [.1, .2])
    models, curves, _, _, heat = load_experiment(EXAMPLE / "robustness.csv")
    np.testing.assert_equal(heat.shape, (3, 5, 5))
    np.testing.assert_equal((heat[1] < 0).sum(), 10)
    close(heat[1, 0, 2], -.00293256, atol=1e-8)
    close(curves[models[0], "T"][1][-1], .76782, atol=1e-5)
    close(read_scores(EXAMPLE / "comparison.csv")["ORCA-Net"][:, 2].mean(), .62898, atol=1e-5)
    print("PASS  rate integral / block bounds / signed heatmaps / seed aggregation")


INK, MUTED, WINE, TEAL = "#172D40", "#4B6071", "#8A1634", "#007678"
GRID = "#DCE3E7"


def setup():
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                            "PingFang SC", "Source Han Sans SC", "SimHei",
                            "Noto Sans CJK JP", "WenQuanYi Zen Hei") if s in fonts), None)
    if not cjk:
        raise ValueError("绘图需要中文字体，例如 Noto Sans CJK SC。可用 --summary-only 仅计算")
    mpl.rcParams.update({
        "font.family": ["DejaVu Sans", cjk], "font.size": 11, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
        "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
        "savefig.facecolor": "white",
    })
    return plt


def _line(fig, y):
    from matplotlib.lines import Line2D
    fig.add_artist(Line2D([.043, .957], [y, y], color=GRID,
                         transform=fig.transFigure, lw=1))


def _section(fig, y, number, title, note):
    fig.text(.043, y, number, color=WINE, fontsize=15, weight="bold", va="center")
    fig.text(.089, y, title, fontsize=15, weight="bold", va="center")
    fig.text(.957, y, note, ha="right", fontsize=10.5, color=MUTED, va="center")


def _save(fig, out, stem, dpi, pdf):
    fig.savefig(out / (stem + ".png"), dpi=dpi)
    if pdf:
        fig.savefig(out / (stem + ".pdf"), metadata={"CreationDate": None})


def _cell(v):
    if v == 0:
        return "0"
    if abs(v) < .005:
        return f"{v:+.1e}"
    return format(v, ".2f" if abs(v) < 10 else ".1f").replace("-", "−")


def render(experiment, scores, out, dpi, pdf, label):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import MaxNLocator, PercentFormatter
    from matplotlib.lines import Line2D

    plt = setup()
    models, curves, lengths, centers, heat = experiment
    if max(len(centers), len(lengths)) > 6:
        raise ValueError("组图每轴最多 6 档，更多档位请分图或用 --summary-only")
    height = 13.1 if scores else 9.6
    fig = plt.figure(figsize=(12, height))
    # 用物理尺寸布局，关闭最后一行时保持其它面板的尺寸。
    def pos(top):
        return 1 - top / height

    def panel(col, top, h, left=1.16, w=3.06, stride=3.62):
        return fig.add_axes([(left + col * stride) / 12, pos(top+h), w / 12, h / height])

    fig.text(.043, pos(.42), "缺模态下的预测误差", weight="bold", fontsize=25, va="center")
    fig.text(.957, pos(.40), label, ha="right", color=TEAL, fontsize=12, weight="bold")
    fig.text(.957, pos(.69), "T  文本      A  语音      V  视觉", ha="right", color=MUTED)
    fig.text(.043, pos(.78), "每列标出被遮挡的模态。完整输入是各模型自己的基准。", color=MUTED)
    _line(fig, pos(1.00))
    sizes = [n for (_, g), v in curves.items() if g in GROUPS for n in v[3]]
    repeats = str(min(sizes)) if min(sizes) == max(sizes) else f"{min(sizes)}–{max(sizes)}"
    sd_note = f"非零缺失率下每点 {repeats} 次遮罩" + ("，阴影为 ±1 SD" if max(sizes) > 1 else "")
    _section(fig, pos(1.31), "01", "随机缺失率与平均绝对误差", sd_note)
    styles = [(WINE, "o", "-"), ("#526A85", "s", "--")]
    handles = [Line2D([], [], color=c, lw=2, marker=m, ls=l, label=name)
               for name, (c, m, l) in zip(models, styles)]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.52, pos(1.72)),
               ncol=2, frameon=False, columnspacing=3)
    bounds = np.concatenate([v[1] + sign * np.nan_to_num(v[2])
                             for (_, g), v in curves.items() if g in GROUPS
                             for sign in (-1, 1)])
    pad = max(.001, np.ptp(bounds) * .085)
    labels = ["文本   T", "语音与视觉   AV", "三模态   TAV"]
    for j, g in enumerate(GROUPS):
        ax = panel(j, 2.29, 1.92)
        ax.set_title(labels[j], color=INK, fontsize=13, weight="bold", pad=10)
        for model, (color, mk, ls) in zip(models, styles):
            q, y, sd, _ = curves[model, g]
            ax.fill_between(q, y-sd, y+sd, color=color, lw=0, alpha=.17)
            ax.plot(q, y, marker=mk, color=color, lw=2.0, ms=5.5, mec="white", mew=.6, ls=ls)
        ax.set_ylim(bounds.min() - pad, bounds.max() + pad)
        ax.grid(axis="y", color=GRID, lw=.8, ls="--")
        ax.set_xticks(np.linspace(0, q[-1], 4))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=None))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if j == 0:
            ax.set_ylabel("MAE", weight="bold")
        else:
            ax.tick_params(labelleft=False)
    fig.text(.523, pos(4.72), "散点缺失率  q", color=MUTED, ha="center")
    _line(fig, pos(4.96))
    _section(fig, pos(5.28), "02", "连续遮挡的位置与时长",
             f"{models[0]}    ·    (遮挡 MAE − 完整 MAE) × 1 000")
    values = heat * 1000
    bound = float(np.max(abs(values))) or 1.
    # 共用带符号平方根色阶，照顾接近零的小量，格内始终是变换前的值。
    scale = Normalize(-1, 1)
    cmap = LinearSegmentedColormap.from_list("signed", ["#005A68", "#57ADAF",
                                              "#FAFAF7", "#E9978A", "#80102D"], N=257)
    for j, matrix in enumerate(values):
        ax = panel(j, 5.96, 2.15)
        ax.set_title(labels[j], color=INK, fontsize=13, weight="bold", pad=10)
        colors = cmap(scale(np.sign(matrix) * np.sqrt(abs(matrix) / bound)))
        from matplotlib.patches import Rectangle
        for (i, k), v in np.ndenumerate(matrix):
            c = colors[i, k]
            ax.add_patch(Rectangle((k-.5, i-.5), 1, 1, facecolor=c, edgecolor="white", lw=1))
            fg = "white" if np.dot(c[:3], [.2126, .7152, .0722]) < .53 else INK
            ax.text(k, i, _cell(v), color=fg, ha="center", va="center", fontsize=10)
        ax.set(xlim=(-.5, len(centers)-.5), ylim=(len(lengths)-.5, -.5))
        ax.set_xticks(range(len(centers)), [f"{c*100:g}%" for c in centers])
        ax.set_yticks(range(len(lengths)), [f"{r*100:g}%" for r in lengths])
        if j == 0:
            ax.set_ylabel("块长占比")
        else:
            ax.tick_params(labelleft=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.525, pos(8.63), "设定的块中心位置  c", color=MUTED, ha="center")
    fig.text(.044, pos(9.04), "负值表示误差下降，正值表示上升。三图共用平方根色阶，边界处平移整块。",
             fontsize=10.5, color=MUTED)
    bar = fig.add_axes([.704, pos(9.0), .235, .095 / height])
    bar.imshow(np.linspace(-1, 1, 257)[None], cmap=cmap, norm=scale, aspect="auto")
    bar.set_xticks([0, 64, 128, 192, 256],
                   [f"{x * abs(x) * bound:.3g}" for x in (-1, -.5, 0, .5, 1)])
    bar.tick_params(labelsize=9.5, pad=3)
    bar.set_yticks([])
    for s in bar.spines.values():
        s.set_visible(False)
    if scores:
        _line(fig, pos(9.49))
        _section(fig, pos(9.80), "03", "模型对比与消融", "小圆点为单个种子，菱形为均值，横线为 ±1 SD")
        names = list(scores)
        if len(names) > 9:
            raise ValueError("每次最多展示 9 个变体，请分图")
        rows = np.concatenate(list(scores.values()))
        space = max(.001, np.ptp(rows) * .16)
        for j, title in enumerate(("完整输入", "语音与视觉缺失", "三模态缺失")):
            ax = panel(j, 10.47, 1.88, left=2.25, w=2.77, stride=3.19)
            ax.set_title(title, weight="bold", fontsize=12, pad=8)
            for i, name in enumerate(names):
                vals = scores[name][:, j]
                color = WINE if name == models[0] else TEAL
                if i % 2 == 0:
                    ax.axhspan(i-.5, i+.5, fc="#F2F5F7", ec="none")
                ax.scatter(vals, i + np.linspace(-.17, .17, len(vals)) if len(vals)>1 else [i],
                           s=21, c=color, alpha=.55, edgecolors="none", zorder=3)
                ax.errorbar(vals.mean(), i, xerr=vals.std(ddof=1) if len(vals)>1 else None,
                            color=color, marker="D", ms=5.5, mec="white", mew=.7, lw=1.6,
                            capsize=2.6, zorder=4)
            translated = {"Text only": "仅文本", "No aug": "无缺失增强",
                          "Regression head": "回归头", "Frozen BERT": "冻结 BERT",
                          "Transformer + aug": "Transformer + 增强"}
            ax.set_yticks(range(len(names)), [translated.get(k, k) for k in names])
            ax.set_ylim(len(names)-.5, -.5)
            ax.set_xlim(rows.min()-space, rows.max()+space)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="x", color=GRID, ls="--")
            ax.tick_params(labelleft=j == 0, labelsize=10)
        fig.text(.545, pos(12.87), "综合得分  S    ·    越高越好", ha="center", color=MUTED)
    _save(fig, out, "missing-modalities", dpi, pdf)
    plt.close(fig)


def draw_diagnostics(out, dpi, pdf):
    """同一组合成样本上计算全部联盟、校准曲线与表征对齐。"""
    import sys
    sys.path.insert(0, str(EXAMPLE.parents[1] / "examples"))
    from modality_diagnostics import coalition_effects, linear_cka, reliability
    from matplotlib.ticker import MaxNLocator
    plt = setup()
    rng = np.random.default_rng(1729)
    n = 1200
    latent = rng.normal(size=(n, 3))
    y = (latent + rng.gumbel(size=latent.shape)).argmax(axis=1)
    features = [latent + rng.normal(scale=s, size=latent.shape) for s in (.4, 1.1, 1.5)]
    weights = [.9, .42, .22]
    results = []
    for mask in range(8):
        scores = sum((weights[i] * a for i, a in enumerate(features) if mask & (1 << i)),
                     np.zeros_like(latent))
        ex = np.exp(scores - scores.max(axis=1, keepdims=True))
        results.append(reliability(y, ex / ex.sum(axis=1, keepdims=True), 10))
    phi, delta = coalition_effects([-r["brier"] for r in results])
    with (out / "synthetic-calibration.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["retained", "upper", "count", "confidence", "accuracy", "ece", "brier"])
        for mask, r in enumerate(results):
            name = "".join(m for i, m in enumerate("TAV") if mask & (1 << i)) or "none"
            for i, cnt in enumerate(r["count"]):
                writer.writerow([name, r["edges"][i+1], cnt,
                                 r["confidence"][i] if cnt else "",
                                 r["accuracy"][i] if cnt else "", r["ece"], r["brier"]])
    sim = np.array([[linear_cka(x, z) for z in features] for x in features])
    fig = plt.figure(figsize=(12, 8))
    fig.text(.05, .923, "模态贡献、置信度与表征相似性", fontsize=22, weight="bold")
    fig.text(.95, .927, "合成数据演示    /    n = 1 200", ha="right", color=TEAL, weight="bold")
    _line(fig, .879)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.090, right=.943, top=.792, bottom=.120, hspace=.63, wspace=.29)
    for ax, values, labs, title in [
        (axes[0, 0], phi, ["T", "A", "V"], "a    Shapley 贡献"),
        (axes[0, 1], delta[[3, 5, 6, 7]], ["TA", "TV", "AV", "TAV"], "b    Möbius 交互项"),
    ]:
        ax.set_title(title, loc="left", pad=10, weight="bold", fontsize=13)
        ax.axvline(0, color=MUTED, lw=.8)
        ax.set_yticks(range(len(labs)), labs)
        ax.set_ylim(len(labs)-.5, -.5)
        ax.set_xlim(min(values.min(), 0) - np.ptp(values)*.34,
                    max(values.max(), 0) + np.ptp(values)*.34)
        for i, v in enumerate(values):
            ax.barh(i, v, height=.53, color=WINE if v < 0 else TEAL)
            ax.annotate(f"{v:+.3f}", (v, i), xytext=(5 if v > 0 else -5, 0),
                        textcoords="offset points", ha="left" if v > 0 else "right",
                        va="center", fontsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color=GRID, ls="--")
    fig.text(.52, .476, "效用取 Brier 分数的相反数，正值表示效用增加", ha="center", color=MUTED)
    ax = axes[1, 0]
    ax.set_title("c    可靠性曲线", loc="left", pad=10, weight="bold", fontsize=13)
    ax.plot([.3, 1], [.3, 1], ls="--", color=MUTED, lw=1)
    for mask, c, marker in [(7, TEAL, "o"), (6, WINE, "s")]:
        r = results[mask]
        ax.plot(r["confidence"], r["accuracy"], color=c, marker=marker,
                lw=1.6, label=f"{'TAV' if mask == 7 else 'AV'}   ECE {r['ece']:.3f}")
    ax.set(xlabel="平均最高置信度", ylabel="准确率", xlim=(.3, 1), ylim=(.25, 1.02))
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.grid(color=GRID, ls="--")
    ax = axes[1, 1]
    ax.set_title("d    线性 CKA", loc="left", pad=10, weight="bold", fontsize=13)
    ax.imshow(sim, vmin=0, vmax=1, cmap="BuGn", aspect="auto")
    ax.set_xticks(range(3), list("TAV"))
    ax.set_yticks(range(3), list("TAV"))
    for (i, j), v in np.ndenumerate(sim):
        ax.text(j, i, f"{v:.3f}", color="white" if v > .65 else INK, ha="center", va="center")
    fig.text(.946, .028, "联盟字母表示保留的模态。缺失时将对应的加权输入置零。", ha="right",
             color=MUTED, fontsize=10)
    _save(fig, out, "diagnostics", dpi, pdf)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="替换示例的实验 CSV")
    parser.add_argument("--scores", type=Path, help="可选的多种子对比 CSV")
    parser.add_argument("--focus", help="主模型名称，默认取第一条完整输入的模型")
    parser.add_argument("--label", help="图右上角的数据划分与样本量")
    parser.add_argument("--out", type=Path, default=Path("build/missing"))
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--summary-only", action="store_true", help="只计算，不依赖绘图库")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--diagnostics", action="store_true", help="另画合成数据诊断图")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 72 <= args.dpi <= 600:
        parser.error("dpi 应在 72 到 600 之间")
    if args.scores and not args.input:
        parser.error("使用自己的 --scores 时请同时提供 --input")
    if args.diagnostics and args.summary_only:
        parser.error("--summary-only 与 --diagnostics 不能同时使用")
    try:
        data = load_experiment(args.input or EXAMPLE / "robustness.csv", args.focus)
        scores_path = args.scores if args.input else EXAMPLE / "comparison.csv"
        scores = read_scores(scores_path) if scores_path else None
        label = args.label or ("缺失实验" if args.input else "华为杯 2026   /   E 题     验证集  n = 728")
        args.out.mkdir(exist_ok=True, parents=True)
        write_summary(args.out / "summary.csv", data[1])
        if not args.summary_only:
            render(data, scores, args.out, args.dpi, args.pdf, label)
        if args.diagnostics:
            draw_diagnostics(args.out, args.dpi, args.pdf)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(f"已输出到 {args.out}")


if __name__ == "__main__":
    main()
