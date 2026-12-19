"""缺模态诊断，输入约定与图例见 references/modality-diagnostics.md。

python examples/modality_diagnostics.py              # 手算示例
python examples/modality_diagnostics.py --self-test  # 数值与边界测试
"""
from __future__ import annotations

import argparse
from itertools import permutations

import numpy as np


def _finite(data, ndim, name):
    a = np.asarray(data)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} 必须是非空的 {ndim} 维实数数组")
    a = a.astype(float, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} 含非有限数")
    return a


def coalition_effects(values) -> tuple[np.ndarray, np.ndarray]:
    """返回 (Shapley 值, Möbius 系数)，位为 1 表示保留该模态。

    输入按整数掩码排列，三模态顺序是 ∅, T, A, TA, V, TV, AV, TAV。
    每个子集必须有同一口径的效用。时间 O(m 2^m)，空间 O(2^m)。
    """
    delta = _finite(values, 1, "values").copy()
    size = delta.size
    if size < 2 or size & (size - 1):
        raise ValueError("需要 2^m 个联盟效用，m 至少为 1")
    m = size.bit_length() - 1
    order = np.zeros(size, dtype=int)
    # 每一位上，含该模态的子集减掉其配对的、不含该模态的子集。
    for bit in range(m):
        step = 1 << bit
        blocks = delta.reshape(-1, 2, step)
        blocks[:, 1] -= blocks[:, 0]
        order[step:2 * step] = order[:step] + 1
    # 每项交互在参与模态间均分。空联盟保留作基线，不参与分摊。
    shares = np.zeros_like(delta)
    shares[1:] = delta[1:] / order[1:]
    phi = np.array([shares.reshape(-1, 2, 1 << i)[:, 1].sum() for i in range(m)])
    return phi, delta


def reliability(y_true, probabilities, n_bins=10) -> dict:
    """等宽分箱的最高置信度校准及多分类 Brier 分数（不除以类别数）。

    y_true 为 0 起始的整数类别，probabilities 为 n×K 概率矩阵。
    分箱右闭，首箱含 0。并列取最小列号，空箱均值为 NaN。
    """
    p = _finite(probabilities, 2, "probabilities")
    n, k = p.shape
    y = np.asarray(y_true)
    if y.shape != (n,) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= k)):
        raise ValueError("需要 n 个范围为 [0, K) 的整数标签")
    if k < 2 or (p < 0).any() or (p > 1).any():
        raise ValueError("需要至少两列概率，每个值在 [0, 1] 内")
    if not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError("概率矩阵的每行之和必须为 1")
    if (isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer))
            or n_bins < 1):
        raise ValueError("n_bins 必须是正整数")
    n_bins = int(n_bins)
    pred = p.argmax(axis=1)
    confidence = p[np.arange(n), pred]
    edges = np.arange(n_bins + 1) / n_bins
    ix = np.searchsorted(edges[1:], confidence, side="left")
    counts = np.bincount(ix, minlength=n_bins)
    used = counts > 0

    def means(vals):
        sums = np.bincount(ix, weights=vals, minlength=n_bins)
        return np.divide(sums, counts, out=np.full(n_bins, np.nan), where=used)

    conf, acc = means(confidence), means(pred == y)
    ece = np.dot(counts[used], np.abs(acc[used] - conf[used])) / n
    residual = p.copy()
    residual[np.arange(n), y] -= 1
    brier = np.mean(np.sum(residual ** 2, axis=1))
    return dict(edges=edges, count=counts, confidence=conf, accuracy=acc,
                ece=float(ece), brier=float(brier))


def linear_cka(x, y) -> float:
    """计算行一一对应、列数可不同的两组表征的线性 CKA（有偏估计）。"""
    x, y = _finite(x, 2, "x"), _finite(y, 2, "y")
    if len(x) < 2 or len(x) != len(y):
        raise ValueError("两矩阵须有相同的样本数，至少两行")

    def centered(a):
        # 常量列中心化后恒为零。先剔除，避免极大常量淹没其它列。
        varying = np.any(a != a[0], axis=0)
        if not varying.any():
            raise ValueError("表征在样本间恒定，CKA 未定义")
        a = a[:, varying]
        # 先减每列的参考样本再求均值，减少大偏移量导致的舍入误差。
        with np.errstate(over="ignore"):
            diff = a - a[0]
        if not np.isfinite(diff).all():
            diff = a / 2 - a[0] / 2
        diff /= np.abs(diff).max()
        diff -= diff.mean(axis=0)
        return diff / np.linalg.norm(diff)

    x, y = centered(x), centered(y)
    # 若特征维度很高，改用样本 Gram 矩阵。
    if len(x) <= max(x.shape[1], y.shape[1]):
        xx, yy = x @ x.T, y @ y.T
        cross = np.sum(xx * yy)
    else:
        xx, yy = x.T @ x, y.T @ y
        cross = np.sum((x.T @ y) ** 2)
    return float(np.clip(cross / (np.linalg.norm(xx) * np.linalg.norm(yy)), 0, 1))


def _self_test():
    check = np.testing.assert_allclose
    v = np.array([1, 3, 2, 6, 0, 2, 1, 10], dtype=float)
    phi, delta = coalition_effects(v)
    check(delta, [1, 2, 1, 2, -1, 0, 0, 5])
    check(phi.sum(), v[-1] - v[0])
    # 独立枚举模态进入的六种顺序，核对边际收益。
    exact = np.zeros(3)
    for perm in permutations(range(3)):
        mask = 0
        for i in perm:
            new = mask | (1 << i)
            exact[i] += v[new] - v[mask]
            mask = new
    check(phi, exact / 6)
    check(coalition_effects([2, 1])[0], [-1])
    check(coalition_effects([4, 7, 4, 7])[0], [3, 0])

    p = [[.5, .5, 0], [0, .8, .2], [0, 0, 1]]
    r = reliability([0, 2, 2], p, 4)
    check(r["count"], [0, 1, 0, 2])
    check(r["confidence"], [np.nan, .5, np.nan, .9])
    check(r["accuracy"], [np.nan, 1, np.nan, .5])
    check([r["ece"], r["brier"]], [1.3 / 3, 1.78 / 3])
    check(reliability([1], [[1, 0]])["brier"], 2)
    check(reliability([0], [[.7, .3]])["count"][6], 1)

    x = np.array([[-1], [0], [1]])
    check(linear_cka(x, -3 * x + 5), 1)
    check(linear_cka(x, [[1], [-2], [1]]), 0, atol=1e-14)
    check(linear_cka(x, [[1], [1], [0]]), .75)
    check(linear_cka(x, np.tile(x, (1, 5))), 1)
    check(linear_cka(np.column_stack((x, np.full(3, 1e300))), x), 1)
    check(linear_cka(x * 1e308, x), 1)
    for fn, args in [
        (coalition_effects, ([1, 2, 3],)),
        (coalition_effects, ([0, np.inf],)),
        (reliability, ([2], [[.5, .5]])),
        (reliability, ([0], [[.6, .5]])),
        (reliability, ([0], [[-.1, 1.1]])),
        (reliability, ([0], [[.5, .5]], 0)),
        (linear_cka, (x, [[0], [1]])),
        (linear_cka, (x, np.ones((3, 2)))),
    ]:
        with np.testing.assert_raises(ValueError):
            fn(*args)
    print("PASS  Shapley / Möbius / ECE / Brier / linear CKA")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        _self_test()
        return
    print("手算示例，全部使用合成数据")
    phi, delta = coalition_effects([1, 3, 2, 6, 0, 2, 1, 10])
    print("Shapley (T, A, V)", phi.round(4))
    print("Möbius (∅, T, A, TA, V, TV, AV, TAV)", delta)
    result = reliability([0, 2, 2], [[.5, .5, 0], [0, .8, .2], [0, 0, 1]], 4)
    print("箱样本数", result["count"])
    print(f"ECE = {result['ece']:.4f}, Brier = {result['brier']:.4f}")
    print("linear CKA =", round(linear_cka([[-1], [0], [1]], [[1], [1], [0]]), 4))


if __name__ == "__main__":
    main()
