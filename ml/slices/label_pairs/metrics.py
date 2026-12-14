"""Agreement metrics for calibrating the labeler against hand grades."""
import numpy as np


def weighted_kappa(a, b, k=4, weights="quadratic"):
    a, b = np.asarray(a, int), np.asarray(b, int)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    n = O.sum()
    if n == 0:
        return float("nan")
    E = np.outer(O.sum(1), O.sum(0)) / n
    i, j = np.indices((k, k))
    W = ((i - j) ** 2 if weights == "quadratic" else np.abs(i - j)) / (k - 1) ** (2 if weights == "quadratic" else 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b).statistic
    return float(r)


def expected_grade(p):
    return np.asarray(p) @ np.arange(4)
