"""Statistical helpers for M4–M7 validation, safety bounds, and paired ablations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return two-sided Wilson score confidence interval (lo, hi)."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_upper(events: int, total: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper confidence bound for Binomial(total, p) via Beta/F or zero rule."""
    if total <= 0:
        return 1.0
    if events >= total:
        return 1.0
    if events == 0:
        return 1.0 - (alpha ** (1.0 / total))
    from scipy.stats import beta

    return float(beta.ppf(1.0 - alpha, events + 1, total - events))


def clopper_pearson_ci(events: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval."""
    if total <= 0:
        return (0.0, 1.0)
    from scipy.stats import beta

    lo = 0.0 if events == 0 else float(beta.ppf(alpha / 2.0, events, total - events + 1))
    hi = 1.0 if events == total else float(beta.ppf(1.0 - alpha / 2.0, events + 1, total - events))
    return (lo, hi)


@dataclass(frozen=True)
class SPRTDecision:
    decision: str  # "accept_h1" | "accept_h0" | "continue"
    llr: float
    upper_bound: float
    lower_bound: float
    n: int
    k: int


def sprt_step(
    successes: int,
    trials: int,
    *,
    p0: float = 0.80,
    p1: float = 0.90,
    alpha: float = 0.05,
    beta: float = 0.20,
    max_trials: int | None = None,
) -> SPRTDecision:
    """Evaluate Wald Sequential Probability Ratio Test at (successes, trials)."""
    upper = math.log((1.0 - beta) / alpha)
    lower = math.log(beta / (1.0 - alpha))
    llr = successes * math.log(p1 / p0) + (trials - successes) * math.log((1.0 - p1) / (1.0 - p0))
    if llr >= upper:
        dec = "accept_h1"
    elif llr <= lower:
        dec = "accept_h0"
    elif max_trials is not None and trials >= max_trials:
        # Truncated SPRT boundary: compare log-likelihood ratio against 0 midpoint.
        dec = "accept_h1" if llr >= 0.0 else "accept_h0"
    else:
        dec = "continue"
    return SPRTDecision(dec, llr, upper, lower, trials, successes)


def sprt_exact_dp(
    p_true: float,
    *,
    p0: float = 0.80,
    p1: float = 0.90,
    alpha: float = 0.05,
    beta: float = 0.20,
    max_n: int = 100,
) -> dict[str, float]:
    """Compute exact finite-horizon DP operating characteristics for truncated SPRT."""
    upper = math.log((1.0 - beta) / alpha)
    lower = math.log(beta / (1.0 - alpha))
    l_succ = math.log(p1 / p0)
    l_fail = math.log((1.0 - p1) / (1.0 - p0))

    dist = {0: 1.0}  # k -> prob among non-terminated paths
    prob_h1 = 0.0
    prob_h0 = 0.0
    expected_n = 0.0

    for n in range(1, max_n + 1):
        nxt: dict[int, float] = {}
        for k, pk in dist.items():
            for dk, p_step in ((1, p_true), (0, 1.0 - p_true)):
                k2 = k + dk
                p_new = pk * p_step
                llr = k2 * l_succ + (n - k2) * l_fail
                if llr >= upper:
                    prob_h1 += p_new
                    expected_n += n * p_new
                elif llr <= lower:
                    prob_h0 += p_new
                    expected_n += n * p_new
                elif n == max_n:
                    if llr >= 0.0:
                        prob_h1 += p_new
                    else:
                        prob_h0 += p_new
                    expected_n += n * p_new
                else:
                    nxt[k2] = nxt.get(k2, 0.0) + p_new
        dist = nxt
        if not dist:
            break
    return {
        "p_true": p_true,
        "prob_accept_h1": prob_h1,
        "prob_accept_h0": prob_h0,
        "expected_n": expected_n,
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    from scipy.stats import binomtest

    return float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(pval))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def cluster_bootstrap_ci(
    clusters: Sequence[Sequence[float]],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Non-parametric cluster bootstrap returning (mean, lo, hi)."""
    if not clusters:
        return (0.0, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    c_means = [float(np.mean(c)) for c in clusters if len(c) > 0]
    if not c_means:
        return (0.0, 0.0, 1.0)
    arr = np.asarray(c_means, dtype=float)
    n_c = len(arr)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        boots[b] = float(np.mean(arr[idx]))
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return (float(np.mean(arr)), lo, hi)
