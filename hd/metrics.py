"""AUROC (primary), AURAC and PRR (appendix) and the per-signal results table.

Conventions, fixed for the whole project:
  * y_wrong  : 1 if the greedy answer is WRONG, 0 if correct.
  * risk     : higher = more likely wrong. Every signal is turned into a risk
               before it reaches these functions (see signals/*.RISK_SIGN).
  * AUROC    : P(risk_wrong > risk_right) for a random wrong/right pair.
  * Intervals: percentile bootstrap over questions, seeded, 1000 resamples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import SEED


def auroc(y_wrong: np.ndarray, risk: np.ndarray) -> float:
    y = np.asarray(y_wrong, dtype=int)
    r = np.asarray(risk, dtype=float)
    ok = ~np.isnan(r)
    if ok.sum() < 2 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], r[ok]))


def bootstrap_auroc(y_wrong, risk, n_boot: int = 1000, seed: int = SEED, alpha: float = 0.05) -> Dict[str, float]:
    """Point estimate plus percentile CI. Returns dict(auroc, lo, hi, n, n_wrong)."""
    y = np.asarray(y_wrong, dtype=int)
    r = np.asarray(risk, dtype=float)
    ok = ~np.isnan(r)
    y, r = y[ok], r[ok]
    point = auroc(y, r)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(roc_auc_score(y[idx], r[idx]))
    if not stats:
        return dict(auroc=point, lo=float("nan"), hi=float("nan"), n=int(n), n_wrong=int(y.sum()))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(auroc=point, lo=float(lo), hi=float(hi), n=int(n), n_wrong=int(y.sum()))


def paired_bootstrap_auroc_difference(y_wrong, risk_a, risk_b, n_boot: int = 1000,
                                      seed: int = SEED, alpha: float = 0.05) -> Dict[str, float]:
    """Paired bootstrap for AUROC(a) - AUROC(b) on the same questions.

    Rows with a missing value in either score are removed once, then every
    bootstrap resample uses the same indices for both scores. This is the
    correct comparison for transfer versus an in-distribution predictor on
    one target set; overlapping standalone confidence intervals are not.
    """
    y = np.asarray(y_wrong, dtype=int)
    a = np.asarray(risk_a, dtype=float)
    b = np.asarray(risk_b, dtype=float)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("paired AUROC inputs must have the same length")
    ok = np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    if len(y) < 2 or len(np.unique(y)) < 2:
        return dict(difference=float("nan"), lo=float("nan"), hi=float("nan"), n=int(len(y)))
    point = auroc(y, a) - auroc(y, b)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(auroc(y[idx], a[idx]) - auroc(y[idx], b[idx]))
    if not stats:
        return dict(difference=point, lo=float("nan"), hi=float("nan"), n=int(len(y)))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(difference=float(point), lo=float(lo), hi=float(hi), n=int(len(y)))


def rejection_accuracy_curve(y_wrong, risk) -> np.ndarray:
    """accuracy on the retained set after rejecting the k riskiest, k = 0..n-1."""
    y_right = 1 - np.asarray(y_wrong, dtype=int)
    order = np.argsort(-np.asarray(risk, dtype=float), kind="stable")   # riskiest first
    kept = y_right[order][::-1]                                            # safest first
    cum_right = np.cumsum(kept)                                            # keep the m safest
    m = np.arange(1, len(kept) + 1)
    acc_keep_m = cum_right / m                                             # accuracy keeping m safest
    return acc_keep_m[::-1]                                                # index k = reject k


def aurac(y_wrong, risk) -> float:
    """Area under the rejection-accuracy curve (Farquhar 2024). Depends on
    base accuracy, so compare only within one model x dataset."""
    curve = rejection_accuracy_curve(y_wrong, risk)
    return float(np.mean(curve)) if len(curve) else float("nan")


def prr(y_wrong, risk) -> float:
    """Prediction Rejection Ratio (Vashurin et al. 2025, eq. 2; LM-Polygraph's headline metric).

    PRR = (AUC_risk - AUC_random) / (AUC_oracle - AUC_random) over the rejection-accuracy
    curve: 1.0 means the signal rejects wrong answers exactly in the oracle order, 0.0 means
    no better than rejecting at random (the random curve is flat at base accuracy), and
    negative means worse than random. Unlike AURAC it is normalised for base accuracy, so
    it is comparable across model x dataset pairs. Appendix column only (DECISIONS.md
    2026-10-15); AUROC stays the headline. NaN if the risk is all-NaN or labels are one class.
    """
    y = np.asarray(y_wrong, dtype=int)
    r = np.asarray(risk, dtype=float)
    ok = ~np.isnan(r)
    y, r = y[ok], r[ok]
    n = len(y)
    if n < 2 or len(np.unique(y)) < 2:
        return float("nan")
    base = 1.0 - y.mean()
    auc_risk = float(np.mean(rejection_accuracy_curve(y, r)))
    # Oracle rejects every wrong answer before any right one: reject k -> accuracy
    # n_right / (n - k) while wrong answers remain, then 1.0.
    k = np.arange(n)
    n_right = n - int(y.sum())
    auc_oracle = float(np.mean(np.minimum(1.0, n_right / (n - k))))
    denom = auc_oracle - base
    return float((auc_risk - base) / denom) if denom > 0 else float("nan")


@dataclass
class SignalSpec:
    name: str
    tier: int
    values: np.ndarray          # already oriented as risk
    cost_flops: float = float("nan")


def evaluate_signals(y_wrong, specs: Iterable[SignalSpec], n_boot: int = 1000, seed: int = SEED,
                     extra: Optional[Dict[str, object]] = None) -> pd.DataFrame:
    """One row per signal: name, tier, auroc, lo, hi, aurac, prr, n, n_wrong, cost_flops (+ extra cols).
    This is the frame plots.pareto_plot() reads and the CSV the paper's tables come from."""
    rows = []
    for s in specs:
        b = bootstrap_auroc(y_wrong, s.values, n_boot=n_boot, seed=seed)
        rows.append(dict(signal=s.name, tier=s.tier, **b, aurac=aurac(y_wrong, s.values),
                         prr=prr(y_wrong, s.values), cost_flops=s.cost_flops, **(extra or {})))
    return pd.DataFrame(rows)
