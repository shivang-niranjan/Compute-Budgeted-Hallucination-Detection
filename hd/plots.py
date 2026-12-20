"""Figure 1: detection quality against compute, with intervals and the frontier.

Input is the frame produced by metrics.evaluate_signals(): one row per signal
with columns signal, tier, auroc, lo, hi, cost_flops. Zero-cost signals are
drawn at a small positive x so they show on the log axis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TIER_COLOURS = {0: "#7f7f7f", 1: "#1f77b4", 2: "#ff7f0e", 3: "#d62728"}
TIER_NAMES = {0: "Tier 0: question only", 1: "Tier 1: single pass", 2: "Tier 2: k samples", 3: "Tier 3: reference"}


def pareto_frontier(cost: np.ndarray, auroc: np.ndarray) -> np.ndarray:
    """Indices of non-dominated points, sorted by cost.

    At one cost, only the highest-AUROC point can be non-dominated. The old
    sweep retained an improving chain of equal-cost points, creating a hidden
    vertical "frontier" behind the zero-cost markers.
    """
    cost = np.asarray(cost, dtype=float)
    auroc = np.asarray(auroc, dtype=float)
    valid = np.isfinite(cost) & np.isfinite(auroc)
    best_at_cost = []
    for value in np.sort(np.unique(cost[valid])):
        candidates = np.flatnonzero(valid & (cost == value))
        best_at_cost.append(int(candidates[np.argmax(auroc[candidates])]))

    keep, best = [], -np.inf
    for i in best_at_cost:
        if auroc[i] > best:
            keep.append(i)
            best = auroc[i]
    return np.asarray(keep, dtype=int)


def pareto_plot(results: pd.DataFrame, out_png: Path, title: str = "", zero_cost_x: Optional[float] = None,
                annotate: bool = True) -> Path:
    df = results.copy()
    cost = df["cost_flops"].astype(float).to_numpy()
    finite = cost[np.isfinite(cost) & (cost > 0)]
    if zero_cost_x is None:
        zero_cost_x = (finite.min() / 10) if len(finite) else 1.0
    x = np.where(np.isfinite(cost) & (cost > 0), cost, zero_cost_x)
    y = df["auroc"].to_numpy(dtype=float)
    yerr = np.vstack([np.clip(y - df["lo"].to_numpy(dtype=float), 0, None),
                      np.clip(df["hi"].to_numpy(dtype=float) - y, 0, None)])

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    for tier, g in df.groupby("tier"):
        idx = g.index.to_numpy()
        ax.errorbar(x[idx], y[idx], yerr=yerr[:, idx], fmt="o", ms=6, capsize=3, lw=1,
                    color=TIER_COLOURS.get(int(tier), "k"), label=TIER_NAMES.get(int(tier), f"Tier {tier}"))
    front = pareto_frontier(x, y)
    if len(front) > 1:
        ax.plot(x[front], y[front], "--", color="k", lw=1, alpha=0.6, label="Pareto frontier")
    if annotate:
        # Label only Pareto-efficient points. Every signal remains visible as a
        # marker and in the companion results CSV; labelling all 20+ points made
        # the zero-cost and Tier-2 clusters unreadable.
        for position, i in enumerate(front):
            if np.isnan(y[i]):
                continue
            # Alternate adjacent frontier labels above and below their points.
            # Stacks often sit close to their strongest input and otherwise
            # produce overlapping boxes even when their x values differ.
            y_offset = 8 if position % 2 == 0 else -13
            ax.annotate(str(df["signal"].iloc[i]), (x[i], y[i]), textcoords="offset points",
                        xytext=(7, y_offset), fontsize=7,
                        va=("bottom" if y_offset > 0 else "top"),
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, ec="none"))
    ax.axhline(0.5, color="k", lw=0.5, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("extra compute per question (FLOPs, analytic; zero-cost signals drawn at left edge)")
    ax.set_ylabel("AUROC (wrong-answer detection)")
    ax.set_ylim(0.4, 1.0)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def rejection_curve_plot(curves: dict, out_png: Path, title: str = "") -> Path:
    """curves: name -> accuracy array from metrics.rejection_accuracy_curve."""
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for name, acc in curves.items():
        frac = np.arange(len(acc)) / len(acc)
        ax.plot(frac, acc, lw=1.2, label=name)
    ax.set_xlabel("fraction of questions rejected (riskiest first)")
    ax.set_ylabel("accuracy on retained questions")
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def transfer_plot(results: pd.DataFrame, out_png: Path, title: str = "") -> Path:
    """Dumbbell plot of in-distribution versus transferred AUROC.

    ``results`` contains both directions for one generator model, with one row
    per transferred detector. Intervals are paired by target questions in the
    companion CSV; this figure shows each point's own bootstrap interval.
    """
    required = {
        "signal", "train_dataset", "test_dataset", "auroc", "lo", "hi",
        "in_domain_auroc", "in_domain_lo", "in_domain_hi",
    }
    missing = sorted(required - set(results.columns))
    if missing:
        raise KeyError(f"transfer plot is missing columns: {missing}")
    if "model" in results and results["model"].nunique() != 1:
        raise ValueError("transfer_plot takes one generator model at a time")
    directions = list(results[["train_dataset", "test_dataset"]].drop_duplicates().itertuples(index=False, name=None))
    if not directions:
        raise ValueError("transfer plot has no rows")
    preferred = [
        "tier0_transferable", "probe_slt", "seprobe_slt",
        "stack_tier0", "stack_tier1", "stack_tier2", "stack_tier3",
    ]
    signals = [name for name in preferred if name in set(results["signal"])]
    signals += sorted(set(results["signal"]) - set(signals))
    labels = {
        "tier0_transferable": "Tier 0 (shared features)",
        "probe_slt": "Accuracy probe",
        "seprobe_slt": "SE-target probe",
        "stack_tier0": "Stack 0",
        "stack_tier1": "Stack 1",
        "stack_tier2": "Stack 2",
        "stack_tier3": "Stack 3",
    }

    low_values = results[["lo", "in_domain_lo"]].to_numpy(dtype=float)
    high_values = results[["hi", "in_domain_hi"]].to_numpy(dtype=float)
    x_min = max(0.0, min(0.5, float(np.nanmin(low_values))) - 0.03)
    x_max = min(1.0, max(0.5, float(np.nanmax(high_values))) + 0.03)
    fig, axes = plt.subplots(1, len(directions), figsize=(5.3 * len(directions), 4.8),
                             dpi=150, sharey=True, squeeze=False)
    y = np.arange(len(signals))
    for column, (train_dataset, test_dataset) in enumerate(directions):
        ax = axes[0, column]
        cell = results[(results["train_dataset"] == train_dataset) &
                       (results["test_dataset"] == test_dataset)].set_index("signal")
        if cell.index.duplicated().any() or set(cell.index) != set(signals):
            raise ValueError(f"transfer plot needs one row per signal for {train_dataset} -> {test_dataset}")
        cell = cell.loc[signals]
        transfer = cell["auroc"].to_numpy(dtype=float)
        baseline = cell["in_domain_auroc"].to_numpy(dtype=float)
        transfer_error = np.vstack([
            np.clip(transfer - cell["lo"].to_numpy(dtype=float), 0, None),
            np.clip(cell["hi"].to_numpy(dtype=float) - transfer, 0, None),
        ])
        baseline_error = np.vstack([
            np.clip(baseline - cell["in_domain_lo"].to_numpy(dtype=float), 0, None),
            np.clip(cell["in_domain_hi"].to_numpy(dtype=float) - baseline, 0, None),
        ])
        ax.hlines(y, np.minimum(transfer, baseline), np.maximum(transfer, baseline),
                  color="#aaaaaa", lw=1.5, zorder=1)
        ax.errorbar(
            baseline, y, xerr=baseline_error,
            fmt="o", mfc="white", mec="#1f77b4", color="#1f77b4", capsize=3,
            label="In-distribution", zorder=2,
        )
        ax.errorbar(
            transfer, y, xerr=transfer_error,
            fmt="s", color="#d62728", capsize=3, label="Transferred", zorder=3,
        )
        ax.axvline(0.5, color="black", lw=0.6, alpha=0.4)
        ax.set_xlim(x_min, x_max)
        ax.set_xlabel("AUROC (wrong-answer detection)")
        dataset_label = {"triviaqa": "TriviaQA", "popqa": "PopQA"}
        ax.set_title(
            f"{dataset_label.get(train_dataset, train_dataset)} -> "
            f"{dataset_label.get(test_dataset, test_dataset)}",
            fontsize=10,
        )
        ax.grid(axis="x", alpha=0.25)
        if column == 0:
            ax.set_yticks(y, [labels.get(name, name) for name in signals])
            ax.invert_yaxis()
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, fontsize=8, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.01))
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png
