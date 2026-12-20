"""Regression tests for the readable Pareto figure (14 Nov 2026)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hd.plots import pareto_frontier, pareto_plot


def test_frontier_keeps_only_the_best_point_at_each_cost():
    cost = np.array([0.0, 0.0, 0.0, 10.0, 20.0, 20.0])
    auroc = np.array([0.70, 0.90, 0.80, 0.85, 0.91, 0.88])
    front = pareto_frontier(cost, auroc)
    assert front.tolist() == [1, 4]
    assert len(set(cost[front])) == len(front)


def test_dominated_paid_points_leave_a_single_visible_frontier_point(tmp_path: Path):
    # Mirrors the real result: a zero-cost probe dominates every paid signal.
    results = pd.DataFrame({
        "signal": ["probe_slt", "max_entropy", "p_true", "semantic_entropy"],
        "tier": [1, 1, 1, 2],
        "auroc": [0.91, 0.86, 0.76, 0.84],
        "lo": [0.89, 0.84, 0.73, 0.82],
        "hi": [0.93, 0.88, 0.79, 0.86],
        "cost_flops": [0.0, 0.0, 4e11, 3e12],
    })
    plotted_x = np.where(results["cost_flops"].to_numpy() > 0,
                         results["cost_flops"].to_numpy(), 4e10)
    front = pareto_frontier(plotted_x, results["auroc"].to_numpy())
    assert front.tolist() == [0]
    out = pareto_plot(results, tmp_path / "pareto.png")
    assert out.stat().st_size > 10_000


def test_transfer_plot_renders_both_directions_and_intervals(tmp_path: Path):
    from hd.plots import transfer_plot

    rows = []
    for train, test in (("triviaqa", "popqa"), ("popqa", "triviaqa")):
        for i, signal in enumerate(("tier0_transferable", "probe_slt", "stack_tier3")):
            transferred = 0.70 + 0.04 * i
            baseline = transferred + 0.05
            rows.append({
                "model": "qwen1.5b", "signal": signal, "train_dataset": train, "test_dataset": test,
                "auroc": transferred, "lo": transferred - 0.02, "hi": transferred + 0.02,
                "in_domain_auroc": baseline, "in_domain_lo": baseline - 0.02,
                "in_domain_hi": baseline + 0.02,
            })
    frame = pd.DataFrame(rows)
    out = transfer_plot(frame, tmp_path / "transfer.png", title="qwen1.5b")
    assert out.stat().st_size > 10_000

    # Percentile intervals can very occasionally exclude the point estimate;
    # plotting clips the negative visual error instead of crashing.
    odd = frame.copy()
    odd.loc[0, "lo"] = odd.loc[0, "auroc"] + 0.001
    assert transfer_plot(odd, tmp_path / "odd_interval.png").exists()

    both_models = pd.concat([frame, frame.assign(model="llama1b")], ignore_index=True)
    with pytest.raises(ValueError, match="one generator model"):
        transfer_plot(both_models, tmp_path / "two_models.png")
