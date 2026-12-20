"""Regression evidence for the 14 Nov 2026 Lane-B/judge hand-off audit."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hd import __version__

ROOT = Path(__file__).resolve().parents[1]
RECEIVED = ROOT / "results" / "week8" / "lane_b_main_12nov" / "original"
REPAIRED = ROOT / "results" / "week8" / "lane_b_main_12nov" / "cost-repaired-0.3.1"


def test_received_lane_b_bundle_has_all_eight_valid_cells():
    manifest = pd.read_json(RECEIVED / "MANIFEST.json", typ="series")
    assert manifest["hd_version"] == "0.3.1"
    assert manifest["n_drop_qids"] == 9
    files = manifest["files"]
    assert len(files) == 8
    assert {(f["model"], f["dataset"], int(f["k"])) for f in files} == {
        (m, d, k) for m in ("qwen1.5b", "llama1b") for d in ("triviaqa", "popqa") for k in (5, 10)
    }
    assert {int(f["rows_analysed"]) for f in files if f["dataset"] == "triviaqa"} == {1991}
    assert {int(f["rows_analysed"]) for f in files if f["dataset"] == "popqa"} == {2000}


def test_031_cost_repair_changes_costs_only_and_obeys_pair_bounds():
    summary = pd.read_csv(REPAIRED / "COST_REPAIR.csv")
    assert len(summary) == 8
    assert (summary["corrected_pairs_per_q"] <= summary["physical_max"]).all()
    assert (summary["reported_pairs_per_q"] > summary["physical_max"]).sum() == 7
    expected = {
        ("llama1b", "popqa", 5): 14.515,
        ("llama1b", "triviaqa", 5): 10.758413,
        ("qwen1.5b", "popqa", 5): 13.725,
        ("qwen1.5b", "triviaqa", 5): 9.300854,
        ("llama1b", "popqa", 10): 56.899,
        ("llama1b", "triviaqa", 10): 37.478654,
        ("qwen1.5b", "popqa", 10): 53.307,
        ("qwen1.5b", "triviaqa", 10): 32.921145,
    }
    for row in summary.itertuples(index=False):
        assert row.corrected_pairs_per_q == pytest.approx(expected[(row.model, row.dataset, row.k)], abs=1e-6)
        stem = f"{row.model}_{row.dataset}_k{row.k}_results.csv"
        old, new = pd.read_csv(RECEIVED / stem), pd.read_csv(REPAIRED / stem)
        np.testing.assert_array_equal(old["signal"], new["signal"])
        np.testing.assert_allclose(old[["auroc", "lo", "hi", "aurac", "prr"]],
                                   new[["auroc", "lo", "hi", "aurac", "prr"]], equal_nan=True)
        p = old["signal"].isin(["p_true", "p_true_logit_diff"])
        np.testing.assert_allclose(new.loc[p, "cost_flops"], old.loc[p, "cost_flops"] * 2)


def test_current_release_requires_cost_fixed_notebook_contract():
    assert __version__ == "0.3.5"
    source = (ROOT / "notebooks" / "src" / "B_signals_colab.py").read_text()
    assert 'REQUIRED_HD = "0.3.4"' in source
    assert 'notebook_contract="B-0.3.4-stacking"' in source
