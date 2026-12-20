"""Tests added 29 Oct 2026 after Lane B's first 2,000-row results.

Four things went wrong or were found that day, and each gets a test so it cannot recur silently:
credentials in file metadata, an unpinned drop list, an under-regularised probe, and results
folders that did not say which code and files produced them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hd import config  # noqa: E402
from hd.pipeline import load_drop_list  # noqa: E402
from hd.schema import META_KEY, REDACTED, redact_secrets, write_parquet  # noqa: E402

RESULTS = ROOT / "results"
FAKE_TOKEN = "hf_" + "A" * 34


# --------------------------------------------------------------- credentials ----
def test_redact_secrets_removes_credential_keys_and_token_shaped_values():
    meta = {"run_config": {"hf_token": FAKE_TOKEN, "seed": 1, "nested": {"api_key": "x", "ok": "fine"}},
            "note": f"used {FAKE_TOKEN} here", "empty_token": None, "list": [{"GITHUB_TOKEN": "ghp_" + "b" * 36}]}
    out = redact_secrets(meta)
    blob = json.dumps(out)
    assert FAKE_TOKEN not in blob and "ghp_" not in blob
    assert out["run_config"]["hf_token"] == REDACTED and out["run_config"]["nested"]["api_key"] == REDACTED
    assert out["run_config"]["seed"] == 1 and out["run_config"]["nested"]["ok"] == "fine"
    assert out["empty_token"] is None                      # nothing to hide, nothing changed
    assert out["note"] == f"used {REDACTED} here"
    assert meta["run_config"]["hf_token"] == FAKE_TOKEN     # input not mutated


def test_write_parquet_never_stores_a_token(tmp_path):
    df = pd.DataFrame(dict(qid=["a", "b"], dataset=["triviaqa"] * 2, model=["qwen1.5b"] * 2, question=["q1", "q2"]))
    path = write_parquet(df, tmp_path / "g.parquet", meta=dict(run_config=dict(hf_token=FAKE_TOKEN, n_samples=5)))
    raw = b"".join((pq.read_metadata(path).metadata or {}).values())
    assert FAKE_TOKEN.encode() not in raw
    stored = json.loads(pq.read_table(path).schema.metadata[META_KEY])
    assert stored["run_config"]["hf_token"] == REDACTED and stored["run_config"]["n_samples"] == 5


# ------------------------------------------------------------------ drop list ----
def test_committed_drop_list_matches_its_pin_and_has_nine_drops():
    drops = load_drop_list(ROOT / "data" / "time_sensitive.csv")
    assert len(drops) == 9 and all(q.startswith("tqa-") for q in drops)


def test_a_different_drop_list_is_refused_unless_explicitly_unpinned(tmp_path):
    src = (ROOT / "data" / "time_sensitive.csv").read_text(encoding="utf-8")
    other = tmp_path / "time_sensitive.csv"
    other.write_text(src.replace(",keep,", ",drop,", 1), encoding="utf-8")   # one more drop than committed
    with pytest.raises(ValueError, match="not the committed"):
        load_drop_list(other)
    assert len(load_drop_list(other, expected_sha256=None)) == 10
    assert load_drop_list(tmp_path / "missing.csv") == set()


# --------------------------------------------------------------------- probe ----
def test_probe_regularisation_sweep_backs_the_nested_cv_probe_and_the_headline_cell():
    """29 Oct 2026: on all 36 (file, position, layer) cells the inner-CV choice of C beats the old fixed
    C = 1.0 by at least 0.03 AUROC, the chosen C is never above 0.01, and the middle-layer SLT cell is
    the best cell on every 2,000-row file (DECISIONS.md Section 7)."""
    summary = pd.read_csv(RESULTS / "week6" / "probe_regularisation_summary.csv")
    nested = pd.read_csv(RESULTS / "week6" / "probe_nested_cv.csv")
    assert len(summary) == 36 and (summary["lift"] >= 0.03).all()
    assert (summary["bestC"] <= 0.01).all()
    assert config.PROBE_LAYER_POS == 0 and config.PROBE_WHICH == "slt" and 1.0 in config.PROBE_CS and 1e-4 in config.PROBE_CS
    for (_, _), part in nested.groupby(["model", "dataset"]):
        top = part.sort_values("auroc", ascending=False).iloc[0]
        assert top["which"] == "slt" and int(top["layer_pos"]) == 0


def test_probe_regularisation_is_wired_and_nested_choice_is_not_worse_than_fixed_c():
    """Mechanism test on a low-rank synthetic problem (the 0.05-0.09 lift itself is pinned on the real
    files above): a fixed C changes the out-of-fold risk, and the nested choice is never materially
    worse than the old fixed C = 1.0."""
    from hd.signals.tier1 import probe_oof_risk
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    n, dim, r = 300, 1024, 60
    y = rng.integers(0, 2, n)
    Z = rng.normal(size=(n, r)); Z[:, 0] += 0.4 * (2 * y - 1)                 # one latent direction carries the label
    W = rng.normal(size=(r, dim)) * rng.uniform(0.2, 3.0, size=(r, 1))        # anisotropic loadings, like hidden states
    H = (Z @ W + 0.1 * rng.normal(size=(n, dim))).astype(np.float32)
    df = pd.DataFrame(dict(qid=[str(i) for i in range(n)], hs_slt=list(H), hidden_layers=[[8]] * n, hidden_dim=[dim] * n))
    fixed_1 = probe_oof_risk(df, y, which="slt", layer_pos=0, C=1.0, seed=0)
    fixed_small = probe_oof_risk(df, y, which="slt", layer_pos=0, C=1e-3, seed=0)
    nested = probe_oof_risk(df, y, which="slt", layer_pos=0, seed=0)
    assert not np.allclose(fixed_1, fixed_small)                               # C reaches the fit
    assert roc_auc_score(y, nested) >= roc_auc_score(y, fixed_1) - 0.01
    assert np.isfinite(nested).all() and nested.min() >= 0 and nested.max() <= 1


# ---------------------------------------------------- Lane B 29 Oct deliverable ----
def test_lane_b_k10_tables_match_the_lane_c_reproduction_except_the_probe_layer():
    """Samriddhi's 29 Oct folder (results/week6/lane_b_k10_29oct, hd 0.2.0 on the k = 10 files, 14 drops) is
    pinned to the local re-run on the same files with the same drop list (results/week6/as_hers_14drops,
    hd 0.2.1): every non-probe signal agrees to 1e-6. The probe rows differ because 0.2.0 reported the
    deepest layer; they equal her own sweep's deepest-layer cells instead."""
    hers_dir, mine_dir = RESULTS / "week6" / "lane_b_k10_29oct", RESULTS / "week6" / "as_hers_14drops"
    deepest = {"qwen1.5b": 28, "llama1b": 16}
    for model in ("qwen1.5b", "llama1b"):
        for dataset, n_expected in (("triviaqa", 1986), ("popqa", 2000)):
            hers = pd.read_csv(hers_dir / f"{model}_{dataset}_results.csv").set_index("signal")
            mine = pd.read_csv(mine_dir / f"{model}_{dataset}_results.csv").set_index("signal")
            sweep = pd.read_csv(hers_dir / f"layer_sweep_{model}_{dataset}.csv")
            assert hers["k"].eq(10).all() and hers["n"].eq(n_expected).all()
            assert {"semantic_entropy", "discrete_semantic_entropy", "tier0_prob"} <= set(hers.index)   # NLI and Tier 0 ran
            common = [s for s in hers.index if s in mine.index and not s.startswith("probe_")]
            assert len(common) >= 14
            np.testing.assert_allclose(hers.loc[common, "auroc"], mine.loc[common, "auroc"], atol=1e-6)
            np.testing.assert_allclose(hers.loc[common, "cost_flops"], mine.loc[common, "cost_flops"], rtol=1e-9)
            deep = sweep[sweep["layer"] == deepest[model]].set_index("which")["auroc"]
            for which in ("tbg", "mean", "slt"):
                assert abs(hers.loc[f"probe_{which}", "auroc"] - deep[which]) < 1e-9
