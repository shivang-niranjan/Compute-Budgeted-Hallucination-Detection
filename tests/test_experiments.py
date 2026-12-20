"""Regression tests for the leakage-safe tier stacks (hd 0.3.4)."""
import numpy as np
import pandas as pd
import pytest

from hd.experiments import (
    TIER_SIGNALS,
    best_split_threshold,
    evaluate_tier_stacks,
    evaluate_transfer,
    expected_calibration_error,
    signals_through_tier,
    stack_oof_risk,
)
from hd.metrics import paired_bootstrap_auroc_difference
from hd.pipeline import label_frame
from hd.signals import tier1, tier2
from test_pipeline_synthetic import make_rows


def test_signal_membership_is_cumulative_and_uses_one_headline_per_duplicate_pair():
    trivia = signals_through_tier(3, "triviaqa")
    popqa = signals_through_tier(3, "popqa")
    assert trivia[:1] == ("tier0_prob",)
    assert "neg_log_popularity" not in trivia and "neg_log_popularity" in popqa
    assert "probe_slt" in trivia and "probe_tbg" not in trivia and "probe_mean" not in trivia
    assert "p_true" in trivia and "p_true_logit_diff" not in trivia
    assert "judge_p_yes" in trivia and "judge_logit_diff" not in trivia
    assert set(TIER_SIGNALS) == {0, 1, 2, 3}
    with pytest.raises(ValueError, match="tier must"):
        signals_through_tier(4, "triviaqa")


def test_scalar_stack_is_oof_finite_and_handles_fold_local_missing_values():
    rng = np.random.default_rng(7)
    y = np.tile([0, 1], 60)
    frame = pd.DataFrame({
        "a": y + rng.normal(0, 0.25, len(y)),
        "b": rng.normal(size=len(y)),
    })
    frame.loc[::9, "b"] = np.nan
    risk = stack_oof_risk(frame, y, ["a", "b"], n_splits=5)
    assert np.isfinite(risk).all()
    assert ((risk >= 0) & (risk <= 1)).all()
    with pytest.raises(KeyError, match="missing"):
        stack_oof_risk(frame, y, ["absent"])


def _synthetic_stack_inputs(n=120):
    df = make_rows(n=n, k=5, dim=12, seed=19)
    labels = label_frame(df)
    y = labels["wrong"].to_numpy()
    features = tier1.tier1_frame(df).merge(tier2.cheap_tier2_frame(df), on="qid")
    rng = np.random.default_rng(23)
    features["semantic_entropy"] = y + rng.normal(0, 0.20, n)
    features["discrete_semantic_entropy"] = y + rng.normal(0, 0.25, n)
    features["n_semantic_clusters"] = 1 + y + (rng.random(n) < 0.1)
    features["probe_slt"] = 0.5  # overwritten by fold-local probe fits
    features["tier0_prob"] = 0.5  # overwritten by fold-local Tier-0 fits
    features["judge_p_yes"] = np.clip(0.90 - 0.80 * y + rng.normal(0, 0.04, n), 0, 1)

    rows = []
    for name in signals_through_tier(3, "triviaqa"):
        if name == "tier0_prob":
            tier_no, cost, seconds = 0, 1e9, 0.01
        elif name in TIER_SIGNALS[1]:
            tier_no = 1
            cost, seconds = ((4e11, 0.2) if name.startswith("p_true") else (0.0, 0.0))
        elif name in TIER_SIGNALS[2]:
            tier_no, cost, seconds = 2, 2e12, 0.9
        else:
            tier_no, cost, seconds = 3, 1e12, 0.13
        rows.append({
            "signal": name, "tier": tier_no, "cost_flops": cost, "measured_s": seconds,
            "model": "qwen1.5b", "dataset": "triviaqa", "k": 5,
            "hd_version": "test", "probe_layer": 7, "probe_which": "slt",
            "n_dropped_time_sensitive": 0,
        })
    results = pd.DataFrame(rows)
    # Pass embeddings explicitly: tests never download MiniLM.  They carry a
    # weak real signal so the Tier-0 code path is exercised.
    embeddings = np.column_stack([
        y + rng.normal(0, 0.6, n),
        rng.normal(size=n),
        rng.normal(size=n),
    ])
    return df, features, labels, results, embeddings


def test_tier_stacks_are_nested_complete_and_keep_the_most_expensive_input_cost():
    df, features, labels, results, embeddings = _synthetic_stack_inputs()
    out = evaluate_tier_stacks(
        df, features, labels, results, tier0_embeddings=embeddings,
        n_splits=3, base_splits=2, n_boot=50,
    )
    predictions = out["predictions"]
    rows = out["results"].set_index("signal")
    assert len(predictions) == len(labels)
    assert predictions.filter(like="stack_tier").notna().all().all()
    assert set(rows.index) == {"stack_tier0", "stack_tier1", "stack_tier2", "stack_tier3"}
    assert rows.loc["stack_tier0", "cost_flops"] == pytest.approx(1e9)
    assert rows.loc["stack_tier1", "cost_flops"] == pytest.approx(1e9 + 4e11)
    assert rows.loc["stack_tier2", "cost_flops"] == pytest.approx(1e9 + 4e11 + 2e12)
    # NLI already includes the sampled generations. MiniLM, P(True), NLI and
    # the judge are independent branches and therefore add once each.
    assert rows.loc["stack_tier3", "cost_flops"] == pytest.approx(1e9 + 4e11 + 2e12 + 1e12)
    assert rows.loc["stack_tier0", "measured_s"] == pytest.approx(0.01)
    assert rows.loc["stack_tier3", "measured_s"] == pytest.approx(0.01 + 0.2 + 0.9 + 0.13)
    assert rows.loc["stack_tier3", "auroc"] > 0.8
    assert rows["hd_version"].eq("0.3.5").all()
    assert rows["cv_protocol"].str.contains("5-fold", regex=False).sum() == 0
    assert rows["cv_protocol"].str.contains("3-fold", regex=False).all()

    calibration = out["calibration"].iloc[0]
    for column in ("raw_ece", "raw_brier", "platt_ece", "platt_brier", "ece", "brier"):
        assert 0 <= calibration[column] <= 1
    assert calibration["ece"] == pytest.approx(calibration["platt_ece"])
    assert calibration["brier"] == pytest.approx(calibration["platt_brier"])
    assert "stack logits" in calibration["calibration_protocol"]
    assert predictions["stack_tier3_platt"].between(0, 1).all()


def test_ece_is_zero_for_two_perfectly_calibrated_bins():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p, n_bins=2) == pytest.approx(0.0)


def test_best_split_threshold_matches_two_group_squared_error_and_rejects_constant_values():
    values = np.array([0.0, 0.1, 0.2, 2.0, 2.1, 2.2])
    threshold = best_split_threshold(values)
    assert 0.2 < threshold < 2.0
    assert (values > threshold).tolist() == [False, False, False, True, True, True]
    with pytest.raises(ValueError, match="constant"):
        best_split_threshold(np.ones(10))


def test_paired_bootstrap_uses_common_rows_and_has_zero_difference_for_identical_risks():
    y = np.tile([0, 1], 50)
    risk = np.linspace(0, 1, len(y))
    out = paired_bootstrap_auroc_difference(y, risk, risk, n_boot=50)
    assert out["difference"] == pytest.approx(0.0)
    assert out["lo"] == pytest.approx(0.0)
    assert out["hi"] == pytest.approx(0.0)
    assert out["n"] == len(y)


def _synthetic_transfer_cell(dataset: str, seed: int):
    df = make_rows(n=120, k=5, dim=12, seed=seed)
    df["dataset"] = dataset
    df["qid"] = [f"{dataset}-{i}" for i in range(len(df))]
    if dataset == "popqa":
        df["popularity"] = np.linspace(8, 10000, len(df))
        df["prop"] = "director"
    labels = label_frame(df)
    y = labels["wrong"].to_numpy()
    features = tier1.tier1_frame(df).merge(tier2.cheap_tier2_frame(df), on="qid")
    rng = np.random.default_rng(seed + 100)
    features["semantic_entropy"] = y + rng.normal(0, 0.20, len(df))
    features["discrete_semantic_entropy"] = y + rng.normal(0, 0.25, len(df))
    features["n_semantic_clusters"] = 1 + y + (rng.random(len(df)) < 0.1)
    features["probe_slt"] = np.clip(0.1 + 0.8 * y + rng.normal(0, 0.08, len(df)), 0, 1)
    features["tier0_prob"] = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.15, len(df)), 0, 1)
    features["judge_p_yes"] = np.clip(0.9 - 0.8 * y + rng.normal(0, 0.05, len(df)), 0, 1)

    rows = []
    for name in signals_through_tier(3, "triviaqa"):
        if name == "tier0_prob":
            tier_no, cost, seconds = 0, 1e9, 0.01
        elif name in TIER_SIGNALS[1]:
            tier_no = 1
            cost, seconds = ((4e11, 0.2) if name == "p_true" else (0.0, 0.0))
        elif name in TIER_SIGNALS[2]:
            tier_no, cost, seconds = 2, 2e12, 0.9
        else:
            tier_no, cost, seconds = 3, 1e12, 0.13
        rows.append({
            "signal": name, "tier": tier_no, "cost_flops": cost, "measured_s": seconds,
            "model": "qwen1.5b", "dataset": dataset, "k": 5,
            "probe_layer": 7, "probe_which": "slt", "n_dropped_time_sensitive": 0,
        })
    results = pd.DataFrame(rows)
    embeddings = np.column_stack([
        y + rng.normal(0, 0.6, len(df)),
        rng.normal(size=len(df)),
        rng.normal(size=len(df)),
    ])
    return df, features, labels, results, embeddings


def test_transfer_is_within_model_source_only_and_writes_all_registered_rows():
    source = _synthetic_transfer_cell("triviaqa", 31)
    target = _synthetic_transfer_cell("popqa", 37)
    out = evaluate_transfer(
        source[0], source[1], source[2], source[3],
        target[0], target[1], target[2], target[3],
        source_embeddings=source[4], target_embeddings=target[4],
        n_splits=3, n_boot=40,
    )
    results = out["results"]
    predictions = out["predictions"]
    assert set(results["signal"]) == {
        "tier0_transferable", "probe_slt", "seprobe_slt",
        "stack_tier0", "stack_tier1", "stack_tier2", "stack_tier3",
    }
    assert len(results) == 7 and len(predictions) == 120
    assert results["model"].eq("qwen1.5b").all()
    assert results["train_dataset"].eq("triviaqa").all()
    assert results["test_dataset"].eq("popqa").all()
    assert results["k"].eq(5).all() and results["hd_version"].eq("0.3.5").all()
    assert results[["auroc", "lo", "hi", "in_domain_auroc", "auroc_drop"]].notna().all().all()
    assert predictions.filter(regex="^(transfer|in_domain)_").notna().all().all()
    assert results["feature_protocol"].str.contains("target labels used only for evaluation", regex=False).all()
    se_row = results.set_index("signal").loc["seprobe_slt"]
    assert np.isfinite(se_row["source_se_threshold"])
    assert np.isfinite(se_row["source_seprobe_C"])
    assert se_row["source_se_threshold"] == pytest.approx(
        best_split_threshold(source[1]["semantic_entropy"])
    )
    np.testing.assert_allclose(
        results["auroc_drop"], results["in_domain_auroc"] - results["auroc"]
    )

    # Supplied embeddings follow their generation rows and must be realigned by
    # qid when an API caller passes shuffled frames.
    permutation = np.random.default_rng(99).permutation(len(source[0]))
    shuffled = evaluate_transfer(
        source[0].iloc[permutation].reset_index(drop=True),
        source[1].iloc[permutation].reset_index(drop=True),
        source[2], source[3], target[0], target[1], target[2], target[3],
        source_embeddings=source[4][permutation], target_embeddings=target[4],
        n_splits=3, n_boot=20,
    )
    transfer_columns = [column for column in predictions if column.startswith("transfer_")]
    pd.testing.assert_frame_equal(
        predictions[transfer_columns], shuffled["predictions"][transfer_columns]
    )

    # Target correctness labels may change evaluation and in-domain baselines,
    # but they must never change a source-trained transfer prediction.
    permuted_target_labels = target[2].copy()
    permuted_target_labels["wrong"] = np.roll(permuted_target_labels["wrong"].to_numpy(), 7)
    permuted_target_labels["correct"] = 1 - permuted_target_labels["wrong"]
    label_permuted = evaluate_transfer(
        source[0], source[1], source[2], source[3],
        target[0], target[1], permuted_target_labels, target[3],
        source_embeddings=source[4], target_embeddings=target[4],
        n_splits=3, n_boot=20,
    )
    pd.testing.assert_frame_equal(
        predictions[transfer_columns], label_permuted["predictions"][transfer_columns]
    )

    wrong_model = target[0].copy()
    wrong_model["model"] = "llama1b"
    with pytest.raises(ValueError, match="within-model"):
        evaluate_transfer(
            source[0], source[1], source[2], source[3],
            wrong_model, target[1], target[2], target[3],
            source_embeddings=source[4], target_embeddings=target[4], n_splits=3, n_boot=10,
        )
