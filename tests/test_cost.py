"""Pins the analytic cost bookkeeping in hd/cost.py (notes/cost_protocol.md).

The numbers on the Pareto x-axis come from here, so the semantics are tested
explicitly: 2 * params * tokens per forward, Tier 1 by-products cost zero,
Tier 2 scales linearly in k, and the NLI term uses the clusterer's counter as
DIRECTED evaluations with no extra factor of 2.
"""
import numpy as np
import pandas as pd
import pytest

from hd.cost import N_PARAMS, forward_flops, measured_seconds, per_question_costs


def _frame(n=4, k=5):
    return pd.DataFrame({
        "question": ["what is the capital of france"] * n,          # 6 words
        "n_prompt_tokens": [100] * n,
        "n_greedy_tokens": [3] * n,
        "samples_n_tokens": [[4] * k] * n,
        "n_ptrue_tokens": [140] * n,
        "n_ptrue_forwards": [2] * n,
        "n_ptrue_choice_tokens": [4] * n,
        "t_greedy_s": ([0.5, 0.6, 0.7, 10.0] * ((n + 3) // 4))[:n],
        "t_samples_s": [2.0] * n,
        "t_ptrue_s": [0.2] * n,
    })


def test_forward_flops_is_two_params_tokens():
    assert forward_flops(1.0e9, 10) == 2.0e10


def test_tier1_byproducts_are_free_and_ptrue_counts_the_two_executed_forwards():
    c = per_question_costs(_frame(), "qwen1.5b", k=5, model_params=1.0e9)
    assert c["tier1_logprob"] == 0.0 and c["tier1_probe"] == 0.0
    assert c["tier1_ptrue"] == pytest.approx(2 * 1.0e9 * (2 * 140 + 4))
    assert c["base_answer"] == pytest.approx(2 * 1.0e9 * (100 + 3 + 1))


def test_ptrue_old_files_use_the_exact_four_choice_token_fallback():
    old = _frame().drop(columns=["n_ptrue_forwards", "n_ptrue_choice_tokens"])
    c = per_question_costs(old, "qwen1.5b", k=5, model_params=1.0e9)
    assert c["tier1_ptrue"] == pytest.approx(2 * 1.0e9 * (2 * 140 + 4))


def test_tier2_scales_linearly_in_k():
    c5 = per_question_costs(_frame(k=5), "qwen1.5b", k=5, model_params=1.0e9)
    c10 = per_question_costs(_frame(k=10), "qwen1.5b", k=10, model_params=1.0e9)
    per_sample = 2 * 1.0e9 * (100 + 4 + 1)
    assert c5["tier2_samples"] == pytest.approx(5 * per_sample)
    assert c10["tier2_samples"] == pytest.approx(10 * per_sample)


def test_nli_term_uses_directed_evaluations_without_double_count():
    # 12 directed evaluations per question (6 unordered pairs, both directions), 40 tokens each
    c = per_question_costs(_frame(), "qwen1.5b", k=5, nli_pairs_per_q=12.0, nli_tokens_per_pair=40.0,
                           model_params=1.0e9)
    expected_nli = 2 * N_PARAMS["deberta-large-mnli"] * 12.0 * 40.0
    assert c["tier2_nli"] - c["tier2_samples"] == pytest.approx(expected_nli)


def test_nli_term_absent_when_no_clustering_ran():
    c = per_question_costs(_frame(), "qwen1.5b", k=5, model_params=1.0e9)
    assert "tier2_nli" not in c


def test_exact_param_count_overrides_table():
    a = per_question_costs(_frame(), "qwen1.5b", k=5)
    b = per_question_costs(_frame(), "qwen1.5b", k=5, model_params=N_PARAMS["qwen1.5b"])
    assert a["tier2_samples"] == pytest.approx(b["tier2_samples"])


def test_measured_seconds_is_median_not_mean():
    s = measured_seconds(_frame())
    assert s["t_greedy_s"] == pytest.approx(0.65)      # median of 0.5, 0.6, 0.7, 10.0; mean would be 2.95
    assert set(s) == {"t_greedy_s", "t_samples_s", "t_ptrue_s"}


def test_nli_pair_count_cannot_exceed_physical_maximum():
    with pytest.raises(ValueError, match="per-file counter delta"):
        per_question_costs(_frame(k=5), "qwen1.5b", k=5, nli_pairs_per_q=20.01,
                           nli_tokens_per_pair=40.0, model_params=1.0e9)
    # No model calls are valid when all normalised samples are identical.
    c = per_question_costs(_frame(k=5), "qwen1.5b", k=5, nli_pairs_per_q=0.0,
                           nli_tokens_per_pair=0.0, model_params=1.0e9)
    assert c["tier2_nli"] == c["tier2_samples"]


def test_measured_seconds_excludes_first_five_warmup_rows():
    df = _frame(n=12)
    df["t_greedy_s"] = [100.0] * 5 + [1.0] * 7
    assert measured_seconds(df)["t_greedy_s"] == pytest.approx(1.0)


def test_semantic_frame_uses_per_file_counter_deltas_with_shared_clusterer():
    from hd.signals.tier2 import semantic_tier2_frame

    class StubClusterer:
        device = "cpu"
        n_pairs_scored = 0
        n_tokens_scored = 0

        def cluster(self, question, answers):
            self.n_pairs_scored += 2
            self.n_tokens_scored += 18
            return [0, 1]

    df = pd.DataFrame({
        "qid": ["a", "b", "c"], "question": ["q"] * 3,
        "samples_text": [["x", "y"]] * 3,
        "samples_logprobs": [[[-0.2], [-0.3]]] * 3,
        "samples_n_tokens": [[1, 1]] * 3,
    })
    clusterer = StubClusterer()
    first = semantic_tier2_frame(df, clusterer)
    second = semantic_tier2_frame(df, clusterer)
    assert first.attrs["nli_pairs_scored"] == second.attrs["nli_pairs_scored"] == 6
    assert first.attrs["nli_tokens_scored"] == second.attrs["nli_tokens_scored"] == 54
    assert first.attrs["nli_tokens_per_pair"] == second.attrs["nli_tokens_per_pair"] == 9
    assert first["semantic_cluster_ids"].tolist() == [[0, 1]] * len(df)
    assert len(first.attrs["t_nli_s_per_question"]) == len(df)
