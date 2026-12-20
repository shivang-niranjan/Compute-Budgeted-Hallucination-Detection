"""End-to-end on synthetic rows shaped exactly like Lane A's output.

Builds 120 fake questions where wrong answers have lower log-probs, higher
entropy and less sample agreement, so every signal should score well above
0.5. Verifies the schema round-trip, the metrics and the whole analyse()
path, and that the Pareto PNG gets written.
"""
import json

import numpy as np
import pandas as pd
import pytest

from hd.config import SCHEMA_VERSION
from hd.metrics import aurac, auroc, bootstrap_auroc, rejection_accuracy_curve
from hd.pipeline import analyse, label_frame, results_table
from hd.schema import read_parquet, unpack_hidden, validate, write_parquet
from hd.signals.tier2 import entropy_over_clusters, _length_normalised_weights


def make_rows(n=120, k=5, dim=16, layers=(7, 14), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        wrong = rng.random() < 0.45
        gold = f"gold{i}"
        n_tok = int(rng.integers(1, 5))
        base_lp = -2.0 if wrong else -0.3
        lps = (base_lp + rng.normal(0, 0.3, n_tok)).clip(-8, -1e-3).tolist() + [-0.01]   # + EOS
        ents = ((2.5 if wrong else 0.4) + rng.normal(0, 0.2, n_tok + 1)).clip(0.01, None).tolist()
        text = f"other{i}" if wrong else gold
        samples = [(f"alt{j}" if (wrong and rng.random() < 0.7) else text) for j in range(k)]
        s_lps = [[-1.0 if wrong else -0.2] * int(rng.integers(1, 4)) + [-0.01] for _ in range(k)]
        hs = rng.normal(0, 1, (len(layers), dim)) + (1.0 if wrong else -1.0)
        rows.append(dict(
            qid=f"syn-{i}", dataset="triviaqa", model="qwen1.5b", question=f"Who is number {i}?",
            gold=gold, aliases=[gold, gold.upper()], popularity=np.nan, maybe_time_sensitive=False,
            n_prompt_tokens=40, greedy_raw=text, greedy_text=text, greedy_token_ids=list(range(n_tok + 1)),
            greedy_logprobs=lps, greedy_entropies=ents, greedy_ended_with_eos=True, n_greedy_tokens=n_tok,
            hidden_layers=list(layers), hidden_dim=dim,
            hs_tbg=hs.reshape(-1).astype(np.float16), hs_mean=hs.reshape(-1).astype(np.float16),
            hs_slt=hs.reshape(-1).astype(np.float16),
            samples_raw=samples, samples_text=samples, samples_logprobs=s_lps,
            samples_n_tokens=[len(x) - 1 for x in s_lps], samples_ended_with_eos=[True] * k,
            p_true=float(np.clip(rng.normal(0.3 if wrong else 0.8, 0.1), 0, 1)), p_true_logit_diff=0.0,
            n_ptrue_tokens=60, t_greedy_s=0.5, t_samples_s=0.6, t_ptrue_s=0.1,
            gen_config=json.dumps({"k": k}), schema_version=SCHEMA_VERSION,
        ))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def gen_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("gen") / "gen_test.parquet"
    write_parquet(make_rows(), path, meta={"note": "synthetic"})
    return path


def test_roundtrip_and_validate(gen_file):
    df = read_parquet(gen_file)
    assert validate(df) == []
    assert df.attrs["hd_meta"]["note"] == "synthetic"
    assert isinstance(df["samples_logprobs"].iloc[0], list) and isinstance(df["samples_logprobs"].iloc[0][0], list)
    assert unpack_hidden(df, "tbg").shape == (120, 2, 16)


def test_metrics_basics():
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])            # the worked example from the study session
    risk = np.arange(10, 0, -1, dtype=float)                 # first row riskiest
    assert auroc(y, risk) == pytest.approx(20 / 24)
    curve = rejection_accuracy_curve(y, risk)
    assert curve[0] == pytest.approx(0.6) and curve[1] == pytest.approx(6 / 9) and curve[2] == pytest.approx(0.75)
    assert 0.6 < aurac(y, risk) <= 1.0
    b = bootstrap_auroc(y, risk, n_boot=200)
    assert b["lo"] <= b["auroc"] <= b["hi"]
    assert np.isnan(auroc(np.zeros(5), np.arange(5)))        # one class -> nan, not crash


def test_prr_normalisation_and_edges():
    from hd.metrics import prr
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
    oracle = y.astype(float) + np.arange(10) * 1e-3           # every wrong answer riskier than every right one
    assert prr(y, oracle) == pytest.approx(1.0)
    assert prr(y, -oracle) < 0                               # rejects right answers first: worse than random
    # Hand computation on the worked example: curve mean vs flat random (0.6) vs oracle.
    risk = np.arange(10, 0, -1, dtype=float)
    curve_mean = float(np.mean(rejection_accuracy_curve(y, risk)))
    k = np.arange(10)
    oracle_mean = float(np.mean(np.minimum(1.0, 6 / (10 - k))))
    assert prr(y, risk) == pytest.approx((curve_mean - 0.6) / (oracle_mean - 0.6))
    # A random ordering is close to 0 in expectation.
    rng = np.random.default_rng(0)
    yy = (rng.random(4000) < 0.4).astype(int)
    assert abs(prr(yy, rng.random(4000))) < 0.05
    assert np.isnan(prr(np.zeros(6), np.arange(6)))          # one class -> nan
    assert np.isnan(prr(y, np.full(10, np.nan)))             # all-NaN risk -> nan
    # Same ranking after a monotone transform -> same PRR (it is rank-based like AUROC).
    assert prr(y, risk) == pytest.approx(prr(y, np.exp(risk / 3)))


def test_tier0_prop_one_hot_is_stable_across_files():
    from hd.data import POPQA_PROPS
    from hd.signals.tier0 import cheap_tier0_frame
    popqa = pd.DataFrame(dict(qid=["a", "b", "c"], question=["Who directed X?", "What is Y's capital?", "Who is Z?"],
                              popularity=[10.0, 200.0, np.nan], prop=["director", "capital of", None]))
    f = cheap_tier0_frame(popqa)
    prop_cols = [c for c in f.columns if c.startswith("prop_")]
    assert len(prop_cols) == len(POPQA_PROPS) == 16
    assert f.loc[0, "prop_director"] == 1 and f.loc[1, "prop_capital_of"] == 1
    assert f[prop_cols].sum(axis=1).tolist() == [1, 1, 0]    # a missing prop is all-zero, not an error
    # TriviaQA, and week-3 files that predate the column: same columns, all zero.
    old = pd.DataFrame(dict(qid=["t"], question=["Who wrote Hamlet?"], popularity=[np.nan]))
    g = cheap_tier0_frame(old)
    assert [c for c in g.columns if c.startswith("prop_")] == prop_cols
    assert g[prop_cols].to_numpy().sum() == 0


def test_semantic_entropy_worked_example():
    # Paris 0.4, It's Paris 0.2, France's capital Paris 0.1, Rome 0.2, It's Rome 0.1
    w = np.array([0.4, 0.2, 0.1, 0.2, 0.1])
    ids = [0, 0, 0, 1, 1]
    assert entropy_over_clusters(ids, w) == pytest.approx(0.611, abs=1e-3)
    assert entropy_over_clusters(ids) == pytest.approx(0.673, abs=1e-3)
    assert entropy_over_clusters([0, 0, 0, 0, 0]) == 0.0


def test_length_normalised_weights_ignore_eos_and_length():
    # same per-token confidence, different lengths -> equal weights
    w = _length_normalised_weights([[-0.5, -0.5, -0.01], [-0.5, -0.01]], [2, 1])
    assert w == pytest.approx([0.5, 0.5])


def test_analyse_end_to_end(gen_file, tmp_path):
    df = read_parquet(gen_file)
    out = analyse(df, out_dir=tmp_path / "results", run_probe=True, run_nli=False, n_boot=100)
    res = out["results"].set_index("signal")
    for sig in ("mean_logprob", "first_entropy", "p_true", "agreement", "naive_entropy", "probe_tbg"):
        assert res.loc[sig, "auroc"] > 0.7, f"{sig} AUROC {res.loc[sig, 'auroc']:.3f}"
    k = int(df["samples_text"].map(len).iloc[0])
    assert (tmp_path / "results" / f"qwen1.5b_triviaqa_k{k}_results.csv").exists()      # k in the name since 0.3.0
    assert (tmp_path / "results" / f"qwen1.5b_triviaqa_k{k}_measured_seconds.csv").exists()
    assert (tmp_path / "results" / f"qwen1.5b_triviaqa_k{k}_pareto.png").stat().st_size > 10_000
    assert {"family", "measured_s", "cost_flops"} <= set(out["measured_seconds"].columns)
    assert res["measured_s"].notna().all()
    assert res["k"].eq(k).all() and res["hd_version"].notna().all() and "probe_layer" in res.columns
    assert set(results_table(out["results"]).columns) >= {"tier", "signal", "auroc", "lo", "hi", "prr"}
    assert (res["prr"].between(-1, 1) | res["prr"].isna()).all()
    assert res.loc["mean_logprob", "prr"] > 0.3                 # a good signal has a clearly positive PRR
    labels = label_frame(df)
    assert labels["wrong"].between(0, 1).all()
    acc = out["accuracy"]
    assert acc["n_dropped_time_sensitive"].iloc[0] == 0
    # The sample-quality diagnostic (DECISIONS 2026-10-15): synthetic rows all end with EOS and are non-empty.
    assert acc["sample_hit_max_tokens"].iloc[0] == 0 and acc["sample_empty_rate"].iloc[0] == 0
    assert acc["greedy_hit_max_tokens"].iloc[0] == 0


def test_analyse_applies_drop_list(gen_file, tmp_path):
    """The week-4 audit's `decision == drop` rows are removed before labels; keeps are not."""
    from hd.pipeline import load_drop_list
    df = read_parquet(gen_file)
    drop_csv = tmp_path / "time_sensitive.csv"
    drop_csv.write_text(
        "qid,dataset,question,decision,reason,decided_by\n"
        f"{df['qid'].iloc[0]},triviaqa,q,drop,changes over time,A\n"
        f"{df['qid'].iloc[1]},triviaqa,q,keep,fixed,A\n"
        f"{df['qid'].iloc[2]},triviaqa,q,DROP,changes over time,A\n", encoding="utf-8")
    drops = load_drop_list(drop_csv, expected_sha256=None)       # a test list, deliberately not the committed one
    assert drops == {df["qid"].iloc[0], df["qid"].iloc[2]}
    assert load_drop_list(tmp_path / "missing.csv") == set()
    out = analyse(df, out_dir=tmp_path / "results", run_probe=False, run_nli=False, n_boot=50, drop_qids=drops)
    assert len(out["labels"]) == len(df) - 2
    assert not set(out["labels"]["qid"]) & drops
    assert out["accuracy"]["n_dropped_time_sensitive"].iloc[0] == 2
    assert out["accuracy"]["n"].iloc[0] == len(df) - 2
