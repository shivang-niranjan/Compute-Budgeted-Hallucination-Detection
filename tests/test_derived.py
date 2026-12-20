"""Tests for hd.derived: hand-computed cases, the within-file k = 5 vs k = 10 design, determinism,
accepted-bundle and generation-Parquet integrity."""
import hashlib
import io
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import binom

from hd import derived
from hd.config import SEED
from hd.labels import max_f1
from hd.metrics import bootstrap_auroc, paired_bootstrap_auroc_difference
from hd.signals import tier2


# ---------------------------------------------------------------- hand-computed --
def test_seed_is_the_frozen_one():
    assert SEED == 20260928 and derived.N_BOOT == 1000 and derived.K_FIRST == 5


def test_clopper_pearson_closed_forms():
    # x = 0: upper = 1 - (alpha/2)^(1/n); x = n: lower = (alpha/2)^(1/n)  (n = 10, alpha = 0.05)
    lo, hi = derived.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** 0.1, abs=1e-12)
    assert hi == pytest.approx(0.30849, abs=1e-5)
    lo, hi = derived.clopper_pearson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** 0.1, abs=1e-12)
    # defining property: the tail probabilities at the bounds equal alpha/2 (x = 3, n = 20)
    lo, hi = derived.clopper_pearson(3, 20)
    assert 1 - binom.cdf(2, 20, lo) == pytest.approx(0.025, abs=1e-9)
    assert binom.cdf(3, 20, hi) == pytest.approx(0.025, abs=1e-9)
    assert all(np.isnan(derived.clopper_pearson(0, 0)))


def test_single_cluster_share_hand_case():
    # 10 questions: wrong = q0..q5; of those q1 and q4 have one cluster; q7 (correct) has one cluster too
    df = pd.DataFrame({"qid": [f"q{i}" for i in range(10)],
                       "wrong": [1] * 6 + [0] * 4,
                       "n_semantic_clusters": [3, 1, 2, 5, 1, 2, 4, 1, 2, 3]})
    r = derived.single_cluster_row(df, "qwen1.5b", "triviaqa", 5)
    assert (r["n_wrong"], r["n_wrong_single_cluster"], r["n_questions"]) == (6, 2, 10)
    assert r["share_wrong_single_cluster"] == pytest.approx(1 / 3)
    assert r["ci_lo"] < 1 / 3 < r["ci_hi"]
    assert (r["ci_lo"], r["ci_hi"]) == derived.clopper_pearson(2, 6)


def test_label_sensitivity_row_hand_case():
    # F1 values: two exactly at the boundary, one just below, one above, one perfect, one zero
    df = pd.DataFrame({"qid": list("abcdef"), "f1": [0.5, 0.5, 0.4999, 0.6, 1.0, 0.0]})
    r = derived.label_sensitivity_row(df, "llama1b", "popqa", 5)
    assert (r["n_correct_ge"], r["n_correct_gt"]) == (4, 2)
    assert r["accuracy_ge"] == pytest.approx(4 / 6) and r["accuracy_gt"] == pytest.approx(2 / 6)
    assert r["n_flip_correct_to_wrong"] == 2 and r["n_flip_wrong_to_correct"] == 0
    assert r["n_at_f1_exactly_0_5"] == 2
    assert r["share_correct_at_boundary_ge"] == pytest.approx(2 / 4)
    assert r["share_correct_at_boundary_gt"] == 0.0
    assert r["n_near_boundary_not_exact"] == 0
    near = derived.label_sensitivity_row(pd.DataFrame({"qid": list("ab"), "f1": [0.5, 0.5 - 1e-12]}), "m", "d", 5)
    assert near["n_near_boundary_not_exact"] == 1


def test_label_consistency_guard():
    ok = pd.DataFrame({"f1": [0.5, 0.4, 0.9], "wrong": [0, 1, 0]})
    derived.check_label_consistency(ok)
    with pytest.raises(ValueError, match="not `f1 < 0.5`"):
        derived.check_label_consistency(pd.DataFrame({"f1": [0.5, 0.4], "wrong": [1, 1]}))


def test_paired_auroc_hand_case_two_labels():
    # frozen labels y_a = [1,0,1,0], strict labels y_b = [1,0,1,1] (the 4th answer flips to wrong); risk shared
    risk = np.array([0.9, 0.1, 0.4, 0.6])
    res = derived.paired_auroc_bootstrap([1, 0, 1, 0], risk, [1, 0, 1, 1], risk, n_boot=50)
    # y_a: pairs (wrong 0.9,0.4 vs right 0.1,0.6) = 3/4 ; y_b: wrong {0.9,0.4,0.6} vs right {0.1} = 3/3
    assert res["auroc_a"] == pytest.approx(0.75)
    assert res["auroc_b"] == pytest.approx(1.0)
    assert res["diff"] == pytest.approx(0.25)


def test_paired_auroc_equals_hd_metrics_when_labels_shared():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    a = y + rng.normal(0, 1.0, 300)
    b = y + rng.normal(0, 1.4, 300)
    mine = derived.paired_auroc_bootstrap(y, b, y, a, n_boot=200)          # diff = AUROC(a) - AUROC(b)
    ref = paired_bootstrap_auroc_difference(y, a, b, n_boot=200, seed=SEED)
    assert mine["diff"] == pytest.approx(ref["difference"], abs=1e-12)
    assert (mine["diff_lo"], mine["diff_hi"]) == pytest.approx((ref["lo"], ref["hi"]), abs=1e-12)
    solo = bootstrap_auroc(y, b, n_boot=200, seed=SEED)
    assert (mine["auroc_a"], mine["lo_a"], mine["hi_a"]) == pytest.approx((solo["auroc"], solo["lo"], solo["hi"]), abs=1e-12)


def test_risk_orientation():
    assert derived.risk_of("agreement", [0.2, 1.0]).tolist() == [-0.2, -1.0]
    assert derived.risk_of("semantic_entropy", [0.2]).tolist() == [0.2]
    assert derived.risk_of("judge_p_yes", [0.9]).tolist() == [-0.9]
    assert derived.risk_of("probe_slt", [0.9]).tolist() == [0.9]
    with pytest.raises(KeyError):
        derived.risk_of("nonsense", [1.0])


# ------------------------------------------------- (a) first five of ten: hand cases --
HAND_IDS = [0, 0, 1, 2, 0, 1, 1, 3, 0, 2]      # first five -> clusters sizes (3,1,1); all ten -> (4,3,1,2)


def test_parse_cluster_ids():
    assert derived.parse_cluster_ids("[0, 1, 2, 2, 3, 3, 4, 4, 4, 3]") == [0, 1, 2, 2, 3, 3, 4, 4, 4, 3]
    assert derived.parse_cluster_ids([0, 0, 1]) == [0, 0, 1]
    assert derived.parse_cluster_ids(np.array([1, 0])) == [1, 0]


def test_discrete_se_hand_case_and_exact_ties():
    se5 = -(0.6 * math.log(0.6) + 2 * 0.2 * math.log(0.2))
    se10 = -(0.4 * math.log(0.4) + 0.3 * math.log(0.3) + 0.1 * math.log(0.1) + 0.2 * math.log(0.2))
    assert derived.discrete_entropy_from_ids(HAND_IDS[:5]) == pytest.approx(se5, abs=1e-15)
    assert derived.discrete_entropy_from_ids(HAND_IDS) == pytest.approx(se10, abs=1e-15)
    assert round(se5, 4) == 0.9503 and round(se10, 4) == 1.2799
    # mathematically tied partitions are bit-identical whatever the label order (np.unique order breaks this)
    a, b = [0, 0, 0, 1, 2], [2, 1, 1, 0, 1]
    assert derived.discrete_entropy_from_ids(a) == derived.discrete_entropy_from_ids(b)
    assert derived.discrete_entropy_from_ids([5, 5, 7, 7, 9, 9, 1, 1, 3, 3]) == derived.discrete_entropy_from_ids([0, 1, 2, 3, 4] * 2)
    assert math.isnan(derived.discrete_entropy_from_counts([]))
    # value agrees with tier2's implementation up to floating-point summation order
    assert derived.discrete_entropy_from_ids(HAND_IDS) == pytest.approx(tier2.entropy_over_clusters(HAND_IDS), abs=1e-14)


def test_first_k_weighted_se_hand_case_with_empty_sample():
    # five samples; sample 3 produced 0 tokens (weight 0); the per-token means are -1, -2, -3, (none), -1
    lp = [[-1.0, -1.0], [-2.0, -2.0, -2.0], [-3.0], [], [-1.0]]
    nt = [2, 3, 1, 0, 1]
    # five extra samples that must NOT influence the first-five result
    lp10 = lp + [[-0.1]] * 5
    nt10 = nt + [1] * 5
    w = np.exp(np.array([-1.0, -2.0, -3.0, -np.inf, -1.0]))
    w = w / w.sum()
    p = {0: w[0] + w[1] + w[4], 1: w[2], 2: 0.0}        # ids[:5] = [0,0,1,2,0]; cluster 2 is the empty sample
    expected = -sum(v * math.log(v) for v in p.values() if v > 0)
    r = derived.first_k_semantic_features(HAND_IDS, lp10, nt10, k=5)
    assert r["semantic_entropy"] == pytest.approx(expected, abs=1e-14)
    assert r["discrete_semantic_entropy"] == pytest.approx(derived.discrete_entropy_from_ids(HAND_IDS[:5]), abs=0)
    assert r["n_semantic_clusters"] == 3.0
    # equals what the tier-2 code returns on the row truncated to five samples
    ref = tier2.entropy_over_clusters(HAND_IDS[:5], tier2._length_normalised_weights(lp, nt))
    assert r["semantic_entropy"] == pytest.approx(ref, abs=1e-15)
    with pytest.raises(ValueError, match="fewer than 5"):
        derived.first_k_semantic_features(HAND_IDS[:4], lp, nt, k=5)


class _StubClusterer(tier2.NLIClusterer):
    """Deterministic stand-in for the NLI model: two answers mean the same when they share a first letter."""
    def __init__(self):
        pass

    def same_meaning(self, question, a, b):
        return a[:1].lower() == b[:1].lower()


def test_cluster_prefix_property():
    # greedy sequential clustering: the ids of the first p answers do not depend on the later answers
    rng = np.random.default_rng(5)
    letters = list("abcde")
    cl = _StubClusterer()
    for _ in range(50):
        answers = ["".join(rng.choice(letters, 3)) for _ in range(10)]
        full = cl.cluster("q", answers)
        for p in (1, 5, 7):
            assert full[:p] == cl.cluster("q", answers[:p])
        assert full == [int(i) for i in full] and full[0] == 0 and max(full) == len(set(full)) - 1


# ------------------------------------------------------------ synthetic archive --
_PAIRS = {  # greedy_text, aliases -> token F1 (checked in the fixture)
    1.0: ("paris", ["paris"]),
    0.0: ("rome", ["paris"]),
    0.5: ("paris berlin", ["paris rome"]),
    2 / 3: ("paris france", ["paris"]),
    0.25: ("w x y z", ["w q r s"]),
}


def _greedy_ids(rng, k):
    """A cluster-id list with the greedy structure (a new id is always max(previous) + 1)."""
    ids = [0]
    for _ in range(k - 1):
        nxt = max(ids) + 1
        ids.append(int(rng.integers(0, nxt + 1)) if rng.random() < 0.6 else nxt)
    return ids


def _synthetic_archive(path: Path, n: int = 80, with_results: bool = True, seed: int = 11, boot: int = 20,
                       parquet_dir: Path = None, break_se_in: tuple = None) -> Path:
    """A zip shaped like the accepted bundle (labels.csv + features.csv [+ results.csv] per cell and k) and,
    when `parquet_dir` is given, a k = 10 generation Parquet per cell carrying the sample columns that the
    k = 5 vs k = 10 analysis reads. `semantic_entropy` and `discrete_semantic_entropy` in the k = 10
    features are computed from the written ids and log-probs with the tier-2 code, as in the real pipeline.
    `break_se_in=(model, dataset)` perturbs one row's log-probs in that Parquet so the integrity gate fails."""
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for (model, dataset) in derived.CELLS:
            qids = [f"{dataset[:3]}-{i:03d}" for i in range(n)]
            f1_keys = rng.choice(list(_PAIRS), size=n)
            for k in derived.KS:
                keys = f1_keys.copy()
                if k == 10 and model == "llama1b":
                    keys[0] = 0.0 if keys[0] != 0.0 else 1.0      # the k = 10 greedy differs from the k = 5 one
                greedy = [_PAIRS[v][0] for v in keys]
                aliases = [_PAIRS[v][1] for v in keys]
                f1 = np.array([max_f1(g, a) for g, a in zip(greedy, aliases)])
                assert np.array_equal(f1, np.array(keys, dtype=float))
                wrong = (f1 < 0.5).astype(int)
                labels = pd.DataFrame({"qid": qids, "f1": f1, "exact": f1 == 1.0, "contains": f1 > 0,
                                       "correct": f1 >= 0.5, "wrong": wrong})
                ids = [_greedy_ids(rng, k) if (rng.random() > 0.2 or wrong[i] == 0) else [0] * k for i in range(n)]
                nt = [[int(x) for x in rng.integers(0, 5, k)] for _ in range(n)]
                lp = [[list(rng.normal(-1.5 - 0.8 * wrong[i], 0.7, max(t, 1))) for t in row] for i, row in enumerate(nt)]
                se = np.array([tier2.entropy_over_clusters(i, tier2._length_normalised_weights(l, t)) for i, l, t in zip(ids, lp, nt)])
                dse = np.array([tier2.entropy_over_clusters(i) for i in ids])
                feats = pd.DataFrame({
                    "qid": qids,
                    "sum_logprob": -wrong * 2.0 + rng.normal(0, 1.5, n),
                    "p_true": 0.5 - 0.3 * wrong + rng.normal(0, 0.2, n),
                    "agreement": 1.0 - 0.4 * wrong + rng.normal(0, 0.2, n),
                    "semantic_entropy": se,
                    "discrete_semantic_entropy": dse,
                    "n_semantic_clusters": [float(len(set(i))) for i in ids],
                    "semantic_cluster_ids": [str(i) for i in ids],
                    "judge_p_yes": 0.7 - 0.5 * wrong + rng.normal(0, 0.2, n),
                    "probe_slt": 0.5 + 0.3 * wrong + rng.normal(0, 0.2, n),
                    "tier0_prob": 0.5 + 0.1 * wrong + rng.normal(0, 0.2, n)})
                stem = f"results/{model}_{dataset}_k{k}"
                zf.writestr(f"{stem}_labels.csv", labels.to_csv(index=False))
                zf.writestr(f"{stem}_features.csv", feats.to_csv(index=False))
                if with_results:
                    rows = []
                    for sig in ("semantic_entropy", "discrete_semantic_entropy", "sum_logprob", "p_true", "agreement"):
                        b = bootstrap_auroc(wrong, derived.risk_of(sig, feats[sig]), n_boot=boot)
                        rows.append(dict(signal=sig, auroc=b["auroc"], lo=b["lo"], hi=b["hi"]))
                    zf.writestr(f"{stem}_results.csv", pd.DataFrame(rows).to_csv(index=False))
                if k == 10 and parquet_dir is not None:
                    if break_se_in == (model, dataset):
                        lp[3][0] = [x - 2.0 for x in lp[3][0]]
                    # extra, unlabelled rows as in the real files (2,000 generated, 1,991 analysed)
                    extra = 3
                    table = pa.table({
                        "qid": qids + [f"{dataset[:3]}-x{i}" for i in range(extra)],
                        "greedy_text": greedy + ["paris"] * extra,
                        "aliases": aliases + [["paris"]] * extra,
                        "samples_text": [[f"s{j}" for j in range(k)] for _ in range(n + extra)],
                        "samples_logprobs": lp + [[[-1.0]] * k] * extra,
                        "samples_n_tokens": nt + [[1] * k] * extra,
                        "hs_tbg": [[0.0] * 4] * (n + extra),           # present but never read
                    })
                    pq.write_table(table, derived.k10_parquet_path(parquet_dir, model, dataset))
    return path


def _synthetic_parquet_shas(parquet_dir: Path):
    return {(m, d): derived.sha256_file(derived.k10_parquet_path(parquet_dir, m, d)) for m, d in derived.CELLS}


def test_load_cell_rejects_mismatched_files(tmp_path):
    p = _synthetic_archive(tmp_path / "b.zip")
    with zipfile.ZipFile(p) as zf:
        df = derived.load_cell(zf, "qwen1.5b", "triviaqa", 5)
        assert len(df) == 80
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(p) as src, zipfile.ZipFile(bad, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith("qwen1.5b_triviaqa_k5_labels.csv"):
                lab = pd.read_csv(io.BytesIO(data))
                lab.loc[0, "wrong"] = 1 - lab.loc[0, "wrong"]
                data = lab.to_csv(index=False).encode()
            dst.writestr(name, data)
    with zipfile.ZipFile(bad) as zf, pytest.raises(ValueError, match="not `f1 < 0.5`"):
        derived.load_cell(zf, "qwen1.5b", "triviaqa", 5)


def test_load_cell_parses_floats_exactly(tmp_path):
    # a value that pandas' default parser does not round-trip must come back bit-identical
    val = 0.9502705392332347
    zpath = tmp_path / "f.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("results/qwen1.5b_triviaqa_k5_labels.csv", "qid,f1,wrong\nq1,0.0,1\nq2,1.0,0\n")
        zf.writestr("results/qwen1.5b_triviaqa_k5_features.csv", f"qid,semantic_entropy\nq1,{val!r}\nq2,0.1\n")
    with zipfile.ZipFile(zpath) as zf:
        df = derived.load_cell(zf, "qwen1.5b", "triviaqa", 5)
    assert df["semantic_entropy"].iloc[0] == val


def test_accepted_crosscheck_passes_and_detects_tampering(tmp_path):
    p = _synthetic_archive(tmp_path / "b.zip")
    with zipfile.ZipFile(p) as zf:
        chk = derived.verify_against_accepted(zf, n_boot=20)
        assert chk["n_checks"] == 8 * 5 and chk["max_abs_dev"] < 1e-12
    tampered = tmp_path / "t.zip"
    with zipfile.ZipFile(p) as src, zipfile.ZipFile(tampered, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith("llama1b_popqa_k10_results.csv"):
                res = pd.read_csv(io.BytesIO(data))
                res.loc[0, "auroc"] += 0.01
                data = res.to_csv(index=False).encode()
            dst.writestr(name, data)
    with zipfile.ZipFile(tampered) as zf, pytest.raises(AssertionError, match="llama1b popqa k=10"):
        derived.verify_against_accepted(zf, n_boot=20)


def test_parquet_pin_and_integrity_gate(tmp_path):
    pdir = tmp_path / "gen"; pdir.mkdir()
    p = _synthetic_archive(tmp_path / "b.zip", parquet_dir=pdir)
    shas = _synthetic_parquet_shas(pdir)
    with pytest.raises(ValueError, match="SHA-256"):
        derived.load_k10_parquet(pdir, "qwen1.5b", "triviaqa")                  # default pin = the real files
    gen = derived.load_k10_parquet(pdir, "qwen1.5b", "triviaqa", expected_sha256=shas)
    assert len(gen) == 83 and gen.attrs["sha256"] == shas[("qwen1.5b", "triviaqa")]
    with zipfile.ZipFile(p) as zf:
        cell = derived.load_cell(zf, "qwen1.5b", "triviaqa", 10)
        g = derived.align_k10_parquet(cell, gen, where="t")
        assert list(g["qid"]) == list(cell["qid"]) and len(g) == 80
        assert g.attrs["max_abs_dev_se10"] < 1e-12 and g.attrs["max_abs_dev_dse10"] < 1e-12
        # a missing qid
        with pytest.raises(ValueError, match="not in the generation file"):
            derived.align_k10_parquet(cell, gen[gen["qid"] != cell["qid"].iloc[0]], where="t")
        # a different greedy answer on one row -> label rule no longer reproduces f1
        bad = gen.copy()
        i = int(np.flatnonzero(bad["qid"] == cell["qid"].iloc[0])[0])
        bad.loc[i, "greedy_text"] = "zzz" if bad.loc[i, "greedy_text"] != "zzz" else "paris"
        with pytest.raises(ValueError, match="do not reproduce the accepted f1"):
            derived.align_k10_parquet(cell, bad, where="t")
        # a stored cluster-count that disagrees with the ids
        bad_cell = cell.copy(); bad_cell.loc[0, "n_semantic_clusters"] += 1
        with pytest.raises(ValueError, match="n_semantic_clusters"):
            derived.align_k10_parquet(bad_cell, gen, where="t")
    # a Parquet whose log-probs do not reproduce the bundle's full-ten semantic entropy
    pdir2 = tmp_path / "gen2"; pdir2.mkdir()
    p2 = _synthetic_archive(tmp_path / "b2.zip", parquet_dir=pdir2, break_se_in=("llama1b", "popqa"))
    with zipfile.ZipFile(p2) as zf:
        cell = derived.load_cell(zf, "llama1b", "popqa", 10)
        gen = derived.load_k10_parquet(pdir2, "llama1b", "popqa", expected_sha256=None)
        with pytest.raises(ValueError, match="full-ten semantic entropy"):
            derived.align_k10_parquet(cell, gen, where="t")
        with pytest.raises(ValueError, match="full-ten semantic entropy"):
            derived.paired_k_table(zf, parquet_dir=pdir2, n_boot=5, expected_parquet_sha256=None)


def test_paired_table_on_synthetic_archive(tmp_path):
    pdir = tmp_path / "gen"; pdir.mkdir()
    p = _synthetic_archive(tmp_path / "b.zip", parquet_dir=pdir)
    with zipfile.ZipFile(p) as zf:
        t = derived.paired_k_table(zf, parquet_dir=pdir, n_boot=40, expected_parquet_sha256=_synthetic_parquet_shas(pdir))
        cell = derived.load_cell(zf, "llama1b", "triviaqa", 10)
        gen = derived.load_k10_parquet(pdir, "llama1b", "triviaqa", expected_sha256=None)
        pf = derived.paired_k_frame(cell, derived.align_k10_parquet(cell, gen))
    assert len(t) == 4 * 2 and (t["design"] == "first_5_of_k10_same_file").all()
    assert (t["n"] == 80).all() and (t["seed"] == SEED).all()        # every k = 10 question; the k = 5 file is never read
    for col in ("pairing", "n_matched_used", "n_dropped_label_disagree"):
        assert col not in t.columns
    assert np.allclose(t["delta_k10_minus_k5"], t["auroc_k10"] - t["auroc_k5"])
    assert (t["source_parquet"] == [f"gen_{m}_{d}_n2000_k10_v1.parquet" for m, d in derived.CELLS for _ in range(2)]).all()
    # the k = 10 condition of the headline signal is the accepted column, bit for bit
    assert np.array_equal(pf["semantic_entropy_k10"].to_numpy(), cell["semantic_entropy"].to_numpy())
    # the first-five discrete SE takes at most the 7 partitions of 5; the full-ten at most the 42 partitions of 10
    assert pf["discrete_semantic_entropy_k5"].nunique() <= 7 and pf["discrete_semantic_entropy_k10"].nunique() <= 42
    d = t[(t.signal == "discrete_semantic_entropy")]
    assert (d["n_distinct_k5"] <= 7).all() and (d["n_distinct_k10"] <= 42).all()
    # k = 10 discrete SE from exact counts agrees with the stored column up to summation-order ulps
    assert np.abs(pf["discrete_semantic_entropy_k10"] - pf["discrete_semantic_entropy_k10_stored"]).max() < 1e-12
    # first-five features agree with a direct recomputation on the truncated rows
    g = derived.align_k10_parquet(cell, gen)
    ref = [tier2.entropy_over_clusters(i[:5], tier2._length_normalised_weights(lp[:5], nt[:5]))
           for i, lp, nt in zip(g["cluster_ids"], g["samples_logprobs"], g["samples_n_tokens"])]
    assert np.allclose(pf["semantic_entropy_k5"], ref, atol=1e-15, rtol=0)
    assert (pf["n_semantic_clusters_k5"] <= pf["n_semantic_clusters_k10"]).all()


def test_label_auroc_flip_sign_and_count(tmp_path):
    p = _synthetic_archive(tmp_path / "b.zip")
    with zipfile.ZipFile(p) as zf:
        s = derived.label_sensitivity_summary(zf)
        a = derived.label_sensitivity_auroc(zf, n_boot=30)
    assert (s["n_flip_correct_to_wrong"] == s["n_at_f1_exactly_0_5"]).all()
    assert (s["accuracy_gt"] <= s["accuracy_ge"]).all()
    assert (a["n_flip_correct_to_wrong"].to_numpy() > 0).all()
    assert np.allclose(a["delta_gt_minus_ge"], a["auroc_gt"] - a["auroc_ge"])


# ----------------------------------------------------------------- determinism --
def _snapshot(out: Path):
    return {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file() and p.suffix in {".csv", ".tex", ".json"}}


def test_two_runs_are_byte_identical(tmp_path):
    pdir = tmp_path / "gen"; pdir.mkdir()
    p = _synthetic_archive(tmp_path / "b.zip", parquet_dir=pdir)
    shas = _synthetic_parquet_shas(pdir)
    o1, o2 = tmp_path / "run1", tmp_path / "run2"
    r1 = derived.run(p, o1, n_boot=40, expected_sha256=None, check_n_boot=20, k10_parquet_dir=pdir, expected_parquet_sha256=shas)
    derived.run(p, o2, n_boot=40, expected_sha256=None, check_n_boot=20, k10_parquet_dir=pdir, expected_parquet_sha256=shas)
    s1, s2 = _snapshot(o1), _snapshot(o2)
    assert s1 == s2
    assert len([k for k in s1 if k.endswith(".csv")]) == 4 and len([k for k in s1 if k.endswith(".tex")]) == 3
    for f in r1["figures"]:
        assert Path(f).stat().st_size > 1000
    assert {Path(f).suffix for f in r1["figures"]} == {".pdf", ".png"} and len(r1["figures"]) == 6
    assert (o1 / "derived_manifest.json").read_text() == (o2 / "derived_manifest.json").read_text()
    man = r1["manifest"]
    assert man["paired_k_design"] == "first_5_of_k10_same_file"
    assert {c: v["sha256"] for c, v in man["k10_parquets"].items()} == {f"{m}_{d}": shas[(m, d)] for m, d in derived.CELLS}


def test_run_refuses_unpinned_inputs_and_never_edits_them(tmp_path):
    pdir = tmp_path / "gen"; pdir.mkdir()
    p = _synthetic_archive(tmp_path / "b.zip", parquet_dir=pdir)
    shas = _synthetic_parquet_shas(pdir)
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        derived.run(p, tmp_path / "o", n_boot=10, k10_parquet_dir=pdir, expected_parquet_sha256=shas)   # bundle pin = the real one
    with pytest.raises(ValueError, match="SHA-256"):
        derived.run(p, tmp_path / "o", n_boot=10, expected_sha256=before, check_n_boot=20,
                    k10_parquet_dir=pdir)                                                                # parquet pin = the real ones
    derived.run(p, tmp_path / "o", n_boot=10, expected_sha256=before, figures=False, check_n_boot=20,
                k10_parquet_dir=pdir, expected_parquet_sha256=shas)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before
    assert _synthetic_parquet_shas(pdir) == shas


def test_latex_tables_are_wellformed(tmp_path):
    pdir = tmp_path / "gen"; pdir.mkdir()
    p = _synthetic_archive(tmp_path / "b.zip", parquet_dir=pdir)
    r = derived.run(p, tmp_path / "o", n_boot=20, expected_sha256=None, figures=False, check_n_boot=20,
                    k10_parquet_dir=pdir, expected_parquet_sha256=None)
    for t in r["tables"]:
        text = Path(t).read_text()
        assert text.count("\\begin{tabular}") == 1 and text.count("\\end{tabular}") == 1
        assert text.count("\\toprule") == text.count("\\bottomrule") == 1
        ncols = text.split("\\begin{tabular}{")[1].split("}")[0]
        for line in text.splitlines():
            if line.endswith("\\\\") and "\\midrule" not in line:
                assert line.count("&") == len(ncols) - 1, line
    paired = Path(r["tables"][0]).read_text()
    assert "first five of the ten samples" in paired and "Matched" not in paired
