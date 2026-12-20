#!/usr/bin/env python3
"""Independent recomputation of the headline numbers in results/derived/*.csv.

Deliberately imports NOTHING from the `hd` package: AUROC is the Mann-Whitney rank statistic
(scipy.stats.rankdata), the bootstrap loop, the exact binomial interval (scipy.stats.binomtest), the
label rule (SQuAD token F1 written out below) and the first-five semantic-entropy reconstruction are all
re-written here. For the k = 5 vs k = 10 analysis it reads the k = 10 generation Parquets itself
(pyarrow, sample columns only) and derives the first-five likelihood weights from `samples_logprobs` /
`samples_n_tokens` and the first-five clusters from `semantic_cluster_ids[:5]`; nothing is taken from the
pipeline except the numbers being checked. Reads every input in place; writes only
results/derived/independent_check.csv.

Usage (repo root):  python tools/derived_independent_check.py [--k10-parquet-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import string
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import binomtest, rankdata

ZIP = "results/week9/lane_b_main_16nov/hd_0.3.3_results_20261116_1136.zip"
K10_DIR = "/Users/wsankalp/Downloads/research_proposal/handoff/scrubbed_generation_files/hd-gen-v1-1"
DERIVED = Path("results/derived")
SEED, NB = 20260928, 1000
CELLS = [(m, d) for m in ("qwen1.5b", "llama1b") for d in ("triviaqa", "popqa")]
K = 5


def auc(y, r):
    """P(risk_wrong > risk_right) + 0.5 P(tie), via average ranks."""
    n1 = int(y.sum()); n0 = len(y) - n1
    rk = rankdata(r)
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(ya, ra, yb, rb):
    rng = np.random.default_rng(SEED)
    n = len(ya)
    A, B = [], []
    for _ in range(NB):
        i = rng.integers(0, n, n)
        if ya[i].min() == ya[i].max() or yb[i].min() == yb[i].max():
            continue
        A.append(auc(ya[i], ra[i])); B.append(auc(yb[i], rb[i]))
    A, B = np.array(A), np.array(B)
    q = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    return auc(ya, ra), q(A), auc(yb, rb), q(B), auc(yb, rb) - auc(ya, ra), q(B - A)


def read(z, m, d, k):
    L = pd.read_csv(io.BytesIO(z.read(f"results/{m}_{d}_k{k}_labels.csv")), float_precision="round_trip")
    F = pd.read_csv(io.BytesIO(z.read(f"results/{m}_{d}_k{k}_features.csv")), float_precision="round_trip")
    return L.merge(F, on="qid")      # labels order preserved


# ---- own label rule (SQuAD normalisation + token F1), to check the Parquet is the file that was labelled ----
_PUNCT = str.maketrans("", "", string.punctuation)
_ART = re.compile(r"\b(a|an|the)\b")


def norm(t):
    t = str(t).lower().translate(_PUNCT)
    return " ".join(_ART.sub(" ", t).split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p and not g:
        return 1.0
    c = sum((Counter(p) & Counter(g)).values())
    if c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def max_f1(pred, golds):
    return max((f1(pred, g) for g in golds), default=0.0)


# ---- own first-k semantic entropy ----
def weights_first_k(lps, nts, k):
    """softmax over the first k samples of the mean per-token log-prob (EOS excluded; -inf for 0 tokens)."""
    means = []
    for lp, n in list(zip(lps, nts))[:k]:
        lp = np.asarray(lp, dtype=float)[: int(n)]
        means.append(lp.mean() if len(lp) else -math.inf)
    means = np.array(means)
    fin = np.isfinite(means)
    if not fin.any():
        return np.full(k, 1.0 / k)
    w = np.where(fin, np.exp(means - means[fin].max()), 0.0)
    return w / w.sum()


def weighted_se(ids, w):
    p = {}
    for c, wi in zip(ids, w):
        p[c] = p.get(c, 0.0) + wi
    return -sum(v * math.log(v) for v in p.values() if v > 0)


def discrete_se(ids):
    n = len(ids)
    return -sum((c / n) * math.log(c / n) for c in sorted(Counter(ids).values()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k10-parquet-dir", default=K10_DIR)
    args = ap.parse_args()
    z = zipfile.ZipFile(ZIP)
    P = pd.read_csv(DERIVED / "paired_k5_vs_k10_semantic_entropy.csv")
    S = pd.read_csv(DERIVED / "label_sensitivity_summary.csv")
    A = pd.read_csv(DERIVED / "label_sensitivity_auroc.csv")
    C = pd.read_csv(DERIVED / "wrong_single_cluster_share.csv")
    rows = []
    for m, d in CELLS:
        d5, d10 = read(z, m, d, 5), read(z, m, d, 10)
        # (a) k = 5 vs k = 10 INSIDE the k = 10 file: first five samples vs all ten, same labels
        pq_path = Path(args.k10_parquet_dir) / f"gen_{m}_{d}_n2000_k10_v1.parquet"
        sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()
        gen = pq.read_table(pq_path, columns=["qid", "greedy_text", "aliases", "samples_text", "samples_logprobs",
                                              "samples_n_tokens"]).to_pandas().set_index("qid").loc[d10.qid]
        ids = [json.loads(s) for s in d10.semantic_cluster_ids]
        assert all(len(i) == 10 and len(t) == 10 for i, t in zip(ids, gen.samples_text)), "ten samples expected"
        f1_pq = np.array([max_f1(t, list(a)) for t, a in zip(gen.greedy_text, gen.aliases)])
        se10 = np.array([weighted_se(i, weights_first_k(lp, nt, 10)) for i, lp, nt in zip(ids, gen.samples_logprobs, gen.samples_n_tokens)])
        y = (d10["f1"].to_numpy() < 0.5).astype(int)
        se5 = np.array([weighted_se(i[:K], weights_first_k(lp, nt, K)) for i, lp, nt in zip(ids, gen.samples_logprobs, gen.samples_n_tokens)])
        dse5 = np.array([discrete_se(i[:K]) for i in ids])
        dse10 = np.array([discrete_se(i) for i in ids])
        ref_any = P[(P.model == m) & (P.dataset == d)].iloc[0]
        rows += [(m, d, "paired", "parquet_sha256_matches", float(sha == ref_any.source_parquet_sha256), 1.0),
                 (m, d, "paired", "f1_reproduced_from_parquet", float(np.array_equal(f1_pq, d10["f1"].to_numpy())), 1.0),
                 (m, d, "paired", "se10_max_abs_dev_vs_bundle", float(np.abs(se10 - d10.semantic_entropy.to_numpy()).max()), 0.0),
                 (m, d, "paired", "n", len(y), ref_any.n), (m, d, "paired", "n_wrong", int(y.sum()), ref_any.n_wrong)]
        for sig, r5, r10 in (("semantic_entropy", se5, d10.semantic_entropy.to_numpy()), ("discrete_semantic_entropy", dse5, dse10)):
            res = boot(y, r5, y, r10)
            ref = P[(P.model == m) & (P.dataset == d) & (P.signal == sig)].iloc[0]
            tag = "paired" if sig == "semantic_entropy" else "paired_discrete"
            rows += [(m, d, tag, "n_distinct_k5", len(np.unique(r5)), ref.n_distinct_k5),
                     (m, d, tag, "auroc_k5", res[0], ref.auroc_k5), (m, d, tag, "auroc_k5_lo", res[1][0], ref.lo_k5),
                     (m, d, tag, "auroc_k5_hi", res[1][1], ref.hi_k5),
                     (m, d, tag, "auroc_k10", res[2], ref.auroc_k10), (m, d, tag, "auroc_k10_lo", res[3][0], ref.lo_k10),
                     (m, d, tag, "auroc_k10_hi", res[3][1], ref.hi_k10),
                     (m, d, tag, "delta", res[4], ref.delta_k10_minus_k5), (m, d, tag, "delta_lo", res[5][0], ref.delta_lo),
                     (m, d, tag, "delta_hi", res[5][1], ref.delta_hi)]
        # (b) label sensitivity on the k = 5 file
        f1v = d5["f1"].to_numpy()
        ref = S[(S.model == m) & (S.dataset == d)].iloc[0]
        rows += [(m, d, "label", "accuracy_ge", (f1v >= .5).mean(), ref.accuracy_ge), (m, d, "label", "accuracy_gt", (f1v > .5).mean(), ref.accuracy_gt),
                 (m, d, "label", "n_flip", int(((f1v >= .5) & ~(f1v > .5)).sum()), ref.n_flip_correct_to_wrong),
                 (m, d, "label", "share_correct_at_0.5", (f1v == .5).sum() / (f1v >= .5).sum(), ref.share_correct_at_boundary_ge)]
        yge, ygt = (f1v < .5).astype(int), (f1v <= .5).astype(int)
        r = d5["semantic_entropy"].to_numpy()
        res = boot(yge, r, ygt, r)
        ref = A[(A.model == m) & (A.dataset == d) & (A.signal == "semantic_entropy")].iloc[0]
        rows += [(m, d, "label", "SE_auroc_ge", res[0], ref.auroc_ge), (m, d, "label", "SE_auroc_gt", res[2], ref.auroc_gt),
                 (m, d, "label", "SE_delta", res[4], ref.delta_gt_minus_ge), (m, d, "label", "SE_delta_lo", res[5][0], ref.delta_lo),
                 (m, d, "label", "SE_delta_hi", res[5][1], ref.delta_hi)]
        # (c) single-cluster share, re-derived from the cluster-id lists (not from n_semantic_clusters)
        for k, df in ((5, d5), (10, d10)):
            wr = df[df.wrong == 1]
            one = sum(len(set(json.loads(s))) == 1 for s in wr.semantic_cluster_ids)
            ci = binomtest(one, len(wr)).proportion_ci(confidence_level=0.95, method="exact")
            ref = C[(C.model == m) & (C.dataset == d) & (C.k == k)].iloc[0]
            rows += [(m, d, f"single_k{k}", "n_one_cluster", one, ref.n_wrong_single_cluster),
                     (m, d, f"single_k{k}", "share", one / len(wr), ref.share_wrong_single_cluster),
                     (m, d, f"single_k{k}", "ci_lo", ci.low, ref.ci_lo), (m, d, f"single_k{k}", "ci_hi", ci.high, ref.ci_hi)]
    out = pd.DataFrame(rows, columns=["model", "dataset", "analysis", "quantity", "independent", "pipeline"])
    out["abs_diff"] = (out["independent"].astype(float) - out["pipeline"].astype(float)).abs()
    out.to_csv(DERIVED / "independent_check.csv", index=False, float_format="%.8f", lineterminator="\n")
    print(out.groupby("analysis")["abs_diff"].max().to_string())
    print("max abs diff overall:", out["abs_diff"].max())
    return 0 if out["abs_diff"].max() < 1e-7 else 1


if __name__ == "__main__":
    sys.exit(main())
