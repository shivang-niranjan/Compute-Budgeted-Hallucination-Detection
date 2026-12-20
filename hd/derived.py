"""Derived analyses computed from the ACCEPTED Lane-B bundle only (no generation, NLI or judge rerun).

Three analyses, all specified in DECISIONS.md Section 8 / Section 5:

  (a) k = 5 versus k = 10 semantic entropy (Section 8 item 5), frozen 2026-10-29 protocol: INSIDE the
      k = 10 file, the first five of its ten samples are the k = 5 condition and all ten the k = 10
      condition, so the greedy answer, labels and hidden states are identical across the two
      conditions. Paired-bootstrap interval of the AUROC difference over the same questions.
      The stored `semantic_cluster_ids` give the clusters of the first five directly (the clustering
      is greedy and sequential, so `cluster(answers)[:5] == cluster(answers[:5])`); the likelihood
      weights of the first five come from `samples_logprobs` / `samples_n_tokens` in the k = 10
      generation Parquet, which is pinned by SHA-256 and verified row by row against the bundle
      (qid, label-reproducing greedy text, full-ten semantic entropy, cluster counts) before use.
  (b) label sensitivity (Section 8, appendix line; Section 5): the frozen rule `F1 >= 0.5` versus a
      strict `F1 > 0.5`. Only answers at F1 == 0.5 exactly can flip (correct -> wrong).
  (c) the share of WRONG answers whose k samples fall in ONE semantic cluster
      (`n_semantic_clusters == 1`, Section 8 item 1), per model x dataset x k, with an exact
      Clopper-Pearson interval.

Conventions (same as hd.metrics): y_wrong = 1 for a wrong greedy answer; every signal is a risk
(higher = more likely wrong); AUROC = P(risk_wrong > risk_right), ties count 0.5; intervals are
percentile bootstrap over questions, 1,000 resamples, seed `hd.config.SEED` (= 20260928,
DECISIONS.md Section 3).

Inputs are read straight from the accepted zip with `zipfile` and from the generation Parquets with
pyarrow (only the sample columns, never the hidden states); nothing is extracted or modified.
Outputs are written only under the output directory (default `results/derived`).
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import beta as _beta
from sklearn.metrics import roc_auc_score

from . import judge as judge_mod
from .config import F1_THRESHOLD, MODELS, DATASETS, SEED
from .labels import max_f1
from .signals import tier0, tier1, tier2

N_BOOT = 1000
ALPHA = 0.05
KS = (5, 10)
K_FIRST = 5          # the k = 5 condition of analysis (a): the first K_FIRST of the k = 10 samples

# The accepted hd 0.3.3 Lane-B bundle (notes/lane_b_main_2026-11-16.md records this SHA-256).
ACCEPTED_BUNDLE = "results/week9/lane_b_main_16nov/hd_0.3.3_results_20261116_1136.zip"
ACCEPTED_BUNDLE_SHA256 = "fc6be95ee5c21158c977f170ba207d0003b2cbbd138c116cea3f74c62c7f13b0"

# The k = 10 generation files Lane B analysed (hd-gen-v1-1), scrubbed copies with identical data and
# clean metadata (DECISIONS.md 2026-10-29). Pinned here because no SHA256SUMS sits next to them.
K10_PARQUET_DIR = "/Users/wsankalp/Downloads/research_proposal/handoff/scrubbed_generation_files/hd-gen-v1-1"
K10_PARQUET_NAME = "gen_{model}_{dataset}_n2000_k10_v1.parquet"
K10_PARQUET_SHA256: Dict[Tuple[str, str], str] = {
    ("qwen1.5b", "triviaqa"): "dfda8874f16b81871b33e872749963a3f712d53d6d42d3c79d3f5fe0f5fdc2d4",
    ("qwen1.5b", "popqa"):    "9d1a1092222861d9edfa35dd3721500ccc09078451933cf80973603cd9875ebb",
    ("llama1b", "triviaqa"):  "870345dbe5c4079f217574def9c6130a7ac41533400a4cdb3590b9f48b27f0cc",
    ("llama1b", "popqa"):     "06581a27875a05e55f302a1b32cff57de579027f1133b25fbf74d00c3a0f4c4c",
}
K10_PARQUET_COLUMNS = ("qid", "greedy_text", "aliases", "samples_text", "samples_logprobs", "samples_n_tokens")
SE_TOL = 1e-9        # full-ten semantic entropy recomputed from the Parquet must match the bundle this closely

PAIRED_SIGNALS = ("semantic_entropy", "discrete_semantic_entropy")   # headline first
LABEL_SIGNALS = ("tier0_prob", "sum_logprob", "p_true", "probe_slt", "agreement",
                 "semantic_entropy", "discrete_semantic_entropy", "judge_p_yes")
CSV_FLOAT_FORMAT = "%.8f"

MODEL_NAMES = {"qwen1.5b": "Qwen2.5-1.5B", "llama1b": "Llama-3.2-1B"}
DATASET_NAMES = {"triviaqa": "TriviaQA", "popqa": "PopQA"}
CELLS: Tuple[Tuple[str, str], ...] = tuple((m, d) for m in MODELS for d in DATASETS)

_RISK_TABLES = (tier0.RISK_SIGN, tier1.RISK_SIGN, tier2.RISK_SIGN, judge_mod.RISK_SIGN)
# Label-trained out-of-fold predictors whose values are already risks of "wrong".
_ALREADY_RISK = {"probe_tbg", "probe_mean", "probe_slt"}


def risk_of(name: str, values) -> np.ndarray:
    """Orient a raw feature column as a risk (higher = more likely wrong)."""
    v = np.asarray(values, dtype=float)
    if name in _ALREADY_RISK:
        return v
    for table in _RISK_TABLES:
        if name in table:
            return table[name] * v
    raise KeyError(f"no risk orientation for signal {name!r}")


# ------------------------------------------------------------------ statistics --
def clopper_pearson(x: int, n: int, alpha: float = ALPHA) -> Tuple[float, float]:
    """Exact two-sided binomial interval for x successes in n trials."""
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if x == 0 else float(_beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(_beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


def _auroc(y: np.ndarray, r: np.ndarray) -> float:
    return float(roc_auc_score(y, r))


def paired_auroc_bootstrap(y_a, risk_a, y_b, risk_b, n_boot: int = N_BOOT, seed: int = SEED,
                           alpha: float = ALPHA) -> Dict[str, float]:
    """AUROC(b) - AUROC(a) over the SAME resampled questions, plus each AUROC's own interval.

    `a` and `b` are two (label, risk) pairs on the same n questions: for k = 5 vs 10 they differ in the
    risk (and, in the own-labels variant, in the label); for label sensitivity they differ in the label.
    One resample stream (`default_rng(seed).integers(0, n, n)`, as in hd.metrics.bootstrap_auroc) is used
    for everything, so when a pair shares labels the result equals
    `hd.metrics.paired_bootstrap_auroc_difference`, and each marginal interval equals
    `hd.metrics.bootstrap_auroc` with the same seed. A resample in which either label vector is
    single-class is skipped (counted in `n_boot_used`).
    """
    ya, yb = np.asarray(y_a, dtype=int), np.asarray(y_b, dtype=int)
    ra, rb = np.asarray(risk_a, dtype=float), np.asarray(risk_b, dtype=float)
    if not (len(ya) == len(yb) == len(ra) == len(rb)):
        raise ValueError("paired inputs must have the same length")
    ok = np.isfinite(ra) & np.isfinite(rb)
    ya, yb, ra, rb = ya[ok], yb[ok], ra[ok], rb[ok]
    n = len(ya)
    nan = float("nan")
    if n < 2 or len(np.unique(ya)) < 2 or len(np.unique(yb)) < 2:
        return dict(n=int(n), auroc_a=nan, lo_a=nan, hi_a=nan, auroc_b=nan, lo_b=nan, hi_b=nan,
                    diff=nan, diff_lo=nan, diff_hi=nan, n_boot_used=0)
    pa, pb = _auroc(ya, ra), _auroc(yb, rb)
    rng = np.random.default_rng(seed)
    sa, sb = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(ya[idx])) < 2 or len(np.unique(yb[idx])) < 2:
            continue
        sa.append(_auroc(ya[idx], ra[idx]))
        sb.append(_auroc(yb[idx], rb[idx]))
    if not sa:
        return dict(n=int(n), auroc_a=pa, lo_a=nan, hi_a=nan, auroc_b=pb, lo_b=nan, hi_b=nan,
                    diff=pb - pa, diff_lo=nan, diff_hi=nan, n_boot_used=0)
    sa, sb = np.asarray(sa), np.asarray(sb)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    lo_a, hi_a = np.percentile(sa, q)
    lo_b, hi_b = np.percentile(sb, q)
    d_lo, d_hi = np.percentile(sb - sa, q)
    return dict(n=int(n), auroc_a=pa, lo_a=float(lo_a), hi_a=float(hi_a),
                auroc_b=pb, lo_b=float(lo_b), hi_b=float(hi_b),
                diff=float(pb - pa), diff_lo=float(d_lo), diff_hi=float(d_hi), n_boot_used=int(len(sa)))


# ---------------------------------------------------------------------- loading --
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _member(zf: zipfile.ZipFile, name: str) -> str:
    """Resolve `name` inside the archive whether or not it carries a leading `results/`."""
    for cand in (f"results/{name}", name):
        if cand in zf.namelist():
            return cand
    raise KeyError(f"{name} not in archive")


def load_cell(zf: zipfile.ZipFile, model: str, dataset: str, k: int) -> pd.DataFrame:
    """qid, f1, wrong + every signal column of one accepted file (labels and features joined by qid)."""
    stem = f"{model}_{dataset}_k{k}"
    # round_trip: pandas' default float parser is not exact and can split or merge mathematically tied
    # scores (discrete semantic entropy takes few distinct values); the exact parser reproduces the
    # accepted AUROCs to machine precision.
    labels = pd.read_csv(io.BytesIO(zf.read(_member(zf, f"{stem}_labels.csv"))), float_precision="round_trip")
    feats = pd.read_csv(io.BytesIO(zf.read(_member(zf, f"{stem}_features.csv"))), float_precision="round_trip")
    if labels["qid"].duplicated().any() or feats["qid"].duplicated().any():
        raise ValueError(f"{stem}: duplicated qid")
    if set(labels["qid"]) != set(feats["qid"]):
        raise ValueError(f"{stem}: labels and features cover different questions")
    df = labels.merge(feats, on="qid", how="inner", validate="one_to_one")
    check_label_consistency(df, stem)
    return df.reset_index(drop=True)      # keep the accepted file order: bootstrap indices depend on it


def check_label_consistency(df: pd.DataFrame, where: str = "") -> None:
    """The frozen rule must reproduce the stored labels exactly, or the analysis is on the wrong file."""
    f1 = df["f1"].to_numpy(dtype=float)
    if not np.array_equal((f1 < F1_THRESHOLD).astype(int), df["wrong"].to_numpy(dtype=int)):
        raise ValueError(f"{where}: stored `wrong` is not `f1 < {F1_THRESHOLD}`")


# ------------------------------------------------------------ (a) k = 5 vs k = 10 --
def parse_cluster_ids(value) -> List[int]:
    """`semantic_cluster_ids` as stored in features.csv ("[0, 1, 2, 2]") or already a list -> list of ints."""
    if isinstance(value, str):
        value = json.loads(value)
    return [int(v) for v in value]


def discrete_entropy_from_counts(counts: Sequence[int]) -> float:
    """-sum (n_c/n) ln(n_c/n) from INTEGER cluster sizes, summed in sorted order so that two questions with
    the same partition of their samples get bit-identical values. `tier2.entropy_over_clusters` sums the
    same terms in `np.unique` label order and therefore separates mathematical ties by 1-3 ulp."""
    counts = sorted(int(c) for c in counts if int(c) > 0)
    n = sum(counts)
    if n == 0:
        return float("nan")
    return float(-sum((c / n) * np.log(c / n) for c in counts))


def discrete_entropy_from_ids(ids: Sequence[int]) -> float:
    return discrete_entropy_from_counts(Counter(int(i) for i in ids).values())


def first_k_semantic_features(ids: Sequence[int], sample_logprobs: Sequence[Sequence[float]],
                              n_tokens: Sequence[int], k: int = K_FIRST) -> Dict[str, float]:
    """Semantic-entropy features of the FIRST k samples of a row, from the stored cluster ids and the raw
    per-token log-probs. Equals what `tier2.semantic_tier2_features` returns on the row truncated to its
    first k samples (clustering is greedy and sequential, so `ids[:k]` are the clusters of `samples[:k]`;
    the likelihood weights are renormalised over the k samples alone). No NLI call is needed."""
    ids = [int(i) for i in ids]
    if len(ids) < k or len(sample_logprobs) < k or len(n_tokens) < k:
        raise ValueError(f"row has fewer than {k} samples")
    idk = ids[:k]
    w = tier2._length_normalised_weights(list(sample_logprobs)[:k], list(n_tokens)[:k])
    return dict(semantic_entropy=tier2.entropy_over_clusters(idk, w),
                discrete_semantic_entropy=discrete_entropy_from_ids(idk),
                n_semantic_clusters=float(len(set(idk))))


def k10_parquet_path(parquet_dir, model: str, dataset: str) -> Path:
    return Path(parquet_dir) / K10_PARQUET_NAME.format(model=model, dataset=dataset)


def load_k10_parquet(parquet_dir, model: str, dataset: str,
                     expected_sha256: Optional[Dict[Tuple[str, str], str]] = K10_PARQUET_SHA256) -> pd.DataFrame:
    """The sample columns of one k = 10 generation file (hidden states are never read). Refuses a file whose
    SHA-256 differs from the pin (`expected_sha256=None` skips the pin). Returns the frame plus
    `attrs['sha256']` and `attrs['path']`."""
    path = k10_parquet_path(parquet_dir, model, dataset)
    digest = sha256_file(path)
    if expected_sha256 is not None:
        want = expected_sha256.get((model, dataset))
        if want is None or digest != want:
            raise ValueError(f"{path.name}: SHA-256 {digest} != pinned {want}")
    missing = set(K10_PARQUET_COLUMNS) - set(pq.ParquetFile(path).schema_arrow.names)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    gen = pq.read_table(path, columns=list(K10_PARQUET_COLUMNS)).to_pandas()
    if gen["qid"].duplicated().any():
        raise ValueError(f"{path.name}: duplicated qid")
    for col in ("aliases", "samples_text", "samples_logprobs", "samples_n_tokens"):
        gen[col] = gen[col].map(lambda v: [x.tolist() if isinstance(x, np.ndarray) else x for x in v])
    gen.attrs["sha256"], gen.attrs["path"] = digest, str(path)
    return gen


def align_k10_parquet(cell: pd.DataFrame, gen: pd.DataFrame, where: str = "", se_tol: float = SE_TOL) -> pd.DataFrame:
    """Row-align the generation file to the accepted k = 10 cell (`cell` order is kept: bootstrap indices
    depend on it) and prove it is the file Lane B analysed. Raises on the first failure of:
      * every accepted qid is in the Parquet;
      * the frozen label rule on the Parquet's `greedy_text` and `aliases` reproduces the accepted `f1`
        exactly (hence `wrong`);
      * each row has exactly ten samples and ten stored cluster ids;
      * `n_semantic_clusters` equals the number of distinct stored ids;
      * the likelihood-weighted semantic entropy recomputed over ALL ten samples from the Parquet's
        `samples_logprobs` / `samples_n_tokens` and the stored ids equals the accepted `semantic_entropy`
        to `se_tol`, and the discrete one equals `discrete_semantic_entropy` to `se_tol`.
    Returns the aligned Parquet rows with a parsed `cluster_ids` column."""
    missing = set(cell["qid"]) - set(gen["qid"])
    if missing:
        raise ValueError(f"{where}: {len(missing)} accepted qids not in the generation file")
    g = gen.set_index("qid").loc[cell["qid"].to_numpy()].reset_index()
    f1 = np.array([max_f1(t, list(a)) for t, a in zip(g["greedy_text"], g["aliases"])], dtype=float)
    if not np.array_equal(f1, cell["f1"].to_numpy(dtype=float)):
        raise ValueError(f"{where}: greedy_text/aliases in the generation file do not reproduce the accepted f1 "
                         f"({int((f1 != cell['f1'].to_numpy(dtype=float)).sum())} rows differ)")
    ids = [parse_cluster_ids(v) for v in cell["semantic_cluster_ids"]]
    n_samples = g["samples_text"].map(len).to_numpy()
    if not (np.all(n_samples == 10) and all(len(i) == 10 for i in ids)):
        raise ValueError(f"{where}: expected ten samples and ten cluster ids on every row")
    if not all(len(set(i)) == int(n) for i, n in zip(ids, cell["n_semantic_clusters"])):
        raise ValueError(f"{where}: n_semantic_clusters does not match the stored cluster ids")
    se10 = np.array([tier2.entropy_over_clusters(i, tier2._length_normalised_weights(lp, nt))
                     for i, lp, nt in zip(ids, g["samples_logprobs"], g["samples_n_tokens"])])
    dse10 = np.array([tier2.entropy_over_clusters(i) for i in ids])
    dev_se = float(np.nanmax(np.abs(se10 - cell["semantic_entropy"].to_numpy(dtype=float))))
    dev_dse = float(np.nanmax(np.abs(dse10 - cell["discrete_semantic_entropy"].to_numpy(dtype=float))))
    if dev_se > se_tol or dev_dse > se_tol:
        raise ValueError(f"{where}: full-ten semantic entropy recomputed from the generation file deviates from "
                         f"the accepted column (SE {dev_se:.3e}, discrete {dev_dse:.3e} > {se_tol})")
    g["cluster_ids"] = ids
    g.attrs.update(gen.attrs)
    g.attrs["max_abs_dev_se10"], g.attrs["max_abs_dev_dse10"] = dev_se, dev_dse
    return g


def paired_k_frame(cell: pd.DataFrame, g: pd.DataFrame, k: int = K_FIRST) -> pd.DataFrame:
    """Per question: label, the stored full-ten features and the first-k features, in `cell` order.
    The k = 10 likelihood-weighted SE is the accepted column (verified equal to its recomputation by
    `align_k10_parquet`); the k = 10 discrete SE is recomputed from integer counts so that mathematical ties
    are exact in both conditions (`discrete_semantic_entropy_k10_stored` keeps the accepted column)."""
    first = pd.DataFrame([first_k_semantic_features(i, lp, nt, k=k)
                          for i, lp, nt in zip(g["cluster_ids"], g["samples_logprobs"], g["samples_n_tokens"])])
    return pd.DataFrame({
        "qid": cell["qid"].to_numpy(), "wrong": cell["wrong"].to_numpy(dtype=int),
        "semantic_entropy_k10": cell["semantic_entropy"].to_numpy(dtype=float),
        "discrete_semantic_entropy_k10": [discrete_entropy_from_ids(i) for i in g["cluster_ids"]],
        "discrete_semantic_entropy_k10_stored": cell["discrete_semantic_entropy"].to_numpy(dtype=float),
        "n_semantic_clusters_k10": cell["n_semantic_clusters"].to_numpy(dtype=float),
        f"semantic_entropy_k{k}": first["semantic_entropy"].to_numpy(),
        f"discrete_semantic_entropy_k{k}": first["discrete_semantic_entropy"].to_numpy(),
        f"n_semantic_clusters_k{k}": first["n_semantic_clusters"].to_numpy(),
    })


def paired_k_table(zf: zipfile.ZipFile, parquet_dir=K10_PARQUET_DIR, n_boot: int = N_BOOT, seed: int = SEED,
                   signals: Sequence[str] = PAIRED_SIGNALS,
                   expected_parquet_sha256: Optional[Dict[Tuple[str, str], str]] = K10_PARQUET_SHA256,
                   k: int = K_FIRST) -> pd.DataFrame:
    """One row per model x dataset x signal: AUROC of the first-k and the full-ten condition on the SAME
    questions and labels of the k = 10 file, with the paired bootstrap of (k = 10 - k = 5)."""
    rows = []
    for model, dataset in CELLS:
        cell = load_cell(zf, model, dataset, 10)
        gen = load_k10_parquet(parquet_dir, model, dataset, expected_sha256=expected_parquet_sha256)
        g = align_k10_parquet(cell, gen, where=f"{model}_{dataset}_k10")
        pf = paired_k_frame(cell, g, k=k)
        y = pf["wrong"].to_numpy()
        for sig in signals:
            r5, r10 = risk_of(sig, pf[f"{sig}_k{k}"]), risk_of(sig, pf[f"{sig}_k10"])
            res = paired_auroc_bootstrap(y, r5, y, r10, n_boot=n_boot, seed=seed)
            rows.append(dict(
                model=model, dataset=dataset, signal=sig, design=f"first_{k}_of_k10_same_file",
                n=res["n"], n_wrong=int(y.sum()),
                n_distinct_k5=int(np.unique(pf[f"{sig}_k{k}"]).size), n_distinct_k10=int(np.unique(pf[f"{sig}_k10"]).size),
                auroc_k5=res["auroc_a"], lo_k5=res["lo_a"], hi_k5=res["hi_a"],
                auroc_k10=res["auroc_b"], lo_k10=res["lo_b"], hi_k10=res["hi_b"],
                delta_k10_minus_k5=res["diff"], delta_lo=res["diff_lo"], delta_hi=res["diff_hi"],
                auroc_k10_stored_column=_auroc(y, risk_of(sig, pf[f"{sig}_k10_stored"])) if f"{sig}_k10_stored" in pf else res["auroc_b"],
                n_boot=n_boot, n_boot_used=res["n_boot_used"], seed=seed,
                source_parquet=Path(g.attrs["path"]).name, source_parquet_sha256=g.attrs["sha256"],
                max_abs_dev_se10=g.attrs["max_abs_dev_se10"], max_abs_dev_dse10=g.attrs["max_abs_dev_dse10"]))
    return pd.DataFrame(rows)


# --------------------------------------------------------- (b) label sensitivity --
def label_sensitivity_summary(zf: zipfile.ZipFile, k: int = 5) -> pd.DataFrame:
    """One line per model x dataset. `>=` is the frozen rule, `>` the strict one. A 'positive' label here
    is a CORRECT answer (the week-4 audit's wording: the inclusive boundary accepts a wrong answer that lands
    on F1 = 0.5). Only answers at F1 == 0.5 exactly can change label."""
    rows = []
    for model, dataset in CELLS:
        df = load_cell(zf, model, dataset, k)
        rows.append(label_sensitivity_row(df, model, dataset, k))
    return pd.DataFrame(rows)


def label_sensitivity_row(df: pd.DataFrame, model: str, dataset: str, k: int) -> Dict[str, object]:
    f1 = df["f1"].to_numpy(dtype=float)
    n = len(f1)
    correct_ge = f1 >= F1_THRESHOLD
    correct_gt = f1 > F1_THRESHOLD
    at = f1 == F1_THRESHOLD
    near = (np.abs(f1 - F1_THRESHOLD) < 1e-9) & ~at
    n_ge, n_gt, n_at = int(correct_ge.sum()), int(correct_gt.sum()), int(at.sum())
    return dict(
        model=model, dataset=dataset, k=k, n=n,
        n_correct_ge=n_ge, n_correct_gt=n_gt, n_wrong_ge=n - n_ge, n_wrong_gt=n - n_gt,
        accuracy_ge=n_ge / n, accuracy_gt=n_gt / n,
        n_flip_correct_to_wrong=int((correct_ge & ~correct_gt).sum()),
        n_flip_wrong_to_correct=int((~correct_ge & correct_gt).sum()),
        n_at_f1_exactly_0_5=n_at,
        share_correct_at_boundary_ge=(n_at / n_ge) if n_ge else float("nan"),
        share_correct_at_boundary_gt=(int((correct_gt & at).sum()) / n_gt) if n_gt else float("nan"),
        share_of_all_answers_at_boundary=n_at / n,
        n_near_boundary_not_exact=int(near.sum()))


def label_sensitivity_auroc(zf: zipfile.ZipFile, k: int = 5, n_boot: int = N_BOOT, seed: int = SEED,
                            signals: Sequence[str] = LABEL_SIGNALS) -> pd.DataFrame:
    """AUROC of the accepted risk scores against the frozen labels and against the strict labels, with a
    paired bootstrap of (strict - frozen). The scores are NOT refitted: the accepted probe and Tier-0 columns
    are out-of-fold predictions trained on the frozen labels, so for them this measures label sensitivity
    of the evaluation only."""
    rows = []
    for model, dataset in CELLS:
        df = load_cell(zf, model, dataset, k)
        f1 = df["f1"].to_numpy(dtype=float)
        y_ge = (f1 < F1_THRESHOLD).astype(int)      # frozen rule: wrong iff F1 < 0.5
        y_gt = (f1 <= F1_THRESHOLD).astype(int)     # strict rule:  wrong iff F1 <= 0.5
        for sig in signals:
            if sig not in df.columns:
                continue
            res = paired_auroc_bootstrap(y_ge, risk_of(sig, df[sig]), y_gt, risk_of(sig, df[sig]),
                                         n_boot=n_boot, seed=seed)
            rows.append(dict(
                model=model, dataset=dataset, k=k, signal=sig, n=res["n"],
                n_wrong_ge=int(y_ge.sum()), n_wrong_gt=int(y_gt.sum()),
                n_flip_correct_to_wrong=int((y_gt - y_ge).sum()),
                auroc_ge=res["auroc_a"], lo_ge=res["lo_a"], hi_ge=res["hi_a"],
                auroc_gt=res["auroc_b"], lo_gt=res["lo_b"], hi_gt=res["hi_b"],
                delta_gt_minus_ge=res["diff"], delta_lo=res["diff_lo"], delta_hi=res["diff_hi"],
                n_boot=n_boot, n_boot_used=res["n_boot_used"], seed=seed))
    return pd.DataFrame(rows)


# ------------------------------------------------------ (c) single-cluster share --
def single_cluster_row(df: pd.DataFrame, model: str, dataset: str, k: int) -> Dict[str, object]:
    wrong = df["wrong"].to_numpy(dtype=int) == 1
    single = df["n_semantic_clusters"].to_numpy(dtype=float) == 1
    n_wrong, x = int(wrong.sum()), int((wrong & single).sum())
    lo, hi = clopper_pearson(x, n_wrong)
    return dict(model=model, dataset=dataset, k=k, n_questions=len(df), n_wrong=n_wrong,
                n_wrong_single_cluster=x,
                share_wrong_single_cluster=(x / n_wrong) if n_wrong else float("nan"),
                ci_method="clopper_pearson_exact", ci_alpha=ALPHA, ci_lo=lo, ci_hi=hi)


def single_cluster_table(zf: zipfile.ZipFile) -> pd.DataFrame:
    rows = []
    for model, dataset in CELLS:
        for k in KS:
            rows.append(single_cluster_row(load_cell(zf, model, dataset, k), model, dataset, k))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ accepted cross-check --
def verify_against_accepted(zf: zipfile.ZipFile, tol: float = 1e-3, n_boot: int = N_BOOT) -> Dict[str, object]:
    """Recompute AUROC and bootstrap interval for the signals used here on the FULL accepted files and compare
    with the accepted `*_results.csv` rows. Raises when any value differs by more than `tol`. With the exact
    (`round_trip`) float parser in `load_cell`, the scores in features.csv are the values the accepted results
    were computed from, so every AUROC reproduces to machine precision; `max_abs_dev` reports the worst case.
    Returns n_checks (0 when the archive carries no results.csv), max_abs_dev and the per-signal maximum."""
    n_checks, worst, by_signal = 0, 0.0, {}
    for model, dataset in CELLS:
        for k in KS:
            try:
                acc = pd.read_csv(io.BytesIO(zf.read(_member(zf, f"{model}_{dataset}_k{k}_results.csv"))))
            except KeyError:
                return dict(n_checks=n_checks, max_abs_dev=worst, by_signal=by_signal)
            df = load_cell(zf, model, dataset, k)
            for sig in sorted(set(PAIRED_SIGNALS) | set(LABEL_SIGNALS)):
                row = acc[acc["signal"] == sig]
                if sig not in df.columns or row.empty:
                    continue
                r = risk_of(sig, df[sig])
                res = paired_auroc_bootstrap(df["wrong"], r, df["wrong"], r, n_boot=n_boot)
                for ours, theirs in ((res["auroc_a"], "auroc"), (res["lo_a"], "lo"), (res["hi_a"], "hi")):
                    dev = abs(ours - float(row.iloc[0][theirs]))
                    if dev > tol:
                        raise AssertionError(f"{model} {dataset} k={k} {sig} {theirs}: "
                                             f"{ours} != accepted {float(row.iloc[0][theirs])}")
                    worst = max(worst, dev)
                    by_signal[sig] = max(by_signal.get(sig, 0.0), dev)
                n_checks += 1
    return dict(n_checks=n_checks, max_abs_dev=worst, by_signal=by_signal)


# ---------------------------------------------------------------------- figures --
# Okabe-Ito colour-blind-safe palette.
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", vermillion="#D55E00",
          sky="#56B4E9", purple="#CC79A7", black="#000000", grey="#777777")
CELL_STYLE = {("qwen1.5b", "triviaqa"): (OI["blue"], "o"), ("qwen1.5b", "popqa"): (OI["orange"], "s"),
              ("llama1b", "triviaqa"): (OI["green"], "^"), ("llama1b", "popqa"): (OI["vermillion"], "D")}


def cell_label(model: str, dataset: str, newline: bool = True) -> str:
    return f"{MODEL_NAMES[model]}{chr(10) if newline else ' / '}{DATASET_NAMES[dataset]}"


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 100,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    })
    return plt


def _save(fig, out_dir: Path, stem: str) -> List[str]:
    paths = []
    for ext, kw in (("pdf", dict(metadata={"CreationDate": None, "Producer": "matplotlib"})),
                    ("png", dict(metadata={"Software": None}))):
        p = Path(out_dir) / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", **kw)
        paths.append(str(p))
    return paths


def figure_paired_k(paired: pd.DataFrame, out_dir: Path) -> List[str]:
    plt = _setup_matplotlib()
    d = paired[paired["signal"] == "semantic_entropy"]
    d = d.set_index(["model", "dataset"]).loc[list(CELLS)].reset_index()
    x = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for off, key, col, mk, lab in ((-0.12, "k5", OI["blue"], "o", "k = 5 (first five of ten)"),
                                   (0.12, "k10", OI["vermillion"], "s", "k = 10")):
        a1.errorbar(x + off, d[f"auroc_{key}"], yerr=[d[f"auroc_{key}"] - d[f"lo_{key}"], d[f"hi_{key}"] - d[f"auroc_{key}"]],
                    fmt=mk, color=col, capsize=3, ms=5, lw=1.2, label=lab)
    a1.set_xticks(x)
    a1.set_xticklabels([cell_label(m, ds, newline=False) for m, ds in zip(d["model"], d["dataset"])],
                       rotation=30, ha="right")
    a1.set_ylabel("AUROC (semantic entropy)")
    a1.set_ylim(top=float(d["hi_k10"].max()) + 0.03)
    a1.set_title("(a) AUROC at k = 5 and k = 10", loc="left")
    a1.legend(frameon=False, loc="upper left", ncol=2)
    a2.errorbar(d["delta_k10_minus_k5"], x, xerr=[d["delta_k10_minus_k5"] - d["delta_lo"], d["delta_hi"] - d["delta_k10_minus_k5"]],
                fmt="o", color=OI["black"], capsize=3, ms=5, lw=1.2)
    a2.axvline(0, color=OI["grey"], lw=0.8, ls="--")
    a2.set_yticks(x)
    a2.set_yticklabels([cell_label(m, ds, newline=False) for m, ds in zip(d["model"], d["dataset"])])
    a2.invert_yaxis()
    a2.set_xlabel("\u0394 AUROC (k=10 \u2212 k=5)")
    a2.set_title("(b) Paired difference, 95% CI", loc="left")
    fig.tight_layout()
    paths = _save(fig, out_dir, "fig_paired_k5_vs_k10_semantic_entropy")
    plt.close(fig)
    return paths


def figure_label_sensitivity(summary: pd.DataFrame, aur: pd.DataFrame, out_dir: Path) -> List[str]:
    plt = _setup_matplotlib()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.8), gridspec_kw=dict(width_ratios=[1, 1.5]))
    s = summary.set_index(["model", "dataset"]).loc[list(CELLS)].reset_index()
    x = np.arange(len(s))
    cols = [CELL_STYLE[(m, ds)][0] for m, ds in zip(s["model"], s["dataset"])]
    a1.bar(x, 100 * s["share_correct_at_boundary_ge"], color=cols, edgecolor=OI["black"], lw=0.6)
    for xi, v, n in zip(x, 100 * s["share_correct_at_boundary_ge"], s["n_flip_correct_to_wrong"]):
        a1.text(xi, v + 0.08, f"{n}", ha="center", va="bottom", fontsize=8)
    a1.set_xticks(x)
    a1.set_xticklabels([cell_label(m, ds, newline=False) for m, ds in zip(s["model"], s["dataset"])],
                       rotation=30, ha="right", fontsize=7)
    a1.set_ylabel("Correct answers at F1 = 0.5 exactly (%)")
    a1.set_title("(a) Share that flips under F1 > 0.5\n(label = count)", loc="left")
    a1.set_ylim(0, max(1.0, 100 * s["share_correct_at_boundary_ge"].max() * 1.25))
    sigs = [sg for sg in LABEL_SIGNALS if sg in set(aur["signal"])]
    ypos = np.arange(len(sigs))
    for j, (m, ds) in enumerate(CELLS):
        sub = aur[(aur["model"] == m) & (aur["dataset"] == ds)].set_index("signal").reindex(sigs)
        col, mk = CELL_STYLE[(m, ds)]
        off = (j - 1.5) * 0.17
        a2.errorbar(sub["delta_gt_minus_ge"], ypos + off,
                    xerr=[sub["delta_gt_minus_ge"] - sub["delta_lo"], sub["delta_hi"] - sub["delta_gt_minus_ge"]],
                    fmt=mk, color=col, capsize=2, ms=4, lw=1.0, label=cell_label(m, ds, newline=False))
    a2.axvline(0, color=OI["grey"], lw=0.8, ls="--")
    a2.set_yticks(ypos)
    a2.set_yticklabels(sigs)
    a2.invert_yaxis()
    a2.set_xlabel("\u0394 AUROC (strict \u2212 frozen)")
    a2.set_title("(b) AUROC change, paired 95% CI", loc="left")
    h, lab = a2.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, lab, frameon=False, fontsize=7, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    paths = _save(fig, out_dir, "fig_label_sensitivity_f1_boundary")
    plt.close(fig)
    return paths


def figure_single_cluster(sc: pd.DataFrame, out_dir: Path) -> List[str]:
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    x = np.arange(len(CELLS))
    for off, k, col, mk in ((-0.1, 5, OI["blue"], "o"), (0.1, 10, OI["vermillion"], "s")):
        d = sc[sc["k"] == k].set_index(["model", "dataset"]).loc[list(CELLS)]
        v = 100 * d["share_wrong_single_cluster"].to_numpy()
        ax.errorbar(x + off, v, yerr=[v - 100 * d["ci_lo"].to_numpy(), 100 * d["ci_hi"].to_numpy() - v],
                    fmt=mk, color=col, capsize=3, ms=5, lw=1.2, label=f"k = {k}")
    ax.set_xticks(x)
    ax.set_xticklabels([cell_label(m, ds) for m, ds in CELLS])
    ax.set_ylabel("Wrong answers whose samples\nform one semantic cluster (%)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    paths = _save(fig, out_dir, "fig_wrong_single_cluster_share")
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------- tables --
def _n(x: float, d: int = 3) -> str:
    """LaTeX number with a proper minus sign."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def _ci(v: float, lo: float, hi: float, d: int = 3) -> str:
    return f"{_n(v, d)} [{_n(lo, d)}, {_n(hi, d)}]"


def _tex(lines: Iterable[str]) -> str:
    return "\n".join(lines) + "\n"


def table_paired_k(paired: pd.DataFrame) -> str:
    d = paired
    hdr = ["% Generated by hd/derived.py; k = 5 (first five of the ten samples) vs k = 10 inside the k = 10 file, same greedy answer "
           "and labels, paired bootstrap (1,000 resamples, seed 20260928).",
           "\\begin{tabular}{llrcccc}", "\\toprule",
           "Model & Dataset & $n$ & Signal & AUROC $k{=}5$ & AUROC $k{=}10$ & $\\Delta$ ($k{=}10$ $-$ $k{=}5$) \\\\",
           "\\midrule"]
    body = []
    for (m, ds) in CELLS:
        for sig in PAIRED_SIGNALS:
            r = d[(d["model"] == m) & (d["dataset"] == ds) & (d["signal"] == sig)].iloc[0]
            name = "SE" if sig == "semantic_entropy" else "Discrete SE"
            body.append(f"{MODEL_NAMES[m]} & {DATASET_NAMES[ds]} & {int(r['n'])} & {name} & "
                        f"{_ci(r['auroc_k5'], r['lo_k5'], r['hi_k5'])} & {_ci(r['auroc_k10'], r['lo_k10'], r['hi_k10'])} & "
                        f"{_ci(r['delta_k10_minus_k5'], r['delta_lo'], r['delta_hi'])} \\\\")
    return _tex(hdr + body + ["\\bottomrule", "\\end{tabular}"])


def table_label_sensitivity(summary: pd.DataFrame, aur: pd.DataFrame) -> str:
    hdr = ["% Generated by hd/derived.py; frozen rule F1 >= 0.5 versus strict F1 > 0.5, k = 5 files.",
           "\\begin{tabular}{llrcccrc}", "\\toprule",
           "Model & Dataset & $n$ & Acc.\\ ($\\geq$) & Acc.\\ ($>$) & Flipped & Correct at 0.5 (\\%) & $\\Delta$AUROC SE (strict $-$ frozen) \\\\",
           "\\midrule"]
    body = []
    for (m, ds) in CELLS:
        s = summary[(summary["model"] == m) & (summary["dataset"] == ds)].iloc[0]
        a = aur[(aur["model"] == m) & (aur["dataset"] == ds) & (aur["signal"] == "semantic_entropy")].iloc[0]
        body.append(f"{MODEL_NAMES[m]} & {DATASET_NAMES[ds]} & {int(s['n'])} & {_n(s['accuracy_ge'])} & {_n(s['accuracy_gt'])} & "
                    f"{int(s['n_flip_correct_to_wrong'])} & {_n(100 * s['share_correct_at_boundary_ge'], 1)} & "
                    f"{_ci(a['delta_gt_minus_ge'], a['delta_lo'], a['delta_hi'], 4)} \\\\")
    return _tex(hdr + body + ["\\bottomrule", "\\end{tabular}"])


def table_single_cluster(sc: pd.DataFrame) -> str:
    hdr = ["% Generated by hd/derived.py; exact Clopper-Pearson 95% intervals.",
           "\\begin{tabular}{llrrrc}", "\\toprule",
           "Model & Dataset & $k$ & Wrong & One cluster & Share (\\%) [95\\% CI] \\\\", "\\midrule"]
    body = []
    for (m, ds) in CELLS:
        for k in KS:
            r = sc[(sc["model"] == m) & (sc["dataset"] == ds) & (sc["k"] == k)].iloc[0]
            body.append(f"{MODEL_NAMES[m]} & {DATASET_NAMES[ds]} & {k} & {int(r['n_wrong'])} & {int(r['n_wrong_single_cluster'])} & "
                        f"{_ci(100 * r['share_wrong_single_cluster'], 100 * r['ci_lo'], 100 * r['ci_hi'], 1)} \\\\")
    return _tex(hdr + body + ["\\bottomrule", "\\end{tabular}"])


# -------------------------------------------------------------------------- run --
def _write_csv(df: pd.DataFrame, path: Path) -> str:
    df.to_csv(path, index=False, float_format=CSV_FLOAT_FORMAT, lineterminator="\n")
    return str(path)


def run(bundle: Path, out_dir: Path, n_boot: int = N_BOOT, seed: int = SEED,
        expected_sha256: Optional[str] = ACCEPTED_BUNDLE_SHA256, figures: bool = True,
        check_n_boot: int = N_BOOT, k10_parquet_dir=K10_PARQUET_DIR,
        expected_parquet_sha256: Optional[Dict[Tuple[str, str], str]] = K10_PARQUET_SHA256) -> Dict[str, object]:
    """Compute everything and write CSVs, LaTeX snippets, figures and a manifest under `out_dir`.
    Refuses to run on an archive whose SHA-256 differs from `expected_sha256` (None skips the pin), and on a
    k = 10 generation Parquet whose SHA-256 differs from `expected_parquet_sha256` (None skips that pin)."""
    bundle, out_dir = Path(bundle), Path(out_dir)
    digest = sha256_file(bundle)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{bundle.name}: SHA-256 {digest} != accepted {expected_sha256}")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as zf:
        checks = verify_against_accepted(zf, n_boot=check_n_boot)
        paired = paired_k_table(zf, parquet_dir=k10_parquet_dir, n_boot=n_boot, seed=seed,
                                expected_parquet_sha256=expected_parquet_sha256)
        lab_sum = label_sensitivity_summary(zf)
        lab_auc = label_sensitivity_auroc(zf, n_boot=n_boot, seed=seed)
        single = single_cluster_table(zf)
    # The two 1e-16-level deviations are kept at full precision in the manifest, not rounded to 0 in the CSV.
    csvs = [_write_csv(paired.drop(columns=["max_abs_dev_se10", "max_abs_dev_dse10"]),
                       out_dir / "paired_k5_vs_k10_semantic_entropy.csv"),
            _write_csv(lab_sum, out_dir / "label_sensitivity_summary.csv"),
            _write_csv(lab_auc, out_dir / "label_sensitivity_auroc.csv"),
            _write_csv(single, out_dir / "wrong_single_cluster_share.csv")]
    tables = []
    for name, text in (("table_paired_k5_vs_k10.tex", table_paired_k(paired)),
                       ("table_label_sensitivity.tex", table_label_sensitivity(lab_sum, lab_auc)),
                       ("table_wrong_single_cluster_share.tex", table_single_cluster(single))):
        p = out_dir / "tables" / name
        p.write_bytes(text.encode("utf-8"))
        tables.append(str(p))
    figs: List[str] = []
    if figures:
        figs += figure_paired_k(paired, out_dir / "figures")
        figs += figure_label_sensitivity(lab_sum, lab_auc, out_dir / "figures")
        figs += figure_single_cluster(single, out_dir / "figures")
    per_cell = paired.drop_duplicates(["model", "dataset"]).set_index(["model", "dataset"])
    k10_parquets = {f"{m}_{ds}": dict(file=per_cell.loc[(m, ds), "source_parquet"],
                                      sha256=per_cell.loc[(m, ds), "source_parquet_sha256"],
                                      n_rows_used=int(per_cell.loc[(m, ds), "n"]),
                                      max_abs_dev_se10=float(per_cell.loc[(m, ds), "max_abs_dev_se10"]),
                                      max_abs_dev_dse10=float(per_cell.loc[(m, ds), "max_abs_dev_dse10"]))
                    for m, ds in CELLS}
    manifest = dict(bundle=bundle.name, bundle_sha256=digest, seed=seed, n_boot=n_boot, alpha=ALPHA,
                    f1_threshold=F1_THRESHOLD, accepted_crosschecks=checks["n_checks"], accepted_max_abs_dev=checks["max_abs_dev"],
                    accepted_max_abs_dev_by_signal={k: v for k, v in sorted(checks["by_signal"].items())},
                    paired_k_design=f"first_{K_FIRST}_of_k10_same_file", k10_parquet_dir=str(k10_parquet_dir),
                    k10_parquets=k10_parquets, csvs=[Path(c).name for c in csvs],
                    tables=[Path(t).name for t in tables], figures=[Path(f).name for f in figs])
    (out_dir / "derived_manifest.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return dict(csvs=csvs, tables=tables, figures=figs, manifest=manifest,
                paired=paired, label_summary=lab_sum, label_auroc=lab_auc, single_cluster=single)
