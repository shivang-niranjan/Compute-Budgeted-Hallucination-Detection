"""Tier 2: signals that need the k sampled answers.

Cheap (no extra model):
  * agreement          fraction of samples whose normalised text equals the greedy answer
  * n_distinct         number of distinct normalised answers among the samples
  * lexical_entropy    discrete entropy over normalised-string clusters
  * naive_entropy      Farquhar eq. 1, Monte Carlo: mean over samples of the negative
                       length-normalised log-likelihood (as in the reference repo)

Needs the NLI model (config.NLI_MODEL):
  * semantic_entropy           Farquhar eq. 5, clusters by bidirectional entailment,
                               weights = renormalised exp(mean log-prob)
  * discrete_semantic_entropy  same clusters, weights = cluster counts / k
  * n_semantic_clusters

Clustering follows Farquhar 2024 Extended Data Fig. 1: greedy, compare each
new answer against the FIRST member of each existing cluster, with the
question prepended to both sides. NLI_RULE picks strict vs relaxed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import time

import numpy as np
import pandas as pd

from ..config import NLI_MODEL, NLI_RULE
from ..labels import lexical_cluster_ids, normalize

RISK_SIGN: Dict[str, int] = {
    "agreement": -1, "n_distinct": +1, "lexical_entropy": +1, "naive_entropy": +1,
    "semantic_entropy": +1, "discrete_semantic_entropy": +1, "n_semantic_clusters": +1,
}


# ---------------------------------------------------------------- weights ----
def _length_normalised_weights(sample_logprobs: Sequence[Sequence[float]],
                               n_tokens: Sequence[int]) -> np.ndarray:
    """exp(mean per-token log-prob) over answer tokens (EOS excluded), renormalised
    to sum to 1 across the k samples. Farquhar 2024 'length normalisation'."""
    means = []
    for lp, n in zip(sample_logprobs, n_tokens):
        lp = np.asarray(lp, dtype=float)[: int(n)]
        means.append(lp.mean() if len(lp) else -np.inf)
    means = np.asarray(means)
    if not np.isfinite(means).any():
        return np.full(len(means), 1.0 / len(means))
    w = np.exp(means - np.nanmax(means[np.isfinite(means)]))
    w[~np.isfinite(w)] = 0.0
    return w / w.sum() if w.sum() > 0 else np.full(len(means), 1.0 / len(means))


def entropy_over_clusters(cluster_ids: Sequence[int], weights: Optional[np.ndarray] = None) -> float:
    """-sum p(C) log p(C). weights=None -> discrete (counts). Returns nats."""
    ids = np.asarray(cluster_ids)
    k = len(ids)
    if k == 0:
        return float("nan")
    w = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, dtype=float)
    probs = np.array([w[ids == c].sum() for c in np.unique(ids)])
    probs = probs[probs > 0]
    return float(-(probs * np.log(probs)).sum())


def naive_entropy(sample_logprobs: Sequence[Sequence[float]], n_tokens: Sequence[int]) -> float:
    """Monte Carlo estimate of the (length-normalised) predictive entropy,
    Farquhar 2024 eq. 1 as implemented in jlko/semantic_uncertainty:
    -(1/k) * sum_i mean_token_logprob(s_i). EOS excluded. Higher = less sure."""
    vals = []
    for lp, n in zip(sample_logprobs, n_tokens):
        lp = np.asarray(lp, dtype=float)[: int(n)]
        if len(lp):
            vals.append(-lp.mean())
    return float(np.mean(vals)) if vals else float("nan")


# ------------------------------------------------------------ cheap tier 2 ----
def cheap_tier2_features(row) -> Dict[str, float]:
    samples: List[str] = list(row["samples_text"])
    if not samples:
        return dict(agreement=np.nan, n_distinct=np.nan, lexical_entropy=np.nan, naive_entropy=np.nan)
    g = normalize(row["greedy_text"])
    norm = [normalize(s) for s in samples]
    ids = lexical_cluster_ids(samples)
    return dict(
        agreement=float(np.mean([s == g for s in norm])),
        n_distinct=float(len(set(norm))),
        lexical_entropy=entropy_over_clusters(ids),
        naive_entropy=naive_entropy(row["samples_logprobs"], row["samples_n_tokens"]),
    )


def cheap_tier2_frame(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame([cheap_tier2_features(r) for _, r in df.iterrows()])
    feats.insert(0, "qid", df["qid"].values)
    return feats


# --------------------------------------------------------------- NLI tier 2 ----
class NLIClusterer:
    """Bidirectional-entailment clustering with an MNLI cross-encoder.

    Loads lazily; ~1.6 GB download for deberta-large-mnli. CPU is fine for a
    200-question file (a few minutes); use a GPU runtime for 4,000.
    """

    def __init__(self, model_name: str = NLI_MODEL, rule: str = NLI_RULE, device: Optional[str] = None,
                 batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.rule = rule
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.i_entail = labels["entailment"]
        self.i_contra = labels["contradiction"]
        self.batch_size = batch_size
        # Lifetime counters let one loaded clusterer serve several files. Callers
        # must take per-file deltas (semantic_tier2_frame does this) rather than
        # treating these cumulative values as one file's cost.
        self.n_pairs_scored = 0
        self.n_tokens_scored = 0

    def _predict(self, premises: List[str], hypotheses: List[str]) -> np.ndarray:
        import torch
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size],
                           return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            # Count non-padding tokens actually presented to DeBERTa. This replaces
            # the old fixed 40-token assumption on the analytic cost axis.
            self.n_tokens_scored += int(enc["attention_mask"].sum().item())
            with torch.inference_mode():
                out.append(self.model(**enc).logits.argmax(-1).cpu().numpy())
        self.n_pairs_scored += len(premises)
        return np.concatenate(out) if out else np.array([], dtype=int)

    def same_meaning(self, question: str, a: str, b: str) -> bool:
        pa_, pb_ = f"{question} {a}", f"{question} {b}"
        f, r = self._predict([pa_, pb_], [pb_, pa_])
        if self.rule == "strict":
            return bool(f == self.i_entail and r == self.i_entail)
        # relaxed: neither direction contradicts and at least one entails
        return bool(f != self.i_contra and r != self.i_contra and (f == self.i_entail or r == self.i_entail))

    def cluster(self, question: str, answers: Sequence[str]) -> List[int]:
        """Greedy clustering (Farquhar 2024, Extended Data Fig. 1). Identical
        normalised strings are merged first without calling the model."""
        reps: List[str] = []          # first member of each cluster
        ids: List[int] = []
        for a in answers:
            assigned = None
            for c, rep in enumerate(reps):
                if normalize(a) == normalize(rep) or self.same_meaning(question, a, rep):
                    assigned = c
                    break
            if assigned is None:
                reps.append(a)
                assigned = len(reps) - 1
            ids.append(assigned)
        return ids


def semantic_tier2_features(row, clusterer: NLIClusterer) -> Dict[str, object]:
    samples: List[str] = list(row["samples_text"])
    if not samples:
        return dict(semantic_entropy=np.nan, discrete_semantic_entropy=np.nan,
                    n_semantic_clusters=np.nan, semantic_cluster_ids=[])
    ids = clusterer.cluster(row["question"], samples)
    w = _length_normalised_weights(row["samples_logprobs"], row["samples_n_tokens"])
    return dict(
        semantic_entropy=entropy_over_clusters(ids, w),
        discrete_semantic_entropy=entropy_over_clusters(ids),
        n_semantic_clusters=float(len(set(ids))),
        semantic_cluster_ids=[int(i) for i in ids],
    )


def semantic_tier2_frame(df: pd.DataFrame, clusterer: Optional[NLIClusterer] = None) -> pd.DataFrame:
    """Compute semantic features and per-file cost/timing metadata.

    ``NLIClusterer`` is deliberately reused across files so its model is loaded
    once. Its counters are lifetime totals, therefore this function records
    counter deltas. Before 14 Nov 2026 it wrote the cumulative total, inflating
    the NLI FLOPs of every file after the first.
    """
    clusterer = clusterer or NLIClusterer()
    from tqdm.auto import tqdm

    start_pairs = int(getattr(clusterer, "n_pairs_scored", 0))
    start_tokens = int(getattr(clusterer, "n_tokens_scored", 0))
    rows, row_seconds = [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        # Include tokenisation, Python clustering and model inference in the
        # measured detector latency. Synchronise around the whole question so
        # CUDA's asynchronous execution cannot leak into the next row.
        try:
            import torch
            if torch.cuda.is_available() and str(getattr(clusterer, "device", "")).startswith("cuda"):
                torch.cuda.synchronize()
        except ImportError:                                      # pragma: no cover - pandas-only tests
            torch = None
        t0 = time.perf_counter()
        rows.append(semantic_tier2_features(row, clusterer))
        if torch is not None and torch.cuda.is_available() and str(getattr(clusterer, "device", "")).startswith("cuda"):
            torch.cuda.synchronize()
        row_seconds.append(time.perf_counter() - t0)

    feats = pd.DataFrame(rows)
    feats.insert(0, "qid", df["qid"].values)
    pairs = int(getattr(clusterer, "n_pairs_scored", 0)) - start_pairs
    tokens = int(getattr(clusterer, "n_tokens_scored", 0)) - start_tokens
    feats.attrs["nli_pairs_scored"] = pairs
    feats.attrs["nli_tokens_scored"] = tokens
    feats.attrs["nli_tokens_per_pair"] = (tokens / pairs) if pairs else np.nan
    feats.attrs["t_nli_s_per_question"] = row_seconds
    return feats


def as_risk(name: str, values) -> np.ndarray:
    return RISK_SIGN[name] * np.asarray(values, dtype=float)
