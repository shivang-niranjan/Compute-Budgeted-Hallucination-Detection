"""Tier 1: everything that falls out of the single greedy pass.

Features are computed over the answer tokens EXCLUDING the EOS token
(n_greedy_tokens), so a confidently-predicted EOS does not inflate every
mean. Each feature is returned twice conceptually: as the raw value and,
via RISK_SIGN, as a risk (higher = more likely wrong).

Includes the hidden-state probe (Farquhar's "embedding regression"
baseline): logistic regression on one saved layer/position, 5-fold CV,
out-of-fold probabilities so the AUROC is honest on small data. The L2
strength is chosen by an inner CV inside each training fold (29 Oct 2026;
a fixed C = 1.0 under-regularised the 1,536-2,048-dimensional probe).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import PROBE_CS, PROBE_INNER_SPLITS, SEED
from ..schema import unpack_hidden

# +1: larger value = more risk. -1: larger value = LESS risk (flip to get risk).
RISK_SIGN: Dict[str, int] = {
    "sum_logprob": -1, "mean_logprob": -1, "min_logprob": -1, "first_logprob": -1,
    "first_entropy": +1, "mean_entropy": +1, "max_entropy": +1,
    "n_tokens": +1,
    "p_true": -1, "p_true_logit_diff": -1,
}


def _answer_slice(row) -> slice:
    return slice(0, int(row["n_greedy_tokens"]))


def tier1_features(row) -> Dict[str, float]:
    s = _answer_slice(row)
    lp = np.asarray(row["greedy_logprobs"], dtype=float)[s]
    ent = np.asarray(row["greedy_entropies"], dtype=float)[s]
    if len(lp) == 0:                       # empty answer: model emitted EOS immediately
        return dict(sum_logprob=np.nan, mean_logprob=np.nan, min_logprob=np.nan, first_logprob=np.nan,
                    first_entropy=np.nan, mean_entropy=np.nan, max_entropy=np.nan, n_tokens=0,
                    p_true=row.get("p_true", np.nan), p_true_logit_diff=row.get("p_true_logit_diff", np.nan))
    return dict(
        sum_logprob=float(lp.sum()), mean_logprob=float(lp.mean()),
        min_logprob=float(lp.min()), first_logprob=float(lp[0]),
        first_entropy=float(ent[0]), mean_entropy=float(ent.mean()), max_entropy=float(ent.max()),
        n_tokens=int(len(lp)),
        p_true=float(row.get("p_true", np.nan)), p_true_logit_diff=float(row.get("p_true_logit_diff", np.nan)),
    )


def tier1_frame(df: pd.DataFrame) -> pd.DataFrame:
    """qid + one column per Tier 1 feature (raw values, not yet risks)."""
    feats = pd.DataFrame([tier1_features(r) for _, r in df.iterrows()])
    feats.insert(0, "qid", df["qid"].values)
    return feats


def as_risk(name: str, values) -> np.ndarray:
    return RISK_SIGN[name] * np.asarray(values, dtype=float)


# ------------------------------------------------------------- the probe ----
def probe_oof_risk(df: pd.DataFrame, y_wrong: np.ndarray, which: str = "tbg", layer_pos: int = -1,
                   n_splits: int = 5, C: Optional[float] = None, seed: int = SEED,
                   Cs: Sequence[float] = PROBE_CS, inner_splits: int = PROBE_INNER_SPLITS) -> np.ndarray:
    """Out-of-fold P(wrong) from a logistic-regression probe on hidden states.

    which     : "tbg" | "mean" | "slt" (see schema)
    layer_pos : index into hidden_layers (-1 = deepest saved layer)
    C         : None (default) = choose the L2 strength by `inner_splits`-fold CV on
                AUROC over `Cs`, inside each outer training fold (nested, so the
                out-of-fold AUROC stays honest). A float fixes C, which is how the
                tables before 29 Oct 2026 were made (C = 1.0): with ~1,600 training
                rows in 1,536-2,048 dimensions that fit separates the training set
                perfectly and scores 0.05-0.09 AUROC below the nested choice on
                every 2,000-row file (results/week6/probe_regularisation_sweep.csv).
    Returns a risk vector aligned with df (higher = more likely wrong).
    """
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = unpack_hidden(df, which)[:, layer_pos, :].astype(np.float64)
    y = np.asarray(y_wrong, dtype=int)
    oof = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        if C is None:
            inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
            lr = LogisticRegressionCV(Cs=list(Cs), cv=inner, scoring="roc_auc", max_iter=5000)
        else:
            lr = LogisticRegression(C=C, max_iter=5000)
        clf = make_pipeline(StandardScaler(), lr)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def probe_all_layers(df: pd.DataFrame, y_wrong: np.ndarray, which_list=("tbg", "mean", "slt"),
                     seed: int = SEED, C: Optional[float] = None) -> pd.DataFrame:
    """AUROC of the probe for every saved (position, layer), with the same nested-CV
    probe as the headline (pass C to reproduce the fixed-C tables). Used to pick the
    layer that goes into DECISIONS.md and for the layer figure."""
    from ..metrics import bootstrap_auroc
    layers: List[int] = list(df["hidden_layers"].iloc[0])
    rows = []
    for which in which_list:
        if f"hs_{which}" not in df.columns:
            continue
        for pos, layer in enumerate(layers):
            risk = probe_oof_risk(df, y_wrong, which=which, layer_pos=pos, seed=seed, C=C)
            rows.append(dict(which=which, layer=layer, **bootstrap_auroc(y_wrong, risk, seed=seed)))
    return pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
