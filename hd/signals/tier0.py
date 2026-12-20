"""Tier 0: predict failure from the question alone, before the model runs.

A model-agnostic P(IK) (Kadavath 2022, Section 5): frozen MiniLM sentence
embedding + log popularity (PopQA only; NaN -> 0 with an indicator) + question
length + wh-type + PopQA relationship type (one-hot, PopQA only), logistic
regression, 5-fold out-of-fold probabilities.
Cost at inference: one 22M-parameter forward pass and a dot product.
"""
from __future__ import annotations

from typing import Optional
import time

import numpy as np
import pandas as pd

from ..config import SEED, TIER0_EMBEDDER
from ..data import POPQA_PROPS, question_type

RISK_SIGN = {"tier0_prob": +1, "neg_log_popularity": +1}
_WH = ("who", "what", "which", "where", "when", "how", "why", "name", "in", "other")


def question_embeddings(questions, model_name: str = TIER0_EMBEDDER, batch_size: int = 64,
                        return_times: bool = False):
    """Embed questions; optionally measure batch-1 latency per question.

    Model loading is deliberately outside the timer. ``return_times=True`` uses
    batch size 1 because the cost protocol reports per-question latency at batch
    1 on the same T4 as the other detector stages.
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    items = list(questions)
    if not return_times:
        return model.encode(items, batch_size=batch_size, show_progress_bar=False,
                            normalize_embeddings=True)

    import torch
    embeddings, times = [], []
    for question in items:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        embedding = model.encode([question], batch_size=1, show_progress_bar=False,
                                 normalize_embeddings=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        embeddings.append(np.asarray(embedding)[0])
    return np.stack(embeddings), np.asarray(times, dtype=float)


def cheap_tier0_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Features that need no embedding model. neg_log_popularity is itself a risk
    signal on PopQA (rarer subject -> riskier).

    `prop_*` is a one-hot over PopQA's 16 relationship types (Mallen 2023 shows
    accuracy varies strongly by type; DECISIONS.md 2026-10-15). All zero on
    TriviaQA and on files generated before the column existed (week 3), so the
    feature matrix has the same columns on every file.
    """
    pop = df["popularity"].astype(float)
    out = pd.DataFrame({
        "qid": df["qid"].values,
        "q_len_words": df["question"].str.split().map(len).values,
        "log_popularity": np.log1p(pop.fillna(0)).values,
        "popularity_missing": pop.isna().astype(int).values,
        "neg_log_popularity": (-np.log1p(pop)).values,          # NaN on TriviaQA, by design
    })
    wh = df["question"].map(question_type)
    for w in _WH:
        out[f"wh_{w}"] = (wh == w).astype(int).values
    prop = df["prop"].fillna("").astype(str).str.strip() if "prop" in df.columns else pd.Series("", index=df.index)
    for p in POPQA_PROPS:
        out[f"prop_{p.replace(' ', '_')}"] = (prop.values == p).astype(int)
    return out


def tier0_oof_risk(df: pd.DataFrame, y_wrong, embeddings: Optional[np.ndarray] = None,
                   n_splits: int = 5, C: float = 1.0, seed: int = SEED) -> np.ndarray:
    """Out-of-fold P(wrong) from question-only features (+ embeddings if given)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cheap = cheap_tier0_frame(df).drop(columns=["qid", "neg_log_popularity"]).to_numpy(dtype=float)
    X = cheap if embeddings is None else np.hstack([cheap, np.asarray(embeddings, dtype=float)])
    y = np.asarray(y_wrong, dtype=int)
    oof = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof
