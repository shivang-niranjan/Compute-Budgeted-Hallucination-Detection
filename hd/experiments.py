"""Leakage-safe stacked detectors for Experiment 3.

The paper reports one logistic-regression stack for every cost tier.  Each
stack uses all detector signals available up to that tier and is evaluated by
five-fold outer cross-validation.  The two learned inputs (the question-only
Tier-0 model and the hidden-state probe) are re-fit inside every outer fold:

* the outer test rows are never used to train a base detector or the stack;
* the outer training rows receive five-fold cross-fitted base predictions;
* the five predictions for each outer test row are averaged.

This extra cross-fitting matters.  Reusing the global out-of-fold probe and
Tier-0 columns would let labels from an outer test fold influence some of the
meta-model's training features.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from . import judge as judge_mod
from .config import PROBE_CS, PROBE_INNER_SPLITS, PROBE_LAYER_POS, PROBE_WHICH, SEED
from .metrics import (
    SignalSpec,
    aurac,
    bootstrap_auroc,
    evaluate_signals,
    paired_bootstrap_auroc_difference,
    prr,
)
from .schema import unpack_hidden
from .signals import tier0, tier1, tier2

# Each underlying detector enters once: P(True) and the judge use their
# headline probability. Their logit-difference rows are monotone re-expressions
# kept for individual diagnostics, not extra detector inputs. The stack also
# uses only the frozen headline hidden-state probe (middle layer, SLT).
_TIER0 = ("tier0_prob",)
_TIER1 = (
    "sum_logprob", "mean_logprob", "min_logprob", "first_logprob",
    "first_entropy", "mean_entropy", "max_entropy", "n_tokens",
    "p_true", "probe_slt",
)
_TIER2 = (
    "agreement", "n_distinct", "lexical_entropy", "naive_entropy",
    "semantic_entropy", "discrete_semantic_entropy", "n_semantic_clusters",
)
_TIER3 = ("judge_p_yes",)

# Public, immutable view used by tests and the notebook manifest.
TIER_SIGNALS: Mapping[int, Tuple[str, ...]] = {
    0: _TIER0,
    1: _TIER1,
    2: _TIER2,
    3: _TIER3,
}


def signals_through_tier(tier: int, dataset: str) -> Tuple[str, ...]:
    """Return the pre-registered cumulative signal list for one stack.

    ``neg_log_popularity`` is PopQA-only.  ``probe_slt`` is the frozen headline
    probe; the other probe positions are diagnostics and are not extra stack
    inputs.  The judge probability is kept once because its logit difference
    has exactly the same ranking.
    """
    if tier not in TIER_SIGNALS:
        raise ValueError(f"tier must be one of {tuple(TIER_SIGNALS)}, got {tier}")
    names = list(_TIER0)
    if dataset == "popqa":
        names.append("neg_log_popularity")
    for level in range(1, tier + 1):
        names.extend(TIER_SIGNALS[level])
    return tuple(names)


def _validate_binary(y_wrong: Sequence[int], n_splits: int, where: str) -> np.ndarray:
    y = np.asarray(y_wrong, dtype=int)
    if len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError(f"{where}: y_wrong must be a non-empty binary vector")
    counts = np.bincount(y, minlength=2)
    if counts.min() < n_splits:
        raise ValueError(
            f"{where}: need at least {n_splits} rows of each class, got "
            f"right={counts[0]}, wrong={counts[1]}"
        )
    return y


def _scalar_estimator(seed: int = SEED, C: float = 1.0):
    """Fold-local imputation, scaling and the frozen L2 logistic stack."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000, random_state=seed),
    )


def stack_oof_risk(features: pd.DataFrame, y_wrong: Sequence[int], signals: Sequence[str],
                   n_splits: int = 5, seed: int = SEED) -> np.ndarray:
    """Five-fold OOF risk for scalar inputs that need no label-trained base model.

    Final project results should call :func:`tier_stack_oof_risks`, which
    rebuilds ``tier0_prob`` and ``probe_slt`` inside every outer fold.  This
    smaller helper is useful for tests and for stacks containing only raw
    detector outputs.
    """
    missing = [name for name in signals if name not in features]
    if missing:
        raise KeyError(f"stack inputs missing from features: {missing}")
    y = _validate_binary(y_wrong, n_splits, "stack_oof_risk")
    X = features.loc[:, list(signals)].to_numpy(dtype=float)
    out = np.full(len(y), np.nan)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(cv.split(X, y)):
        model = _scalar_estimator(seed + fold)
        model.fit(X[train], y[train])
        out[test] = model.predict_proba(X[test])[:, 1]
    return out


def _align(generation: pd.DataFrame, features: pd.DataFrame,
           labels: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for name, frame in (("generation", generation), ("features", features), ("labels", labels)):
        if "qid" not in frame:
            raise KeyError(f"{name} has no qid column")
        if frame["qid"].duplicated().any():
            raise ValueError(f"{name} has duplicate qids")
    qids = labels["qid"].astype(str).tolist()
    g = generation.assign(qid=generation["qid"].astype(str)).set_index("qid", drop=False)
    f = features.assign(qid=features["qid"].astype(str)).set_index("qid", drop=False)
    missing_g = sorted(set(qids) - set(g.index))
    missing_f = sorted(set(qids) - set(f.index))
    if missing_g or missing_f:
        raise ValueError(
            f"cannot align stack inputs: {len(missing_g)} generation qids and "
            f"{len(missing_f)} feature qids are missing"
        )
    g = g.loc[qids].reset_index(drop=True)
    f = f.loc[qids].reset_index(drop=True)
    l = labels.reset_index(drop=True).copy()
    return g, f, l


def _align_supplied_embeddings(generation: pd.DataFrame, labels: pd.DataFrame,
                               embeddings: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Reorder caller-supplied embeddings to the labels/qid order.

    ``_align`` may reorder generation rows. A mere length check would silently
    attach the wrong question embedding whenever an API caller supplied an
    unaligned frame, even though the hand-off notebooks pre-align their rows.
    """
    if embeddings is None:
        return None
    values = np.asarray(embeddings, dtype=float)
    if len(values) != len(generation):
        raise ValueError(f"embeddings have {len(values)} rows for {len(generation)} questions")
    generation_qids = generation["qid"].astype(str).tolist()
    label_qids = labels["qid"].astype(str).tolist()
    if len(set(generation_qids)) != len(generation_qids):
        raise ValueError("generation has duplicate qids")
    position = {qid: index for index, qid in enumerate(generation_qids)}
    missing = sorted(set(label_qids) - set(position))
    if missing:
        raise ValueError(f"cannot align embeddings: {len(missing)} label qids are missing")
    return values[[position[qid] for qid in label_qids]]


def _oriented_features(generation: pd.DataFrame, features: pd.DataFrame,
                       dataset: str) -> pd.DataFrame:
    """Build one scalar risk column per stack input, aligned by row."""
    out = pd.DataFrame({"qid": features["qid"].values})
    cheap0 = tier0.cheap_tier0_frame(generation)
    out["tier0_prob"] = features["tier0_prob"].to_numpy(dtype=float)
    if dataset == "popqa":
        out["neg_log_popularity"] = cheap0["neg_log_popularity"].to_numpy(dtype=float)
    for name in _TIER1:
        if name == "probe_slt":
            out[name] = features[name].to_numpy(dtype=float)
        else:
            out[name] = tier1.as_risk(name, features[name])
    for name in _TIER2:
        out[name] = tier2.as_risk(name, features[name])
    if "judge_p_yes" in features:
        out["judge_p_yes"] = judge_mod.as_risk("judge_p_yes", features["judge_p_yes"])
    return out


def _tier0_matrix(generation: pd.DataFrame, embeddings: np.ndarray) -> np.ndarray:
    cheap = tier0.cheap_tier0_frame(generation).drop(
        columns=["qid", "neg_log_popularity"]
    ).to_numpy(dtype=float)
    emb = np.asarray(embeddings, dtype=float)
    if len(emb) != len(generation):
        raise ValueError(f"Tier-0 embeddings have {len(emb)} rows for {len(generation)} questions")
    return np.hstack([cheap, emb])


def _fixed_base_estimator(C: float, seed: int):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000, random_state=seed),
    )


def _probe_c(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    splits = min(PROBE_INNER_SPLITS, int(np.bincount(y, minlength=2).min()))
    if splits < 2:
        raise ValueError("probe regularisation needs at least two rows of each class")
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(
            Cs=list(PROBE_CS), cv=cv, scoring="roc_auc", max_iter=5000,
            random_state=seed,
        ),
    )
    model.fit(X, y)
    # scikit-learn 1.10 changes C_ from a one-element array to a scalar.
    return float(np.ravel(model.named_steps["logisticregressioncv"].C_)[0])


def _crossfit_base(train_X: np.ndarray, train_y: np.ndarray, test_X: np.ndarray,
                   kind: str, seed: int, n_splits: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Leakage-free base predictions for one outer stack fold.

    Each outer-training row is predicted by a base model that did not see that
    row or its label.  Each outer-test prediction is the mean of the models
    fitted to the inner training halves.
    """
    _validate_binary(train_y, n_splits, f"{kind} base cross-fit")
    train_pred = np.full(len(train_y), np.nan)
    test_pred = []
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (fit_idx, held_idx) in enumerate(cv.split(train_X, train_y)):
        fold_seed = seed + fold
        C = _probe_c(train_X[fit_idx], train_y[fit_idx], fold_seed) if kind == "probe" else 1.0
        model = _fixed_base_estimator(C=C, seed=fold_seed)
        model.fit(train_X[fit_idx], train_y[fit_idx])
        train_pred[held_idx] = model.predict_proba(train_X[held_idx])[:, 1]
        test_pred.append(model.predict_proba(test_X)[:, 1])
    if np.isnan(train_pred).any():  # pragma: no cover - defensive assertion
        raise RuntimeError(f"{kind} cross-fit left rows without predictions")
    return train_pred, np.mean(np.vstack(test_pred), axis=0)


def _stack_oof_from_inputs(qids: Sequence[object], y_wrong: Sequence[int],
                           scalar: pd.DataFrame, X_tier0: np.ndarray,
                           X_probe: np.ndarray,
                           signal_sets: Mapping[int, Sequence[str]],
                           n_splits: int, base_splits: int, seed: int) -> pd.DataFrame:
    """Shared nested OOF engine for in-domain and transferable stacks."""
    requested = tuple(sorted(int(t) for t in signal_sets))
    if not requested:
        raise ValueError("at least one stack tier is required")
    y = _validate_binary(y_wrong, n_splits, "tier stacks")
    if not (len(qids) == len(y) == len(scalar) == len(X_tier0) == len(X_probe)):
        raise ValueError("stack inputs do not have the same number of rows")
    required = {name for names in signal_sets.values() for name in names}
    missing = sorted(required - set(scalar.columns))
    if missing:
        raise KeyError(f"stack inputs missing from this analysis: {missing}")

    predictions = pd.DataFrame({"qid": list(qids), "wrong": y})
    for tier_no in requested:
        predictions[f"stack_tier{tier_no}"] = np.nan

    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for outer_fold, (train, test) in enumerate(outer.split(scalar, y)):
        fold_seed = seed + 100 * outer_fold
        train_scalar = scalar.iloc[train].reset_index(drop=True).copy()
        test_scalar = scalar.iloc[test].reset_index(drop=True).copy()
        train_t0, test_t0 = _crossfit_base(
            X_tier0[train], y[train], X_tier0[test], "tier0", fold_seed + 10,
            n_splits=base_splits,
        )
        train_probe, test_probe = _crossfit_base(
            X_probe[train], y[train], X_probe[test], "probe", fold_seed + 20,
            n_splits=base_splits,
        )
        train_scalar["tier0_prob"], test_scalar["tier0_prob"] = train_t0, test_t0
        train_scalar["probe_slt"], test_scalar["probe_slt"] = train_probe, test_probe

        for tier_no in requested:
            names = list(signal_sets[tier_no])
            model = _scalar_estimator(seed=fold_seed + tier_no)
            model.fit(train_scalar[names].to_numpy(dtype=float), y[train])
            predictions.loc[test, f"stack_tier{tier_no}"] = model.predict_proba(
                test_scalar[names].to_numpy(dtype=float)
            )[:, 1]

    stack_cols = [f"stack_tier{t}" for t in requested]
    if predictions[stack_cols].isna().any().any():  # pragma: no cover - defensive assertion
        raise RuntimeError("stack cross-validation left rows without predictions")
    return predictions


def tier_stack_oof_risks(generation: pd.DataFrame, features: pd.DataFrame,
                         labels: pd.DataFrame, dataset: Optional[str] = None,
                         tier0_embeddings: Optional[np.ndarray] = None,
                         tiers: Iterable[int] = (0, 1, 2, 3), n_splits: int = 5,
                         base_splits: int = 5, seed: int = SEED) -> pd.DataFrame:
    """Return leakage-safe OOF predictions for the cumulative tier stacks."""
    tier0_embeddings = _align_supplied_embeddings(generation, labels, tier0_embeddings)
    generation, features, labels = _align(generation, features, labels)
    if "wrong" not in labels:
        raise KeyError("labels has no wrong column")
    y = _validate_binary(labels["wrong"].to_numpy(), n_splits, "tier stacks")
    dataset = dataset or str(generation["dataset"].iloc[0])
    if generation["dataset"].nunique() != 1 or dataset != str(generation["dataset"].iloc[0]):
        raise ValueError("tier_stack_oof_risks takes one dataset at a time")

    requested = tuple(sorted(set(int(t) for t in tiers)))
    signal_sets = {tier_no: signals_through_tier(tier_no, dataset) for tier_no in requested}
    scalar = _oriented_features(generation, features, dataset)
    if tier0_embeddings is None:
        tier0_embeddings = tier0.question_embeddings(generation["question"])
    X_tier0 = _tier0_matrix(generation, tier0_embeddings)
    if f"hs_{PROBE_WHICH}" not in generation:
        raise KeyError(f"generation file has no hs_{PROBE_WHICH} hidden states")
    X_probe = unpack_hidden(generation, PROBE_WHICH)[:, PROBE_LAYER_POS, :].astype(np.float64)
    return _stack_oof_from_inputs(
        labels["qid"].tolist(), y, scalar, X_tier0, X_probe, signal_sets,
        n_splits=n_splits, base_splits=base_splits, seed=seed,
    )


# Independent inference branches add; signals inside one branch share their
# computation. In particular, semantic entropy already includes the five
# sampled generations, so ``tier2_samples`` must not be added a second time.
_STACK_COST_REPRESENTATIVES: Mapping[int, Tuple[str, ...]] = {
    0: ("tier0_prob",),
    1: ("tier0_prob", "p_true"),
    2: ("tier0_prob", "p_true", "semantic_entropy"),
    3: ("tier0_prob", "p_true", "semantic_entropy", "judge_p_yes"),
}


def _stack_recorded_cost(results: pd.DataFrame, tier_no: int, column: str) -> float:
    """Sum distinct inference branches used by a cumulative stack.

    Individual result rows are cumulative within a branch: semantic entropy's
    row already contains sampled-generation plus NLI cost, while P(True),
    MiniLM and the 7B judge are separate forwards and therefore add.
    """
    if column not in results:
        return float("nan")
    representatives = _STACK_COST_REPRESENTATIVES[tier_no]
    lookup = results.drop_duplicates("signal").set_index("signal")[column]
    missing = [name for name in representatives if name not in lookup.index]
    if missing:
        raise KeyError(f"{column} is missing for stack cost branches: {missing}")
    values = pd.to_numeric(lookup.loc[list(representatives)], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{column} has a non-finite stack cost branch for tier {tier_no}: {values}")
    return float(values.sum())


def expected_calibration_error(y_true: Sequence[int], probability: Sequence[float],
                               n_bins: int = 10) -> float:
    """Equal-width expected calibration error for a probability of wrong."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.digitize(p, edges[1:-1], right=False), n_bins - 1)
    total = 0.0
    for i in range(n_bins):
        mask = bins == i
        if mask.any():
            total += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(total)


def platt_oof(y_wrong: Sequence[int], risk: Sequence[float], n_splits: int = 5,
              seed: int = SEED) -> np.ndarray:
    """Cross-fitted Platt calibration of an OOF stack risk vector."""
    y = _validate_binary(y_wrong, n_splits, "Platt calibration")
    p = np.asarray(risk, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Platt calibration received a non-finite stack score")
    # Platt scaling is sigmoid(a * raw_logit + b), not sigmoid(a * probability + b).
    # Feeding probabilities directly cannot represent the identity map and can
    # make an already calibrated logistic stack worse for purely geometric reasons.
    eps = np.finfo(float).eps
    clipped = np.clip(p, eps, 1.0 - eps)
    x = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    calibrated = np.full(len(y), np.nan)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 1)
    for fold, (train, test) in enumerate(cv.split(x, y)):
        model = LogisticRegression(C=1.0, max_iter=2000, random_state=seed + fold)
        model.fit(x[train], y[train])
        calibrated[test] = model.predict_proba(x[test])[:, 1]
    return calibrated


def evaluate_tier_stacks(generation: pd.DataFrame, features: pd.DataFrame,
                         labels: pd.DataFrame, results: pd.DataFrame,
                         tier0_embeddings: Optional[np.ndarray] = None,
                         tiers: Iterable[int] = (0, 1, 2, 3), n_splits: int = 5,
                         base_splits: int = 5, n_boot: int = 1000,
                         seed: int = SEED) -> Dict[str, pd.DataFrame]:
    """Compute stack predictions, metric rows and final-stack calibration."""
    if results.empty:
        raise ValueError("results table is empty")
    model = str(results["model"].iloc[0])
    dataset = str(results["dataset"].iloc[0])
    k = int(results["k"].iloc[0])
    requested = tuple(sorted(set(int(t) for t in tiers)))
    predictions = tier_stack_oof_risks(
        generation, features, labels, dataset=dataset,
        tier0_embeddings=tier0_embeddings, tiers=requested,
        n_splits=n_splits, base_splits=base_splits, seed=seed,
    )
    y = predictions["wrong"].to_numpy(dtype=int)

    specs = []
    measured = {}
    inputs = {}
    for tier_no in requested:
        name = f"stack_tier{tier_no}"
        signal_names = signals_through_tier(tier_no, dataset)
        inputs[name] = signal_names
        specs.append(SignalSpec(
            name=name,
            tier=tier_no,
            values=predictions[name].to_numpy(dtype=float),
            cost_flops=_stack_recorded_cost(results, tier_no, "cost_flops"),
        ))
        measured[name] = _stack_recorded_cost(results, tier_no, "measured_s")

    carry = {}
    for column in ("model", "dataset", "k", "probe_layer", "probe_which",
                   "n_dropped_time_sensitive"):
        if column in results:
            carry[column] = results[column].iloc[0]
    carry["hd_version"] = __version__
    stack_results = evaluate_signals(y, specs, n_boot=n_boot, seed=seed, extra=carry)
    stack_results["measured_s"] = stack_results["signal"].map(measured)
    stack_results["input_signals"] = stack_results["signal"].map(
        lambda name: ",".join(inputs[name])
    )
    stack_results["n_inputs"] = stack_results["signal"].map(lambda name: len(inputs[name]))
    stack_results["cv_protocol"] = (
        f"{n_splits}-fold outer OOF; {base_splits}-fold cross-fit for Tier-0/probe"
    )
    stack_results["meta_model"] = "median imputation + standardisation + L2 logistic (C=1)"

    final_name = f"stack_tier{max(requested)}"
    final_risk = predictions[final_name].to_numpy(dtype=float)
    calibrated = platt_oof(y, final_risk, n_splits=n_splits, seed=seed)
    predictions[f"{final_name}_platt"] = calibrated
    calibration = pd.DataFrame([{
        **carry,
        "signal": final_name,
        "n": len(y),
        "n_wrong": int(y.sum()),
        "n_bins": 10,
        "raw_ece": expected_calibration_error(y, final_risk, n_bins=10),
        "raw_brier": float(np.mean((final_risk - y) ** 2)),
        "platt_ece": expected_calibration_error(y, calibrated, n_bins=10),
        "platt_brier": float(np.mean((calibrated - y) ** 2)),
        # Backward-friendly names point to the pre-registered post-Platt values.
        "ece": expected_calibration_error(y, calibrated, n_bins=10),
        "brier": float(np.mean((calibrated - y) ** 2)),
        "calibration_protocol": f"{n_splits}-fold cross-fitted Platt scaling on stack logits",
    }])
    return {"predictions": predictions, "results": stack_results, "calibration": calibration}


# ----------------------------------------------------- Experiment 4: transfer ----
def best_split_threshold(values: Sequence[float]) -> float:
    """Kossen et al. Eq. 5 threshold minimizing within-group squared error.

    Candidate thresholds sit halfway between adjacent distinct semantic-entropy
    values, so the ``>``/``>=`` convention cannot change a row's class.
    """
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("semantic entropy must contain at least two finite values")
    ordered = np.sort(x)
    prefix = np.cumsum(ordered)
    prefix2 = np.cumsum(ordered ** 2)
    total, total2 = prefix[-1], prefix2[-1]
    candidates = np.flatnonzero(ordered[:-1] < ordered[1:]) + 1
    if not len(candidates):
        raise ValueError("semantic entropy is constant; a best split does not exist")
    losses = []
    for split in candidates:
        left_n, right_n = split, len(ordered) - split
        left_sum, right_sum = prefix[split - 1], total - prefix[split - 1]
        left2, right2 = prefix2[split - 1], total2 - prefix2[split - 1]
        left_loss = left2 - left_sum * left_sum / left_n
        right_loss = right2 - right_sum * right_sum / right_n
        losses.append(left_loss + right_loss)
    best = int(candidates[int(np.argmin(losses))])
    return float((ordered[best - 1] + ordered[best]) / 2.0)


def _transferable_tier0_matrix(generation: pd.DataFrame, embeddings: np.ndarray) -> np.ndarray:
    """Dataset-independent Tier-0 inputs: MiniLM, length and wh-type.

    Popularity, its missingness flag and PopQA relationship types identify the
    dataset rather than transfer across it, so Experiment 4 excludes them in
    both directions.
    """
    cheap = tier0.cheap_tier0_frame(generation)
    common = ["q_len_words", *sorted(c for c in cheap.columns if c.startswith("wh_"))]
    emb = np.asarray(embeddings, dtype=float)
    if len(emb) != len(generation):
        raise ValueError(f"Tier-0 embeddings have {len(emb)} rows for {len(generation)} questions")
    return np.hstack([cheap[common].to_numpy(dtype=float), emb])


def _fit_probe_transfer(train_X: np.ndarray, train_y: np.ndarray, test_X: np.ndarray,
                        seed: int) -> Tuple[np.ndarray, float]:
    C = _probe_c(train_X, train_y, seed)
    model = _fixed_base_estimator(C=C, seed=seed)
    model.fit(train_X, train_y)
    return model.predict_proba(test_X)[:, 1], C


def _oof_base(X: np.ndarray, y: np.ndarray, kind: str, n_splits: int, seed: int) -> np.ndarray:
    predictions, _ = _crossfit_base(X, y, X[:1], kind, seed, n_splits=n_splits)
    return predictions


def _transfer_signal_sets(tiers: Iterable[int]) -> Dict[int, Tuple[str, ...]]:
    """Cumulative stack inputs shared by TriviaQA and PopQA."""
    requested = tuple(sorted(set(int(t) for t in tiers)))
    return {tier_no: signals_through_tier(tier_no, "triviaqa") for tier_no in requested}


def _fit_transfer_stacks(source_scalar: pd.DataFrame, target_scalar: pd.DataFrame,
                         y_source: np.ndarray, X0_source: np.ndarray,
                         X0_target: np.ndarray, Xprobe_source: np.ndarray,
                         Xprobe_target: np.ndarray,
                         signal_sets: Mapping[int, Sequence[str]],
                         base_splits: int, seed: int) -> pd.DataFrame:
    """Fit source stacks from cross-fitted base inputs and score the target."""
    source_t0, target_t0 = _crossfit_base(
        X0_source, y_source, X0_target, "tier0", seed + 10, n_splits=base_splits
    )
    source_probe, target_probe = _crossfit_base(
        Xprobe_source, y_source, Xprobe_target, "probe", seed + 20, n_splits=base_splits
    )
    source_scalar = source_scalar.copy()
    target_scalar = target_scalar.copy()
    source_scalar["tier0_prob"], target_scalar["tier0_prob"] = source_t0, target_t0
    source_scalar["probe_slt"], target_scalar["probe_slt"] = source_probe, target_probe

    out = pd.DataFrame(index=np.arange(len(target_scalar)))
    for tier_no, names in signal_sets.items():
        missing_source = sorted(set(names) - set(source_scalar.columns))
        missing_target = sorted(set(names) - set(target_scalar.columns))
        if missing_source or missing_target:
            raise KeyError(
                f"transfer stack tier {tier_no} missing source={missing_source}, target={missing_target}"
            )
        model = _scalar_estimator(seed=seed + tier_no)
        model.fit(source_scalar[list(names)].to_numpy(dtype=float), y_source)
        out[f"stack_tier{tier_no}"] = model.predict_proba(
            target_scalar[list(names)].to_numpy(dtype=float)
        )[:, 1]
    return out


def _result_cost(results: pd.DataFrame, signal: str, column: str) -> float:
    rows = results.loc[results["signal"] == signal, column]
    if len(rows) != 1 or not np.isfinite(float(rows.iloc[0])):
        raise ValueError(f"expected one finite {column} value for {signal}, got {rows.tolist()}")
    return float(rows.iloc[0])


def evaluate_transfer(source_generation: pd.DataFrame, source_features: pd.DataFrame,
                      source_labels: pd.DataFrame, source_results: pd.DataFrame,
                      target_generation: pd.DataFrame, target_features: pd.DataFrame,
                      target_labels: pd.DataFrame, target_results: pd.DataFrame,
                      source_embeddings: Optional[np.ndarray] = None,
                      target_embeddings: Optional[np.ndarray] = None,
                      tiers: Iterable[int] = (0, 1, 2, 3), n_splits: int = 5,
                      n_boot: int = 1000, seed: int = SEED) -> Dict[str, pd.DataFrame]:
    """Run one within-model source-dataset -> target-dataset transfer cell.

    Every fit uses source data only. Target labels enter only the metric and
    paired-bootstrap calculations after all target risks have been produced.
    """
    source_embeddings = _align_supplied_embeddings(
        source_generation, source_labels, source_embeddings
    )
    target_embeddings = _align_supplied_embeddings(
        target_generation, target_labels, target_embeddings
    )
    sg, sf, sl = _align(source_generation, source_features, source_labels)
    tg, tf, tl = _align(target_generation, target_features, target_labels)
    if sg["dataset"].nunique() != 1 or tg["dataset"].nunique() != 1:
        raise ValueError("each transfer side must contain one dataset")
    if sg["model"].nunique() != 1 or tg["model"].nunique() != 1:
        raise ValueError("each transfer side must contain one model")
    source_dataset = str(sg["dataset"].iloc[0])
    target_dataset = str(tg["dataset"].iloc[0])
    source_model = str(sg["model"].iloc[0])
    target_model = str(tg["model"].iloc[0])
    if source_dataset == target_dataset:
        raise ValueError("transfer needs two different datasets")
    if source_model != target_model:
        raise ValueError(f"transfer is within-model only, got {source_model} -> {target_model}")
    if set(sl["qid"].astype(str)) & set(tl["qid"].astype(str)):
        raise ValueError("source and target qids overlap")

    for role, table, expected_model, expected_dataset, frame in (
        ("source", source_results, source_model, source_dataset, sg),
        ("target", target_results, target_model, target_dataset, tg),
    ):
        if table.empty:
            raise ValueError(f"{role} results table is empty")
        if table["model"].nunique() != 1 or str(table["model"].iloc[0]) != expected_model:
            raise ValueError(f"{role} results model does not match its generation frame")
        if table["dataset"].nunique() != 1 or str(table["dataset"].iloc[0]) != expected_dataset:
            raise ValueError(f"{role} results dataset does not match its generation frame")
        if table["k"].nunique() != 1 or int(table["k"].iloc[0]) != 5:
            raise ValueError("Experiment 4 uses only the k=5 files")
        expected_layer = int(list(frame["hidden_layers"].iloc[0])[PROBE_LAYER_POS])
        if "probe_which" in table and set(table["probe_which"].dropna().astype(str)) != {PROBE_WHICH}:
            raise ValueError(f"{role} results use a different probe position")
        if "probe_layer" in table and set(table["probe_layer"].dropna().astype(int)) != {expected_layer}:
            raise ValueError(f"{role} results use a different probe layer")

    y_source = _validate_binary(sl["wrong"].to_numpy(), n_splits, "transfer source")
    y_target = _validate_binary(tl["wrong"].to_numpy(), n_splits, "transfer target")
    if source_embeddings is None:
        source_embeddings = tier0.question_embeddings(sg["question"])
    if target_embeddings is None:
        target_embeddings = tier0.question_embeddings(tg["question"])
    X0_source = _transferable_tier0_matrix(sg, source_embeddings)
    X0_target = _transferable_tier0_matrix(tg, target_embeddings)
    Xprobe_source = unpack_hidden(sg, PROBE_WHICH)[:, PROBE_LAYER_POS, :].astype(np.float64)
    Xprobe_target = unpack_hidden(tg, PROBE_WHICH)[:, PROBE_LAYER_POS, :].astype(np.float64)
    if Xprobe_source.shape[1] != Xprobe_target.shape[1]:
        raise ValueError("source and target hidden dimensions differ")
    if not (np.isfinite(Xprobe_source).all() and np.isfinite(Xprobe_target).all()):
        raise ValueError("probe hidden states contain NaN or infinity")

    # Standalone transferred predictors.
    tier0_model = _fixed_base_estimator(C=1.0, seed=seed + 30)
    tier0_model.fit(X0_source, y_source)
    transfer_tier0 = tier0_model.predict_proba(X0_target)[:, 1]
    in_domain_tier0 = _oof_base(X0_target, y_target, "tier0", n_splits, seed + 31)

    transfer_probe, probe_C = _fit_probe_transfer(
        Xprobe_source, y_source, Xprobe_target, seed + 40
    )
    in_domain_probe = tf["probe_slt"].to_numpy(dtype=float)

    source_se = sf["semantic_entropy"].to_numpy(dtype=float)
    target_se = tf["semantic_entropy"].to_numpy(dtype=float)
    source_threshold = best_split_threshold(source_se)
    target_threshold = best_split_threshold(target_se)
    y_se_source = (source_se > source_threshold).astype(int)
    y_se_target = (target_se > target_threshold).astype(int)
    _validate_binary(y_se_source, n_splits, "source semantic-entropy split")
    _validate_binary(y_se_target, n_splits, "target semantic-entropy split")
    transfer_seprobe, seprobe_C = _fit_probe_transfer(
        Xprobe_source, y_se_source, Xprobe_target, seed + 50
    )
    in_domain_seprobe = tier1.probe_oof_risk(
        tg, y_se_target, which=PROBE_WHICH, layer_pos=PROBE_LAYER_POS,
        n_splits=n_splits, seed=seed + 51,
    )

    # Dataset-independent cumulative stacks. Source base predictions are OOF;
    # target base predictions come only from source-fitted fold models.
    signal_sets = _transfer_signal_sets(tiers)
    source_scalar = _oriented_features(sg, sf, source_dataset)
    target_scalar = _oriented_features(tg, tf, target_dataset)
    transfer_stacks = _fit_transfer_stacks(
        source_scalar, target_scalar, y_source, X0_source, X0_target,
        Xprobe_source, Xprobe_target, signal_sets, n_splits, seed + 60,
    )
    in_domain_stacks = _stack_oof_from_inputs(
        tl["qid"].tolist(), y_target, target_scalar, X0_target, Xprobe_target,
        signal_sets, n_splits=n_splits, base_splits=n_splits, seed=seed + 70,
    )

    transferred: Dict[str, np.ndarray] = {
        "tier0_transferable": transfer_tier0,
        "probe_slt": transfer_probe,
        "seprobe_slt": transfer_seprobe,
    }
    in_domain: Dict[str, np.ndarray] = {
        "tier0_transferable": in_domain_tier0,
        "probe_slt": in_domain_probe,
        "seprobe_slt": in_domain_seprobe,
    }
    for tier_no in signal_sets:
        name = f"stack_tier{tier_no}"
        transferred[name] = transfer_stacks[name].to_numpy(dtype=float)
        in_domain[name] = in_domain_stacks[name].to_numpy(dtype=float)

    prediction_rows = {
        "qid": tl["qid"].values,
        "wrong": y_target,
    }
    result_rows = []
    for index, (name, transfer_risk) in enumerate(transferred.items()):
        baseline_risk = in_domain[name]
        transfer_ci = bootstrap_auroc(y_target, transfer_risk, n_boot=n_boot, seed=seed + index)
        baseline_ci = bootstrap_auroc(y_target, baseline_risk, n_boot=n_boot, seed=seed + index)
        drop = paired_bootstrap_auroc_difference(
            y_target, baseline_risk, transfer_risk, n_boot=n_boot, seed=seed + index
        )
        if name.startswith("stack_tier"):
            tier_no = int(name[-1])
            cost_flops = _stack_recorded_cost(target_results, tier_no, "cost_flops")
            measured_s = _stack_recorded_cost(target_results, tier_no, "measured_s")
        elif name == "tier0_transferable":
            tier_no = 0
            cost_flops = _result_cost(target_results, "tier0_prob", "cost_flops")
            measured_s = _result_cost(target_results, "tier0_prob", "measured_s")
        else:
            tier_no = 1
            cost_flops = _result_cost(target_results, "probe_slt", "cost_flops")
            measured_s = _result_cost(target_results, "probe_slt", "measured_s")
        prediction_rows[f"transfer_{name}"] = transfer_risk
        prediction_rows[f"in_domain_{name}"] = baseline_risk
        result_rows.append({
            "signal": name,
            "tier": tier_no,
            **transfer_ci,
            "aurac": aurac(y_target, transfer_risk),
            "prr": prr(y_target, transfer_risk),
            "in_domain_auroc": baseline_ci["auroc"],
            "in_domain_lo": baseline_ci["lo"],
            "in_domain_hi": baseline_ci["hi"],
            "auroc_drop": drop["difference"],
            "auroc_drop_lo": drop["lo"],
            "auroc_drop_hi": drop["hi"],
            "cost_flops": cost_flops,
            "measured_s": measured_s,
            "model": source_model,
            "train_dataset": source_dataset,
            "test_dataset": target_dataset,
            "k": 5,
            "hd_version": __version__,
            "probe_layer": int(list(tg["hidden_layers"].iloc[0])[PROBE_LAYER_POS]),
            "probe_which": PROBE_WHICH,
            "source_probe_C": probe_C if name == "probe_slt" else np.nan,
            "source_seprobe_C": seprobe_C if name == "seprobe_slt" else np.nan,
            "source_se_threshold": source_threshold if name == "seprobe_slt" else np.nan,
            "target_se_threshold_for_in_domain": target_threshold if name == "seprobe_slt" else np.nan,
            "mean_transfer_risk": float(np.mean(transfer_risk)),
            "target_wrong_rate": float(np.mean(y_target)),
            "feature_protocol": "dataset-independent; target labels used only for evaluation",
        })

    predictions = pd.DataFrame(prediction_rows)
    transfer_columns = [column for column in predictions if column.startswith(("transfer_", "in_domain_"))]
    if not np.isfinite(predictions[transfer_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("transfer produced a missing or non-finite prediction")
    result_frame = pd.DataFrame(result_rows)
    required_metrics = ["auroc", "lo", "hi", "in_domain_auroc", "auroc_drop",
                        "auroc_drop_lo", "auroc_drop_hi", "cost_flops", "measured_s"]
    if not np.isfinite(result_frame[required_metrics].to_numpy(dtype=float)).all():
        raise RuntimeError("transfer produced a missing or non-finite result metric")
    return {"predictions": predictions, "results": result_frame}
