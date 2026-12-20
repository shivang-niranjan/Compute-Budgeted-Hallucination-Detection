"""Lane B entry point: from a generation Parquet to a results table and Figure 1.

    df = read_parquet(path)
    res = analyse(df, out_dir="results", run_probe=True, run_nli=False)
    # with the Tier 3 judge file for the same model x dataset (hd.judge.run output):
    res = analyse(df, ..., judge=read_parquet(judge_path))

Everything the notebook shows comes from the returned frames; every number in
the paper comes from the CSVs this writes (rule 6 of WORKING_PLAN.md).
"""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from . import __version__
from . import judge as judge_mod
from .config import PROBE_LAYER_POS, PROBE_WHICH, SEED, TIME_SENSITIVE_SHA256
from .cost import measured_seconds, median_seconds, per_question_costs
from .labels import contains_alias, exact_match, is_correct, max_f1
from .metrics import SignalSpec, evaluate_signals
from .plots import pareto_plot
from .signals import tier0, tier1, tier2


def label_frame(df: pd.DataFrame) -> pd.DataFrame:
    """qid, f1, exact, contains, correct, wrong. `wrong` is the target everywhere."""
    f1 = np.array([max_f1(t, a) for t, a in zip(df["greedy_text"], df["aliases"])])
    out = pd.DataFrame({
        "qid": df["qid"].values,
        "f1": f1,
        "exact": [exact_match(t, a) for t, a in zip(df["greedy_text"], df["aliases"])],
        "contains": [contains_alias(t, a) for t, a in zip(df["greedy_text"], df["aliases"])],
    })
    out["correct"] = [is_correct(t, a) for t, a in zip(df["greedy_text"], df["aliases"])]
    out["wrong"] = (~out["correct"]).astype(int)
    return out


def accuracy_summary(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Base accuracy plus the sample-quality diagnostic that stands in for a
    temperature sweep (DECISIONS.md 2026-10-15): the share of T=1.0 samples that
    came back empty, and the share cut off at max_new_tokens (no EOS). Both are
    reported per model x dataset in the appendix; a high value is a finding about
    the model at this temperature, not a reason to change the frozen sampling."""
    def _share(col, fn):
        return df[col].map(fn).values if col in df.columns else np.full(len(df), np.nan)
    g = pd.DataFrame({"model": df["model"].values, "dataset": df["dataset"].values,
                      "correct": labels["correct"].values, "exact": labels["exact"].values,
                      "empty": (df["greedy_text"].str.len() == 0).values,
                      "greedy_no_eos": (~df["greedy_ended_with_eos"].astype(bool)).values
                      if "greedy_ended_with_eos" in df.columns else np.full(len(df), np.nan),
                      "sample_empty": _share("samples_text", lambda xs: float(np.mean([len(str(x).strip()) == 0 for x in xs])) if len(xs) else np.nan),
                      "sample_no_eos": _share("samples_ended_with_eos", lambda xs: float(np.mean([not bool(x) for x in xs])) if len(xs) else np.nan)})
    return g.groupby(["model", "dataset"]).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                                exact_match=("exact", "mean"), empty_answers=("empty", "mean"),
                                                greedy_hit_max_tokens=("greedy_no_eos", "mean"),
                                                sample_empty_rate=("sample_empty", "mean"),
                                                sample_hit_max_tokens=("sample_no_eos", "mean")).reset_index()


def examples(df: pd.DataFrame, labels: pd.DataFrame, n: int = 10, seed: int = SEED) -> pd.DataFrame:
    """A few rows to eyeball: question, greedy, gold, f1, label, and the samples."""
    idx = np.random.default_rng(seed).choice(len(df), size=min(n, len(df)), replace=False)
    view = df.iloc[idx][["question", "greedy_text", "gold", "samples_text", "p_true"]].copy()
    view.insert(3, "f1", labels["f1"].values[idx].round(2))
    view.insert(4, "correct", labels["correct"].values[idx])
    view["samples_text"] = view["samples_text"].map(lambda s: " | ".join(s))
    return view.reset_index(drop=True)


def load_drop_list(path: Path = Path("data/time_sensitive.csv"),
                   expected_sha256: Optional[str] = TIME_SENSITIVE_SHA256) -> set:
    """qids the time-sensitive audit decided to DROP (DECISIONS.md Section 3).

    The CSV is committed under data/ with columns qid, dataset, question, decision,
    reason, decided_by; only rows whose `decision` is "drop" are excluded. A missing
    file means no audit has run yet and nothing is dropped.

    `expected_sha256` (default: the committed file's hash from config) guards against
    analysing with a different list: on 29 Oct 2026 Lane B ran with an unreviewed
    14-drop sheet taken from the group chat instead of the committed 9-drop file.
    Pass None to skip the check (e.g. for a deliberately different list in a test).
    """
    path = Path(path)
    if not path.exists():
        return set()
    raw = path.read_bytes()
    if expected_sha256 is not None:
        got = hashlib.sha256(raw).hexdigest()
        if got != expected_sha256:
            raise ValueError(
                f"{path} is not the committed time-sensitive list (sha256 {got[:12]}... != "
                f"{expected_sha256[:12]}...). Use data/time_sensitive.csv from the current zip; a changed "
                f"list must be reviewed and the hash in hd/config.py updated in the same change.")
    return {r["qid"] for r in csv.DictReader(io.StringIO(raw.decode("utf-8")))
            if r.get("decision", "").strip().lower() == "drop"}


def analyse(df: pd.DataFrame, out_dir: Path = Path("results"), run_probe: bool = True, run_nli: bool = False,
            run_tier0: bool = False, k: Optional[int] = None, n_boot: int = 1000, seed: int = SEED,
            nli_clusterer: Optional[tier2.NLIClusterer] = None, tag: str = "",
            drop_qids: Optional[Iterable[str]] = None, judge: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """Compute labels, features, AUROCs and the Pareto plot for ONE model x dataset file.

    `drop_qids` (normally `load_drop_list()`) removes the audit's time-sensitive
    questions before anything is computed; the number removed is written to
    accuracy.csv so the paper can state it.

    `judge` is the Tier 3 judge file for this model x dataset (`hd.judge.run` output,
    read with `read_parquet`). When given, the rows `judge_p_yes` and `judge_logit_diff`
    are added at tier 3 with the cost of one 7B forward over the judge prompt, and the
    results carry `judge_model`, `judge_n_matched`, `judge_n_mismatched`,
    `judge_n_missing` (see `hd.judge.attach` for the matching rule).

    Returns dict(labels, features, results, measured_seconds, accuracy). Writes
    out_dir/{tag}labels.csv, features.csv, results.csv, measured_seconds.csv,
    accuracy.csv and pareto.png.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if df["model"].nunique() != 1 or df["dataset"].nunique() != 1:
        raise ValueError("analyse() takes one model x dataset; split the frame first "
                         "(for m, d), g in df.groupby(['model','dataset'])")
    n_dropped = 0
    if drop_qids:
        keep = ~df["qid"].isin(set(drop_qids))
        n_dropped = int((~keep).sum())
        attrs = df.attrs
        df = df[keep].reset_index(drop=True)
        df.attrs = attrs
        if len(df) == 0:
            raise ValueError("drop_qids removed every row")
    model_key, dataset = df["model"].iloc[0], df["dataset"].iloc[0]
    k = k or int(df["samples_text"].map(len).iloc[0])
    # k is part of the name (29 Oct 2026): a k = 5 and a k = 10 file of the same
    # model x dataset used to write to the same five output files, the later one
    # silently replacing the earlier.
    prefix = f"{tag}{model_key}_{dataset}_k{k}_"

    labels = label_frame(df)
    y = labels["wrong"].to_numpy()
    t1 = tier1.tier1_frame(df)
    t2 = tier2.cheap_tier2_frame(df)
    features = t1.merge(t2, on="qid")

    nli_pairs = np.nan
    nli_tokens_per_pair = np.nan
    nli_row_seconds = None
    if run_nli:
        se = tier2.semantic_tier2_frame(df, nli_clusterer)
        nli_pairs_total = int(se.attrs.get("nli_pairs_scored", 0))
        nli_pairs = nli_pairs_total / max(len(df), 1)
        nli_tokens_total = int(se.attrs.get("nli_tokens_scored", 0))
        nli_tokens_per_pair = (nli_tokens_total / nli_pairs_total) if nli_pairs_total else 0.0
        nli_row_seconds = np.asarray(se.attrs.get("t_nli_s_per_question", []), dtype=float)
        if len(nli_row_seconds) != len(df):
            raise ValueError(f"NLI timing has {len(nli_row_seconds)} rows for {len(df)} questions")
        features = features.merge(se, on="qid")
    judge_tokens, judge_stats = np.nan, {}
    judge_row_seconds = None
    use_judge = judge is not None and len(judge) > 0
    if use_judge:
        aligned, judge_stats = judge_mod.attach(df, judge)
        judge_tokens = float(aligned["n_judge_tokens"].mean())
        if "t_judge_s" in aligned:
            judge_row_seconds = aligned["t_judge_s"].to_numpy(dtype=float)
        features = features.merge(aligned[["qid", *judge_mod.SIGNALS]], on="qid", how="left")
    meta = df.attrs.get("hd_meta") or {}
    meta = meta if isinstance(meta, dict) else {}
    costs = per_question_costs(df, model_key, k, nli_pairs_per_q=nli_pairs,
                               nli_tokens_per_pair=nli_tokens_per_pair,
                               model_params=meta.get("n_params"), judge_tokens_per_q=judge_tokens)

    tier0_row_seconds = None
    specs: List[SignalSpec] = []
    for name in ("mean_logprob", "sum_logprob", "min_logprob", "first_logprob", "first_entropy", "mean_entropy",
                 "max_entropy", "n_tokens"):
        specs.append(SignalSpec(name, 1, tier1.as_risk(name, features[name]), costs["tier1_logprob"]))
    for name in ("p_true", "p_true_logit_diff"):
        specs.append(SignalSpec(name, 1, tier1.as_risk(name, features[name]), costs["tier1_ptrue"]))
    if run_probe and "hs_tbg" in df.columns and y.sum() >= 5 and (len(y) - y.sum()) >= 5:
        for which in ("tbg", "mean", "slt"):
            if f"hs_{which}" in df.columns:
                risk = tier1.probe_oof_risk(df, y, which=which, layer_pos=PROBE_LAYER_POS, seed=seed)
                features[f"probe_{which}"] = risk
                specs.append(SignalSpec(f"probe_{which}", 1, risk, costs["tier1_probe"]))
    for name in ("agreement", "n_distinct", "lexical_entropy", "naive_entropy"):
        specs.append(SignalSpec(name, 2, tier2.as_risk(name, features[name]), costs["tier2_samples"]))
    if run_nli:
        for name in ("semantic_entropy", "discrete_semantic_entropy", "n_semantic_clusters"):
            specs.append(SignalSpec(name, 2, tier2.as_risk(name, features[name]), costs["tier2_nli"]))
    if run_tier0 and y.sum() >= 5 and (len(y) - y.sum()) >= 5:
        cheap0 = tier0.cheap_tier0_frame(df)
        emb, tier0_row_seconds = tier0.question_embeddings(df["question"], return_times=True)
        risk = tier0.tier0_oof_risk(df, y, embeddings=emb, seed=seed)
        features["tier0_prob"] = risk
        # Keep the PopQA-only metadata signal in features as well as results so
        # the cumulative Tier-0/1/2/3 stacks can consume the exact analysed rows.
        if dataset == "popqa":
            features["neg_log_popularity"] = cheap0["neg_log_popularity"].to_numpy(dtype=float)
        specs.append(SignalSpec("tier0_prob", 0, risk, costs["tier0"]))
        if dataset == "popqa":
            specs.append(SignalSpec("neg_log_popularity", 0,
                                    cheap0["neg_log_popularity"].to_numpy(), 0.0))
    if use_judge:
        for name in judge_mod.SIGNALS:
            specs.append(SignalSpec(name, 3, judge_mod.as_risk(name, features[name]), costs["tier3_judge"]))

    probe_layer = int(list(df["hidden_layers"].iloc[0])[PROBE_LAYER_POS]) if "hidden_layers" in df.columns else None
    results = evaluate_signals(y, specs, n_boot=n_boot, seed=seed,
                               extra=dict(model=model_key, dataset=dataset, k=k, hd_version=__version__,
                                          probe_layer=probe_layer, probe_which=PROBE_WHICH,
                                          n_dropped_time_sensitive=n_dropped,
                                          nli_pairs_per_q=nli_pairs,
                                          nli_tokens_per_pair=nli_tokens_per_pair,
                                          **judge_stats))

    # Measured companion to the analytic FLOPs axis. Generation files already
    # carry batch-1 per-question timings; this run adds Tier 0 and NLI timings,
    # and an attached judge file contributes its own timing. The first five
    # rows are excluded as warm-up by median_seconds/measured_seconds.
    recorded = measured_seconds(df)
    measured_values = {
        "base_answer": recorded.get("t_greedy_s", np.nan),
        "tier1_logprob": 0.0,
        "tier1_probe": 0.0,
        "tier1_ptrue": recorded.get("t_ptrue_s", np.nan),
        "tier2_samples": recorded.get("t_samples_s", np.nan),
    }
    if tier0_row_seconds is not None:
        measured_values["tier0"] = median_seconds(tier0_row_seconds)
        measured_values["tier0_metadata"] = 0.0
    if nli_row_seconds is not None:
        measured_values["nli_model_only"] = median_seconds(nli_row_seconds)
        if "t_samples_s" in df:
            measured_values["tier2_nli"] = median_seconds(
                df["t_samples_s"].to_numpy(dtype=float) + nli_row_seconds)
    if judge_row_seconds is not None:
        measured_values["tier3_judge"] = median_seconds(judge_row_seconds)

    analytic_by_family = {
        "base_answer": costs["base_answer"], "tier0": costs.get("tier0", np.nan),
        "tier0_metadata": 0.0, "tier1_logprob": costs["tier1_logprob"],
        "tier1_probe": costs["tier1_probe"], "tier1_ptrue": costs["tier1_ptrue"],
        "tier2_samples": costs["tier2_samples"], "tier2_nli": costs.get("tier2_nli", np.nan),
        "nli_model_only": (costs.get("tier2_nli", np.nan) - costs["tier2_samples"])
                          if "tier2_nli" in costs else np.nan,
        "tier3_judge": costs.get("tier3_judge", np.nan),
    }
    measured = pd.DataFrame([
        dict(family=family, measured_s=value, cost_flops=analytic_by_family.get(family, np.nan),
             n=len(df), warmup_rows_excluded=(5 if len(df) > 10 else 0),
             nli_pairs_per_q=(nli_pairs if family in {"tier2_nli", "nli_model_only"} else np.nan),
             nli_tokens_per_pair=(nli_tokens_per_pair if family in {"tier2_nli", "nli_model_only"} else np.nan))
        for family, value in measured_values.items()
    ])

    logprob_signals = {"mean_logprob", "sum_logprob", "min_logprob", "first_logprob",
                       "first_entropy", "mean_entropy", "max_entropy", "n_tokens"}
    ptrue_signals = {"p_true", "p_true_logit_diff"}
    cheap_tier2_signals = {"agreement", "n_distinct", "lexical_entropy", "naive_entropy"}
    nli_signals = {"semantic_entropy", "discrete_semantic_entropy", "n_semantic_clusters"}
    measured_by_signal = {}
    for signal in results["signal"]:
        if signal == "tier0_prob":
            family = "tier0"
        elif signal == "neg_log_popularity":
            family = "tier0_metadata"
        elif signal.startswith("probe_"):
            family = "tier1_probe"
        elif signal in logprob_signals:
            family = "tier1_logprob"
        elif signal in ptrue_signals:
            family = "tier1_ptrue"
        elif signal in cheap_tier2_signals:
            family = "tier2_samples"
        elif signal in nli_signals:
            family = "tier2_nli"
        elif signal in judge_mod.SIGNALS:
            family = "tier3_judge"
        else:                                                   # pragma: no cover - new signal must choose a family
            raise KeyError(f"no measured-cost family for signal {signal!r}")
        measured_by_signal[signal] = measured_values.get(family, np.nan)
    results["measured_s"] = results["signal"].map(measured_by_signal)

    acc = accuracy_summary(df, labels)
    acc["n_dropped_time_sensitive"] = n_dropped
    acc["hd_version"] = __version__

    labels.to_csv(out_dir / f"{prefix}labels.csv", index=False)
    features.to_csv(out_dir / f"{prefix}features.csv", index=False)
    results.to_csv(out_dir / f"{prefix}results.csv", index=False)
    measured.to_csv(out_dir / f"{prefix}measured_seconds.csv", index=False)
    acc.to_csv(out_dir / f"{prefix}accuracy.csv", index=False)
    pareto_plot(results, out_dir / f"{prefix}pareto.png",
                title=f"{model_key} on {dataset} (n={len(df)}, k={k}); base accuracy {acc['accuracy'].iloc[0]:.2f}")
    return dict(labels=labels, features=features, results=results, measured_seconds=measured, accuracy=acc)


def results_table(results: pd.DataFrame) -> pd.DataFrame:
    """Compact view for the notebook / progress note."""
    t = results[["tier", "signal", "auroc", "lo", "hi", "aurac", "prr", "cost_flops", "measured_s", "n", "n_wrong"]].copy()
    for c in ("auroc", "lo", "hi", "aurac", "prr", "measured_s"):
        t[c] = t[c].round(3)
    return t.sort_values(["tier", "auroc"], ascending=[True, False]).reset_index(drop=True)
