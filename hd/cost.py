"""Cost axis: analytic FLOPs per question per tier, plus measured wall-clock.

Rule (Kaplan et al. 2020): a forward pass costs ~2 * N_params * N_tokens FLOPs.
Tokens processed include the prompt, because the model reads it every time.
Generation is counted as prompt + generated tokens (KV-caching makes the
prompt cost roughly once per call, which this captures).

Tier costs are EXTRA cost over producing the answer at all (Tier 1 base = 0
for pure log-prob features, since they are a by-product of the greedy pass).
Everything here is a lower-bound analytic estimate; the paper reports these
and the measured medians side by side.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

# Approximate parameter counts used for the analytic axis. Runtime meta.json
# records the exact count for each generator model.
N_PARAMS = {
    "qwen1.5b": 1.54e9, "llama1b": 1.24e9,
    "deberta-large-mnli": 0.435e9, "all-MiniLM-L6-v2": 0.022e9, "judge7b": 7.61e9,   # Qwen2.5-7B-Instruct, total parameters (model card)
}


def forward_flops(n_params: float, n_tokens: float) -> float:
    return 2.0 * n_params * n_tokens


def per_question_costs(df: pd.DataFrame, model_key: str, k: int, nli_pairs_per_q: float = np.nan,
                       nli_tokens_per_pair: float = 40.0, n_params: Dict[str, float] = N_PARAMS,
                       model_params: float = None, judge_tokens_per_q: float = np.nan,
                       judge_key: str = "judge7b") -> Dict[str, float]:
    """Mean analytic extra FLOPs per question for each signal family.

    nli_pairs_per_q is the number of DIRECTED entailment evaluations per question
    for this file (the delta of NLIClusterer.n_pairs_scored across the call). The
    physical maximum k*(k-1) is enforced so a cumulative counter cannot silently
    inflate later files. nli_tokens_per_pair is the measured mean number of
    non-padding tokens presented to the NLI model.
    model_params: exact count (from the file's hd_meta['n_params']) overrides the table.
    judge_tokens_per_q: mean prompt length of the Tier 3 judge query (judge file,
    `n_judge_tokens`); when given, `tier3_judge` = 2 x N_judge x (P_judge + 1), one
    scoring forward of the judge counted at its full parameter count whatever the
    kernel precision (notes/cost_protocol.md Section 3)."""
    P = model_params or n_params.get(model_key, np.nan)
    prompt = df["n_prompt_tokens"].mean()
    gen = df["n_greedy_tokens"].mean() + 1                  # +1 for EOS
    sample_gen = df["samples_n_tokens"].map(np.mean).mean() + 1
    ptrue_prompt = df["n_ptrue_tokens"].astype(float) if "n_ptrue_tokens" in df else pd.Series(prompt + 30, index=df.index)
    # Generator.p_true scores both options with separate uncached forwards. New
    # files record the number of forwards and total continuation tokens; the
    # four-token fallback is exact for the existing Qwen/Llama files because
    # both "(A)" and "(B)" tokenise to two tokens on each model.
    ptrue_forwards = (df["n_ptrue_forwards"].astype(float) if "n_ptrue_forwards" in df
                      else pd.Series(2.0, index=df.index))
    ptrue_choice_tokens = (df["n_ptrue_choice_tokens"].astype(float) if "n_ptrue_choice_tokens" in df
                           else pd.Series(4.0, index=df.index))
    ptrue_tokens = float((ptrue_forwards * ptrue_prompt + ptrue_choice_tokens).mean())

    if not np.isnan(nli_pairs_per_q):
        max_directed_pairs = k * (k - 1)
        if nli_pairs_per_q < 0 or nli_pairs_per_q > max_directed_pairs + 1e-9:
            raise ValueError(
                f"nli_pairs_per_q={nli_pairs_per_q:.3f} is outside [0, {max_directed_pairs}] for k={k}; "
                "use the per-file counter delta, not a cumulative NLIClusterer total")
        if nli_pairs_per_q > 0 and (not np.isfinite(nli_tokens_per_pair) or nli_tokens_per_pair <= 0):
            raise ValueError("nli_tokens_per_pair must be a positive measured mean when NLI pairs were scored")

    base = forward_flops(P, prompt + gen)                   # producing the answer at all
    costs = {
        "tier0": forward_flops(n_params["all-MiniLM-L6-v2"], df["question"].str.split().map(len).mean() * 1.3),
        "tier1_logprob": 0.0,
        "tier1_probe": 0.0,                                 # hidden states are free by-products; probe is a dot product
        "tier1_ptrue": forward_flops(P, ptrue_tokens),
        "tier2_samples": k * forward_flops(P, prompt + sample_gen),
    }
    if not np.isnan(nli_pairs_per_q):
        costs["tier2_nli"] = costs["tier2_samples"] + forward_flops(
            n_params["deberta-large-mnli"], nli_pairs_per_q * nli_tokens_per_pair)
    if not np.isnan(judge_tokens_per_q):
        costs["tier3_judge"] = forward_flops(n_params[judge_key], judge_tokens_per_q + 1)
    costs["base_answer"] = base
    return costs


def median_seconds(values, warmup: int = 5) -> float:
    """Median of one per-question timing series after the warm-up prefix."""
    s = pd.Series(values, dtype=float).dropna()
    if warmup and len(s) > 2 * warmup:
        s = s.iloc[warmup:]
    return float(s.median()) if len(s) else float("nan")


def measured_seconds(df: pd.DataFrame, warmup: int = 5) -> Dict[str, float]:
    """Median wall-clock per recorded stage, excluding warm-up rows.

    The first five questions include kernel compilation and cache fill. Small
    smoke frames (<= 2 * warmup rows) are left intact so the summary does not
    collapse to an unrepresentative handful of rows.
    """
    return {c: median_seconds(df[c], warmup=warmup) for c in ("t_greedy_s", "t_samples_s", "t_ptrue_s", "t_judge_s")
            if c in df and df[c].notna().any()}
