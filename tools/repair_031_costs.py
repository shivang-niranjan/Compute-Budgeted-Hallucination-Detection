"""Repair analytic costs in an hd 0.3.1 Lane-B result folder without rerunning models.

Usage:
    python tools/repair_031_costs.py SOURCE_DIR OUT_DIR

hd 0.3.1 reused one NLIClusterer across files but recorded its cumulative pair
counter as though it belonged to each file. It also counted P(True) as one
``P+2`` forward although generation executed two uncached forwards; because
both choices are two tokens, the correct old-file cost is exactly twice the
reported value. This tool reconstructs per-file NLI pair deltas in MANIFEST
order, corrects the three NLI rows and two P(True) rows, regenerates Pareto
figures with the current plotting code, and marks the output as repaired.

It cannot recover measured NLI token lengths or wall-clock times; a 0.3.3+
rerun remains required for the final measured-seconds table.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from hd.cost import N_PARAMS, forward_flops
from hd.plots import pareto_plot

NLI_SIGNALS = {"semantic_entropy", "discrete_semantic_entropy", "n_semantic_clusters"}
PTRUE_SIGNALS = {"p_true", "p_true_logit_diff"}
NLI_TOKENS_ASSUMED_BY_031 = 40.0


def repair(source: Path, out: Path) -> pd.DataFrame:
    source, out = Path(source), Path(out)
    manifest = json.loads((source / "MANIFEST.json").read_text())
    if manifest.get("hd_version") != "0.3.1":
        raise ValueError(f"this repair is only for hd 0.3.1, got {manifest.get('hd_version')!r}")
    if source.resolve() == out.resolve():
        raise ValueError("OUT_DIR must differ from SOURCE_DIR; preserve the received evidence verbatim")
    shutil.copytree(source, out, dirs_exist_ok=True)

    cumulative_before = 0.0
    summaries = []
    corrected_frames = []
    for entry in manifest["files"]:
        stem = f"{entry['model']}_{entry['dataset']}_k{entry['k']}"
        path = out / f"{stem}_results.csv"
        frame = pd.read_csv(path)
        by_signal = frame.set_index("signal")
        sample_cost = float(by_signal.loc["agreement", "cost_flops"])
        reported_nli_cost = float(by_signal.loc["semantic_entropy", "cost_flops"])
        n = int(by_signal.loc["semantic_entropy", "n"])
        cumulative_pairs_per_q = (
            (reported_nli_cost - sample_cost)
            / forward_flops(N_PARAMS["deberta-large-mnli"], NLI_TOKENS_ASSUMED_BY_031)
        )
        cumulative_total = cumulative_pairs_per_q * n
        file_pairs = cumulative_total - cumulative_before
        if file_pairs < -0.5:
            raise ValueError(f"{stem}: cumulative NLI counter moved backwards")
        file_pairs = max(0.0, file_pairs)
        pairs_per_q = file_pairs / n
        physical_max = int(entry["k"]) * (int(entry["k"]) - 1)
        if pairs_per_q > physical_max + 1e-6:
            raise ValueError(f"{stem}: reconstructed {pairs_per_q:.3f} pairs/q exceeds {physical_max}")
        corrected_nli_cost = sample_cost + forward_flops(
            N_PARAMS["deberta-large-mnli"], pairs_per_q * NLI_TOKENS_ASSUMED_BY_031)

        nli_mask = frame["signal"].isin(NLI_SIGNALS)
        ptrue_mask = frame["signal"].isin(PTRUE_SIGNALS)
        frame.loc[nli_mask, "cost_flops"] = corrected_nli_cost
        frame.loc[ptrue_mask, "cost_flops"] *= 2.0
        frame["cost_repair"] = "hd-0.3.1-cumulative-nli-and-ptrue-2026-11-14"
        frame["nli_pairs_per_q_repaired"] = np.where(nli_mask, pairs_per_q, np.nan)
        frame.to_csv(path, index=False)
        pareto_plot(frame, out / f"{stem}_pareto.png",
                    title=f"{entry['model']} on {entry['dataset']} (n={n}, k={entry['k']}); corrected 0.3.1 costs")
        corrected_frames.append(frame)
        summaries.append(dict(file=entry["file"], model=entry["model"], dataset=entry["dataset"],
                              k=entry["k"], n=n, reported_pairs_per_q=cumulative_pairs_per_q,
                              corrected_pairs_per_q=pairs_per_q, physical_max=physical_max,
                              reported_nli_cost=reported_nli_cost, corrected_nli_cost=corrected_nli_cost,
                              ptrue_cost_multiplier=2.0))
        cumulative_before = cumulative_total

    pd.concat(corrected_frames, ignore_index=True).to_csv(out / "all_results.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "COST_REPAIR.csv", index=False)
    manifest["cost_repair"] = {
        "source_hd_version": "0.3.1",
        "tool": "tools/repair_031_costs.py",
        "date": "2026-11-14",
        "nli_tokens_per_pair": NLI_TOKENS_ASSUMED_BY_031,
        "limitations": "analytic repair only; measured NLI tokens and seconds require a 0.3.3+ rerun",
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(repair(args.source, args.out).to_string(index=False))


if __name__ == "__main__":
    main()
