#!/usr/bin/env python3
"""Check Shivang's Kaggle dataset shivangniranjan/hd-judge-v1 (version 1), 15 Nov 2026.

Usage:
  python -I check_judge.py <judge_dir> <gen_k5_dir> <lane_b_bundle_dir> <out_dir>

judge_dir   the four judge_*_k5_v1.parquet + *_timings.json (kagglehub cache, untrusted input)
gen_k5_dir  the four gen_*_k5_v1.parquet the judge scored (hd-gen-v1 version 1)
bundle_dir  Lane B's 12 Nov results (labels.csv / features.csv / results.csv per file, drop list applied)
out_dir     where the evidence CSVs and a verbatim copy of the Kaggle files go
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from hd.config import SEED
from hd.cost import forward_flops
from hd.judge import attach, read_source, validate_judge
from hd.metrics import auroc, bootstrap_auroc
from hd.pipeline import label_frame
from hd.schema import read_parquet

FILES = [("qwen1.5b", "triviaqa"), ("qwen1.5b", "popqa"), ("llama1b", "triviaqa"), ("llama1b", "popqa")]
TOKEN_RE = re.compile(rb"hf_[A-Za-z0-9]{20,}")
FREE_T1 = ["sum_logprob", "mean_logprob", "min_logprob", "first_logprob", "first_entropy",
           "mean_entropy", "max_entropy", "n_tokens"]          # zero extra FLOPs, no labels needed
SHIVANG = {("llama1b", "popqa"): 0.840, ("llama1b", "triviaqa"): 0.899,
           ("qwen1.5b", "popqa"): 0.840, ("qwen1.5b", "triviaqa"): 0.906}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def oriented(y, x, target):
    """Return the orientation of feature x whose AUROC equals Lane B's results.csv value."""
    a = auroc(y, x)
    if abs(a - target) < 1e-6:
        return x
    if abs((1 - a) - target) < 1e-6:
        return -x
    raise AssertionError(f"cannot reproduce results.csv AUROC {target:.6f} (got {a:.6f} / {1 - a:.6f})")


def paired(y, a, b, n_boot=1000, seed=SEED):
    """AUROC(a) - AUROC(b) on the same questions, percentile 95% interval over paired resamples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return auroc(y, a) - auroc(y, b), float(lo), float(hi)


def main(judge_dir: Path, gen_dir: Path, bundle: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    copy = out / "kaggle_hd-judge-v1_v1"
    copy.mkdir(exist_ok=True)
    summary, versus, sums, examples = [], [], [], []
    pyes_popqa = {}

    for model, dataset in FILES:
        stem = f"{model}_{dataset}_n2000_k5_v1"
        jp, tp = judge_dir / f"judge_{stem}.parquet", judge_dir / f"judge_{stem}_timings.json"
        gp = gen_dir / f"gen_{stem}.parquet"
        for p in (jp, tp):
            shutil.copy2(p, copy / p.name)
            sums.append(f"{sha256(p)}  {p.name}")
        raw = jp.read_bytes() + tp.read_bytes()
        n_token_like = len(TOKEN_RE.findall(raw))

        jdf = read_parquet(jp)
        meta = jdf.attrs.get("hd_meta", {})
        timings = json.loads(tp.read_text())
        src = read_source(gp)
        problems = validate_judge(jdf, source=src, strict=False)

        # labels for ALL 2,000 rows (Shivang's PEEK convention) from the generation file itself
        names = pq.read_schema(gp).names
        gen = pq.read_table(gp, columns=[c for c in names if not c.startswith("hs_")]).to_pandas()
        lab_all = label_frame(gen)[["qid", "wrong"]]
        # main-table rows: Lane B's labels (9 time-sensitive TriviaQA questions dropped)
        tag = f"{model}_{dataset}_k5"
        lab = pd.read_csv(bundle / f"{tag}_labels.csv")
        feats = pd.read_csv(bundle / f"{tag}_features.csv")
        res = pd.read_csv(bundle / f"{tag}_results.csv").set_index("signal")

        aligned_all, st_all = attach(src, jdf)
        a_all = aligned_all.merge(lab_all, on="qid")
        auc_all = auroc(a_all["wrong"].to_numpy(), -a_all["judge_p_yes"].to_numpy())

        main = lab[["qid", "wrong"]].merge(feats, on="qid").merge(aligned_all, on="qid", how="left")
        assert len(main) == len(lab) and main["judge_p_yes"].notna().all()
        y = main["wrong"].to_numpy(dtype=int)
        j = -main["judge_p_yes"].to_numpy(dtype=float)
        b = bootstrap_auroc(y, j)
        p = main["judge_p_yes"].to_numpy(dtype=float)
        agree = float(np.mean((p >= 0.5) == (y == 0)))

        # every Lane B signal reproduces from features+labels on these rows (proves the join)
        sig = {}
        for s in FREE_T1 + ["probe_slt", "p_true", "semantic_entropy", "tier0_prob"]:
            sig[s] = oriented(y, main[s].to_numpy(dtype=float), float(res.loc[s, "auroc"]))
        best_free = max(FREE_T1, key=lambda s: auroc(y, sig[s]))

        tok = float(jdf["n_judge_tokens"].mean())
        t = jdf["t_judge_s"].astype(float).iloc[5:]
        summary.append(dict(
            model=model, dataset=dataset, rows=len(jdf), problems="; ".join(problems) or "none",
            token_like_strings=n_token_like,
            judge_n_matched=st_all["judge_n_matched"], judge_n_mismatched=st_all["judge_n_mismatched"],
            judge_n_missing=st_all["judge_n_missing"],
            auroc_all_2000=round(auc_all, 4), auroc_shivang=SHIVANG[(model, dataset)],
            n_main=b["n"], n_wrong_main=b["n_wrong"], auroc_main=round(b["auroc"], 4),
            lo=round(b["lo"], 4), hi=round(b["hi"], 4),
            accuracy_by_label=round(1 - y.mean(), 4), share_pyes_ge_05=round(float((p >= 0.5).mean()), 4),
            agree_with_label=round(agree, 4), mean_pyes=round(float(p.mean()), 4),
            min_pyes=float(p.min()), max_pyes=float(p.max()),
            mean_judge_tokens=round(tok, 2), judge_flops_per_q=forward_flops(7.61e9, tok + 1),
            se_k5_flops_per_q=float(res.loc["semantic_entropy", "cost_flops"]),
            t_median_s=round(float(t.median()), 4), t_p90_s=round(float(t.quantile(0.9)), 4),
            t_total_min=round(float(jdf["t_judge_s"].sum()) / 60, 2),
            timings_json_median_s=round(timings["t_judge_s"]["median"], 4),
            single_token=bool(meta.get("single_token_choices")) and bool(timings.get("single_token_choices")),
            choice_token_ids=json.dumps(meta.get("choice_token_ids")), hd_version=meta.get("hd_version"),
            judge_id=meta.get("judge_id"), quant=meta.get("quant"), gpu=meta.get("gpu"),
            transformers=meta.get("transformers"), bitsandbytes=meta.get("bitsandbytes"),
            created=meta.get("created"), source_file=meta.get("source_file"),
            source_hd_version=(meta.get("source") or {}).get("hd_version"),
            meta_keys_with_token=",".join(k for k in json.dumps(meta).lower().split('"') if "token" in k and "tokens" not in k and "token_ids" not in k and "single_token" not in k),
        ))
        for name, other in [(f"best free single-pass ({best_free})", sig[best_free]),
                            ("hidden-state probe (probe_slt)", sig["probe_slt"]),
                            ("semantic entropy k=5", sig["semantic_entropy"]),
                            ("P(True)", sig["p_true"]), ("question-only (tier0_prob)", sig["tier0_prob"])]:
            d, lo, hi = paired(y, j, other)
            versus.append(dict(model=model, dataset=dataset, compared_with=name,
                               judge_auroc=round(auroc(y, j), 4), other_auroc=round(auroc(y, other), 4),
                               judge_minus_other=round(d, 4), lo=round(lo, 4), hi=round(hi, 4),
                               verdict="judge higher" if lo > 0 else ("judge lower" if hi < 0 else "interval includes 0")))
        if dataset == "popqa":
            pyes_popqa[model] = jdf.set_index("qid")[["greedy_text", "judge_p_yes"]]
        hits = main.merge(gen[["qid", "question", "greedy_text"]], on="qid")
        for pat in ("Purcell", "Sangrur"):
            h = hits[hits["greedy_text"].str.contains(pat, case=False, na=False)]
            for _, r in h.iterrows():
                examples.append(dict(model=model, dataset=dataset, qid=r["qid"], question=r["question"],
                                     greedy_text=r["greedy_text"], label="wrong" if r["wrong"] else "right",
                                     judge_p_yes=round(float(r["judge_p_yes"]), 4)))

    a, q = pyes_popqa["llama1b"], pyes_popqa["qwen1.5b"]
    common = a.index.intersection(q.index)
    dup = dict(common_qids=len(common),
               same_greedy_text=int((a.loc[common, "greedy_text"] == q.loc[common, "greedy_text"]).sum()),
               identical_pyes=int(np.isclose(a.loc[common, "judge_p_yes"], q.loc[common, "judge_p_yes"]).sum()),
               pearson_pyes=round(float(np.corrcoef(a.loc[common, "judge_p_yes"], q.loc[common, "judge_p_yes"])[0, 1]), 4))

    pd.DataFrame(summary).to_csv(out / "judge_check_summary.csv", index=False)
    pd.DataFrame(versus).to_csv(out / "judge_vs_signals.csv", index=False)
    pd.DataFrame(examples).to_csv(out / "judge_examples_cited.csv", index=False)
    (out / "popqa_duplicate_check.json").write_text(json.dumps(dup, indent=2))
    (copy / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 60)
    s = pd.DataFrame(summary)
    print(s.T.to_string())
    print()
    print(pd.DataFrame(versus).to_string(index=False))
    print()
    print(pd.DataFrame(examples).to_string(index=False))
    print()
    print("popqa duplicate check:", dup)


if __name__ == "__main__":
    main(*[Path(x) for x in sys.argv[1:5]])
