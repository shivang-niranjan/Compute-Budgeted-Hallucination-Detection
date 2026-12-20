"""Lane C check of the k = 10 files (hd-gen-v1-1) and reproduction of Samriddhi's 29 Oct results.

Writes everything under results/week6/ in the repo so nothing lives only in this scratch folder.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import hd
from hd import schema, pipeline, data as hdata, config


K10 = Path.home() / ".cache/kagglehub/datasets/shivangniranjan/hd-gen-v1-1/versions/1"
K5 = Path.home() / ".cache/kagglehub/datasets/shivangniranjan/hd-gen-v1/versions/1"
HERS = REPO / "results/week6/lane_b_k10_29oct"
OUT = REPO / "results/week6"
OUT.mkdir(parents=True, exist_ok=True)
FILES = [("qwen1.5b", "triviaqa"), ("qwen1.5b", "popqa"), ("llama1b", "triviaqa"), ("llama1b", "popqa")]

print("hd version", hd.__version__, "PROBE_LAYER_POS", config.PROBE_LAYER_POS, "PROBE_WHICH", config.PROBE_WHICH)

# ---------- 1. file metadata + sanity ----------
rows = []
for m, d in FILES:
    p = K10 / f"gen_{m}_{d}_n2000_k10_v1.parquet"
    df = schema.read_parquet(p)
    meta = df.attrs.get("hd_meta", {}) or {}
    rc = meta.get("run_config", meta)
    tim = json.loads((K10 / f"gen_{m}_{d}_n2000_k10_v1_timings.json").read_text())
    try:
        schema.validate(df, strict=True); ok = "clean"
    except Exception as e:
        ok = f"FAIL {e}"
    lp = df["greedy_logprobs"]
    nan_lp = int(sum(bool(np.any(~np.isfinite(np.asarray(x, dtype=float)))) for x in lp))
    ks = df["samples_text"].map(len)
    empty_s = int(sum(sum(1 for s in xs if not str(s).strip()) for xs in df["samples_text"]))
    rows.append(dict(model=m, dataset=d, n=len(df), k_min=int(ks.min()), k_max=int(ks.max()), schema=ok,
                     hd=meta.get("hd_version", rc.get("hd_version")), dtype=rc.get("dtype"), gpu=meta.get("gpu", rc.get("gpu")),
                     n_samples=rc.get("n_samples"), seed=rc.get("seed"), nan_logprob_rows=nan_lp, empty_samples=empty_s,
                     ptrue_nan=int(df["p_true"].isna().sum()) if "p_true" in df else None,
                     gpu_hours=tim.get("total_gpu_hours", tim.get("gpu_hours")), timing_keys=",".join(list(tim)[:8])))
meta_df = pd.DataFrame(rows); print(meta_df.to_string()); meta_df.to_csv(OUT / "k10_file_check.csv", index=False)
print("raw timings example:", json.dumps(json.loads((K10 / "gen_qwen1.5b_triviaqa_n2000_k10_v1_timings.json").read_text()))[:600])

# ---------- 2. determinism: greedy pass k5 vs k10 ----------
det = []
for m, d in FILES:
    a = schema.read_parquet(K5 / f"gen_{m}_{d}_n2000_k5_v1.parquet").set_index("qid")
    b = schema.read_parquet(K10 / f"gen_{m}_{d}_n2000_k10_v1.parquet").set_index("qid")
    common = a.index.intersection(b.index)
    same_q = (a.loc[common, "question"] == b.loc[common, "question"]).mean()
    same_g = (a.loc[common, "greedy_text"] == b.loc[common, "greedy_text"]).mean()
    pt = np.abs(a.loc[common, "p_true"].astype(float) - b.loc[common, "p_true"].astype(float))
    lp_diff = max(float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))) if len(x) == len(y) else np.inf
                  for x, y in zip(a.loc[common, "greedy_logprobs"], b.loc[common, "greedy_logprobs"]))
    det.append(dict(model=m, dataset=d, common_qids=len(common), same_question=same_q, same_greedy_text=same_g,
                    max_abs_ptrue_diff=float(pt.max()), max_abs_greedy_logprob_diff=lp_diff))
det_df = pd.DataFrame(det); print(det_df.to_string()); det_df.to_csv(OUT / "k5_vs_k10_greedy_determinism.csv", index=False)

# ---------- 3. reproduce her run (her 14-drop list) and the correct run (committed 9 drops) ----------
committed = set(pipeline.load_drop_list(REPO / "data/time_sensitive.csv"))
akshar = pd.read_csv(REPO / "data/time_sensitive_2026-10-16_akshar.csv")
hers = set(akshar[akshar.decision == "drop"].qid)
print("committed drops", len(committed), "| Akshar-sheet drops", len(hers), "| overlap", len(committed & hers))

try:
    import sentence_transformers  # noqa
    RUN_T0 = True
except Exception:
    RUN_T0 = False
print("tier0 embeddings available:", RUN_T0)

cmp_rows = []
for m, d in FILES:
    df = schema.read_parquet(K10 / f"gen_{m}_{d}_n2000_k10_v1.parquet")
    for label, drops in (("as_hers_14drops", hers), ("committed_9drops", committed)):
        t0 = time.time()
        res = pipeline.analyse(df, out_dir=OUT / label, run_probe=True, run_nli=False, run_tier0=RUN_T0,
                               drop_qids=drops, tag="")
        print(f"{m} {d} {label}: {time.time()-t0:.0f}s  n={res['accuracy']['n'].iloc[0]}")
        if label == "as_hers_14drops":
            mine = res["results"].set_index("signal")
            theirs = pd.read_csv(HERS / f"{m}_{d}_results.csv").set_index("signal")
            for s in mine.index:
                if s in theirs.index:
                    cmp_rows.append(dict(model=m, dataset=d, signal=s, mine=mine.loc[s, "auroc"], hers=theirs.loc[s, "auroc"],
                                         diff=mine.loc[s, "auroc"] - theirs.loc[s, "auroc"],
                                         cost_mine=mine.loc[s, "cost_flops"], cost_hers=theirs.loc[s, "cost_flops"]))
cmp = pd.DataFrame(cmp_rows); cmp.to_csv(OUT / "reproduction_vs_samriddhi_29oct.csv", index=False)
print("\n== reproduction vs her tables (same files, her drop list) ==")
print(cmp.assign(absdiff=cmp["diff"].abs()).groupby("signal")["absdiff"].max().sort_values(ascending=False).to_string())
print("\nrows with |diff| > 1e-6:"); print(cmp[cmp["diff"].abs() > 1e-6].to_string())
print("\ncost mismatches:"); print(cmp[(cmp.cost_mine - cmp.cost_hers).abs() > 1].to_string())
print("DONE")
