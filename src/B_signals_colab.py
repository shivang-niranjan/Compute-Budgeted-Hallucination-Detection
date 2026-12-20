# %% [markdown]
# # Lane B: labels, signals, AUROC, Figure 1 (Colab, CPU is enough)
#
# Reads the Parquet files Lane A published, labels every greedy answer (SQuAD F1 >= 0.5 against
# gold aliases), computes every Tier 1 and cheap Tier 2 signal, scores each with AUROC and a
# bootstrap interval, and draws the Pareto plot. One call does all of it: `hd.pipeline.analyse`.
#
# **Before you run:** Runtime -> Change runtime type -> **CPU** (weeks 2-4) or **T4 GPU** (week 5,
# when `RUN_NLI = True`). Drag `hd-pareto.zip` from WhatsApp into the **Files pane** on the left
# (once the GitHub repo exists, set `REPO_URL` in the SETUP cell instead). Add Colab secrets (key
# icon on the left): `KAGGLE_USERNAME`, `KAGGLE_KEY` (kaggle.com -> Settings -> API -> Create
# token). Edit the **CONFIG** cell only.
#
# Free-tier facts: a Colab session dies after ~90 min idle and 12 h max, and `/content` is wiped
# with it (so the zip must be dragged in again next session). Results are written under
# `/content/results` AND copied to Drive if `DRIVE_DIR` is set. Send the results folder back to
# Sankalp (zip it) until the GitHub repo exists; then commit it under `results/`.

# %%
# ---------------------------------------------------------------- SETUP (no edits) ----
import os, sys, subprocess, glob, shutil, zipfile
from pathlib import Path

REPO_URL = "https://github.com/<GITHUB_USER>/hd-pareto.git"   # set once the GitHub repo exists; until then the zip is used
REPO_DIR = Path("/content/hd-pareto")
# Where the code zip Sankalp sent may sit: dragged into the Files pane, or in Drive
CODE_ZIP_GLOBS = ["/content/hd-pareto*.zip", "/content/drive/MyDrive/hd-pareto*.zip", "/content/drive/MyDrive/*/hd-pareto*.zip"]
CODE_DIR_GLOBS = ["/content/hd-pareto/hd/config.py", "/content/drive/MyDrive/*/hd-pareto/hd/config.py"]


def secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None


def get_code():
    """Clone from GitHub if REPO_URL is real; otherwise use the uploaded zip / folder."""
    if (REPO_DIR / "hd" / "config.py").exists():
        return f"code already at {REPO_DIR}"
    if "<" not in REPO_URL:
        gh = secret("GITHUB_TOKEN")
        url = REPO_URL.replace("https://", f"https://{gh}@") if gh else REPO_URL
        subprocess.run(["git", "clone", "--depth", "1", url, str(REPO_DIR)], check=True)
        return f"cloned {REPO_URL}"
    zips = [p for g in CODE_ZIP_GLOBS for p in sorted(glob.glob(g))]
    if zips:
        tmp = REPO_DIR.parent / "_hd_unzip"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(tmp)
        src = next(tmp.rglob("hd/config.py")).parents[1]
        shutil.copytree(src, REPO_DIR, dirs_exist_ok=True)
        return f"unzipped {zips[0]}"
    dirs = [Path(p).parents[1] for g in CODE_DIR_GLOBS for p in sorted(glob.glob(g))]
    if dirs:
        shutil.copytree(dirs[0], REPO_DIR, dirs_exist_ok=True)
        return f"copied {dirs[0]}"
    raise SystemExit("Code not found. Drag hd-pareto.zip from WhatsApp into the Files pane on the left "
                     "(it lands in /content), or set REPO_URL once the GitHub repo exists.")


print(get_code())
sys.path.insert(0, str(REPO_DIR))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow>=14", "scikit-learn>=1.3", "kagglehub", "tqdm"], check=True)

import numpy as np, pandas as pd
import hd
from hd.schema import read_parquet, validate
from hd.pipeline import analyse, label_frame, accuracy_summary, examples, results_table, load_drop_list
print("hd", hd.__version__)
REQUIRED_HD = "0.3.4"   # 16 Nov 2026: hd 0.3.3 cost/timing fixes + leakage-safe cumulative tier stacks
if tuple(int(x) for x in hd.__version__.split(".")) < tuple(int(x) for x in REQUIRED_HD.split(".")):
    raise SystemExit(f"hd {hd.__version__} is older than {REQUIRED_HD}: delete /content/hd-pareto, drag in the current "
                     f"hd-pareto.zip from the latest hand-off, and run SETUP again.")

# %%
# ---------------------------------------------------------------- CONFIG (edit here) ----
KAGGLE_DATASETS = ["shivangniranjan/hd-gen-v1",     # 16 Oct 2026: both models x both datasets, k = 5  (the main table, Tier 2 budget)
                   "shivangniranjan/hd-gen-v1-1"]   # 17 Oct 2026: the same questions, k = 10 (Tier 3 reference; k = 5 vs 10 experiment)
JUDGE_DATASET  = "shivangniranjan/hd-judge-v1"  # verified 15 Nov: four k=5 judge files
DRIVE_DIR      = None                          # e.g. "/content/drive/MyDrive/hd-pareto/results" to keep results across sessions
RUN_PROBE      = True                          # hidden-state logistic probe (needs >= 5 wrong and >= 5 right answers)
RUN_NLI        = True                          # semantic entropy with DeBERTa-MNLI. Needs a GPU runtime (T4).
RUN_TIER0      = True                          # question-only predictor (embeddings + PopQA relationship type)
RUN_STACKS     = True                          # Experiment 3: cumulative Tier 0/1/2/3 stacks on the four k=5 files
N_BOOT         = 1000

# %%
# ---------------------------------------------------------------- DATA (no edits) ----
os.environ.setdefault("KAGGLE_USERNAME", secret("KAGGLE_USERNAME") or "")
os.environ.setdefault("KAGGLE_KEY", secret("KAGGLE_KEY") or "")
import kagglehub
from hd.config import DATASETS, MODELS, N_QUESTIONS_FULL, N_SAMPLES_TIER2, N_SAMPLES_TIER3

def fetch_generation_files(handle: str) -> Path:
    """Whole-dataset download, falling back to the known file names (k = 5 and k = 10 generation
    files, and the k = 5 judge files) one by one.
    Kaggle builds a dataset version's archive some time after upload; until then the
    whole-dataset call fails with '404 ... No gcs url found' while per-file downloads
    already work (seen 16 Oct 2026, the day the v1 files were uploaded)."""
    try:
        return Path(kagglehub.dataset_download(handle))
    except Exception as e:                      # noqa: BLE001 - kagglehub raises its own HTTP error class
        print(f"whole-dataset download failed ({str(e).splitlines()[0][:80]}); trying file by file")
    tag = "v1"                                  # the TAG of the 2,000-question generation runs (both k = 5 and k = 10 files)
    got = None
    for model_key in MODELS:
        for dataset in DATASETS:
            for k in (N_SAMPLES_TIER2, N_SAMPLES_TIER3):
                for prefix, suffix in (("gen", ".parquet"), ("gen", "_timings.json"), ("judge", ".parquet")):
                    if prefix == "judge" and k != N_SAMPLES_TIER2:
                        continue                # the judge runs on the k = 5 files only (DECISIONS.md Section 7)
                    name = f"{prefix}_{model_key}_{dataset}_n{N_QUESTIONS_FULL}_k{k}_{tag}{suffix}"
                    try:
                        got = Path(kagglehub.dataset_download(handle, path=name)).parent
                    except Exception:           # noqa: BLE001 - a run that has not happened yet is not an error here
                        pass
    if got is None:
        raise SystemExit(f"no file of {handle} could be downloaded; is the dataset public or shared with you?")
    return got

files, judge_files = [], []
for handle in KAGGLE_DATASETS + ([JUDGE_DATASET] if JUDGE_DATASET else []):
    data_dir = fetch_generation_files(handle)
    found = sorted(p for p in data_dir.rglob("gen_*.parquet"))
    judged = sorted(p for p in data_dir.rglob("judge_*.parquet"))
    if not found and not judged:
        raise SystemExit(f"no gen_*.parquet or judge_*.parquet under {data_dir} for {handle}; is the dataset public and the slug right?")
    files += found
    judge_files += judged
    for f in found + judged:
        print(f"{handle}: {f.name}")
print(f"{len(files)} generation files (expect 8: four model x dataset files at k = 5 and four at k = 10)")
print(f"{len(judge_files)} judge files" + ("" if judge_files else
      " (none yet: Shivang's Tier 3 judge pass has not been uploaded; the tables will have no tier-3 rows, which is fine until it has)"))
if DRIVE_DIR:
    from google.colab import drive
    drive.mount("/content/drive")
    Path(DRIVE_DIR).mkdir(parents=True, exist_ok=True)

# %%
# ---------------------------------------------------------------- LABELS: eyeball before trusting ----
pd.set_option("display.max_colwidth", 70)
frames = {f.name: read_parquet(f) for f in files}
for name, df in frames.items():
    problems = validate(df, strict=False)
    labels = label_frame(df)
    print("=" * 100)
    print(name, "| rows", len(df), "| schema problems:", problems or "none")
    display(accuracy_summary(df, labels))
    display(examples(df, labels, n=8))
# If a label looks wrong to you, do not patch it here: add the case to tests/test_labels.py,
# make the test fail, and bring it to the Monday call. The label rule is frozen in DECISIONS.md.

# %%
# ---------------------------------------------------------------- ANALYSE (no edits) ----
from IPython.display import Image, display
OUT = Path("/kaggle/working/results") if Path("/kaggle/working").exists() else Path("/content/results")
OUT.mkdir(parents=True, exist_ok=True)
clusterer = None
if RUN_NLI:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.45,<5"], check=True)
    from hd.signals.tier2 import NLIClusterer
    clusterer = NLIClusterer()                       # ~1.6 GB download, once per session
if RUN_TIER0:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers>=2.7"], check=True)

all_results = []
analysis_outputs, analysis_parts = {}, {}
drop_qids = load_drop_list(REPO_DIR / "data" / "time_sensitive.csv")   # audited decisions (DECISIONS.md Section 3); the loader
print(f"time-sensitive questions to drop: {len(drop_qids)}")           # refuses any file but the committed one (hash in hd/config.py)
# Tier 3 judge files (hd.judge.run output), one per model x dataset, made from the k = 5 files.
# analyse() joins them by qid and checks the judged greedy_text row by row; on a k = 10 file the
# ~1 % of Llama rows whose greedy answer differs from the k = 5 run get no judge score (counted
# in the results as judge_n_mismatched). No judge files = no tier-3 rows, nothing else changes.
judges = {}
for jf in judge_files:
    jd = read_parquet(jf)
    key = (jd["model"].iloc[0], jd["dataset"].iloc[0])
    if key in judges:
        print(f"WARNING: two judge files for {key}: keeping {judges[key].attrs.get('file')}, ignoring {jf.name}")
        continue
    jd.attrs["file"] = jf.name
    judges[key] = jd
    print(f"judge file {jf.name}: {len(jd)} rows, judge {jd['judge_model'].iloc[0]}, "
          f"made from {jd.attrs['hd_meta'].get('source_file')} with hd {jd.attrs['hd_meta'].get('hd_version')}")
import datetime, json, platform, torch
from hd.config import PROBE_CS, PROBE_LAYER_POS, PROBE_WHICH
manifest = dict(hd_version=hd.__version__, notebook_contract="B-0.3.4-stacking",
                run_at_utc=datetime.datetime.utcnow().isoformat(timespec="seconds"),
                platform=("kaggle" if Path("/kaggle/working").exists() else "colab"),
                kaggle_datasets=KAGGLE_DATASETS, judge_dataset=JUDGE_DATASET, files=[], judge_files=[p.name for p in judge_files],
                n_drop_qids=len(drop_qids), run_nli=RUN_NLI, run_tier0=RUN_TIER0,
                run_probe=RUN_PROBE, n_boot=N_BOOT, device=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()),
                probe=dict(layer_pos=PROBE_LAYER_POS, which=PROBE_WHICH, Cs=list(PROBE_CS)))
for name, df in frames.items():
    for (model, dataset), part in df.groupby(["model", "dataset"]):
        part = part.reset_index(drop=True)
        part.attrs["hd_meta"] = df.attrs.get("hd_meta", {})         # exact n_params for the cost axis
        judge = judges.get((model, dataset))
        out = analyse(part, out_dir=OUT, run_probe=RUN_PROBE, run_nli=RUN_NLI, run_tier0=RUN_TIER0,
                      n_boot=N_BOOT, nli_clusterer=clusterer, drop_qids=drop_qids, judge=judge)
        all_results.append(out["results"])
        k = int(out["results"]["k"].iloc[0])
        analysis_outputs[(model, dataset, k)] = out
        analysis_parts[(model, dataset, k)] = part
        meta = df.attrs.get("hd_meta", {}) or {}
        r0 = out["results"].iloc[0]
        manifest["files"].append(dict(file=name, model=model, dataset=dataset, k=k, rows_in_file=len(part),
                                      rows_analysed=int(out["accuracy"]["n"].iloc[0]),
                                      generated_with_hd=meta.get("hd_version"), gpu=meta.get("gpu"),
                                      nli_pairs_per_q=(float(r0["nli_pairs_per_q"]) if RUN_NLI else None),
                                      nli_tokens_per_pair=(float(r0["nli_tokens_per_pair"]) if RUN_NLI else None),
                                      measured_seconds_file=f"{model}_{dataset}_k{k}_measured_seconds.csv",
                                      judge_file=(judge.attrs.get("file") if judge is not None else None),
                                      judge_n_matched=(int(r0["judge_n_matched"]) if judge is not None else None),
                                      judge_n_mismatched=(int(r0["judge_n_mismatched"]) if judge is not None else None)))
        print("=" * 100)
        print(f"{model} on {dataset}, k={k}: n={len(part)}, accuracy={out['accuracy']['accuracy'].iloc[0]:.3f}"
              + (f" | judge rows matched {int(r0['judge_n_matched'])}, mismatched {int(r0['judge_n_mismatched'])}" if judge is not None else " | no judge file"))
        display(results_table(out["results"]))
        display(out["measured_seconds"].round({"measured_s": 4, "cost_flops": 0,
                                                "nli_pairs_per_q": 2, "nli_tokens_per_pair": 1}))
        display(Image(filename=str(OUT / f"{model}_{dataset}_k{k}_pareto.png")))

results = pd.concat(all_results, ignore_index=True)
results.to_csv(OUT / "all_results.csv", index=False)
(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str))   # what produced this folder
if DRIVE_DIR:
    for p in OUT.iterdir():
        shutil.copy(p, Path(DRIVE_DIR) / p.name)
print("written:", sorted(p.name for p in OUT.iterdir()))

# %%
# ---------------------------------------------------------------- STACKS (Experiment 3; k=5 only) ----
# This is a second, quick analysis pass over the four completed k=5 cells. It does NOT rerun
# generation or NLI. The two label-trained inputs (Tier 0 and the hidden-state probe) are rebuilt
# inside every outer fold so a held-out question cannot leak into the stack through a base model.
if RUN_STACKS:
    if not (RUN_PROBE and RUN_NLI and RUN_TIER0):
        raise SystemExit("RUN_STACKS needs RUN_PROBE = RUN_NLI = RUN_TIER0 = True")
    from sentence_transformers import SentenceTransformer
    from hd.config import TIER0_EMBEDDER
    from hd.experiments import evaluate_tier_stacks
    from hd.plots import pareto_plot

    embedder = SentenceTransformer(TIER0_EMBEDDER)
    embedding_cache, all_stack_results, all_calibration = {}, [], []
    for (model, dataset, k), out in sorted(analysis_outputs.items()):
        if k != 5:
            continue                         # k=10 is Experiment 5, never mixed into the main stack
        part = analysis_parts[(model, dataset, k)]
        qids = out["labels"]["qid"].astype(str).tolist()
        aligned = part.assign(qid=part["qid"].astype(str)).set_index("qid").loc[qids].reset_index()
        cache_key = (dataset, tuple(qids))
        if cache_key not in embedding_cache:
            embedding_cache[cache_key] = embedder.encode(
                aligned["question"].tolist(), batch_size=64, show_progress_bar=True,
                normalize_embeddings=True,
            )
        tiers = (0, 1, 2, 3) if "judge_p_yes" in out["features"] else (0, 1, 2)
        stack = evaluate_tier_stacks(
            aligned, out["features"], out["labels"], out["results"],
            tier0_embeddings=embedding_cache[cache_key], tiers=tiers,
            n_boot=N_BOOT,
        )
        stem = f"{model}_{dataset}_k{k}"
        stack["predictions"].to_csv(OUT / f"{stem}_stack_predictions.csv", index=False)
        stack["results"].to_csv(OUT / f"{stem}_stack_results.csv", index=False)
        stack["calibration"].to_csv(OUT / f"{stem}_stack_calibration.csv", index=False)
        combined = pd.concat([out["results"], stack["results"]], ignore_index=True, sort=False)
        pareto_plot(
            combined, OUT / f"{stem}_pareto_with_stacks.png",
            title=f"{model} on {dataset} (n={len(out['labels'])}, k={k}); signals and cumulative stacks",
        )
        all_stack_results.append(stack["results"])
        all_calibration.append(stack["calibration"])
        print("=" * 100)
        print(f"cumulative stacks: {model} on {dataset}, k={k}")
        display(results_table(stack["results"]))
        display(stack["calibration"].round({"ece": 4, "brier": 4}))

    stacks = pd.concat(all_stack_results, ignore_index=True)
    calibration = pd.concat(all_calibration, ignore_index=True)
    stacks.to_csv(OUT / "all_stacks.csv", index=False)
    calibration.to_csv(OUT / "all_stack_calibration.csv", index=False)
    pd.concat([results, stacks], ignore_index=True, sort=False).to_csv(
        OUT / "all_results_with_stacks.csv", index=False
    )
    manifest["stacking"] = dict(
        status="complete", files=len(all_stack_results), source_k=5,
        protocol="5-fold outer OOF; 5-fold cross-fit for Tier-0/probe; L2 logistic C=1",
        outputs=["all_stacks.csv", "all_stack_calibration.csv", "all_results_with_stacks.csv"],
    )
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str))
    if DRIVE_DIR:
        for p in OUT.iterdir():
            shutil.copy(p, Path(DRIVE_DIR) / p.name)
    print("stacking written:", sorted(p.name for p in OUT.glob("*stack*")))
else:
    print("RUN_STACKS=False: Experiment 3 skipped")

# %%
# ---------------------------------------------------------------- LAYER SWEEP (no edits) ----
# Probe AUROC for every saved (position, layer): 9 rows per model x dataset x k; this table is the
# appendix layer figure. The headline probe_* uses the MIDDLE saved layer (config.PROBE_LAYER_POS = 0)
# and the SLT position (config.PROBE_WHICH), set on 16 Oct 2026 and re-confirmed on 29 Oct 2026 with
# the nested-CV probe: middle/SLT is the best cell on all four 2,000-row files
# (results/week6/probe_nested_cv.csv). Expect the same pattern here. The sweep runs the same nested-CV
# probe as the headline, so each cell takes a few seconds on a T4.
from hd.signals.tier1 import probe_all_layers
for name, df in frames.items():
    for (model, dataset), part in df.groupby(["model", "dataset"]):
        part = part.reset_index(drop=True)
        if drop_qids:
            part = part[~part["qid"].isin(drop_qids)].reset_index(drop=True)
        y = label_frame(part)["wrong"].to_numpy()
        if "hs_tbg" not in part.columns or y.sum() < 5 or (len(y) - y.sum()) < 5:
            print(f"{model} on {dataset}: no hidden states or too few rows of one class; sweep skipped")
            continue
        k = int(part["samples_text"].map(len).iloc[0])
        sweep = probe_all_layers(part, y)
        sweep.insert(0, "k", k); sweep.insert(0, "dataset", dataset); sweep.insert(0, "model", model)
        sweep.to_csv(OUT / f"layer_sweep_{model}_{dataset}_k{k}.csv", index=False)
        print("=" * 100); print(f"layer sweep: {model} on {dataset}, k={k} (n={len(part)}); deepest saved layer = {part['hidden_layers'].iloc[0][-1]}")
        display(sweep.round(3))

# %% [markdown]
# ## Reading the table
#
# * `auroc` 0.5 = useless, 1.0 = perfect. `lo`/`hi` = 95 % bootstrap interval. On 200 questions
#   the interval is roughly +-0.07, so two signals within that are NOT distinguishable yet; say so.
# * If a signal's interval sits **below** 0.5, its sign is probably flipped: check `RISK_SIGN` in
#   `hd/signals/tier1.py` / `tier2.py` and raise it, do not silently negate.
# * `n_wrong` must be at least ~30 before any of this means anything; with the 20-question smoke
#   file, expect nonsense and wide intervals. That file is for checking the code path, not results.
# * `prr` is the LM-Polygraph community's score on the same ranking: 1 = perfect, 0 = random,
#   negative = worse than random. Appendix column; `auroc` stays the headline.
# * `probe_*` rows are out-of-fold (5-fold CV) so they are honest, but the probe is FITTED on the
#   rows it is given: the same cell scored 0.08-0.12 lower on the 200-row pilot than on the 2,000-row
#   files (results/week4/lane_b_pilot/REPRODUCTION.md), so only the 2,000-row numbers are reported.
#   Since hd 0.3.0 the L2 strength is chosen by an inner CV (DECISIONS.md 29 Oct 2026); tables made
#   with older code report the probe 0.04-0.09 AUROC too low and must not be mixed with these.
#   The headline uses the middle saved layer at the SLT position (DECISIONS.md Section 7);
#   the LAYER SWEEP cell above shows all nine (position, layer) combinations.
# * Every results CSV now carries `hd_version`, `probe_layer`, `probe_which`, `k` and
#   `n_dropped_time_sensitive`, and the folder has a `MANIFEST.json`: a table is only usable
#   if these say what the paper says (k = 5 for the main table, 9 drops, hd >= 0.3.0).
# * `judge_p_yes` and `judge_logit_diff` (tier 3) appear only when a judge file for that model x
#   dataset was downloaded; they rank the same answers, so their AUROC is identical and only
#   `judge_p_yes` goes in the paper. Their cost is one 7B forward over the judge prompt. On a
#   k = 10 Llama file expect `judge_n_mismatched` of about 20: those rows' greedy answers differ
#   from the k = 5 run the judge scored, so they carry no judge score (DECISIONS.md 2026-10-29).
#
# ## Hand-off
#
# 1. Download `/content/results` (Files pane -> right-click -> Download) or take it from Drive.
# 2. Send the folder to Sankalp (zip over WhatsApp until the shared repo exists). Keep MANIFEST.json
#    and every `*_measured_seconds.csv`; together they name the code/data version and give the
#    measured companion to the analytic FLOPs axis.
# 3. One sentence per signal: does its interval clear 0.5, yes or no.

# %%
# ---------------------------------------------------------------- OPTIONAL: rejection-accuracy curves (appendix) ----
from hd.metrics import rejection_accuracy_curve
from hd.plots import rejection_curve_plot
from hd.signals import tier1, tier2
name, df = next(iter(frames.items()))
part = df.reset_index(drop=True)
if drop_qids:
    part = part[~part["qid"].isin(drop_qids)].reset_index(drop=True)
y = label_frame(part)["wrong"].to_numpy()
t1 = tier1.tier1_frame(part); t2 = tier2.cheap_tier2_frame(part)
curves = {
    "mean_logprob": rejection_accuracy_curve(y, tier1.as_risk("mean_logprob", t1["mean_logprob"])),
    "p_true": rejection_accuracy_curve(y, tier1.as_risk("p_true", t1["p_true"])),
    "agreement (k samples)": rejection_accuracy_curve(y, tier2.as_risk("agreement", t2["agreement"])),
    "random": rejection_accuracy_curve(y, np.random.default_rng(0).random(len(y))),
}
display(Image(filename=str(rejection_curve_plot(curves, OUT / "rejection_curves.png", title=name))))
