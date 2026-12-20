# %% [markdown]
# # Experiment 3: cumulative tier stacks (Colab, no generation or NLI rerun)
#
# This notebook takes the **validated hd 0.3.3 results zip from 16 Nov**, downloads the four public
# k=5 generation files for their hidden states, and produces the leakage-safe Tier 0/1/2/3 stacks.
# It does not regenerate answers and does not rerun DeBERTa. Upload the two files from Sankalp's
# stacking hand-off: `hd-pareto.zip` and `hd_0.3.3_results_20261116_1136.zip`, then choose
# **Runtime -> Run all**. Do not edit any cell.

# %%
# ---------------------------------------------------------------- SETUP (no edits) ----
import glob, hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path("/content")
REPO = ROOT / "hd-pareto"
OUT = ROOT / "stacking-results"
OUT.mkdir(parents=True, exist_ok=True)

code_zips = [Path(p) for p in glob.glob("/content/hd-pareto*.zip")]
if not code_zips:
    raise SystemExit("Upload hd-pareto.zip from Samriddhi_Stacking_0.3.4.zip, then run all again.")
with zipfile.ZipFile(code_zips[0]) as z:
    z.extractall(ROOT / "_stack_code")
repo_candidates = list((ROOT / "_stack_code").rglob("hd/config.py"))
if not repo_candidates:
    raise SystemExit("The uploaded code zip has no hd/config.py")
source_repo = repo_candidates[0].parents[1]
shutil.copytree(source_repo, REPO, dirs_exist_ok=True)
sys.path.insert(0, str(REPO))
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "pyarrow>=14", "scikit-learn>=1.3", "sentence-transformers>=2.7", "kagglehub",
], check=True)

import numpy as np
import pandas as pd
import hd
from hd.config import SEED, TIER0_EMBEDDER
from hd.experiments import evaluate_tier_stacks
from hd.plots import pareto_plot
from hd.schema import read_parquet

print("hd", hd.__version__)
if tuple(int(x) for x in hd.__version__.split(".")) < (0, 3, 4):
    raise SystemExit("Expected hd 0.3.4 or newer. Delete old uploads and use the latest stacking hand-off.")

# %%
# ---------------------------------------------------------------- VALIDATED BASE RESULTS (no edits) ----
result_zips = [
    Path(p) for p in glob.glob("/content/*results*20261116*zip")
    if Path(p).name != code_zips[0].name
]
if len(result_zips) != 1:
    raise SystemExit(
        "Upload exactly one hd_0.3.3_results_20261116_1136.zip from the stacking hand-off; "
        f"found {[p.name for p in result_zips]}"
    )
base_zip = result_zips[0]
base_sha = hashlib.sha256(base_zip.read_bytes()).hexdigest()
BASE = ROOT / "base-results"
with zipfile.ZipFile(base_zip) as z:
    z.extractall(BASE)
manifest_paths = list(BASE.rglob("MANIFEST.json"))
if len(manifest_paths) != 1:
    raise SystemExit(f"Expected one MANIFEST.json in the base results, found {len(manifest_paths)}")
BASE_RESULTS = manifest_paths[0].parent
manifest = json.loads(manifest_paths[0].read_text())
expected_cells = {(m, d, k) for m in ("qwen1.5b", "llama1b")
                  for d in ("triviaqa", "popqa") for k in (5, 10)}
got_cells = {(f["model"], f["dataset"], int(f["k"])) for f in manifest.get("files", [])}
checks = {
    "hd_version": manifest.get("hd_version") == "0.3.3",
    "contract": manifest.get("notebook_contract") == "B-0.3.3-cost-fixed",
    "drop_list": manifest.get("n_drop_qids") == 9,
    "judge": manifest.get("judge_dataset") == "shivangniranjan/hd-judge-v1",
    "eight_cells": got_cells == expected_cells,
}
print("base zip sha256", base_sha)
print("base checks", checks)
if not all(checks.values()):
    raise SystemExit("Wrong or incomplete base results zip; do not continue: " + str(checks))

# %%
# ---------------------------------------------------------------- FOUR k=5 GENERATION FILES (no edits) ----
import kagglehub

handle = "shivangniranjan/hd-gen-v1"
try:
    data_dir = Path(kagglehub.dataset_download(handle))
    gen_paths = sorted(data_dir.rglob("gen_*_n2000_k5_v1.parquet"))
except Exception as error:  # Kaggle can expose files before its full archive is ready.
    print("whole-dataset download failed; using the four known files:", str(error).splitlines()[0])
    gen_paths = []
if len(gen_paths) != 4:
    gen_paths = []
    for model in ("qwen1.5b", "llama1b"):
        for dataset in ("triviaqa", "popqa"):
            name = f"gen_{model}_{dataset}_n2000_k5_v1.parquet"
            downloaded = Path(kagglehub.dataset_download(handle, path=name))
            if downloaded.is_file():
                gen_paths.append(downloaded)
            else:
                matches = list(downloaded.rglob(name))
                if len(matches) != 1:
                    raise SystemExit(f"Could not resolve {name} after Kaggle download")
                gen_paths.append(matches[0])
    gen_paths = sorted(gen_paths)
if len(gen_paths) != 4:
    raise SystemExit(f"Expected four public k=5 generation files, found {len(gen_paths)}")
frames = {}
for path in gen_paths:
    frame = read_parquet(path)
    key = (str(frame["model"].iloc[0]), str(frame["dataset"].iloc[0]))
    frames[key] = frame
    print(path.name, len(frame), "rows")
if set(frames) != {(m, d) for m in ("qwen1.5b", "llama1b") for d in ("triviaqa", "popqa")}:
    raise SystemExit(f"Unexpected model/dataset set: {sorted(frames)}")

# %%
# ---------------------------------------------------------------- LEAKAGE-SAFE STACKS (no edits) ----
# The outer test fold is untouched. Inside each outer training fold, Tier 0 and the hidden-state
# probe are cross-fitted again before the logistic stack sees them. This is slower than stacking
# the old OOF columns directly, but avoids an optimistic result.
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer(TIER0_EMBEDDER)
embedding_cache = {}
all_rows, all_calibration = [], []
for model, dataset in sorted(frames):
    print("=" * 100)
    print("stacking", model, dataset)
    stem = f"{model}_{dataset}_k5"
    features = pd.read_csv(BASE_RESULTS / f"{stem}_features.csv")
    labels = pd.read_csv(BASE_RESULTS / f"{stem}_labels.csv")
    base_results = pd.read_csv(BASE_RESULTS / f"{stem}_results.csv")
    generation = frames[(model, dataset)]

    qids = labels["qid"].astype(str).tolist()
    aligned = generation.assign(qid=generation["qid"].astype(str)).set_index("qid").loc[qids].reset_index()
    questions = tuple(aligned["question"].astype(str))
    if dataset not in embedding_cache:
        embedding_cache[dataset] = {
            "qids": tuple(qids),
            "questions": questions,
            "values": embedder.encode(
                list(questions), batch_size=64, show_progress_bar=True,
                normalize_embeddings=True,
            ),
        }
    cached = embedding_cache[dataset]
    if cached["qids"] != tuple(qids) or cached["questions"] != questions:
        raise SystemExit(f"{dataset} questions differ between generator models; refusing to reuse embeddings")

    stack = evaluate_tier_stacks(
        aligned, features, labels, base_results,
        tier0_embeddings=cached["values"], tiers=(0, 1, 2, 3),
        n_splits=5, base_splits=5, n_boot=1000, seed=SEED,
    )
    stack["predictions"].to_csv(OUT / f"{stem}_stack_predictions.csv", index=False)
    stack["results"].to_csv(OUT / f"{stem}_stack_results.csv", index=False)
    stack["calibration"].to_csv(OUT / f"{stem}_stack_calibration.csv", index=False)
    combined = pd.concat([base_results, stack["results"]], ignore_index=True, sort=False)
    pareto_plot(
        combined, OUT / f"{stem}_pareto_with_stacks.png",
        title=f"{model} on {dataset} (k=5): individual signals and cumulative stacks",
    )
    all_rows.append(stack["results"])
    all_calibration.append(stack["calibration"])
    display(stack["results"][[
        "signal", "auroc", "lo", "hi", "cost_flops", "measured_s", "n_inputs"
    ]].round({"auroc": 3, "lo": 3, "hi": 3, "measured_s": 3}))

stacks = pd.concat(all_rows, ignore_index=True)
calibration = pd.concat(all_calibration, ignore_index=True)
stacks.to_csv(OUT / "all_stacks.csv", index=False)
calibration.to_csv(OUT / "all_stack_calibration.csv", index=False)
run_manifest = {
    "hd_version": hd.__version__,
    "notebook_contract": "D-0.3.4-stacking-only",
    "source_results_zip": base_zip.name,
    "source_results_sha256": base_sha,
    "source_results_manifest": manifest,
    "source_generation_dataset": "shivangniranjan/hd-gen-v1",
    "source_k": 5,
    "seed": SEED,
    "protocol": "5-fold outer OOF; 5-fold base cross-fit; L2 logistic C=1",
    "outputs": sorted(p.name for p in OUT.iterdir()),
}
(OUT / "STACKING_MANIFEST.json").write_text(json.dumps(run_manifest, indent=2, default=str))
print("written", sorted(p.name for p in OUT.iterdir()))

# %%
# ---------------------------------------------------------------- DOWNLOAD (no edits) ----
archive = Path(shutil.make_archive("/content/hd_0.3.4_stacking_results", "zip", OUT))
print("Download this file and send it to Sankalp:", archive)
print("sha256", hashlib.sha256(archive.read_bytes()).hexdigest())
try:
    from google.colab import files as colab_files
    colab_files.download(str(archive))
except ImportError:
    print("Outside Colab: download it from the Files pane.")
