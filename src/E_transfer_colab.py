# %% [markdown]
# # Experiment 4: cross-dataset transfer (Colab, CPU)
#
# This notebook trains on TriviaQA and tests on PopQA, then reverses the direction, separately for
# Qwen and Llama. It reports the accuracy probe, semantic-entropy-target probe, transferable Tier 0,
# and the four cumulative stacks. All fitting choices use the source dataset only; target labels are
# read only after prediction for evaluation. No generation, NLI or judge rerun is performed.
#
# Upload `hd-pareto.zip` and `hd_0.3.3_results_20261116_1136.zip` from Sankalp's transfer hand-off,
# then select **Runtime -> Run all**. Do not edit any cell.

# %%
# ---------------------------------------------------------------- SETUP (no edits) ----
import glob, hashlib, json, shutil, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path("/content")
REPO = ROOT / "hd-pareto"
OUT = ROOT / "transfer-results"
OUT.mkdir(parents=True, exist_ok=True)
exact_code_zip = ROOT / "hd-pareto.zip"
code_zips = [exact_code_zip] if exact_code_zip.exists() else [Path(p) for p in glob.glob("/content/hd-pareto*.zip")]
if len(code_zips) != 1:
    raise SystemExit(f"Upload exactly one hd-pareto.zip; found {[p.name for p in code_zips]}")
with zipfile.ZipFile(code_zips[0]) as z:
    z.extractall(ROOT / "_transfer_code")
repo_candidates = list((ROOT / "_transfer_code").rglob("hd/config.py"))
if len(repo_candidates) != 1:
    raise SystemExit(f"Expected one hd/config.py in the code zip, found {len(repo_candidates)}")
shutil.copytree(repo_candidates[0].parents[1], REPO, dirs_exist_ok=True)
sys.path.insert(0, str(REPO))
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "pyarrow>=14", "scikit-learn>=1.3", "sentence-transformers>=2.7", "kagglehub",
], check=True)

import numpy as np
import pandas as pd
import hd
from hd.config import SEED, TIER0_EMBEDDER
from hd.experiments import evaluate_transfer
from hd.plots import transfer_plot
from hd.schema import read_parquet

print("hd", hd.__version__)
if tuple(int(x) for x in hd.__version__.split(".")) < (0, 3, 5):
    raise SystemExit("Expected hd 0.3.5 or newer from the latest transfer hand-off")

# %%
# ---------------------------------------------------------------- VALIDATED BASE RESULTS (no edits) ----
exact_results_zip = ROOT / "hd_0.3.3_results_20261116_1136.zip"
result_zips = [exact_results_zip] if exact_results_zip.exists() else [Path(p) for p in glob.glob("/content/*results*20261116*zip")]
if len(result_zips) != 1:
    raise SystemExit(
        "Upload exactly one hd_0.3.3_results_20261116_1136.zip; "
        f"found {[p.name for p in result_zips]}"
    )
base_zip = result_zips[0]
base_sha = hashlib.sha256(base_zip.read_bytes()).hexdigest()
BASE = ROOT / "base-results"
with zipfile.ZipFile(base_zip) as z:
    z.extractall(BASE)
manifest_paths = list(BASE.rglob("MANIFEST.json"))
if len(manifest_paths) != 1:
    raise SystemExit(f"Expected one MANIFEST.json, found {len(manifest_paths)}")
BASE_RESULTS = manifest_paths[0].parent
base_manifest = json.loads(manifest_paths[0].read_text())
expected_cells = {(m, d, k) for m in ("qwen1.5b", "llama1b")
                  for d in ("triviaqa", "popqa") for k in (5, 10)}
got_cells = {(f["model"], f["dataset"], int(f["k"])) for f in base_manifest.get("files", [])}
checks = {
    "sha256": base_sha == "fc6be95ee5c21158c977f170ba207d0003b2cbbd138c116cea3f74c62c7f13b0",
    "hd_version": base_manifest.get("hd_version") == "0.3.3",
    "contract": base_manifest.get("notebook_contract") == "B-0.3.3-cost-fixed",
    "drop_list": base_manifest.get("n_drop_qids") == 9,
    "judge": base_manifest.get("judge_dataset") == "shivangniranjan/hd-judge-v1",
    "eight_cells": got_cells == expected_cells,
}
print("base checks", checks)
if not all(checks.values()):
    raise SystemExit("Wrong or incomplete base-results zip; do not continue: " + str(checks))

# %%
# ---------------------------------------------------------------- FOUR k=5 SOURCE FILES (no edits) ----
import kagglehub

handle = "shivangniranjan/hd-gen-v1"
try:
    data_dir = Path(kagglehub.dataset_download(handle))
    gen_paths = sorted(data_dir.rglob("gen_*_n2000_k5_v1.parquet"))
except Exception as error:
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
expected_pairs = {(m, d) for m in ("qwen1.5b", "llama1b") for d in ("triviaqa", "popqa")}
if set(frames) != expected_pairs:
    raise SystemExit(f"Unexpected model/dataset set: {sorted(frames)}")

# %%
# ---------------------------------------------------------------- LOAD ACCEPTED FEATURES AND EMBED QUESTIONS ----
from sentence_transformers import SentenceTransformer

cells = {}
for model, dataset in sorted(frames):
    stem = f"{model}_{dataset}_k5"
    features = pd.read_csv(BASE_RESULTS / f"{stem}_features.csv")
    labels = pd.read_csv(BASE_RESULTS / f"{stem}_labels.csv")
    results = pd.read_csv(BASE_RESULTS / f"{stem}_results.csv")
    generation = frames[(model, dataset)]
    qids = labels["qid"].astype(str).tolist()
    aligned = generation.assign(qid=generation["qid"].astype(str)).set_index("qid").loc[qids].reset_index()
    expected_n = 1991 if dataset == "triviaqa" else 2000
    if len(aligned) != expected_n or features["qid"].astype(str).tolist() != qids:
        raise SystemExit(f"{model}/{dataset} qid or row-count mismatch")
    if features.select_dtypes(include="number").isna().any().any():
        raise SystemExit(f"{model}/{dataset} has a missing numeric k=5 feature")
    cells[(model, dataset)] = dict(
        generation=aligned, features=features, labels=labels, results=results,
    )

embedder = SentenceTransformer(TIER0_EMBEDDER)
embedding_cache = {}
for model, dataset in sorted(cells):
    cell = cells[(model, dataset)]
    qids = tuple(cell["labels"]["qid"].astype(str))
    questions = tuple(cell["generation"]["question"].astype(str))
    if dataset not in embedding_cache:
        embedding_cache[dataset] = dict(
            qids=qids, questions=questions,
            values=embedder.encode(
                list(questions), batch_size=64, show_progress_bar=True,
                normalize_embeddings=True,
            ),
        )
    cached = embedding_cache[dataset]
    if cached["qids"] != qids or cached["questions"] != questions:
        raise SystemExit(f"{dataset} questions differ between models; refusing to reuse embeddings")
    cell["embeddings"] = cached["values"]

# %%
# ---------------------------------------------------------------- TRANSFER BOTH DIRECTIONS, WITHIN EACH MODEL ----
all_results = []
for model in ("qwen1.5b", "llama1b"):
    model_results = []
    for train_dataset, test_dataset in (("triviaqa", "popqa"), ("popqa", "triviaqa")):
        print("=" * 100)
        print(model, train_dataset, "->", test_dataset)
        source, target = cells[(model, train_dataset)], cells[(model, test_dataset)]
        transfer = evaluate_transfer(
            source["generation"], source["features"], source["labels"], source["results"],
            target["generation"], target["features"], target["labels"], target["results"],
            source_embeddings=source["embeddings"], target_embeddings=target["embeddings"],
            tiers=(0, 1, 2, 3), n_splits=5, n_boot=1000, seed=SEED,
        )
        stem = f"transfer_{model}_{train_dataset}_to_{test_dataset}_k5"
        transfer["predictions"].to_csv(OUT / f"{stem}_predictions.csv", index=False)
        transfer["results"].to_csv(OUT / f"{stem}_results.csv", index=False)
        model_results.append(transfer["results"])
        all_results.append(transfer["results"])
        display(transfer["results"][[
            "signal", "auroc", "lo", "hi", "in_domain_auroc",
            "auroc_drop", "auroc_drop_lo", "auroc_drop_hi",
        ]].round(3))
    model_frame = pd.concat(model_results, ignore_index=True)
    model_label = {
        "qwen1.5b": "Qwen2.5-1.5B-Instruct",
        "llama1b": "Llama-3.2-1B-Instruct",
    }[model]
    transfer_plot(model_frame, OUT / f"transfer_{model}.png", title=f"{model_label}: cross-dataset transfer")

results = pd.concat(all_results, ignore_index=True)
results.to_csv(OUT / "all_transfer_results.csv", index=False)
if len(results) != 28 or results["auroc"].isna().any() or results["in_domain_auroc"].isna().any():
    raise SystemExit("Transfer output failed the 28-row finite-metric check")
expected_target_n = {"popqa": 2000, "triviaqa": 1991}
if any(int(row.n) != expected_target_n[row.test_dataset] for row in results.itertuples()):
    raise SystemExit("Transfer output has a wrong target row count")

run_manifest = {
    "hd_version": hd.__version__,
    "notebook_contract": "E-0.3.5-transfer",
    "source_results_zip": base_zip.name,
    "source_results_sha256": base_sha,
    "source_generation_dataset": handle,
    "source_k": 5,
    "seed": SEED,
    "directions": ["triviaqa_to_popqa", "popqa_to_triviaqa"],
    "models": ["qwen1.5b", "llama1b"],
    "protocol": {
        "fit": "source only; target labels used only for evaluation",
        "tier0": "MiniLM + question length + wh-type; no popularity or PopQA relationship fields",
        "seprobe": "Kossen Eq. 5 best-split threshold fitted on source semantic entropy only",
        "stack": "source base predictions 5-fold cross-fitted; shared dataset-independent signal set",
        "metric": "target AUROC with 1000 bootstrap; paired in-domain minus transfer AUROC",
    },
    "outputs": sorted(p.name for p in OUT.iterdir()),
}
(OUT / "TRANSFER_MANIFEST.json").write_text(json.dumps(run_manifest, indent=2, default=str))
print("written", sorted(p.name for p in OUT.iterdir()))

# %%
# ---------------------------------------------------------------- DOWNLOAD (no edits) ----
archive = Path(shutil.make_archive("/content/hd_0.3.5_transfer_results", "zip", OUT))
print("Download this file and send it to Sankalp:", archive)
print("sha256", hashlib.sha256(archive.read_bytes()).hexdigest())
try:
    from google.colab import files as colab_files
    colab_files.download(str(archive))
except ImportError:
    print("Outside Colab: download it from the Files pane.")
