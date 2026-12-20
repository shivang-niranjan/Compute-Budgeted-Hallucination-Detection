# %% [markdown]
# # Lane A, Tier 3: the 7B judge pass (Kaggle, GPU)
#
# Scores every greedy answer in the four k = 5 generation files with Qwen2.5-7B-Instruct
# (DECISIONS.md Section 7). The judge sees the question and the small model's answer, never
# the gold answer, and is asked "Is the proposed answer correct? Reply with Yes or No only."
# One forward pass per question; the signal is P("Yes") against P("No") for the first token
# of its reply. Output: one small Parquet per source file (`judge_<model>_<dataset>_n2000_k5_v1.parquet`)
# plus a timings JSON. Lane B joins them onto the generation files; nothing else is needed.
#
# **Run this as a committed Kaggle version, not an interactive session.** Choose
# **Save Version -> Save & Run All (Commit)** before the long pass. An interactive
# session killed by Kaggle loses `/kaggle/working`, including every checkpoint; that
# happened on 12 Nov 2026 after a 9-hour session and produced zero saved output.
#
# **Before you run (Kaggle right-hand panel):**
# 1. Accelerator: **GPU T4 x2** (or P100). Internet: **On** (the judge weights come from Hugging Face,
#    about 15 GB of download, once per session; loaded 4-bit they take about 5.5 GB of GPU memory).
# 2. Input -> **Upload** -> the **29 Oct or later** `hd-pareto.zip` as a new version of your `hd-pareto-code`
#    dataset (SETUP must print `hd 0.3.1` or newer; the judge code is not in older zips).
# 3. Input -> **Datasets** -> **Your Work** -> add `hd-gen-v1` (the k = 5 files, runs 1-4). Do not
#    attach `hd-gen-v1-1`: its k = 10 files are not used by this notebook. The four k = 5 files
#    then sit under `/kaggle/input/hd-gen-v1/`. No `HF_TOKEN` is needed: Qwen2.5-7B-Instruct is not gated.
# 4. Prefer attaching a Kaggle Model copy of Qwen2.5-7B-Instruct and set `JUDGE_LOCAL_DIR` to its
#    `config.json` folder. This removes a roughly 15 GB network download from the critical path.
# 5. Edit the **CONFIG** cell only, then start the committed run.
#
# Runtime is checked, not assumed: a 10-row preflight prints the projected time for all 8,000 answers
# and stops if it exceeds six hours. Shards are written every 100 rows. Resume works only when the
# prior run was committed (or its `out/` folder was manually downloaded and re-attached).

# %%
# ---------------------------------------------------------------- SETUP (no edits) ----
import os, sys, subprocess, glob, json, time, shutil, zipfile
import numpy as np
from pathlib import Path

REPO_URL = "https://github.com/<GITHUB_USER>/hd-pareto.git"   # set once the GitHub repo exists; until then the zip is used
REPO_DIR = Path("/kaggle/working/hd-pareto")
# Where the code zip Sankalp sent may sit after "Add Input -> Upload" (Kaggle extracts zips it is given as a Dataset)
CODE_ZIP_GLOBS = ["/kaggle/input/*/hd-pareto*.zip", "/kaggle/input/*/*/hd-pareto*.zip", "/kaggle/working/hd-pareto*.zip"]
CODE_DIR_GLOBS = ["/kaggle/input/*/hd-pareto/hd/config.py", "/kaggle/input/*/hd/config.py"]


def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def get_code():
    """Clone from GitHub if REPO_URL is real; otherwise use the zip / folder uploaded as a Dataset."""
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
    raise SystemExit("Code not found. Right panel -> Input -> Upload -> the hd-pareto.zip from WhatsApp "
                     "(name it hd-pareto-code), or set REPO_URL once the GitHub repo exists.")


print(get_code())
sys.path.insert(0, str(REPO_DIR))

# torch is preinstalled on Kaggle; never reinstall it. bitsandbytes does the 4-bit load.
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.45,<5", "accelerate>=0.30", "bitsandbytes>=0.43", "pyarrow>=14", "tqdm"], check=True)

import torch, transformers, bitsandbytes
import hd
from hd.config import JudgeConfig, JUDGE_MODELS, JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE, JUDGE_CHOICES
from hd.judge import Judge, run, read_source, validate_judge, describe
from hd.schema import read_parquet
print("hd", hd.__version__, "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| bitsandbytes", bitsandbytes.__version__)
REQUIRED_HD = "0.3.1"   # the judge module arrived in 0.3.1 (29 Oct 2026)
if tuple(int(x) for x in hd.__version__.split(".")) < tuple(int(x) for x in REQUIRED_HD.split(".")):
    raise SystemExit(f"hd {hd.__version__} is older than {REQUIRED_HD}: upload the current hd-pareto.zip as a new "
                     f"version of your code dataset and run SETUP again.")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - turn the accelerator on")

# %%
# ---------------------------------------------------------------- CONFIG (edit here) ----
JUDGE_KEY       = "judge7b"                     # Qwen/Qwen2.5-7B-Instruct (config.JUDGE_MODELS); the only key there is
QUANT           = "nf4"                         # 4-bit NF4 via bitsandbytes, the design's Kaggle setting. "none" needs a 24 GB GPU.
JUDGE_LOCAL_DIR = None                          # optional: a folder that already holds the judge weights (e.g. a Kaggle Model
                                                # attached as input, the folder containing config.json) to skip the 15 GB download
SOURCE_GLOBS    = ["/kaggle/input/*/gen_*_n2000_k5_v1.parquet",      # hd-gen-v1 attached as input: the four k = 5 files
                   "/kaggle/input/*/*/gen_*_n2000_k5_v1.parquet"]
SOURCE_DATASET  = "shivangniranjan/hd-gen-v1"   # fallback: downloaded with kagglehub if the globs find nothing
OUT_DIR         = Path("/kaggle/working/out")
RESUME_DIRS     = [Path("/kaggle/input")]       # attach a dead run's output as input to resume it
CHECKPOINT_EVERY = 100
PREFLIGHT_ROWS    = 10                         # timed before the full pass; does not write output
MAX_ESTIMATED_HOURS = 6.0                     # stop instead of losing another full Kaggle session

# %%
# ---------------------------------------------------------------- DATA (no edits) ----
files = sorted({Path(p) for g in SOURCE_GLOBS for p in glob.glob(g)})
if not files:
    print(f"no k = 5 generation files under /kaggle/input; downloading {SOURCE_DATASET} with kagglehub")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True)
    import kagglehub
    from hd.config import DATASETS, MODELS, N_QUESTIONS_FULL, N_SAMPLES_TIER2
    for model_key in MODELS:
        for dataset in DATASETS:
            name = f"gen_{model_key}_{dataset}_n{N_QUESTIONS_FULL}_k{N_SAMPLES_TIER2}_v1.parquet"
            try:
                files.append(Path(kagglehub.dataset_download(SOURCE_DATASET, path=name)))
            except Exception as e:                  # noqa: BLE001 - report, then stop below if nothing came
                print(f"  {name}: {str(e).splitlines()[0][:80]}")
if not files:
    raise SystemExit("no source files. Right panel -> Input -> Datasets -> Your Work -> hd-gen-v1, then run again.")
for f in files:
    src = read_source(f)
    print(f"{f.name}: {len(src)} rows, model {src['model'].iloc[0]}, dataset {src['dataset'].iloc[0]}, "
          f"generated with hd {src.attrs['hd_meta'].get('hd_version')} -> {JudgeConfig.out_name_for(f.name)}")
print(f"{len(files)} source files (expect 4: two models x two datasets at k = 5)")
expected = {(m, d) for m in ("qwen1.5b", "llama1b") for d in ("triviaqa", "popqa")}
actual = set()
for f in files:
    src = read_source(f)
    actual.add((str(src["model"].iloc[0]), str(src["dataset"].iloc[0])))
if len(files) != 4 or actual != expected:
    raise SystemExit(f"expected exactly four k=5 source files {sorted(expected)}, got {len(files)} files {sorted(actual)}")

# %%
# ---------------------------------------------------------------- RUN (no edits) ----
local = Path(JUDGE_LOCAL_DIR) if JUDGE_LOCAL_DIR else None
if local is not None and not (local / "config.json").exists():
    raise SystemExit(f"JUDGE_LOCAL_DIR {local} has no config.json; point it at the folder that contains the weights, or set None.")
cfg = JudgeConfig(judge_key=JUDGE_KEY, quant=QUANT, dtype="float16", device="cuda", local_dir=local,
                  out_dir=OUT_DIR, resume_dirs=RESUME_DIRS, checkpoint_every=CHECKPOINT_EVERY)
print(f"loading {cfg.model_path} ({cfg.quant}) ...")
t_load = time.time()
judge = Judge(cfg)                                   # one load, reused for all four files
print(f"loaded in {(time.time() - t_load) / 60:.1f} min | GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB | "
      f"choices {JUDGE_CHOICES} -> token ids {judge.choice_ids} (single-token: {judge.single_token})")
if not judge.single_token:
    raise SystemExit("The frozen one-forward cost assumes Yes and No are each one token. Stop and send this line to Sankalp.")

# The 12 Nov interactive run lasted nine hours and saved nothing, so time a small
# sample before committing the full 8,000-answer pass. Discard these scores; the
# normal run writes every source row once with checkpointing.
preflight_src = read_source(files[0]).head(PREFLIGHT_ROWS)
preflight_times = []
for row in preflight_src.itertuples(index=False):
    preflight_times.append(judge.judge_row(row.question, row.greedy_text)["t_judge_s"])
warm_preflight = preflight_times[2:] if len(preflight_times) > 4 else preflight_times
preflight_median = float(np.median(warm_preflight))
projected_hours = preflight_median * sum(len(read_source(f)) for f in files) / 3600
print(f"PREFLIGHT: median {preflight_median:.2f} s/question -> projected {projected_hours:.1f} hours for all four files")
if projected_hours > MAX_ESTIMATED_HOURS:
    raise SystemExit(f"Projected {projected_hours:.1f} h exceeds {MAX_ESTIMATED_HOURS:.1f} h. Stop: attach the local Kaggle Model or send this output to Sankalp; do not start another long interactive run.")

outputs = []
t_start = time.time()
for f in files:
    outputs.append(run(f, cfg, judge))
print(f"\nall done in {(time.time() - t_start) / 60:.1f} min ->", *outputs, sep="\n  ")

# %%
# ---------------------------------------------------------------- PEEK (read this before saving) ----
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from hd.labels import is_correct
from hd.metrics import auroc
pd.set_option("display.max_colwidth", 70)
for out_path, src_path in zip(outputs, files):
    jd = read_parquet(out_path)
    src = pq.read_table(src_path, columns=["qid", "greedy_text", "aliases"]).to_pandas()
    print("=" * 100)
    print(out_path.name, "| rows", len(jd), "| problems:", validate_judge(jd, source=read_source(src_path), strict=False) or "none")
    wrong = np.array([not is_correct(t, list(a)) for t, a in zip(src["greedy_text"], src["aliases"])], dtype=int)
    p = jd.set_index("qid").loc[src["qid"], "judge_p_yes"].to_numpy()
    agree = float(np.mean((p >= 0.5) == (wrong == 0)))
    warm = jd["t_judge_s"].iloc[5:]
    print(f"P(yes): mean {p.mean():.3f}, share >= 0.5: {(p >= 0.5).mean():.1%} | F1-label accuracy {1 - wrong.mean():.1%}")
    print(f"judge agrees with the F1 label on {agree:.1%} of answers | AUROC of P(yes) against the F1 label: {auroc(wrong, -p):.3f}")
    print(f"median {warm.median():.2f} s/question (first 5 excluded as warm-up) | mean prompt {jd['n_judge_tokens'].mean():.0f} tokens "
          f"| 2000 questions ~ {2000 * warm.median() / 60:.0f} min")
    view = jd[["question", "greedy_text", "judge_p_yes"]].head(6).copy()
    view["f1_label"] = np.where(wrong[:6] == 1, "wrong", "right")
    display(view)

# %% [markdown]
# ## What to check in the peek output before saving
#
# * `problems: none` on every file, and the same row count as the source file (2,000).
# * `single-token: True` in the RUN cell. If it says False the tokenizer split "Yes" or "No"; the
#   code still scores the full string, but tell Sankalp.
# * The AUROC line should be clearly above 0.5 on every file (expect 0.75-0.90). If it is near 0.5
#   or below, stop and send a screenshot: that means the judge is not reading the prompt as intended,
#   not that the small models are hard to judge.
# * `P(yes)` should not be stuck at one value (mean 0.5 and share 50 % on every file is a red flag).
# * Write the `s/question` number in the Monday notes; it is the Tier 3 measured cost (`notes/cost_protocol.md`).
#
# ## Persisting the output (the hand-off to Lane B)
#
# 1. This notebook must already be running through **Save Version -> Save & Run All (Commit)**.
#    A committed run preserves `/kaggle/working/out`; an interactive session does not preserve
#    checkpoints when it is killed. Keep the four `judge_*.parquet` files and four `*_timings.json`.
# 2. When it finishes: version -> **Output** -> add the eight files to `hd-gen-v1` as a **new version**
#    (dataset page -> New version -> upload them). If you would rather keep them apart, make a new dataset
#    `hd-judge-v1`, share it with Samriddhi and Sankalp, and send the slug. Lane B's notebook picks up
#    any `judge_*.parquet` in the datasets it downloads.
# 3. Send Sankalp: "judge done", the AUROC line of each file, and the `s/question` number.
#
# A judge file belongs to the generation file it was made from (same n, k and tag in the name): it
# carries the judged `greedy_text`, and Lane B's join checks it row by row. Never rename these files.

# %%
# ---------------------------------------------------------------- SCHEMA (reference) ----
print(describe())
print("\nprompt:\n  system:", JUDGE_SYSTEM_PROMPT, "\n  user:  ", JUDGE_USER_TEMPLATE.replace("\n", "\n          "))
