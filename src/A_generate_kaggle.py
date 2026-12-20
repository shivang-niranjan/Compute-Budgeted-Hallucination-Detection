# %% [markdown]
# # Lane A: generation run (Kaggle, GPU)
#
# Produces one Parquet per (model, dataset) with, for every question: the greedy answer with
# per-token log-probs, entropies and hidden states; k sampled answers with their log-probs;
# P(True); and per-stage timings. Lane B reads these files; nothing else is needed.
#
# **Before you run (Kaggle right-hand panel):**
# 1. Accelerator: **GPU T4 x2** (or P100). Internet: **On**. (Both need phone verification once.)
# 2. Input -> **Upload** -> the `hd-pareto.zip` from WhatsApp, name it `hd-pareto-code`. (Once the
#    GitHub repo exists, set `REPO_URL` in the SETUP cell instead and skip this.)
# 3. Add-ons -> Secrets: `HF_TOKEN` (only needed for `llama1b`; accept the Llama 3.2 licence on
#    huggingface.co first). `GITHUB_TOKEN` only if a private repo is used later.
# 4. Edit the **CONFIG** cell only. Start with `N_QUESTIONS = 20`.
#
# **Escalation ladder (do not skip a rung):** 20 questions interactively -> read the peek cell ->
# 200 questions via *Save Version -> Save & Run All* -> Lane B works on that file ->
# 2,000 questions per dataset, two models, in week 5.
#
# Free-tier facts that shape this notebook: 30 GPU-hours/week, 12 h per session, outputs under
# `/kaggle/working` survive only committed runs, and a committed run starts from an empty
# `/kaggle/working`. Hence shards + resume: attach a previous run's output as an input dataset
# and the code continues where it stopped.

# %%
# ---------------------------------------------------------------- SETUP (no edits) ----
import os, sys, subprocess, glob, json, time, shutil, zipfile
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

# torch is preinstalled on Kaggle; never reinstall it. Pins match pyproject [generate].
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.45,<5", "accelerate>=0.30", "datasets>=2.19", "pyarrow>=14", "tqdm"], check=True)

import torch, transformers
import hd
from hd.config import RunConfig, MODELS
from hd.generate import Generator, run
from hd.schema import read_parquet, validate, describe
print("hd", hd.__version__, "| torch", torch.__version__, "| transformers", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - turn the accelerator on")

# %%
# ---------------------------------------------------------------- CONFIG (edit here) ----
MODEL_KEY   = "qwen1.5b"                 # "qwen1.5b" first; "llama1b" needs HF_TOKEN + licence
DATASETS    = ["triviaqa", "popqa"]
N_QUESTIONS = 20                         # 20 smoke -> 200 (week 2) -> 2000 (week 5)
N_SAMPLES   = 5                          # 5 = Tier 2. Week 5 adds a k=10 run for Tier 3.
DTYPE       = "float32"                  # safe on T4/P100. "float16" is ~2x faster; use only if float32 fits the time budget badly
TAG         = "v0"                       # v0 = smoke/200, v1 = the frozen full run
OUT_DIR     = Path("/kaggle/working/out")
RESUME_DIRS = [Path("/kaggle/input")]    # attach an earlier run's output as input to resume it
CHECKPOINT_EVERY = 50

# %%
# ---------------------------------------------------------------- RUN (no edits) ----
hf_token = secret("HF_TOKEN")
if MODEL_KEY == "llama1b" and not hf_token:
    raise SystemExit("llama1b is gated: add HF_TOKEN in Add-ons -> Secrets after accepting the licence on HF.")

gen = None
outputs = []
t_start = time.time()
for ds in DATASETS:
    cfg = RunConfig(model_key=MODEL_KEY, dataset=ds, n_questions=N_QUESTIONS, n_samples=N_SAMPLES,
                    dtype=DTYPE, out_dir=OUT_DIR, resume_dirs=RESUME_DIRS, checkpoint_every=CHECKPOINT_EVERY,
                    hf_token=hf_token, tag=TAG)
    gen = gen or Generator(cfg)          # load the model once, reuse across datasets
    outputs.append(run(cfg, gen))
print(f"\nall done in {(time.time() - t_start) / 60:.1f} min ->", *outputs, sep="\n  ")

# %%
# ---------------------------------------------------------------- PEEK (read this before scaling up) ----
import pandas as pd
pd.set_option("display.max_colwidth", 80)
for path in outputs:
    df = read_parquet(path)
    print("=" * 100)
    print(path.name, "| rows", len(df), "| schema problems:", validate(df, strict=False) or "none")
    meta = df.attrs["hd_meta"]
    print("model", meta["model_id"], "| layers saved", meta["hidden_layers"], "| dim", meta["hidden_dim"], "| gpu", meta["gpu"])
    view = df[["question", "greedy_text", "gold", "p_true", "n_greedy_tokens"]].head(8).copy()
    view["samples"] = df["samples_text"].head(8).map(lambda s: " | ".join(s))
    display(view)
    per_q = (df["t_greedy_s"] + df["t_samples_s"] + df["t_ptrue_s"]).median()
    print(f"median s/question: greedy {df['t_greedy_s'].median():.2f}  samples {df['t_samples_s'].median():.2f}  "
          f"p_true {df['t_ptrue_s'].median():.2f}  total {per_q:.2f}")
    print(f"=> 2000 questions on this GPU ~ {2000 * per_q / 3600:.1f} h; empty answers: {(df['greedy_text'] == '').mean():.1%}; "
          f"hit max_new_tokens: {(~df['greedy_ended_with_eos']).mean():.1%}")

# %% [markdown]
# ## What to check in the peek output before going to 200
#
# * `greedy_text` is a short phrase, not a sentence. If most answers are sentences, tell Sankalp:
#   the fix is the prompt in `hd/config.py`, agreed in the Friday meeting, not a local edit.
# * `hit max_new_tokens` should be near 0 %. If it is high, answers are being cut off.
# * `schema problems: none`. A NaN warning means fp16 overflow: keep `DTYPE = "float32"`.
# * The `2000 questions ~ h` line is your week-5 budget. Two datasets x two models must fit in
#   about four sessions of under 12 h each. Write the number in the Monday call notes.
#
# ## Persisting the output (this is the hand-off to Lane B)
#
# 1. **Save Version -> Save & Run All (Commit)**. This re-runs the notebook in the background
#    (the interactive session can be closed) and keeps `/kaggle/working/out`.
# 2. When it finishes, open the version -> **Output** tab -> **New Dataset** -> name it
#    `hd-gen-<TAG>` (e.g. `hd-gen-v0`), keep it private, **Settings -> Collaborators -> add**
#    Samriddhi and Sankalp. Lane B downloads it by slug `<your-kaggle-user>/hd-gen-v0`.
# 3. If a committed run dies (12 h cap), open the notebook again, **Add Input -> Your Work ->
#    that notebook's output**, and commit again: `RESUME_DIRS` finds the shards and continues.
#
# Never edit and re-run a `v1` file after week 5: that is the frozen data. Bump `TAG` instead.

# %%
# ---------------------------------------------------------------- SCHEMA (reference) ----
print(describe())
