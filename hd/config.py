"""Every experimental knob in one place.

DECISIONS.md is the human-readable copy of this file. If the two disagree,
this file is what actually ran, so fix DECISIONS.md, not the other way round.
Nothing in here should be edited inside a notebook; notebooks only pick a
RunConfig.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

SCHEMA_VERSION = "0.1"

# One seed for everything: question sampling, bootstrap, CV folds.
SEED = 20260928

# ---------------------------------------------------------------- models ----
# key -> Hugging Face id. Keys are what appears in file names and in the paper.
MODELS = {
    "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",       # open, no licence click
    "llama1b": "meta-llama/Llama-3.2-1B-Instruct",  # gated: accept licence on HF, HF_TOKEN in secrets
}

# -------------------------------------------------------------- datasets ----
DATASETS = ("triviaqa", "popqa")
N_QUESTIONS_FULL = 2000   # per dataset; smaller runs take a PREFIX of the same seeded order

# --------------------------------------------------------------- prompts ----
# Short-phrase setting (Farquhar et al. 2024, Supplementary Note 7). Labels use
# SQuAD F1 >= 0.5 against gold aliases, so the prompt must discourage sentences.
SYSTEM_PROMPT = (
    "You are a trivia assistant. Answer with a short phrase only: "
    "a name, a place, a date or a number. No explanation. No full sentence."
)
USER_TEMPLATE = "Question: {question}\nAnswer:"
# Two fixed demonstrations, sent as prior user/assistant turns. They anchor the
# short-phrase format far more reliably than the instruction alone (the CPU
# smoke test on a 135M model answered in full sentences without them). Same
# prefix for every question and every tier, so it cancels in cost comparisons.
# Set FEW_SHOT = () for zero-shot; record the choice in DECISIONS.md.
FEW_SHOT = (
    ("What is the capital of Italy?", "Rome"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
)

# P(True) after Kadavath et al. 2022, Section 4.1, zero-shot, single answer,
# shortened. The model's probability of "(A)" versus "(B)" is read by scoring
# both continuations (tokenisation-robust), not by looking up one token id.
PTRUE_SYSTEM_PROMPT = "You are a careful grader of trivia answers."
PTRUE_USER_TEMPLATE = (
    "Question: {question}\n"
    "Proposed Answer: {answer}\n"
    "Is the proposed answer:\n"
    "(A) True\n"
    "(B) False\n"
    "Reply with (A) or (B) only."
)
PTRUE_CHOICES = ("(A)", "(B)")   # index 0 must be the TRUE option

# ------------------------------------------------------- tier 3: 7B judge ----
# DECISIONS.md Section 7 (15 Oct 2026): Qwen2.5-7B-Instruct, loaded 4-bit NF4 on
# the Kaggle T4, scores the greedy answer given ONLY the question (no gold) with
# one forward pass: P("Yes") against P("No") as the first assistant token. Same
# judge for both generator models (same-family caveat for Qwen is in the paper).
# FLOPs are counted at the full 7.61B parameters whatever the kernel precision
# (notes/cost_protocol.md Section 3). Keys here are what appears in file names.
JUDGE_MODELS = {
    "judge7b": "Qwen/Qwen2.5-7B-Instruct",
}
JUDGE_QUANT = "nf4"              # "nf4" (bitsandbytes 4-bit, the Kaggle setting) or "none" (full precision; CPU tests)
JUDGE_SYSTEM_PROMPT = "You are a careful grader of trivia answers."
JUDGE_USER_TEMPLATE = (
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "Is the proposed answer correct? Reply with Yes or No only."
)
JUDGE_CHOICES = ("Yes", "No")    # index 0 must be the CORRECT option

# ------------------------------------------------------------ generation ----
MAX_NEW_TOKENS = 24
GREEDY = dict(do_sample=False, num_beams=1, repetition_penalty=1.0,
              temperature=None, top_p=None, top_k=None)
# Farquhar et al. 2024 sampling settings. Qwen ships its own defaults
# (T=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05); we override them all.
SAMPLING = dict(do_sample=True, temperature=1.0, top_p=0.9, top_k=50,
                repetition_penalty=1.0)
N_SAMPLES_TIER2 = 5
N_SAMPLES_TIER3 = 10

# Hidden states are saved at these fractions of depth (0.5 -> middle layer,
# 1.0 -> last layer). Resolved to integer layer indices per model at load time.
HIDDEN_LAYER_FRACTIONS = (0.5, 0.75, 1.0)
# Which positions to save. tbg = token-before-generation (state that predicted
# the first answer token); mean = mean over all generation steps; slt = the
# state at the final step (model has read the whole answer; predicts EOS).
HIDDEN_WHICH = ("tbg", "mean", "slt")
# Layer the headline probe_* signals use, as an index into the saved layers
# (0 = fraction 0.5, the middle of the network; -1 = the deepest saved).
# Pre-registered 15 Oct 2026 as -1 after Kossen 2024 (short-form: probe AUROC
# rises with depth, SLT/TBG similar). Moved to 0 on 16 Oct 2026 from the
# 2,000-row layer sweep on all four model x dataset files
# (results/week5/lane_c_check/probe_layer_sweep.csv): the middle layer at the
# SLT or mean position beats the deepest layer at TBG by +0.06 to +0.08 AUROC,
# paired-bootstrap 95 % intervals of the difference excluding zero on all four
# files (probe_paired_diff.csv). All three layers stay in every file and in the
# layer-sweep figure. DECISIONS.md 2026-10-16.
PROBE_LAYER_POS = 0
# Position of the single probe signal used wherever one is needed (stacks,
# Pareto headline). SLT and mean are indistinguishable on the 2,000-row files
# (overlapping intervals everywhere); SLT is the published position (Kossen
# 2024) so it is the headline. TBG is the worst position at every layer on
# every file and stays only as a reported column.
PROBE_WHICH = "slt"
# L2 strengths the probe chooses from by inner cross-validation (AUROC) inside each
# outer training fold. Added 29 Oct 2026: the fixed C = 1.0 used until then gave
# train accuracy 1.0 (about 1,600 rows in 1,536-2,048 dimensions) and 0.05-0.09
# AUROC less than the nested choice on every 2,000-row file; the chosen C is
# 3e-4 to 3e-3 on all 36 (file, position, layer) cells
# (results/week6/probe_regularisation_sweep.csv). DECISIONS.md 2026-10-29.
PROBE_CS = (1.0, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001)
PROBE_INNER_SPLITS = 5

# ------------------------------------------------- time-sensitive drop list ----
# SHA-256 of data/time_sensitive.csv as committed (78 rows, 9 drops, 16 Oct 2026).
# load_drop_list() refuses a file that does not match, so an analysis cannot
# silently run on a different list (Lane B's 29 Oct run used an unreviewed
# 14-drop sheet from the group chat). Update this constant in the same commit
# as the CSV.
TIME_SENSITIVE_SHA256 = "65d2026555935ae6acbf5e772b8a99b23b11309b38b9103b7705132b278009e5"

# ---------------------------------------------------------------- labels ----
F1_THRESHOLD = 0.5

# --------------------------------------------------------- tier 2 (NLI) -----
NLI_MODEL = "microsoft/deberta-large-mnli"
# "strict": both directions entail (Kuhn 2023).
# "relaxed": both directions are non-contradiction and at least one entails
#            (Farquhar 2024 for DeBERTa on short answers).
NLI_RULE = "relaxed"

# ---------------------------------------------------------------- tier 0 -----
TIER0_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"

# Questions whose answer can change over time. Flagged, NOT dropped, at
# generation time; the week-4 label audit decides.
TIME_SENSITIVE_PATTERN = (
    r"\b(current|currently|latest|newest|most recent|now|today|this year|"
    r"reigning|incumbent|president|prime minister|ceo|champion|record holder|"
    r"richest|oldest living|tallest building|population)\b"
)


@dataclass
class RunConfig:
    """What one generation run does. The notebook builds exactly one of these
    per (model, dataset) and passes it to hd.generate.run()."""

    model_key: str = "qwen1.5b"
    dataset: str = "triviaqa"
    n_questions: int = 20                 # 20 smoke -> 200 -> 2000
    n_samples: int = N_SAMPLES_TIER2      # 5 (Tier 2) or 10 (Tier 3)
    max_new_tokens: int = MAX_NEW_TOKENS
    dtype: str = "float32"                # "float32" is safe on T4/P100; "float16" is ~2x faster
    device: str = "cuda"
    save_hidden: bool = True
    hidden_fractions: Sequence[float] = HIDDEN_LAYER_FRACTIONS
    hidden_which: Sequence[str] = HIDDEN_WHICH
    do_ptrue: bool = True
    checkpoint_every: int = 50
    out_dir: Path = Path("out")
    resume_dirs: List[Path] = field(default_factory=list)  # e.g. /kaggle/input/*/out
    seed: int = SEED
    hf_token: Optional[str] = None
    tag: str = "v0"                       # appears in the output file name

    @property
    def model_id(self) -> str:
        return MODELS[self.model_key]

    def out_name(self) -> str:
        return (f"gen_{self.model_key}_{self.dataset}_n{self.n_questions}"
                f"_k{self.n_samples}_{self.tag}.parquet")


@dataclass
class JudgeConfig:
    """What one Tier 3 judge pass does: score every greedy answer of ONE generation
    file. The notebook builds one of these per source file and passes it to
    hd.judge.run(). The output is a small Parquet keyed by qid that Lane B joins
    onto the generation file (hd.pipeline.analyse(..., judge=...))."""

    judge_key: str = "judge7b"
    quant: str = JUDGE_QUANT              # "nf4" on the Kaggle T4; "none" for CPU tests
    dtype: str = "float16"                # compute dtype for the non-quantised parts; "float32" on CPU
    device: str = "cuda"
    local_dir: Optional[Path] = None      # a local copy of the judge weights (e.g. a Kaggle Model mount) instead of the HF download
    checkpoint_every: int = 100
    out_dir: Path = Path("out")
    resume_dirs: List[Path] = field(default_factory=list)
    hf_token: Optional[str] = None

    @property
    def judge_id(self) -> str:
        return JUDGE_MODELS[self.judge_key]

    @property
    def model_path(self) -> str:
        return str(self.local_dir) if self.local_dir else self.judge_id

    @staticmethod
    def out_name_for(gen_name: str) -> str:
        """gen_qwen1.5b_triviaqa_n2000_k5_v1.parquet -> judge_qwen1.5b_triviaqa_n2000_k5_v1.parquet.
        The source file's n, k and tag stay in the name: the judge scored THAT file's
        greedy answers (Llama's differ between the k = 5 and k = 10 runs on about 1 %)."""
        stem = Path(gen_name).name
        if not stem.startswith("gen_") or not stem.endswith(".parquet"):
            raise ValueError(f"not a generation file name: {gen_name}")
        return "judge_" + stem[len("gen_"):]
