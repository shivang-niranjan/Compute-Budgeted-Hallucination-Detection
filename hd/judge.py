"""Tier 3 reference: a 7B judge scores every greedy answer with one forward pass.

DECISIONS.md Section 7 (15 Oct 2026): Qwen2.5-7B-Instruct, loaded 4-bit NF4 on the
Kaggle T4, sees the question and the small model's greedy answer (never the gold)
and is asked "Is the proposed answer correct? Reply with Yes or No only." The
signal is P("Yes") against P("No") for the first assistant token, read from the
next-token distribution of ONE forward over the prompt. Both choice strings are a
single token in the Qwen2.5 and Llama 3 tokenizers (checked at load time and
recorded in the file metadata); if a tokenizer ever splits one, the remaining
tokens are scored by teacher forcing, so the number is always the probability of
the full string.

Lane A runs this once per k = 5 generation file (`notebooks/C_judge_kaggle.ipynb`).
The output is a small Parquet keyed by qid, named after the source file
(`judge_qwen1.5b_triviaqa_n2000_k5_v1.parquet`), carrying the judged `greedy_text`
so Lane B's join can verify it scored the answers it is being attached to. Lane B
passes that frame to `hd.pipeline.analyse(..., judge=...)`, which adds the two
Tier 3 rows `judge_p_yes` and `judge_logit_diff` at the cost of one 7.61B-parameter
forward over the judge prompt (`notes/cost_protocol.md` Section 3).

Shards every `checkpoint_every` rows and resumes from any shard found in out_dir
or resume_dirs, like hd.generate.
"""
from __future__ import annotations

import glob
import json
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import __version__
from .config import JUDGE_CHOICES, JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE, SCHEMA_VERSION, JudgeConfig
from .cost import N_PARAMS
from .schema import read_parquet, write_parquet

# The judge file is a second, small file type next to the generation file. Column
# names are frozen with SCHEMA_VERSION like the generation columns.
JUDGE_COLUMNS: Dict[str, str] = {
    "qid": "question id, joins onto the generation file",
    "dataset": "triviaqa | popqa (copied from the source file)",
    "model": "generator model key whose answer was judged (copied from the source file)",
    "question": "question text as shown to the judge",
    "greedy_text": "the answer that was judged (copied from the source file; the join checks it)",
    "judge_model": "judge key from config.JUDGE_MODELS",
    "judge_p_yes": "float, P('Yes') / (P('Yes') + P('No')) for the first assistant token",
    "judge_logit_diff": "float, log P('Yes') - log P('No')",
    "judge_logp_yes": "float, log P('Yes'), full choice string",
    "judge_logp_no": "float, log P('No'), full choice string",
    "n_judge_tokens": "int, tokens in the rendered judge prompt (for cost accounting)",
    "t_judge_s": "float, wall-clock seconds for the scoring forward, cuda-synchronised",
    "schema_version": "str",
}
REQUIRED_JUDGE = ["qid", "greedy_text", "judge_model", "judge_p_yes", "judge_logit_diff", "n_judge_tokens"]
# What the judge needs from a generation file. Read with column projection so the
# hidden states (most of the file) never leave the disk.
SOURCE_COLUMNS = ["qid", "dataset", "model", "question", "greedy_text"]

# +1: larger value = more risk. -1: larger value = LESS risk (flip to get risk).
RISK_SIGN: Dict[str, int] = {"judge_p_yes": -1, "judge_logit_diff": -1}
SIGNALS = tuple(RISK_SIGN)

_DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


def as_risk(name: str, values) -> np.ndarray:
    return RISK_SIGN[name] * np.asarray(values, dtype=float)


def choice_scores(logp_yes: float, logp_no: float) -> Dict[str, float]:
    """The two signals from the two log-probabilities (pure function, unit-tested).
    p_yes is the renormalised probability of the correct option, as P(True) does
    for "(A)" against "(B)" (hd.generate.Generator.p_true)."""
    denom = float(np.logaddexp(logp_yes, logp_no))
    return dict(judge_p_yes=float(math.exp(logp_yes - denom)), judge_logit_diff=float(logp_yes - logp_no),
                judge_logp_yes=float(logp_yes), judge_logp_no=float(logp_no))


def read_source(path: Path) -> pd.DataFrame:
    """qid, dataset, model, question, greedy_text of a generation file, plus its metadata
    in df.attrs['hd_meta']; the hidden-state columns are never read."""
    table = pq.read_table(path, columns=SOURCE_COLUMNS)
    df = table.to_pandas()
    raw = (table.schema.metadata or {}).get(b"hd_meta")
    df.attrs["hd_meta"] = json.loads(raw) if raw else {}
    return df


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Judge:
    """Holds the loaded judge model. Build once and reuse across the four source files."""

    def __init__(self, cfg: JudgeConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = cfg
        if cfg.judge_key not in N_PARAMS or not np.isfinite(N_PARAMS[cfg.judge_key]) or N_PARAMS[cfg.judge_key] <= 0:
            raise KeyError(f"no positive analytic parameter count for judge_key={cfg.judge_key!r} in hd.cost.N_PARAMS")
        self.n_params_table = float(N_PARAMS[cfg.judge_key])
        token = cfg.hf_token
        dtype = getattr(torch, _DTYPES[cfg.dtype])
        self.tok = AutoTokenizer.from_pretrained(cfg.model_path, token=token)
        if cfg.quant == "nf4":
            from transformers import BitsAndBytesConfig
            qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                    bnb_4bit_compute_dtype=dtype)
            # device_map pins the whole model to ONE device (the Kaggle "T4 x2" session has
            # two; 4-bit 7B needs about 5.5 GB, so no splitting). bitsandbytes places the
            # weights itself; calling .to() afterwards is an error.
            self.model = AutoModelForCausalLM.from_pretrained(
                cfg.model_path, quantization_config=qc, torch_dtype=dtype, token=token,
                attn_implementation="sdpa", device_map={"": cfg.device}).eval()
        elif cfg.quant == "none":
            self.model = AutoModelForCausalLM.from_pretrained(
                cfg.model_path, torch_dtype=dtype, token=token, attn_implementation="sdpa").to(cfg.device).eval()
        else:
            raise ValueError(f"quant must be 'nf4' or 'none', got {cfg.quant!r}")
        self.device = next(self.model.parameters()).device
        self.choice_ids: List[List[int]] = [self.tok(c, add_special_tokens=False).input_ids for c in JUDGE_CHOICES]
        if any(len(ids) == 0 for ids in self.choice_ids):
            raise RuntimeError(f"a judge choice tokenised to nothing: {JUDGE_CHOICES} -> {self.choice_ids}")
        self.single_token = all(len(ids) == 1 for ids in self.choice_ids)
        # Analytic FLOPs use the table value (full parameter count, whatever the kernel
        # precision; cost_protocol.md Section 3). The loaded count is recorded only: under
        # 4-bit it is the packed count and would understate the model by about 4x.
        self.n_params_loaded = int(sum(p.numel() for p in self.model.parameters()))

    # ------------------------------------------------------------ helpers --
    def prompt_ids(self, question: str, answer: str):
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_USER_TEMPLATE.format(question=question, answer=answer or "(no answer)")},
        ]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    def choice_logprobs(self, prefix) -> List[float]:
        """log P(choice string | prompt) for every choice, from one forward over the prompt.
        The next-token distribution at the last prompt position gives the first token of
        every choice at once; a multi-token choice (not the case for Yes/No on Qwen2.5 or
        Llama 3) gets its remaining tokens by one teacher-forced forward."""
        import torch
        with torch.inference_mode():
            logits = self.model(input_ids=prefix, attention_mask=torch.ones_like(prefix)).logits[0, -1].float()
            first = torch.log_softmax(logits, dim=-1)
            out = []
            for ids in self.choice_ids:
                lp = float(first[ids[0]])
                if len(ids) > 1:
                    lp += self._rest_logprob(prefix, ids)
                out.append(lp)
        return out

    def _rest_logprob(self, prefix, ids: List[int]) -> float:
        """Sum of log P(ids[1:]) given prompt + ids[:-1] (teacher forcing)."""
        import torch
        cont = torch.tensor([ids], device=prefix.device)
        full = torch.cat([prefix, cont], dim=1)
        logits = self.model(input_ids=full, attention_mask=torch.ones_like(full)).logits[0].float()
        # token at position j is predicted by logits at j-1; ids[1:] sit at positions P+1 .. P+len-1
        pred = torch.log_softmax(logits[prefix.shape[1]: full.shape[1] - 1], dim=-1)
        return float(pred.gather(1, cont[0][1:, None]).sum())

    # ------------------------------------------------------------ one row --
    def judge_row(self, question: str, answer: str) -> Dict:
        ids = self.prompt_ids(question, answer)
        _sync(); t0 = time.perf_counter()
        lp_yes, lp_no = self.choice_logprobs(ids)
        _sync(); t1 = time.perf_counter()
        return dict(judge_model=self.cfg.judge_key, **choice_scores(lp_yes, lp_no),
                    n_judge_tokens=int(ids.shape[1]), t_judge_s=t1 - t0, schema_version=SCHEMA_VERSION)

    def meta(self) -> Dict:
        import torch
        import transformers
        bnb = None
        if self.cfg.quant == "nf4":
            import bitsandbytes
            bnb = bitsandbytes.__version__
        return dict(
            judge_key=self.cfg.judge_key, judge_id=self.cfg.judge_id, model_path=self.cfg.model_path,
            quant=self.cfg.quant, dtype=self.cfg.dtype,
            n_params=self.n_params_table, n_params_loaded=self.n_params_loaded,
            judge_system_prompt=JUDGE_SYSTEM_PROMPT, judge_user_template=JUDGE_USER_TEMPLATE,
            judge_choices=list(JUDGE_CHOICES), choice_token_ids=self.choice_ids, single_token_choices=self.single_token,
            schema_version=SCHEMA_VERSION, hd_version=__version__,
            torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bnb,
            python=platform.python_version(),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )


# ------------------------------------------------------------ the driver ----
def _shard_glob(out_name: str) -> str:
    return "jshard_" + out_name[len("judge_"):].replace(".parquet", "_*.parquet")


def _existing_rows(cfg: JudgeConfig, out_name: str) -> pd.DataFrame:
    paths: List[str] = []
    for d in [cfg.out_dir, *cfg.resume_dirs]:
        paths += glob.glob(str(Path(d) / "**" / _shard_glob(out_name)), recursive=True)
    if not paths:
        return pd.DataFrame()
    df = pd.concat([read_parquet(Path(p)) for p in sorted(set(paths))], ignore_index=True)
    return df.drop_duplicates(subset="qid", keep="last")


def validate_judge(df: pd.DataFrame, source: Optional[pd.DataFrame] = None, strict: bool = True) -> List[str]:
    """Problems with a judge file (empty list = valid). With `source` (the generation
    frame it was made from) also checks that every qid is present exactly once and that
    the judged greedy_text is the source's. strict=True raises."""
    problems: List[str] = []
    for col in REQUIRED_JUDGE:
        if col not in df.columns:
            problems.append(f"missing column: {col}")
    if problems:
        if strict:
            raise ValueError("; ".join(problems))
        return problems
    if df["qid"].duplicated().any():
        problems.append("duplicate qid values")
    if df["judge_model"].nunique() > 1:
        problems.append(f"more than one judge in the file: {sorted(df['judge_model'].unique())}")
    p = df["judge_p_yes"].astype(float)
    if p.isna().any() or not p.between(0, 1).all():
        problems.append("judge_p_yes missing or outside [0, 1]")
    if df["judge_logit_diff"].astype(float).isna().any():
        problems.append("NaN in judge_logit_diff")
    if source is not None:
        s = source.set_index("qid")["greedy_text"]
        missing = set(s.index) - set(df["qid"])
        extra = set(df["qid"]) - set(s.index)
        if missing:
            problems.append(f"{len(missing)} source qids not judged")
        if extra:
            problems.append(f"{len(extra)} judged qids not in the source file")
        common = df[df["qid"].isin(s.index)]
        changed = int((common["greedy_text"].values != s.loc[common["qid"]].values).sum())
        if changed:
            problems.append(f"{changed} rows: judged greedy_text differs from the source file")
    if problems and strict:
        raise ValueError("; ".join(problems))
    return problems


def run(gen_path: Path, cfg: JudgeConfig, judge: Optional[Judge] = None) -> Path:
    """Judge every greedy answer of one generation file. Returns the judge Parquet path.
    Pass a prebuilt Judge to reuse the loaded 7B model across the four source files."""
    gen_path = Path(gen_path)
    cfg.out_dir = Path(cfg.out_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    judge = judge or Judge(cfg)
    src = read_source(gen_path)
    out_name = JudgeConfig.out_name_for(gen_path.name)

    done = _existing_rows(cfg, out_name)
    done_ids = set(done["qid"]) if len(done) else set()
    todo = src[~src["qid"].isin(done_ids)].to_dict("records")
    print(f"[{gen_path.name}] {len(done_ids)} rows resumed, {len(todo)} to judge with {cfg.judge_key} ({cfg.quant})")

    buffer: List[Dict] = []
    shard_start = len(done_ids)

    def flush():
        nonlocal buffer, shard_start
        if not buffer:
            return
        name = _shard_glob(out_name).replace("*", f"{shard_start:05d}")
        path = write_parquet(pd.DataFrame(buffer), cfg.out_dir / name, judge.meta())
        print(f"checkpoint: {path} ({len(buffer)} new rows; next start {shard_start + len(buffer)})")
        shard_start += len(buffer)
        buffer = []

    try:
        from tqdm.auto import tqdm
        it = tqdm(todo, desc=out_name.replace(".parquet", ""))
    except ImportError:                                           # pragma: no cover
        it = todo
    for q in it:
        row = {c: q[c] for c in SOURCE_COLUMNS}
        row.update(judge.judge_row(q["question"], q["greedy_text"]))
        buffer.append(row)
        if len(buffer) >= cfg.checkpoint_every:
            flush()
    flush()

    full = _existing_rows(cfg, out_name)
    full = full.set_index("qid").loc[src["qid"]].reset_index()             # source order
    full = full[[c for c in JUDGE_COLUMNS if c in full.columns] + [c for c in full.columns if c not in JUDGE_COLUMNS]]
    validate_judge(full, source=src, strict=True)
    src_meta = src.attrs.get("hd_meta") or {}
    judge_config = {k: v for k, v in asdict(cfg).items() if k != "hf_token"}   # never store credentials
    meta = dict(judge.meta(), source_file=gen_path.name,
                source=dict((k, src_meta.get(k)) for k in ("model_key", "model_id", "hd_version", "gpu", "created")),
                judge_config=judge_config)
    out = write_parquet(full, cfg.out_dir / out_name, meta)
    _timing_report(full, judge, cfg.out_dir / out_name.replace(".parquet", "_timings.json"))
    print(f"wrote {out} ({len(full)} rows)")
    return out


def _timing_report(df: pd.DataFrame, judge: Judge, path: Path) -> None:
    t = df["t_judge_s"].astype(float)
    warm = t.iloc[5:] if len(t) > 10 else t                      # cost_protocol.md Section 4: first 5 rows are warm-up
    rep = dict(t_judge_s=dict(median=float(warm.median()), mean=float(warm.mean()), p90=float(warm.quantile(0.9))),
               n_rows=int(len(df)), mean_judge_tokens=float(df["n_judge_tokens"].mean()),
               judge_key=judge.cfg.judge_key, quant=judge.cfg.quant, single_token_choices=judge.single_token,
               n_params_for_cost=judge.n_params_table)
    path.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


# ------------------------------------------------------- the analysis join ----
def attach(df: pd.DataFrame, judge: pd.DataFrame, max_unmatched_share: float = 0.05) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Align a judge frame onto a generation frame by qid.

    Returns (frame with qid, judge_p_yes, judge_logit_diff, n_judge_tokens in df's row
    order; stats). A row whose current `greedy_text` is not the one the judge scored gets
    NaN: the judge files are made from the k = 5 generation files, and Llama's greedy
    answers differ from them on about 1 % of questions in the k = 10 files (GPU
    non-determinism, DECISIONS.md 2026-10-29), so the k = 10 analysis carries the judge
    on the 99 % it can vouch for and reports the count. More than `max_unmatched_share`
    unmatched or missing rows means the wrong judge file was passed, and raises.
    """
    if "model" in judge.columns and "dataset" in judge.columns:
        judge = judge[(judge["model"] == df["model"].iloc[0]) & (judge["dataset"] == df["dataset"].iloc[0])]
    if judge.empty:
        raise ValueError("judge frame has no rows for this model x dataset")
    if judge["judge_model"].nunique() > 1:
        raise ValueError(f"judge frame mixes judges: {sorted(judge['judge_model'].unique())}")
    cols = ["qid", "greedy_text", "judge_p_yes", "judge_logit_diff", "n_judge_tokens"]
    if "t_judge_s" in judge.columns:
        cols.append("t_judge_s")
    m = df[["qid", "greedy_text"]].merge(judge[cols].drop_duplicates("qid"), on="qid", how="left",
                                         suffixes=("", "_judged"))
    missing = m["greedy_text_judged"].isna() & m["judge_p_yes"].isna()
    mismatched = ~missing & (m["greedy_text"].fillna("") != m["greedy_text_judged"].fillna(""))
    for c in ("judge_p_yes", "judge_logit_diff", "n_judge_tokens", "t_judge_s"):
        if c in m.columns:
            m.loc[mismatched, c] = np.nan
    stats = dict(judge_model=str(judge["judge_model"].iloc[0]),
                 judge_n_matched=int((~missing & ~mismatched).sum()),
                 judge_n_mismatched=int(mismatched.sum()), judge_n_missing=int(missing.sum()))
    unmatched = (stats["judge_n_mismatched"] + stats["judge_n_missing"]) / max(len(m), 1)
    if unmatched > max_unmatched_share:
        raise ValueError(f"{unmatched:.1%} of rows have no usable judge score ({stats}); this judge file was not "
                         f"made from these greedy answers. Judge files are per source generation file.")
    out_cols = ["qid", "judge_p_yes", "judge_logit_diff", "n_judge_tokens"]
    if "t_judge_s" in m.columns:
        out_cols.append("t_judge_s")
    return m[out_cols], stats


def describe() -> str:
    return "\n".join(f"{k:20s} {v}" for k, v in JUDGE_COLUMNS.items())
