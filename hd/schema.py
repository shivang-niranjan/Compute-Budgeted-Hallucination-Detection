"""The contract between Lane A (writes) and Lane B (reads).

One row = one question answered by one model. Column names are frozen with
SCHEMA_VERSION; adding a column is fine, renaming or changing meaning bumps
the version. Lane B code must only ever read columns listed here.

Hidden states are stored flattened as float16 lists of length
n_layers * hidden_dim, one column per position in HIDDEN_WHICH
(hs_tbg, hs_mean, hs_slt). Use unpack_hidden() to get (n_rows, n_layers, dim).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import SCHEMA_VERSION

META_KEY = b"hd_meta"

# name -> short description. Order is the on-disk column order.
COLUMNS: Dict[str, str] = {
    # identity
    "qid": "dataset-native question id, string",
    "dataset": "triviaqa | popqa",
    "model": "model key from config.MODELS",
    "question": "question text as shown to the model",
    "gold": "primary gold answer",
    "aliases": "list[str], all accepted gold strings (includes gold)",
    "popularity": "PopQA subject popularity (s_pop); NaN for TriviaQA",
    "prop": "PopQA relationship type, one of data.POPQA_PROPS (16 values); None for TriviaQA. Added 15 Oct 2026; absent in week-3 files",
    "maybe_time_sensitive": "bool, regex flag; audited in week 4, never auto-dropped",
    "n_prompt_tokens": "int, tokens in the rendered chat prompt",
    # greedy answer (Tier 1 lives here)
    "greedy_raw": "decoded generation before cleaning",
    "greedy_text": "clean_answer(greedy_raw); THIS is what gets labelled",
    "greedy_token_ids": "list[int], generated ids incl. EOS if produced",
    "greedy_logprobs": "list[float], raw model log-prob of each generated token (same length)",
    "greedy_entropies": "list[float], full-vocab entropy (nats) at each step (same length)",
    "greedy_ended_with_eos": "bool",
    "n_greedy_tokens": "int, generated tokens EXCLUDING EOS",
    # hidden states
    "hidden_layers": "list[int], layer indices saved (index into hidden_states tuple, 0 = embeddings)",
    "hidden_dim": "int",
    "hs_tbg": "list[float16] flattened (n_layers*dim): state that predicted the first answer token",
    "hs_mean": "list[float16] flattened: mean over generation steps of the predicting state",
    "hs_slt": "list[float16] flattened: state at the final generation step",
    # samples (Tier 2 lives here)
    "samples_raw": "list[str], n_samples raw generations",
    "samples_text": "list[str], cleaned",
    "samples_logprobs": "list[list[float]], raw per-token log-probs per sample (incl. EOS if produced)",
    "samples_n_tokens": "list[int], tokens per sample EXCLUDING EOS",
    "samples_ended_with_eos": "list[bool]",
    # P(True)
    "p_true": "float, P('(A)') / (P('(A)') + P('(B)')) on the greedy answer",
    "p_true_logit_diff": "float, log P('(A)') - log P('(B)')",
    "n_ptrue_tokens": "int, prompt tokens of the P(True) query (for cost accounting)",
    "n_ptrue_forwards": "int, separate uncached forwards used to score the choices (2 when enabled)",
    "n_ptrue_choice_tokens": "int, total continuation tokens across all P(True) choices",
    # timings (seconds, wall-clock, cuda-synchronised)
    "t_greedy_s": "float",
    "t_samples_s": "float",
    "t_ptrue_s": "float",
    # provenance
    "gen_config": "json string: max_new_tokens, sampling params, n_samples, dtype",
    "schema_version": "str",
}

REQUIRED_FOR_TIER1 = [
    "qid", "dataset", "model", "question", "aliases", "greedy_text",
    "greedy_logprobs", "greedy_entropies", "n_greedy_tokens", "p_true",
]
REQUIRED_FOR_TIER2 = ["samples_text", "samples_logprobs", "samples_n_tokens"]


def validate(df: pd.DataFrame, strict: bool = True) -> List[str]:
    """Return a list of problems (empty = valid). strict=True raises."""
    problems: List[str] = []
    for col in REQUIRED_FOR_TIER1 + REQUIRED_FOR_TIER2:
        if col not in df.columns:
            problems.append(f"missing column: {col}")
    if problems:
        if strict:
            raise ValueError("; ".join(problems))
        return problems
    if df["qid"].duplicated().any():
        problems.append("duplicate qid values")
    bad_len = (df["greedy_logprobs"].map(len) != df["greedy_entropies"].map(len)).sum()
    if bad_len:
        problems.append(f"{bad_len} rows: greedy_logprobs and greedy_entropies differ in length")
    n_tok_over = (df["n_greedy_tokens"] > df["greedy_logprobs"].map(len)).sum()
    if n_tok_over:
        problems.append(f"{n_tok_over} rows: n_greedy_tokens exceeds number of logprobs")
    k = df["samples_text"].map(len)
    if k.nunique() > 1:
        problems.append(f"inconsistent number of samples per row: {sorted(k.unique())}")
    if df["p_true"].between(0, 1).sum() != df["p_true"].notna().sum():
        problems.append("p_true outside [0, 1]")
    nan_lp = df["greedy_logprobs"].map(lambda xs: any(x != x for x in xs)).sum()
    if nan_lp:
        problems.append(f"{nan_lp} rows with NaN in greedy_logprobs (fp16 overflow? use dtype=float32)")
    if problems and strict:
        raise ValueError("; ".join(problems))
    return problems


_SECRET_KEY = re.compile(r"token|secret|password|passwd|api_key|apikey|credential", re.I)
_SECRET_VALUE = re.compile(r"\b(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,})\b")
REDACTED = "<redacted>"


def redact_secrets(meta):
    """Return a copy of `meta` with credentials removed, recursively.

    Any key that looks like a credential (token, secret, password, api_key, ...) has
    its value replaced by "<redacted>", and any string value that looks like a known
    token format (hf_..., ghp_..., sk-...) is replaced wherever it appears. Added 29 Oct
    2026 after the k = 5 and k = 10 generation files were found to carry the Hugging
    Face token that `asdict(RunConfig)` had copied into `run_config`.
    """
    if isinstance(meta, dict):
        return {k: (REDACTED if (_SECRET_KEY.search(str(k)) and v not in (None, "", False)) else redact_secrets(v))
                for k, v in meta.items()}
    if isinstance(meta, (list, tuple)):
        return [redact_secrets(v) for v in meta]
    if isinstance(meta, str):
        return _SECRET_VALUE.sub(REDACTED, meta)
    return meta


def write_parquet(df: pd.DataFrame, path: Path, meta: Optional[dict] = None) -> Path:
    """Write with file-level metadata (prompts, versions, GPU) so the file
    explains itself without the notebook. Credentials never reach the file:
    the metadata goes through redact_secrets() first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in COLUMNS if c in df.columns] + [c for c in df.columns if c not in COLUMNS]
    df = df[cols]
    existing_meta = {META_KEY: json.dumps(redact_secrets(meta or {}), default=str).encode()}
    try:
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}), **existing_meta}),
                       path, compression="zstd")
    except (pa.ArrowNotImplementedError, pa.ArrowInvalid):
        # Old pyarrow cannot write list<halffloat>; store hidden states as float32 instead.
        df = df.copy()
        for c in [c for c in df.columns if c.startswith("hs_")]:
            df[c] = df[c].map(lambda v: np.asarray(v, dtype=np.float32))
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}), **existing_meta}),
                       path, compression="zstd")
    return path


def _to_py(value):
    """numpy array (possibly of arrays) -> plain nested Python lists."""
    if isinstance(value, np.ndarray):
        return [_to_py(v) for v in value] if value.dtype == object else value.tolist()
    return value


def read_parquet(path: Path) -> pd.DataFrame:
    """Read a generation file; the metadata dict is attached as df.attrs['hd_meta'].
    List columns come back as plain Python lists (hs_* stay numpy for speed)."""
    table = pq.read_table(path)
    df = table.to_pandas()
    raw = (table.schema.metadata or {}).get(META_KEY)
    df.attrs["hd_meta"] = json.loads(raw) if raw else {}
    for col in df.columns:
        if col.startswith("hs_") or df[col].dtype != object or not len(df):
            continue
        if isinstance(df[col].iloc[0], np.ndarray):
            df[col] = df[col].map(_to_py)
    return df


def read_many(paths: List[Path]) -> pd.DataFrame:
    """Concatenate several generation files (e.g. one per model x dataset)."""
    frames = [read_parquet(p) for p in paths]
    out = pd.concat(frames, ignore_index=True)
    out.attrs["hd_meta"] = [f.attrs.get("hd_meta", {}) for f in frames]
    return out


def unpack_hidden(df: pd.DataFrame, which: str = "tbg") -> np.ndarray:
    """(n_rows, n_layers, hidden_dim) float32 array from a flattened hs_* column."""
    col = f"hs_{which}"
    if col not in df.columns:
        raise KeyError(f"{col} not in file; available: {[c for c in df.columns if c.startswith('hs_')]}")
    n_layers = len(df["hidden_layers"].iloc[0])
    dim = int(df["hidden_dim"].iloc[0])
    flat = np.stack([np.asarray(v, dtype=np.float32) for v in df[col]])
    return flat.reshape(len(df), n_layers, dim)


def describe() -> str:
    return "\n".join(f"{k:24s} {v}" for k, v in COLUMNS.items())
