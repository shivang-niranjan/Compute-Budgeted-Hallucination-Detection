"""Lane A: run a model over questions and save everything the signals need.

Per question, three GPU stages, each timed:
  1. greedy  - one generate() call. Saves the answer, the raw model log-prob
               and full-vocab entropy at every generated token, and hidden
               states at chosen layers/positions.
  2. samples - one generate() call with num_return_sequences=k at T=1.0,
               top_p=0.9, top_k=50 (Farquhar 2024). Saves texts and raw
               per-token log-probs. Raw = read from `output_logits` (before
               top-k/top-p filtering), so sequence probabilities are the
               model's own, not renormalised ones.
  3. p_true  - Kadavath-style self-grade of the greedy answer. Both option
               strings are scored by teacher forcing in two separate uncached
               forwards, so it works whatever the tokenizer does to "(A)".

Writes shards every `checkpoint_every` rows and resumes from any shard found
in out_dir or resume_dirs, so a killed Kaggle session costs at most one shard.
"""
from __future__ import annotations

import glob
import json
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import __version__
from .config import (FEW_SHOT, GREEDY, PTRUE_CHOICES, PTRUE_SYSTEM_PROMPT, PTRUE_USER_TEMPLATE,
                     SAMPLING, SCHEMA_VERSION, SYSTEM_PROMPT, USER_TEMPLATE, RunConfig)
from .data import load_questions
from .labels import clean_answer
from .schema import validate, write_parquet

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Generator:
    """Holds one loaded model. Build once per (model) and reuse across datasets."""

    def __init__(self, cfg: RunConfig):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = cfg
        token = cfg.hf_token
        self.tok = AutoTokenizer.from_pretrained(cfg.model_id, token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, torch_dtype=_DTYPES[cfg.dtype], token=token,
            attn_implementation="sdpa",
        ).to(cfg.device).eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.eos_ids = self._eos_ids()
        n_layers = self.model.config.num_hidden_layers
        # hidden_states tuple has n_layers+1 entries; entry 0 is the embedding output.
        self.layers = sorted({max(1, min(n_layers, round(f * n_layers))) for f in cfg.hidden_fractions})
        self.hidden_dim = self.model.config.hidden_size
        self.n_params = sum(p.numel() for p in self.model.parameters())

    # ------------------------------------------------------------ helpers --
    def _eos_ids(self) -> List[int]:
        ids = self.model.generation_config.eos_token_id
        if ids is None:
            ids = self.tok.eos_token_id
        ids = ids if isinstance(ids, (list, tuple)) else [ids]
        return [int(i) for i in ids if i is not None]

    def _chat_ids(self, messages: List[Dict[str, str]]) -> torch.Tensor:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.cfg.device)

    def prompt_ids(self, question: str) -> torch.Tensor:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in FEW_SHOT:
            messages.append({"role": "user", "content": USER_TEMPLATE.format(question=q)})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": USER_TEMPLATE.format(question=question)})
        return self._chat_ids(messages)

    def _cut_at_eos(self, ids: torch.Tensor) -> tuple:
        """(length including EOS, n tokens excluding EOS, ended_with_eos)."""
        for pos, t in enumerate(ids.tolist()):
            if t in self.eos_ids:
                return pos + 1, pos, True
        return len(ids), len(ids), False

    @staticmethod
    def _require_logits(out):
        if getattr(out, "logits", None) is None:
            raise RuntimeError("generate() returned no raw logits. transformers >= 4.38 is needed "
                               "for output_logits=True; pip install 'transformers>=4.45,<5'.")

    # ------------------------------------------------------------- stages --
    @torch.inference_mode()
    def greedy(self, ids: torch.Tensor) -> Dict:
        cfg = self.cfg
        out = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=cfg.max_new_tokens, pad_token_id=self.tok.pad_token_id,
            output_logits=True, output_hidden_states=cfg.save_hidden,
            return_dict_in_generate=True, **GREEDY,
        )
        self._require_logits(out)
        gen = out.sequences[0, ids.shape[1]:]
        logits = torch.stack(out.logits, 0)[:, 0, :].float()          # (T, V)
        logp = torch.log_softmax(logits, dim=-1)
        chosen = logp.gather(1, gen[:, None]).squeeze(1)              # (T,)
        entropy = -(logp.exp() * logp).sum(-1)                         # (T,)
        _, n_ans, eos = self._cut_at_eos(gen)
        raw = self.tok.decode(gen[:n_ans], skip_special_tokens=True)
        row = dict(
            greedy_raw=raw, greedy_text=clean_answer(raw),
            greedy_token_ids=gen.tolist(), greedy_logprobs=chosen.tolist(),
            greedy_entropies=entropy.tolist(), greedy_ended_with_eos=eos,
            n_greedy_tokens=int(n_ans),
        )
        if cfg.save_hidden:
            row.update(self._hidden(out.hidden_states))
        return row

    def _hidden(self, hs) -> Dict:
        """hs[t][layer] is (1, seq, dim); t=0 covers the whole prompt, t>0 one token.
        hs[t][layer][0, -1] is the state from which answer token t was predicted."""
        T = len(hs)
        per_step = torch.stack([torch.stack([hs[t][l][0, -1, :] for l in self.layers]) for t in range(T)])
        per_step = per_step.float()                                    # (T, n_layers, dim)
        out = dict(hidden_layers=self.layers, hidden_dim=int(self.hidden_dim))
        which = set(self.cfg.hidden_which)
        if "tbg" in which:
            out["hs_tbg"] = per_step[0].reshape(-1).half().cpu().numpy()
        if "mean" in which:
            out["hs_mean"] = per_step.mean(0).reshape(-1).half().cpu().numpy()
        if "slt" in which:
            out["hs_slt"] = per_step[-1].reshape(-1).half().cpu().numpy()
        return out

    @torch.inference_mode()
    def samples(self, ids: torch.Tensor, k: int) -> Dict:
        cfg = self.cfg
        out = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=cfg.max_new_tokens, pad_token_id=self.tok.pad_token_id,
            num_return_sequences=k, output_logits=True, return_dict_in_generate=True,
            **SAMPLING,
        )
        self._require_logits(out)
        seqs = out.sequences[:, ids.shape[1]:]                        # (k, Tmax), padded after EOS
        logits = torch.stack(out.logits, 1).float()                   # (k, Tmax, V) raw, pre-warper
        logp = torch.log_softmax(logits, dim=-1).gather(-1, seqs[..., None]).squeeze(-1)  # (k, Tmax)
        raws, texts, lps, ntoks, eoss = [], [], [], [], []
        for i in range(k):
            L, n_ans, eos = self._cut_at_eos(seqs[i])
            raw = self.tok.decode(seqs[i, :n_ans], skip_special_tokens=True)
            raws.append(raw)
            texts.append(clean_answer(raw))
            lps.append(logp[i, :L].tolist())
            ntoks.append(int(n_ans))
            eoss.append(eos)
        return dict(samples_raw=raws, samples_text=texts, samples_logprobs=lps,
                    samples_n_tokens=ntoks, samples_ended_with_eos=eoss)

    @torch.inference_mode()
    def _continuation_logprob(self, prefix: torch.Tensor, continuation: str) -> Tuple[float, int]:
        cont = self.tok(continuation, return_tensors="pt", add_special_tokens=False).input_ids.to(prefix.device)
        full = torch.cat([prefix, cont], dim=1)
        logits = self.model(input_ids=full, attention_mask=torch.ones_like(full)).logits[0].float()
        # token at position j is predicted by logits at j-1
        pred = torch.log_softmax(logits[prefix.shape[1] - 1: full.shape[1] - 1], dim=-1)
        return float(pred.gather(1, cont[0][:, None]).sum()), int(cont.shape[1])

    def p_true(self, question: str, answer: str) -> Dict:
        prefix = self._chat_ids([
            {"role": "system", "content": PTRUE_SYSTEM_PROMPT},
            {"role": "user", "content": PTRUE_USER_TEMPLATE.format(question=question, answer=answer or "(no answer)")},
        ])
        la, na = self._continuation_logprob(prefix, PTRUE_CHOICES[0])
        lb, nb = self._continuation_logprob(prefix, PTRUE_CHOICES[1])
        denom = np.logaddexp(la, lb)
        return dict(p_true=float(math.exp(la - denom)), p_true_logit_diff=float(la - lb),
                    n_ptrue_tokens=int(prefix.shape[1]), n_ptrue_forwards=2,
                    n_ptrue_choice_tokens=na + nb)

    # ---------------------------------------------------------- one row ----
    def run_question(self, q: Dict, k: int) -> Dict:
        ids = self.prompt_ids(q["question"])
        row = dict(q, model=self.cfg.model_key, n_prompt_tokens=int(ids.shape[1]))

        _sync(); t0 = time.perf_counter()
        row.update(self.greedy(ids))
        _sync(); t1 = time.perf_counter()
        row.update(self.samples(ids, k))
        _sync(); t2 = time.perf_counter()
        if self.cfg.do_ptrue:
            row.update(self.p_true(q["question"], row["greedy_text"]))
        else:
            row.update(p_true=np.nan, p_true_logit_diff=np.nan, n_ptrue_tokens=0,
                       n_ptrue_forwards=0, n_ptrue_choice_tokens=0)
        _sync(); t3 = time.perf_counter()

        row.update(t_greedy_s=t1 - t0, t_samples_s=t2 - t1, t_ptrue_s=t3 - t2,
                   gen_config=json.dumps(dict(max_new_tokens=self.cfg.max_new_tokens, n_samples=k,
                                              dtype=self.cfg.dtype, **SAMPLING)),
                   schema_version=SCHEMA_VERSION)
        return row

    def meta(self) -> Dict:
        import transformers
        return dict(
            model_key=self.cfg.model_key, model_id=self.cfg.model_id, n_params=self.n_params,
            hidden_layers=self.layers, hidden_dim=int(self.hidden_dim),
            system_prompt=SYSTEM_PROMPT, user_template=USER_TEMPLATE, few_shot=[list(x) for x in FEW_SHOT],
            ptrue_system_prompt=PTRUE_SYSTEM_PROMPT, ptrue_user_template=PTRUE_USER_TEMPLATE,
            ptrue_choices=list(PTRUE_CHOICES), greedy=GREEDY, sampling=SAMPLING,
            dtype=self.cfg.dtype, schema_version=SCHEMA_VERSION, hd_version=__version__,
            torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )


# ------------------------------------------------------------ the driver ----
def _shard_glob(cfg: RunConfig) -> str:
    return f"shard_{cfg.model_key}_{cfg.dataset}_k{cfg.n_samples}_*.parquet"


def _existing_rows(cfg: RunConfig) -> pd.DataFrame:
    """Rows already generated for this (model, dataset, k), from out_dir and resume_dirs."""
    paths: List[str] = []
    for d in [cfg.out_dir, *cfg.resume_dirs]:
        paths += glob.glob(str(Path(d) / "**" / _shard_glob(cfg)), recursive=True)
    if not paths:
        return pd.DataFrame()
    from .schema import read_parquet
    df = pd.concat([read_parquet(Path(p)) for p in sorted(set(paths))], ignore_index=True)
    return df.drop_duplicates(subset="qid", keep="last")


def run(cfg: RunConfig, gen: Optional[Generator] = None) -> Path:
    """Generate for one (model, dataset). Returns the consolidated Parquet path.
    Pass a prebuilt Generator to reuse the loaded model across datasets."""
    cfg.out_dir = Path(cfg.out_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    gen = gen or Generator(cfg)
    questions = load_questions(cfg.dataset, cfg.n_questions, cfg.seed)

    done = _existing_rows(cfg)
    done_ids = set(done["qid"]) if len(done) else set()
    todo = questions[~questions["qid"].isin(done_ids)].to_dict("records")
    print(f"[{cfg.model_key}/{cfg.dataset}] {len(done_ids)} rows resumed, {len(todo)} to generate")

    buffer: List[Dict] = []
    shard_start = len(done_ids)

    def flush():
        nonlocal buffer, shard_start
        if not buffer:
            return
        name = _shard_glob(cfg).replace("*", f"{shard_start:05d}")
        write_parquet(pd.DataFrame(buffer), cfg.out_dir / name, gen.meta())
        shard_start += len(buffer)
        buffer = []

    for q in tqdm(todo, desc=f"{cfg.model_key}/{cfg.dataset}"):
        buffer.append(gen.run_question(q, cfg.n_samples))
        if len(buffer) >= cfg.checkpoint_every:
            flush()
    flush()

    full = _existing_rows(cfg)
    full = full.set_index("qid").loc[questions["qid"]].reset_index()      # restore seeded order
    validate(full, strict=True)
    run_config = {k: v for k, v in asdict(cfg).items() if k != "hf_token"}   # never store credentials (29 Oct 2026)
    out = write_parquet(full, cfg.out_dir / cfg.out_name(), dict(gen.meta(), run_config=run_config))
    _timing_report(full, cfg.out_dir / (cfg.out_name().replace(".parquet", "_timings.json")))
    print(f"wrote {out} ({len(full)} rows)")
    return out


def _timing_report(df: pd.DataFrame, path: Path) -> None:
    rep = {}
    for col in ("t_greedy_s", "t_samples_s", "t_ptrue_s"):
        rep[col] = dict(median=float(df[col].median()), mean=float(df[col].mean()), p90=float(df[col].quantile(0.9)))
    rep["per_question_median_s"] = float((df["t_greedy_s"] + df["t_samples_s"] + df["t_ptrue_s"]).median())
    rep["n_rows"] = int(len(df))
    rep["mean_prompt_tokens"] = float(df["n_prompt_tokens"].mean())
    rep["mean_greedy_tokens"] = float(df["n_greedy_tokens"].mean())
    rep["mean_sample_tokens"] = float(df["samples_n_tokens"].map(np.mean).mean())
    path.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
