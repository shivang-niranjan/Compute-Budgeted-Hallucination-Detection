"""Load TriviaQA and PopQA into one frame with the same columns.

Design point: for each dataset we shuffle ONCE with SEED and always take a
prefix. The 20-question smoke run, the 200-question week-2 run and the
2,000-question week-5 run therefore share their first rows, so numbers
computed on the small file remain valid rows of the big one.

Requires the `datasets` library and internet (Kaggle: Settings -> Internet on).
"""
from __future__ import annotations

import json
import re
from typing import List

import numpy as np
import pandas as pd

from .config import N_QUESTIONS_FULL, SEED, TIME_SENSITIVE_PATTERN

_TIME_RE = re.compile(TIME_SENSITIVE_PATTERN, re.IGNORECASE)

QUESTION_COLUMNS = ["qid", "dataset", "question", "gold", "aliases", "popularity", "prop",
                    "maybe_time_sensitive"]

# PopQA's 16 relationship types (Mallen et al. 2023, Table 1), read from the
# `prop` field of akariasai/PopQA on 15 Oct 2026. Fixed and alphabetical so the
# Tier 0 one-hot has the same columns on every file; None on TriviaQA.
POPQA_PROPS = ("author", "capital", "capital of", "color", "composer", "country", "director",
               "father", "genre", "mother", "occupation", "place of birth", "producer",
               "religion", "screenwriter", "sport")


def _dedupe_aliases(gold: str, aliases: List[str]) -> List[str]:
    seen, out = set(), []
    for a in [gold, *aliases]:
        a = str(a).strip()
        if a and a.lower() not in seen:
            seen.add(a.lower())
            out.append(a)
    return out


def _load_triviaqa() -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rows = []
    for ex in ds:
        ans = ex["answer"]
        gold = ans["value"]
        aliases = _dedupe_aliases(gold, list(ans.get("aliases", [])))
        rows.append(dict(qid=f"tqa-{ex['question_id']}", dataset="triviaqa",
                         question=ex["question"].strip(), gold=gold, aliases=aliases,
                         popularity=np.nan, prop=None))
    return pd.DataFrame(rows)


def _load_popqa() -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset("akariasai/PopQA", split="test")
    rows = []
    for ex in ds:
        answers = ex["possible_answers"]
        if isinstance(answers, str):
            try:
                answers = json.loads(answers)
            except json.JSONDecodeError:
                answers = [answers]
        answers = [str(a) for a in answers]
        gold = answers[0] if answers else str(ex.get("obj", ""))
        rows.append(dict(qid=f"pop-{ex['id']}", dataset="popqa",
                         question=ex["question"].strip(), gold=gold,
                         aliases=_dedupe_aliases(gold, answers),
                         popularity=float(ex["s_pop"]) if ex.get("s_pop") is not None else np.nan,
                         prop=(str(ex["prop"]).strip() or None) if ex.get("prop") is not None else None))
    return pd.DataFrame(rows)


_LOADERS = {"triviaqa": _load_triviaqa, "popqa": _load_popqa}


def clean_question(question: str) -> str:
    """Undo the CSV-quoting artefact in TriviaQA question text; otherwise a no-op.

    126 of our 2,000 seeded TriviaQA questions (6.3 %) arrive as
    ``"Who wrote the opera ""Gloriana"" ...?"``: the whole question wrapped in
    double quotes with every inner quote doubled (`tools/question_text_census.py`,
    found by Lane A's week-4 audit). Those were fed to the model verbatim in the
    week-3 files. We unwrap only when BOTH the wrapper and a doubled inner quote
    are present, so a question that legitimately opens with a quoted title
    ("'Captain Yossarian' is the central character of ...") is left alone, as
    are the three source typos with a single stray quote. Runs of whitespace
    collapse to one space. PopQA text is unaffected (0 hits).
    """
    q = str(question).strip()
    if len(q) >= 2 and q[0] == '"' and q[-1] == '"' and '""' in q[1:-1]:
        q = q[1:-1].replace('""', '"').strip()
    return " ".join(q.split())


def load_questions(dataset: str, n: int, seed: int = SEED) -> pd.DataFrame:
    """First `n` questions of the seeded order for `dataset`.

    n <= N_QUESTIONS_FULL. Duplicated question texts are dropped before
    shuffling so the order is stable across library versions. Question text is
    cleaned (`clean_question`) AFTER the shuffle and prefix are fixed, so the
    cleaning cannot change which questions are in the first n or their order.
    """
    if dataset not in _LOADERS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {list(_LOADERS)}")
    if n > N_QUESTIONS_FULL:
        raise ValueError(f"n={n} exceeds N_QUESTIONS_FULL={N_QUESTIONS_FULL}; "
                         "raise the constant in config.py deliberately, not here")
    df = _LOADERS[dataset]()
    df = df[df["question"].str.len() > 0]
    df = df.drop_duplicates(subset="question").reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)   # one fixed shuffle
    df = df.head(N_QUESTIONS_FULL).head(n).copy()
    df["question"] = df["question"].map(clean_question)   # text only; order and membership fixed above
    df["maybe_time_sensitive"] = df["question"].map(lambda q: bool(_TIME_RE.search(q)))
    return df[QUESTION_COLUMNS].reset_index(drop=True)


def question_type(question: str) -> str:
    """Coarse wh-type for Tier 0 features."""
    q = question.lower()
    for w in ("who", "what", "which", "where", "when", "how many", "how much", "how", "why", "in what", "name"):
        if q.startswith(w) or f" {w} " in f" {q} ":
            return w.split()[0]
    return "other"
