"""Answer cleaning, normalisation and correctness labels.

Label rule (DECISIONS.md): an answer is CORRECT if its SQuAD token-F1 against
the best-matching gold alias is >= F1_THRESHOLD (0.5). This is the
short-phrase rule of Farquhar et al. 2024 (Supplementary Note 7). No LLM judge.

Pure Python, no heavy imports: this module is used both on the GPU side
(cleaning raw generations) and on the CPU side (labels, Tier 2 lexical
agreement), and it is the most unit-tested file in the repo.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, List, Sequence

from .config import F1_THRESHOLD

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS = re.compile(r"\s+")
_LEADING_PREFIX = re.compile(
    r"^\s*(answer\s*:|the answer is|it is|it's|its)\s*", re.IGNORECASE
)


def clean_answer(raw: str) -> str:
    """Turn a raw generation into the short phrase we label and compare.

    Keeps only the first non-empty line, strips an echoed "Answer:" prefix,
    surrounding quotes and a trailing full stop. Does NOT lowercase or remove
    punctuation; that is normalize()'s job. Cleaning is deterministic and
    applied identically to greedy and sampled answers.
    """
    if raw is None:
        return ""
    lines = [ln.strip() for ln in str(raw).splitlines() if ln.strip()]
    text = lines[0] if lines else ""
    text = _LEADING_PREFIX.sub("", text)
    text = text.strip().strip('"\u201c\u201d\'`').strip()
    text = text.rstrip(".").strip()
    return text


def normalize(text: str) -> str:
    """SQuAD normalisation: lowercase, drop punctuation, drop articles,
    collapse whitespace. Used for exact match, F1 and lexical clustering."""
    if text is None:
        return ""
    text = str(text).lower()
    text = text.translate(_PUNCT_TABLE)
    text = _ARTICLES.sub(" ", text)
    return _WS.sub(" ", text).strip()


def tokens(text: str) -> List[str]:
    norm = normalize(text)
    return norm.split() if norm else []


def token_f1(pred: str, gold: str) -> float:
    """SQuAD token-overlap F1 between one prediction and one gold string."""
    p, g = tokens(pred), tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(p)
    recall = n_same / len(g)
    return 2 * precision * recall / (precision + recall)


def max_f1(pred: str, golds: Iterable[str]) -> float:
    """Best F1 over all gold aliases (TriviaQA and PopQA both provide lists)."""
    best = 0.0
    for g in golds:
        best = max(best, token_f1(pred, g))
        if best == 1.0:
            break
    return best


def exact_match(pred: str, golds: Iterable[str]) -> bool:
    np_ = normalize(pred)
    return any(np_ == normalize(g) for g in golds)


def contains_alias(pred: str, golds: Iterable[str]) -> bool:
    """Looser auxiliary label: some normalised alias appears inside the
    normalised prediction. Used only for the week-4 label audit, never as the
    headline label."""
    np_ = f" {normalize(pred)} "
    return any(normalize(g) and f" {normalize(g)} " in np_ for g in golds)


def is_correct(pred: str, golds: Sequence[str], threshold: float = F1_THRESHOLD) -> bool:
    """THE label. Boundary is inclusive: F1 == 0.5 counts as correct
    (e.g. "1998" vs "1 October 1998" -> F1 0.5 -> correct; cf. Farquhar
    Table 1 row 4)."""
    return max_f1(pred, golds) >= threshold


def lexical_cluster_ids(answers: Sequence[str]) -> List[int]:
    """Cluster answers by identical normalised string. Cheap stand-in for NLI
    clustering; used for Tier 2 self-consistency."""
    seen: dict = {}
    ids = []
    for a in answers:
        key = normalize(a)
        if key not in seen:
            seen[key] = len(seen)
        ids.append(seen[key])
    return ids
