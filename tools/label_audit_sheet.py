"""Write the second label-audit sheet (week 5) from the 2,000-row generation files.

    python tools/label_audit_sheet.py --files DIR_WITH_gen_*.parquet [--n-per-file 25] [--seed 20260928]
                                      [--out data/label_audit_todo_2000.csv]
                                      [--key private/label_audit_todo_2000_key.csv]

The week-4 audit taught us that an auditor who can see the rule's verdict ends up checking the
string against the alias list instead of judging the answer. So this sheet is BLIND: it carries
question, gold, aliases and the model's answer, and empty `human_label` / `note` columns. The
rule's own verdict (`auto_label`, `f1`, `contains_alias`) goes to a separate key file that the
reviewer compares against afterwards with `tools/audit_review.py` (after joining the key back).

Rows: `n_per_file` per model x dataset file, drawn with a fixed seed from the rows that are NOT
in the time-sensitive drop list; the same qids may appear for both models (that is useful: the
same question answered by two models).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hd.config import SEED  # noqa: E402
from hd.labels import contains_alias, is_correct, max_f1  # noqa: E402
from hd.pipeline import load_drop_list  # noqa: E402
from hd.schema import read_parquet  # noqa: E402

SHEET_COLS = ["qid", "dataset", "model", "question", "gold", "aliases", "greedy_text", "human_label", "note"]
KEY_COLS = ["qid", "model", "auto_label", "f1", "contains_alias"]


def build(files, n_per_file: int, seed: int, drop_qids: set):
    rng = np.random.default_rng(seed)
    sheet, key = [], []
    for p in sorted(files):
        df = read_parquet(p)
        df = df[~df["qid"].isin(drop_qids)].reset_index(drop=True)
        take = df.iloc[np.sort(rng.choice(len(df), size=n_per_file, replace=False))]
        for r in take.itertuples(index=False):
            aliases = list(r.aliases)
            sheet.append(dict(qid=r.qid, dataset=r.dataset, model=r.model, question=r.question, gold=r.gold,
                              aliases=" | ".join(aliases), greedy_text=r.greedy_text, human_label="", note=""))
            key.append(dict(qid=r.qid, model=r.model, auto_label=int(is_correct(r.greedy_text, aliases)),
                            f1=round(max_f1(r.greedy_text, aliases), 4),
                            contains_alias=int(contains_alias(r.greedy_text, aliases))))
    return pd.DataFrame(sheet, columns=SHEET_COLS), pd.DataFrame(key, columns=KEY_COLS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True, help="directory holding gen_*_n2000_k5_*.parquet")
    ap.add_argument("--n-per-file", type=int, default=25)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(ROOT / "data" / "label_audit_todo_2000.csv"))
    ap.add_argument("--key", default=str(ROOT / "private" / "label_audit_todo_2000_key.csv"))
    args = ap.parse_args(argv)
    files = sorted(Path(args.files).glob("gen_*_n2000_k5_*.parquet"))
    if not files:
        raise SystemExit(f"no gen_*_n2000_k5_*.parquet under {args.files}")
    drops = load_drop_list(ROOT / "data" / "time_sensitive.csv")
    sheet, key = build(files, args.n_per_file, args.seed, drops)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.key).parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(args.out, index=False)
    key.to_csv(args.key, index=False)
    print(f"sheet: {args.out} ({len(sheet)} rows from {len(files)} files, {args.n_per_file} each)")
    print(f"key:   {args.key}  (rule says right on {int(key['auto_label'].sum())}/{len(key)})")
    print(sheet.groupby(["model", "dataset"]).size().to_string())


if __name__ == "__main__":
    main()
