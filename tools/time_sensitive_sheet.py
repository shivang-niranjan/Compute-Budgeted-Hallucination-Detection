"""Write the time-sensitive review sheet for the 2,000-question run.

    python tools/time_sensitive_sheet.py [--out data/time_sensitive_todo_2000.csv]

Lists every question in the seeded 2,000-question prefix of each dataset whose text
matches config.TIME_SENSITIVE_PATTERN and that has NOT already been decided in
data/time_sensitive.csv (the 9 week-4 decisions). The reviewer fills `decision`
(keep / drop) and `reason` per row, applying one test:

    would the correct answer have been different ten years ago, or ten years from now?

keep = the answer is fixed (a dated event, a former office-holder, a title that merely
contains the word "now"); drop = a current-state fact that changes (the present
holder of an office, the largest/richest/latest X). Filled rows are appended to
data/time_sensitive.csv by Sankalp; `hd.pipeline.load_drop_list` applies the drops.

Needs only the `datasets` package and a network connection; no GPU, no model.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hd.config import DATASETS, N_QUESTIONS_FULL  # noqa: E402
from hd.data import load_questions  # noqa: E402

FIELDS = ["qid", "dataset", "question", "gold", "decision", "reason", "decided_by"]


def already_decided(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["qid"] for r in csv.DictReader(f)}


def main(out: Path, decided_csv: Path) -> None:
    done = already_decided(decided_csv)
    rows = []
    for ds in DATASETS:
        q = load_questions(ds, N_QUESTIONS_FULL)
        flagged = q[q["maybe_time_sensitive"]]
        new = flagged[~flagged["qid"].isin(done)]
        print(f"{ds}: {len(flagged)} flagged of {len(q)}, {len(new)} still to decide")
        for _, r in new.iterrows():
            rows.append(dict(qid=r["qid"], dataset=ds, question=r["question"], gold=r["gold"],
                             decision="", reason="", decided_by=""))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "time_sensitive_todo_2000.csv"))
    ap.add_argument("--decided", default=str(ROOT / "data" / "time_sensitive.csv"))
    main(Path(ap.parse_args().out), Path(ap.parse_args().decided))
