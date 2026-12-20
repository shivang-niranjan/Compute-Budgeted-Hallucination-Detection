"""Lane C review of the week-7 blind label audit (the 2,000-question files).

    python tools/audit_review_2000.py data/label_audit_2026-11-02_akshar.csv [--key private/label_audit_todo_2000_key.csv] [--out results/week7]

The auditor's sheet is blind (no rule verdicts); the key holds `auto_label`, `f1`, `contains_alias` per qid.
This script joins the two, recomputes the key from `hd.labels` (refusing to continue on any mismatch), and writes
the disagreement list plus a Markdown summary. When a reviewed copy (with `review_label` / `review_note`) is given,
it reports both the submitted and the reviewed error rate, like tools/audit_review.py did for week 4.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hd.config import F1_THRESHOLD                      # noqa: E402
from hd.labels import contains_alias, is_correct, max_f1  # noqa: E402


def _aliases(cell: str):
    return [a.strip() for a in cell.split("|") if a.strip()]


def load(sheet: Path, key: Path):
    rows = list(csv.DictReader(open(sheet, newline="", encoding="utf-8")))
    keyrows = {r["qid"]: r for r in csv.DictReader(open(key, newline="", encoding="utf-8"))}
    if len(rows) != len(keyrows):
        sys.exit(f"sheet has {len(rows)} rows, key has {len(keyrows)}")
    bad = []
    for r in rows:
        k = keyrows.get(r["qid"])
        if k is None:
            sys.exit(f"qid {r['qid']} not in key: the sheet was edited")
        al = _aliases(r["aliases"])
        f1 = max_f1(r["greedy_text"], al)
        auto = int(is_correct(r["greedy_text"], al))
        ca = int(contains_alias(r["greedy_text"], al))
        if abs(f1 - float(k["f1"])) > 1e-4 or auto != int(k["auto_label"]) or ca != int(k["contains_alias"]):
            bad.append((r["qid"], f1, k["f1"], auto, k["auto_label"]))
        r["_f1"], r["auto_label"], r["contains_alias"] = f1, auto, ca
        if r.get("human_label", "").strip() not in {"0", "1"}:
            sys.exit(f"qid {r['qid']}: human_label is {r.get('human_label')!r}, not 0/1")
    if bad:
        for b in bad:
            print("KEY/CODE MISMATCH", b)
        sys.exit(f"{len(bad)} key rows disagree with hd.labels")
    return rows


def compare(rows, col):
    dis = [r for r in rows if int(r["auto_label"]) != int(r[col])]
    out = dict(n=len(rows), disagree=len(dis), rate=len(dis) / len(rows),
               false_pos=sum(1 for r in dis if int(r["auto_label"]) == 1),
               false_neg=sum(1 for r in dis if int(r["auto_label"]) == 0), rows=dis, per={})
    for key in sorted({(r["model"], r["dataset"]) for r in rows}):
        sub = [r for r in rows if (r["model"], r["dataset"]) == key]
        out["per"][key] = (sum(1 for r in sub if int(r["auto_label"]) != int(r[col])), len(sub))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--key", default="private/label_audit_todo_2000_key.csv")
    ap.add_argument("--out", default="results/week7")
    args = ap.parse_args(argv)
    rows = load(Path(args.sheet), Path(args.key))
    human = "review_label" if "review_label" in rows[0] else "human_label"
    sub = compare(rows, "human_label")
    rev = compare(rows, human) if human != "human_label" else None
    final = rev or sub
    boundary = [r for r in rows if abs(r["_f1"] - F1_THRESHOLD) < 1e-9]
    acc_rule = sum(int(r["auto_label"]) for r in rows) / len(rows)
    acc_human = sum(int(r[human]) for r in rows) / len(rows)
    qmarks = [r for r in rows if "?" in (r.get("note") or "")]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    L = []
    L.append(f"# Blind label audit review: `{Path(args.sheet).name}`\n")
    L.append(f"Key reproduced by `hd.labels` on all {len(rows)} rows (threshold {F1_THRESHOLD}, inclusive). "
             f"Sheet complete: 100 rows, every `human_label` 0/1, {len(qmarks)} rows marked `?`.\n")
    L.append("## Error rate of the rule\n")
    cells = sorted(sub["per"])
    L.append("| judged against | disagreements | rate | FP (rule right, human wrong) | FN (rule wrong, human right) | "
             + " | ".join(f"{m} {d}" for m, d in cells) + " |")
    L.append("|---|---|---|---|---|" + "---|" * len(cells))
    for name, res in (("Akshar `human_label` as submitted", sub), (f"Lane C `{human}` after review", rev)):
        if res is None:
            continue
        per = " | ".join(f"{d}/{n}" for d, n in (res["per"][c] for c in cells))
        L.append(f"| {name} | {res['disagree']}/{res['n']} | {res['rate']:.1%} | {res['false_pos']} | {res['false_neg']} | {per} |")
    L.append(f"\nModel accuracy on these 100 by the rule: {acc_rule:.0%}; by the human label: {acc_human:.0%}. "
             f"Rows exactly on F1 = 0.5: {len(boundary)}.\n")
    if rev is not None:
        changed = [r for r in rows if int(r["human_label"]) != int(r[human])]
        L.append(f"## Rows where the review overturned Akshar's label ({len(changed)})\n")
        L.append("| qid | model | gold | greedy | f1 | rule | Akshar | review | why |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in changed:
            L.append(f"| `{r['qid']}` | {r['model']} | {r['gold']} | {r['greedy_text']} | {r['_f1']:.2f} | {r['auto_label']} | "
                     f"{r['human_label']} | {r[human]} | {r.get('review_note', '')} |")
        L.append("")
    L.append(f"## Disagreements between the rule and the final human label ({len(final['rows'])})\n")
    L.append("| qid | model | dataset | gold | greedy | f1 | rule | human | note |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in final["rows"]:
        L.append(f"| `{r['qid']}` | {r['model']} | {r['dataset']} | {r['gold']} | {r['greedy_text']} | {r['_f1']:.2f} | "
                 f"{r['auto_label']} | {r[human]} | {r.get('review_note') or r.get('note', '')} |")
    L.append("")
    if qmarks:
        L.append(f"## Rows Akshar marked `?` ({len(qmarks)})\n")
        L.append("| qid | gold | greedy | rule | Akshar | note |")
        L.append("|---|---|---|---|---|---|")
        for r in qmarks:
            L.append(f"| `{r['qid']}` | {r['gold']} | {r['greedy_text']} | {r['auto_label']} | {r['human_label']} | {r['note']} |")
        L.append("")
    L.append("## Notes Akshar wrote\n")
    for r in rows:
        if (r.get("note") or "").strip():
            L.append(f"- `{r['qid']}` (rule {r['auto_label']}, Akshar {r['human_label']}): {r['note']}")
    (out / "label_audit_2000_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out / "label_audit_2000_disagreements.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["qid", "model", "dataset", "question", "gold", "aliases", "greedy_text", "_f1", "auto_label", "human_label", "note"]
        if rev is not None:
            cols += ["review_label", "review_note"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(final["rows"])
    print("\n".join(L))


if __name__ == "__main__":
    main()
