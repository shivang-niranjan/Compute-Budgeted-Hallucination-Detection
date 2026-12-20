"""Lane C review of a week-4 label-audit sheet.

    python tools/audit_review.py data/label_audit_2026-10-14_reviewed.csv [--out results/week4]

Standard library only, so it runs on any laptop. It does four things:

1. Recomputes `f1`, `auto_label` and `contains_alias` from `greedy_text` and `aliases`
   with `hd.labels` and refuses to continue if the sheet disagrees with the code.
2. Reports the audit numbers both ways: Lane A's `my_label` against the rule, and the
   reviewed `review_label` (if present) against the rule, with direction and per dataset.
3. Lists every row sitting exactly on the F1 = 0.5 boundary and what a strict `> 0.5`
   threshold would change, so the DECISIONS.md discussion has numbers.
4. Writes a Markdown summary and a CSV of the disagreements under --out.

Every number in notes/label_audit.md comes from this file (WORKING_PLAN rule 6).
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


def check_sheet(rows):
    """Sheet columns must equal what hd.labels computes; otherwise the audit judged other labels."""
    bad = []
    for r in rows:
        al = _aliases(r["aliases"])
        f1 = max_f1(r["greedy_text"], al)
        auto = int(is_correct(r["greedy_text"], al))
        ca = int(contains_alias(r["greedy_text"], al))
        if abs(f1 - float(r["f1"])) > 1e-6 or auto != int(r["auto_label"]) or ca != int(r["contains_alias"]):
            bad.append((r["qid"], f1, r["f1"], auto, r["auto_label"]))
        r["_f1"] = f1
    return bad


def compare(rows, col):
    """Error rate of the rule against a human column, overall, per dataset and by direction."""
    out = {"n": len(rows)}
    dis = [r for r in rows if int(r["auto_label"]) != int(r[col])]
    out["disagree"] = len(dis)
    out["rate"] = len(dis) / len(rows)
    out["false_pos"] = sum(1 for r in dis if int(r["auto_label"]) == 1)   # rule said right, human said wrong
    out["false_neg"] = sum(1 for r in dis if int(r["auto_label"]) == 0)   # rule said wrong, human said right
    per = {}
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        d = sum(1 for r in sub if int(r["auto_label"]) != int(r[col]))
        per[ds] = (d, len(sub))
    out["per_dataset"] = per
    out["rows"] = dis
    return out


def strict_threshold_effect(rows, col):
    """What `F1 > 0.5` instead of `>= 0.5` would do on this sheet."""
    boundary = [r for r in rows if abs(r["_f1"] - F1_THRESHOLD) < 1e-9]
    flipped_ok = [r for r in boundary if int(r[col]) == 0]   # strict would fix these
    flipped_bad = [r for r in boundary if int(r[col]) == 1]  # strict would break these
    return boundary, flipped_ok, flipped_bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--out", default="results/week4")
    ap.add_argument("--human-col", default="review_label",
                    help="column holding the reviewed human label (falls back to my_label)")
    args = ap.parse_args(argv)

    rows = list(csv.DictReader(open(args.sheet, newline="", encoding="utf-8")))
    if not rows:
        sys.exit("empty sheet")
    bad = check_sheet(rows)
    if bad:
        for b in bad:
            print("SHEET/CODE MISMATCH", b)
        sys.exit(f"{len(bad)} rows disagree with hd.labels; regenerate the sheet before auditing")

    human = args.human_col if args.human_col in rows[0] else "my_label"
    lane_a = compare(rows, "my_label")
    review = compare(rows, human) if human != "my_label" else None
    final_col = human
    boundary, fix, brk = strict_threshold_effect(rows, final_col)
    gold_issues = [r for r in rows if r.get("gold_issue", "0") == "1"]
    acc_rule = sum(int(r["auto_label"]) for r in rows) / len(rows)
    acc_human = sum(int(r[final_col]) for r in rows) / len(rows)
    note_counts = Counter(r.get("note", "") for r in rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    L = lines.append
    L(f"# Label audit review: `{Path(args.sheet).name}`")
    L("")
    L(f"Sheet columns `f1`, `auto_label`, `contains_alias` reproduced by `hd.labels` on all {len(rows)} rows "
      f"(threshold {F1_THRESHOLD}, inclusive).")
    L("")
    L("## Error rate of the rule")
    L("")
    L("| judged against | disagreements | rate | rule said right, human wrong (FP) | rule said wrong, human right (FN) | " +
      " | ".join(sorted(lane_a["per_dataset"])) + " |")
    L("|---|---|---|---|---|" + "---|" * len(lane_a["per_dataset"]))
    for name, res in (("Lane A `my_label` as submitted", lane_a), (f"Lane C `{human}` after review", review)):
        if res is None:
            continue
        per = " | ".join(f"{d}/{n} ({d / n:.0%})" for d, n in (res["per_dataset"][k] for k in sorted(res["per_dataset"])))
        L(f"| {name} | {res['disagree']}/{res['n']} | {res['rate']:.1%} | {res['false_pos']} | {res['false_neg']} | {per} |")
    L("")
    L(f"Accuracy of the model on these 100 by the rule: {acc_rule:.0%}; by the reviewed human label: {acc_human:.0%}.")
    L("")
    if review is not None:
        changed = [r for r in rows if int(r["my_label"]) != int(r[human])]
        L(f"## Rows where the review overturned Lane A's label ({len(changed)})")
        L("")
        L("| qid | gold | greedy | f1 | auto | Lane A | review | why |")
        L("|---|---|---|---|---|---|---|---|")
        for r in changed:
            L(f"| `{r['qid']}` | {r['gold']} | {r['greedy_text']} | {r['_f1']:.2f} | {r['auto_label']} | {r['my_label']} | {r[human]} | {r.get('review_note', '')} |")
        L("")
    L(f"## Genuine disagreements between the rule and the reviewed label ({len(compare(rows, final_col)['rows'])})")
    L("")
    L("| qid | dataset | gold | greedy | f1 | rule | human | note |")
    L("|---|---|---|---|---|---|---|---|")
    for r in compare(rows, final_col)["rows"]:
        L(f"| `{r['qid']}` | {r['dataset']} | {r['gold']} | {r['greedy_text']} | {r['_f1']:.2f} | {r['auto_label']} | {r[final_col]} | {r.get('review_note', r.get('note', ''))} |")
    L("")
    L(f"## Rows exactly on the F1 = {F1_THRESHOLD} boundary ({len(boundary)})")
    L("")
    L(f"A strict `>` threshold would turn {len(fix)} of them from wrong-but-accepted into correctly rejected "
      f"and would wrongly reject {len(brk)} that the human marked right.")
    L("")
    for r in boundary:
        L(f"- `{r['qid']}`: gold *{r['gold']}*, model *{r['greedy_text']}*, human {r[final_col]}")
    L("")
    L(f"## Gold-label issues flagged, not counted as rule errors ({len(gold_issues)})")
    L("")
    for r in gold_issues:
        L(f"- `{r['qid']}`: {r['question']} gold *{r['gold']}*, model *{r['greedy_text']}*. {r.get('review_note', '')}")
    L("")
    L("## Note text distribution in the submitted sheet")
    L("")
    for note, n in note_counts.most_common():
        L(f"- {n}: {note}")
    (out / "label_audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(out / "label_audit_disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "dataset", "gold", "greedy_text", "f1", "auto_label", "my_label", final_col, "review_note"])
        for r in rows:
            if int(r["auto_label"]) != int(r[final_col]) or int(r["my_label"]) != int(r[final_col]):
                w.writerow([r["qid"], r["dataset"], r["gold"], r["greedy_text"], f"{r['_f1']:.3f}",
                            r["auto_label"], r["my_label"], r[final_col], r.get("review_note", "")])
    print("\n".join(lines))
    print(f"\nwrote {out / 'label_audit_summary.md'} and {out / 'label_audit_disagreements.csv'}")


if __name__ == "__main__":
    main()
