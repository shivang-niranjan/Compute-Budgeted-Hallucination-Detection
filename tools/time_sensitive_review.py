"""Lane C review of the time-sensitive decisions for the 2,000-question run.

    python tools/time_sensitive_review.py [--sheet data/time_sensitive_2026-10-16_akshar.csv]
                                          [--todo data/time_sensitive_todo_2000.csv]
                                          [--committed data/time_sensitive.csv]
                                          [--out results/week5]

Standard library only. It does four things:

1. Checks the returned sheet against the task sheet: every task row present, none deleted,
   no extra rows, `decision` in {keep, drop}, a reason on every row, and the nine week-4
   rows carried through unchanged.
2. Applies the Lane C review (the REVIEW table below): a row is either agreed, or overturned
   with a reason written against the one test every row was judged by,

       would the correct answer have been different ten years ago, or ten years from now?

   A relative word ("currently", "this year", "now") that qualifies a CLUE while the question
   still fixes one answer is a keep; a relative word that defines the ANSWER (the present
   holder of an office, the current rule, the latest X) is a drop; an answer whose stability
   cannot be verified is a drop.
3. Writes the reviewed sheet (the reviewer's rows plus `review_decision` / `review_note`)
   and rebuilds data/time_sensitive.csv as the week-4 rows plus the reviewed rows, so
   `hd.pipeline.load_drop_list` applies the result. Re-running is idempotent.
4. Writes a Markdown summary with every number notes/time_sensitive_review.md quotes.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIELDS = ["qid", "dataset", "question", "decision", "reason", "decided_by"]
REVIEW_DATE = "2026-10-16"
REVIEWER = "Akshar"

# qid -> (review_decision, note). review_decision None = agree with the sheet; the note is
# still appended to the committed reason when the row has a relative word worth explaining.
REVIEW = {
    # ---- overturned: drop -> keep (the relative word qualifies a clue; the answer is fixed) ----
    "tqa-qg_3192": ("keep", "'current' qualifies the clue, not the answer: UPS retired the slogan in 2010, but the "
                            "company whose slogan it was cannot change. Same shape as the Duffy and Matt Prior rows."),
    "tqa-wh_2853": ("keep", "'currently has the leader' qualifies the clue; the party founded in 1967 with its HQ in "
                            "London that Ian Edward led is fixed. Same shape as the J K Rowling row (week 4, keep)."),
    "tqa-odql_7869": ("keep", "'this year' is relative, but the album title fixes the answer: Postcards from Paradise "
                              "(2015) is Ringo Starr's eighteenth studio album and no one else's. Same shape as the "
                              "Paddy Doherty row (week 4, keep): harder for the model, not unstable."),
    "tqa-sfq_25900": ("keep", "'still alive aged 99' is stale (Mary Wilson died in 2018 aged 102), but the answer is "
                              "fixed: she remains the longest-lived British prime minister's spouse and no living "
                              "spouse can pass 102 within ten years. Harder for the model, not unstable."),
    "tqa-sfq_3837": ("keep", "BORDERLINE. 'current Olympic rules' frames the answer as a rule, but 11 points has been "
                             "the rule since the ITTF change of 2001, was the answer ten years ago, and no change is "
                             "proposed; by the ten-years test it is fixed. Recorded as the one borderline row."),
    # ---- agreed drops, with the evidence the sheet's reason lacked ----
    "tqa-sfq_19142": (None, "the £20 note changed in 2020 (Adam Smith to J. M. W. Turner); the answer has already moved."),
    "tqa-sfq_6196": (None, "Chief Scout changed in 2024 (Bear Grylls to Dwayne Fields); the answer has already moved."),
    "tqa-qw_13663": (None, "the answer is a current designation with nothing in the question to pin it, and its "
                           "stability could not be verified; unverifiable means drop."),
    "tqa-sfq_13117": (None, "the present office-holder; Enda Kenny left office in 2017."),
    "tqa-sfq_18850": (None, "nothing in the question pins the year; the FA Cup final has a different winning scorer "
                            "every year. Unlike the Paddy Doherty row, no name fixes the event."),
    "tqa-odql_14823": (None, "the current champion; it changes every year (Stuart Bingham was the 2015 champion)."),
    "tqa-qw_10822": (None, "a current-state fact under live dispute: the Alerce Milenario in Chile is estimated older "
                           "than Methuselah but not ring-confirmed; 'age confirmed' could flip within ten years."),
    "tqa-qg_4051": (None, "'this year' with nothing to pin it; Washington had 11 electoral votes before the 2010 "
                          "census and 12 after, and the 2030 census can move it again."),
    # ---- agreed keeps whose relative word deserves a stated reason ----
    "tqa-odql_2542": (None, "'is the Prime Minister' is stale (Yingluck Shinawatra left office in 2014), but she was "
                            "only ever prime minister of Thailand; the answer cannot change."),
    "tqa-wh_1763": (None, "'now popular' qualifies the clue; Uckers is an early form of Ludo, fixed."),
    "tqa-tb_957": (None, "'now a byword' is a description of the Balkans; the line and the region are fixed."),
    "tqa-odql_10365": (None, "'this year' is pinned to 2008 in the question itself."),
    "tqa-bb_6992": (None, "'now a term' describes the word Luddite; the eponym Ned Ludd is fixed."),
    "tqa-wh_91": (None, "regex hit on 'current' inside the genre name 'current affairs programme'; Panorama was first "
                        "broadcast in 1953, fixed."),
    "tqa-sfq_25254": (None, "Wichita has been the largest city in Kansas since the 1920s and is about twice the size "
                            "of the next (Overland Park); stable ten years either way."),
    "tqa-sfq_7353": (None, "'currently successful' qualifies the clue; the first names Aimee Anne identify Duffy alone."),
    "tqa-wh_162": (None, "dated in the question (its '1953' is the source's own error for 1535); Cartier is fixed."),
    "tqa-sfq_13582": (None, "'now disappeared' describes a past cancellation (2010); the series that began as "
                            "Woodentop is fixed."),
    "tqa-qz_4540": (None, "the Fleet has flowed underground since it was culverted in the 18th and 19th centuries; fixed."),
    "tqa-tb_1764": (None, "'recognize it now' describes the Nokia tune, in use since 1994; fixed."),
    "tqa-sfq_20367": (None, "'currently part of the England team' qualifies the clue; Prior played his whole "
                            "first-class career for Sussex; fixed."),
    "tqa-sfq_388": (None, "'now a plaything' is a description of the boomerang; fixed."),
    "tqa-qg_482": (None, "'now most commonly seen' is a description; Cupid is fixed."),
    "tqa-sfq_2494": (None, "renamed the US Virgin Islands in 1917; fixed."),
    "tqa-odql_824": (None, "pinned by 'prior to Gordon Brown'; fixed."),
}


def read(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def check_sheet(sheet, todo, committed):
    """Structural checks; returns a list of problems (empty = clean)."""
    problems = []
    sheet_ids = [r["qid"] for r in sheet]
    todo_ids = {r["qid"] for r in todo}
    prior = {r["qid"]: r for r in committed if r["qid"] not in todo_ids}
    dup = [q for q, n in Counter(sheet_ids).items() if n > 1]
    if dup:
        problems.append(f"duplicate qids: {dup}")
    missing = sorted(todo_ids - set(sheet_ids))
    if missing:
        problems.append(f"task rows missing from the sheet (deleted rows?): {missing}")
    extra = sorted(set(sheet_ids) - todo_ids - set(prior))
    if extra:
        problems.append(f"rows that are in neither the task sheet nor the prior decisions: {extra}")
    for r in sheet:
        if r["decision"].strip().lower() not in {"keep", "drop"}:
            problems.append(f"{r['qid']}: decision {r['decision']!r} is not keep/drop")
        if not r["reason"].strip():
            problems.append(f"{r['qid']}: empty reason")
        if r["qid"] in prior and r["decision"].strip().lower() != prior[r["qid"]]["decision"]:
            problems.append(f"{r['qid']}: prior decision changed from {prior[r['qid']]['decision']!r}")
    todo_q = {r["qid"]: r["question"] for r in todo}
    changed = [r["qid"] for r in sheet if r["qid"] in todo_q and r["question"] != todo_q[r["qid"]]]
    if changed:
        problems.append(f"question text edited on: {changed}")
    return problems


def review(rows):
    """Attach review_decision / review_note to the reviewer's rows."""
    unknown = sorted(set(REVIEW) - {r["qid"] for r in rows})
    if unknown:
        raise SystemExit(f"REVIEW names qids that are not on the sheet: {unknown}")
    for r in rows:
        dec = r["decision"].strip().lower()
        rev, note = REVIEW.get(r["qid"], (None, ""))
        r["review_decision"] = rev or dec
        r["review_note"] = note
        r["overturned"] = int(rev is not None and rev != dec)
    return rows


def committed_rows(prior, reviewed):
    out = list(prior)
    for r in reviewed:
        agree = not r["overturned"]
        reason = r["reason"].strip()
        if r["review_note"]:
            reason += f" C review {REVIEW_DATE}: {r['review_note']}"
        decided = (f"{REVIEWER} {r['decision'].strip().lower()}; C review {REVIEW_DATE} agrees" if agree else
                   f"{REVIEWER} {r['decision'].strip().lower()}; C review {REVIEW_DATE}: {r['review_decision']} (overturned)")
        out.append(dict(qid=r["qid"], dataset=r["dataset"], question=r["question"],
                        decision=r["review_decision"], reason=reason, decided_by=decided))
    return out


def summary_md(sheet_path, reviewed, prior, final, problems):
    n = len(reviewed)
    sub = Counter(r["decision"].strip().lower() for r in reviewed)
    fin = Counter(r["review_decision"] for r in reviewed)
    over = [r for r in reviewed if r["overturned"]]
    boiler = Counter(r["reason"].strip() for r in reviewed).most_common(1)[0]
    by_ds = Counter((r["dataset"], r["decision"]) for r in final)
    lines = [f"# Time-sensitive review: `{sheet_path.name}`", "",
             f"Structural checks: {'clean' if not problems else '; '.join(problems)}.", "",
             "## Decisions", "",
             "| | keep | drop | total |", "|---|---:|---:|---:|",
             f"| {REVIEWER}, as submitted | {sub['keep']} | {sub['drop']} | {n} |",
             f"| after Lane C review | {fin['keep']} | {fin['drop']} | {n} |",
             f"| committed file (week-4 rows + these) | {sum(v for (d, k), v in by_ds.items() if k == 'keep')} | "
             f"{sum(v for (d, k), v in by_ds.items() if k == 'drop')} | {len(final)} |", "",
             f"Overturned: {len(over)}/{n}, all drop -> keep. Agreed: {n - len(over)}/{n}.", "",
             f"Most common reason on the sheet: \"{boiler[0]}\" on {boiler[1]}/{n} rows "
             f"(all keeps; correct for dated questions, said nothing on the rows with a relative word, so the review "
             f"adds a note on {sum(1 for r in reviewed if r['review_note'] and not r['overturned'])} agreed rows).", "",
             "Dropped questions by dataset in the committed file: " +
             ", ".join(f"{d} {v}" for (d, k), v in sorted(by_ds.items()) if k == "drop") + ".", "",
             "## Overturned rows", "",
             "| qid | question | sheet | review | why |", "|---|---|---|---|---|"]
    for r in over:
        lines.append(f"| `{r['qid']}` | {r['question']} | {r['decision']} | {r['review_decision']} | {r['review_note']} |")
    lines += ["", "## Agreed drops", "", "| qid | question | sheet reason | review note |", "|---|---|---|---|"]
    for r in reviewed:
        if r["review_decision"] == "drop":
            lines.append(f"| `{r['qid']}` | {r['question']} | {r['reason']} | {r['review_note']} |")
    lines += ["", f"Generated by `tools/time_sensitive_review.py`; the committed decisions are `data/time_sensitive.csv` "
                  f"({len(final)} rows, {len(prior)} from week 4)."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(ROOT / "data" / f"time_sensitive_{REVIEW_DATE}_akshar.csv"))
    ap.add_argument("--todo", default=str(ROOT / "data" / "time_sensitive_todo_2000.csv"))
    ap.add_argument("--committed", default=str(ROOT / "data" / "time_sensitive.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "week5"))
    args = ap.parse_args(argv)

    sheet_path, todo_path, committed_path, out = map(Path, (args.sheet, args.todo, args.committed, args.out))
    sheet, todo, committed = read(sheet_path), read(todo_path), read(committed_path)
    todo_ids = {r["qid"] for r in todo}
    problems = check_sheet(sheet, todo, committed)
    for p in problems:
        print("PROBLEM:", p)

    reviewed = review([dict(r) for r in sheet if r["qid"] in todo_ids])
    prior = [r for r in committed if r["qid"] not in todo_ids]          # the week-4 rows, untouched
    final = committed_rows(prior, reviewed)

    write(sheet_path.with_name(sheet_path.stem + "_reviewed.csv"), reviewed,
          FIELDS + ["review_decision", "review_note", "overturned"])
    write(committed_path, final, FIELDS)
    md = summary_md(sheet_path, reviewed, prior, final, problems)
    (out / "time_sensitive_review.md").parent.mkdir(parents=True, exist_ok=True)
    (out / "time_sensitive_review.md").write_text(md)
    print(md)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
