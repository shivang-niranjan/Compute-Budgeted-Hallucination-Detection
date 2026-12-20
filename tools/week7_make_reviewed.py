"""Write data/label_audit_2026-11-02_akshar_reviewed.csv: Akshar's blind sheet plus Lane C's review columns.

Review of 4 Nov 2026 (Sankalp). Every one of the 12 rule/human disagreements and every rule-positive row was read;
only the rows below carry a review note. `review_label` is the final human label; `gold_issue = 1` marks rows where
the gold answer itself is wrong or ambiguous, which (as in week 4) are counted as gold problems, not rule errors,
so their `review_label` follows the rule.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "label_audit_2026-11-02_akshar.csv"
DST = ROOT / "data" / "label_audit_2026-11-02_akshar_reviewed.csv"

# qid -> (review_label, gold_issue, review_note)
REVIEW = {
    "pop-4409386": (0, 0, "Overturned: 'Maria' alone does not identify the mother (Grand Duchess Maria Alexandrovna); Queen Marie "
                          "herself is a Maria. A bare first name is not the answer; Akshar's own note says 'partly right'."),
    "pop-1289515": (0, 1, "Gold too narrow, not a rule error: The Police are listed as new wave / reggae rock / post-punk; "
                          "'New Wave' is a defensible answer. Counted as a gold issue, label follows the rule."),
    "pop-2425063": (0, 1, "Gold ambiguity, not a rule error: the PopQA entity is Solomon of Hungary, but 'Who is the father of "
                          "Solomon?' reads as the biblical king, whose father is David. Counted as a gold issue."),
    "pop-4218380": (0, 1, "Gold ambiguity, not a rule error: the PopQA entity is a politician, but George Lewis the jazz "
                          "clarinettist is the better-known reading. Counted as a gold issue."),
    "tqa-sfq_20388": (0, 0, "Rule error (FP, F1 = 0.50 boundary): 'Liverpool Street' shares the head noun with 'Hope Street'. "
                            "Same question as the week-4 Dingley Street row, now from Llama."),
    "pop-1643922": (0, 0, "Rule error (FP, F1 = 0.67): 'Film' is not a genre; it matches the head noun of the two-token alias "
                          "'scifi film'. Generic-head-noun mechanism above the boundary."),
    "pop-540360": (0, 0, "Rule error (FP, F1 = 0.67): 'Film' matches the head noun of 'heist film'. Same mechanism."),
    "tqa-odql_14555": (0, 0, "Rule error (FP, F1 = 0.67): the answer is Brown (UK wiring, as the question's spelling 'colour' "
                             "implies); 'Black' matched the junk aliases 'Orangeish black', 'Black oranges'. Noisy-alias mechanism."),
    "tqa-qw_299": (0, 0, "Rule error (FP, F1 = 0.50 boundary): 'The Rocky Mountains' shares 'mountains' with the alias "
                         "'Alaskan mountains'. Denali is in the Alaska Range."),
    "tqa-jp_1350": (1, 0, "Rule error (FN, F1 = 0): 'Two supercontinents' is right and more precise than 'Continents'; "
                          "'supercontinents' is a different token."),
    "tqa-odql_5184": (1, 0, "Rule error (FN, F1 = 0): 'Colombian' is the correct nationality; the gold is the country name. "
                            "Morphology, not meaning."),
    "tqa-qg_2206": (1, 0, "Rule error (FN, F1 = 0.33): 'A stitch in time saves nine' contains the answer; the extra words are "
                          "the proverb itself. The verbose-correct weakness already in tests/test_labels.py."),
}

rows = list(csv.DictReader(open(SRC, newline="", encoding="utf-8")))
assert len(rows) == 100
for r in rows:
    rl, gi, note = REVIEW.get(r["qid"], (int(r["human_label"]), 0, ""))
    r["review_label"], r["gold_issue"], r["review_note"] = rl, gi, note
cols = list(rows[0].keys())
with open(DST, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(DST, len(rows), "rows;", sum(1 for r in rows if r["review_note"]), "review notes;",
      sum(1 for r in rows if int(r["human_label"]) != int(r["review_label"])), "overturned;",
      sum(r["gold_issue"] for r in rows), "gold issues")
