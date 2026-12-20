"""Question-text cleaning (hd.data.clean_question) and the committed data/ CSVs.

No network: the loaders themselves are exercised by tools/question_text_census.py.
"""
from pathlib import Path

import pandas as pd
import pytest

from hd.data import clean_question
from hd.pipeline import load_drop_list

ROOT = Path(__file__).resolve().parents[1]


# ---- clean_question: the TriviaQA CSV-quoting artefact ------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    # the artefact: wrapped in double quotes, inner quotes doubled (126/2,000 seeded TriviaQA rows)
    ('"Who wrote the opera ""Gloriana"" for the coronation of Queen Elizabeth II?"',
     'Who wrote the opera "Gloriana" for the coronation of Queen Elizabeth II?'),
    ('"What play is about ""star-crossed lovers""?"', 'What play is about "star-crossed lovers"?'),
    ('"In what sport would one ""bully off""?"', 'In what sport would one "bully off"?'),   # audited row tqa-qw_949
    # whitespace runs collapse (one PopQA row, one TriviaQA row)
    ("What is Mariángel  Carolina Ruiz Diaz's occupation?", "What is Mariángel Carolina Ruiz Diaz's occupation?"),
    ("  Who painted the Mona Lisa?  ", "Who painted the Mona Lisa?"),
])
def test_clean_question_fixes_artefacts(raw, expected):
    assert clean_question(raw) == expected


@pytest.mark.parametrize("untouched", [
    # a legitimate quoted title at the start (15 such rows): single quotes, not wrapped
    "'Captain Yossarian' is the central character of which 20th century novel?",
    # wrapped in double quotes but NO doubled inner quote: not the artefact, leave it
    '"Danny Boy" is sung to which traditional tune?',
    # source typos with one stray quote: not ours to fix
    'Which king of the UK had the nickname The Uncle of Europe"?',
    # curly apostrophes are real text
    "Who designed St Paul’s Cathedral in London?",
    # PopQA style, no quotes at all
    "In what city was Doug Gwosdz born?",
])
def test_clean_question_leaves_real_text_alone(untouched):
    assert clean_question(untouched) == untouched


def test_clean_question_is_idempotent():
    raw = '"Who wrote ""Gloriana""?"'
    once = clean_question(raw)
    assert clean_question(once) == once


# ---- committed CSVs under data/ must parse with pandas, not only with csv.DictReader ---------------

def test_time_sensitive_csv_parses_and_has_the_audit_decisions():
    path = ROOT / "data" / "time_sensitive.csv"
    df = pd.read_csv(path)   # raises on an unquoted comma inside a field
    assert list(df.columns) == ["qid", "dataset", "question", "decision", "reason", "decided_by"]
    assert set(df["decision"]) <= {"keep", "drop"}
    assert df["qid"].is_unique
    assert (df["reason"].str.len() > 20).all(), "every row needs its own reason, not a boilerplate line"
    assert load_drop_list(path) == set(df.loc[df["decision"] == "drop", "qid"])
    assert "tqa-jp_3697" in load_drop_list(path)


def test_reviewed_audit_sheet_parses_with_the_expected_columns():
    df = pd.read_csv(ROOT / "data" / "label_audit_2026-10-14_reviewed.csv")
    assert len(df) == 100
    for col in ["qid", "dataset", "f1", "auto_label", "my_label", "review_label", "gold_issue", "review_note"]:
        assert col in df.columns, col
    assert df["dataset"].value_counts().to_dict() == {"triviaqa": 50, "popqa": 50}
    # the headline numbers of notes/label_audit.md, pinned
    assert int((df["auto_label"] != df["review_label"]).sum()) == 3
    assert int((df["auto_label"] != df["my_label"]).sum()) == 6


def test_lane_a_corrected_sheet_agrees_with_the_review_on_every_row():
    """15 Oct 2026: Lane A re-submitted the audit after the review. The audit is closed only because the two
    sheets now hold the same label on all 100 rows; this test keeps that true if either file is touched."""
    reviewed = pd.read_csv(ROOT / "data" / "label_audit_2026-10-14_reviewed.csv").set_index("qid")
    corrected = pd.read_csv(ROOT / "data" / "label_audit_2026-10-15_shivang_corrected.csv").set_index("qid")
    assert list(corrected.index) == list(reviewed.index)
    assert (corrected["my_label"] == reviewed["review_label"]).all()
    assert int((corrected["auto_label"] != corrected["my_label"]).sum()) == 3
    assert set(corrected.index[corrected["auto_label"] != corrected["my_label"]]) == {
        "tqa-odql_3651", "tqa-sfq_20388", "tqa-sfq_11506"}


def test_lane_a_corrected_time_sensitive_list_is_the_committed_keeps():
    """He recorded the agreed drop by deleting the row; the committed file must still carry it as `drop`.
    Since 16 Oct the file also holds the 69 week-5 rows (decided by Akshar), so compare the week-4 rows only."""
    committed = pd.read_csv(ROOT / "data" / "time_sensitive.csv").set_index("qid")
    week4 = committed[~committed["decided_by"].str.startswith("Akshar")]
    corrected = pd.read_csv(ROOT / "data" / "time_sensitive_2026-10-15_shivang_corrected.csv").set_index("qid")
    assert len(week4) == 9
    assert (corrected["decision"] == "keep").all()
    assert set(corrected.index) == set(week4.index[week4["decision"] == "keep"])
    assert set(week4.index) - set(corrected.index) == {"tqa-jp_3697"}
    assert week4.loc["tqa-jp_3697", "decision"] == "drop"


def test_akshar_time_sensitive_sheet_covers_the_task_sheet_without_deleting_rows():
    """16 Oct 2026: Akshar returned the 69-row task sheet appended to the week-4 file. The convention
    'a drop is a drop row, never a deleted row' held: every task qid is present and the week-4 rows are unchanged."""
    sheet = pd.read_csv(ROOT / "data" / "time_sensitive_2026-10-16_akshar.csv")
    todo = pd.read_csv(ROOT / "data" / "time_sensitive_todo_2000.csv")
    assert set(todo["qid"]) <= set(sheet["qid"])
    assert sheet["qid"].is_unique
    his = sheet[sheet["decided_by"] == "Akshar"]
    assert len(his) == 69 and set(his["qid"]) == set(todo["qid"])
    assert set(his["decision"]) == {"keep", "drop"} and his["reason"].notna().all()
    assert his["decision"].value_counts().to_dict() == {"keep": 56, "drop": 13}


def test_committed_time_sensitive_decisions_are_the_reviewed_akshar_sheet_plus_week_4():
    """The committed file is rebuilt by tools/time_sensitive_review.py: 9 week-4 rows + 69 reviewed rows.
    Five of his drops were overturned to keep (the relative word qualified a clue, the answer is fixed)."""
    committed = pd.read_csv(ROOT / "data" / "time_sensitive.csv").set_index("qid")
    reviewed = pd.read_csv(ROOT / "data" / "time_sensitive_2026-10-16_akshar_reviewed.csv").set_index("qid")
    assert len(committed) == 78 and len(reviewed) == 69
    assert (committed.loc[reviewed.index, "decision"] == reviewed["review_decision"]).all()
    assert set(reviewed.index[reviewed["overturned"] == 1]) == {
        "tqa-qg_3192", "tqa-wh_2853", "tqa-odql_7869", "tqa-sfq_25900", "tqa-sfq_3837"}
    assert (reviewed.loc[reviewed["overturned"] == 1, "review_decision"] == "keep").all()
    drops = load_drop_list(ROOT / "data" / "time_sensitive.csv")
    assert drops == {"tqa-jp_3697", "tqa-sfq_19142", "tqa-sfq_6196", "tqa-qw_13663", "tqa-sfq_13117",
                     "tqa-sfq_18850", "tqa-odql_14823", "tqa-qw_10822", "tqa-qg_4051"}
    assert committed.loc[list(drops), "dataset"].eq("triviaqa").all(), "no PopQA question was dropped"


RESULTS = ROOT / "results"


def test_lane_b_pilot_results_are_internally_consistent_and_match_the_filed_sweep():
    """16 Oct 2026: Lane B's Colab run on the two 200-row Qwen pilot files (hd 0.2.0) is filed verbatim under
    results/week4/lane_b_pilot and reproduced locally to 6 decimals (REPRODUCTION.md there). This pins the
    shape of what was filed: 17 signals per file with sane intervals, 9 sweep cells per file, the 0.2.0
    headline probe rows equal to the deepest-layer sweep rows, and the drop list applied once on TriviaQA."""
    folder = RESULTS / "week4" / "lane_b_pilot"
    deepest = {"qwen1.5b": 28}
    for dataset, n_expected, n_dropped in (("triviaqa", 199, 1), ("popqa", 200, 0)):
        res = pd.read_csv(folder / f"qwen1.5b_{dataset}_results.csv").set_index("signal")
        acc = pd.read_csv(folder / f"qwen1.5b_{dataset}_accuracy.csv").iloc[0]
        sweep = pd.read_csv(folder / f"layer_sweep_qwen1.5b_{dataset}.csv")
        assert len(res) == 17 and res["n"].eq(n_expected).all()
        assert int(acc["n"]) == n_expected and int(acc["n_dropped_time_sensitive"]) == n_dropped
        assert (res["lo"] <= res["auroc"]).all() and (res["auroc"] <= res["hi"]).all()
        assert res["auroc"].between(0.5, 1.0).all(), "a signal below chance means a flipped RISK_SIGN"
        assert len(sweep) == 9 and set(sweep["which"]) == {"tbg", "mean", "slt"} and set(sweep["layer"]) == {14, 21, 28}
        deep = sweep[sweep["layer"] == deepest["qwen1.5b"]].set_index("which")["auroc"]
        for which in ("tbg", "mean", "slt"):                       # 0.2.0 reported the deepest layer as the headline
            assert abs(res.loc[f"probe_{which}", "auroc"] - deep[which]) < 1e-9
        # the pilot's best cell sits at the middle layer, the same layer the 2,000-row sweep chose (Section 7)
        assert int(sweep.sort_values("auroc", ascending=False).iloc[0]["layer"]) == 14


def test_lane_c_2000_row_sweep_backs_the_recorded_probe_decision():
    """DECISIONS.md Section 7 (16 Oct 2026): headline probe = middle saved layer (PROBE_LAYER_POS = 0) at the SLT
    position, because the paired-bootstrap difference against the pre-registered deepest/TBG cell excludes zero on
    all four 2,000-row files. Keep the recorded evidence and the config constant in step."""
    from hd import config
    sweep = pd.read_csv(RESULTS / "week5" / "lane_c_check" / "probe_layer_sweep.csv")
    paired = pd.read_csv(RESULTS / "week5" / "lane_c_check" / "probe_paired_diff.csv")
    assert config.PROBE_LAYER_POS == 0 and config.PROBE_WHICH == "slt"
    assert len(sweep) == 36 and sweep["n"].ge(1991).all()
    chosen = paired[(paired["candidate"] == "slt@layer_pos0") & (paired["vs"] == "tbg@layer_pos-1")]
    assert len(chosen) == 4 and chosen["excludes_zero"].all() and (chosen["lo"] > 0).all()
    for (_, _), part in sweep.groupby(["model", "dataset"]):      # TBG is the worst position at every layer, every file
        by_layer = part.pivot(index="layer", columns="which", values="auroc")
        assert (by_layer["tbg"] <= by_layer[["mean", "slt"]].min(axis=1)).all()



def test_week7_blind_audit_sheet_pins_the_reviewed_numbers():
    """4 Nov 2026: Akshar's blind audit of the 2,000-row files, reviewed (notes/label_audit_2000.md).
    The sheet is blind, so the rule's verdict is recomputed here rather than read from a column."""
    from hd.labels import is_correct
    df = pd.read_csv(ROOT / "data" / "label_audit_2026-11-02_akshar_reviewed.csv")
    assert len(df) == 100
    for col in ["qid", "dataset", "model", "aliases", "greedy_text", "human_label", "review_label", "gold_issue", "review_note"]:
        assert col in df.columns, col
    assert df.groupby(["model", "dataset"]).size().eq(25).all()
    auto = df.apply(lambda r: int(is_correct(str(r["greedy_text"]), [a.strip() for a in str(r["aliases"]).split("|") if a.strip()])), axis=1)
    assert int((auto != df["human_label"]).sum()) == 12          # as submitted
    assert int((auto != df["review_label"]).sum()) == 8          # after review: 5 FP, 3 FN
    assert int(((auto == 1) & (df["review_label"] == 0)).sum()) == 5
    assert int(((auto == 0) & (df["review_label"] == 1)).sum()) == 3
    assert int(df["gold_issue"].sum()) == 3
    assert int((df["human_label"] != df["review_label"]).sum()) == 4
