"""30 hand-made label cases. If you change labels.py, every one of these must
still pass; if you disagree with a case, change DECISIONS.md first."""
import pytest

from hd.labels import (clean_answer, contains_alias, exact_match, is_correct, lexical_cluster_ids,
                       max_f1, normalize, token_f1)

# (prediction, gold aliases, expected label) -------------------------------
CASES = [
    # exact and near-exact
    ("Paris", ["Paris"], True),
    ("paris", ["Paris"], True),                                   # case
    ("Paris.", ["Paris"], True),                                  # punctuation
    ("The Beatles", ["Beatles"], True),                           # article
    ("Beatles", ["The Beatles"], True),
    ("  Roald Amundsen ", ["Roald Amundsen", "Amundsen"], True),  # whitespace
    ("Amundsen", ["Roald Amundsen", "Amundsen"], True),           # alias hit
    ("Roald Amundsen", ["Amundsen"], True),                       # F1 = 0.667
    # partial overlap around the 0.5 boundary
    ("1998", ["1 October 1998"], True),                           # F1 = 0.5 exactly -> correct (boundary inclusive)
    ("October 1998", ["1 October 1998"], True),                   # F1 = 0.8
    ("Paris, France", ["Paris"], True),                           # F1 = 0.667
    ("New York City", ["New York"], True),                        # F1 = 0.8
    ("George Washington Carver", ["George Washington"], True),    # F1 = 0.8 (a known F1 weakness; audited in week 4)
    ("Washington", ["George Washington"], True),                  # F1 = 0.667
    # wrong
    ("Rome", ["Paris"], False),
    ("Robert Falcon Scott", ["Roald Amundsen"], False),
    ("", ["Paris"], False),                                       # empty answer is wrong
    ("I don't know", ["Paris"], False),
    ("The capital of France is Paris", ["Paris"], False),         # verbose: F1 = 0.333 -> wrong (prompt forbids sentences)
    ("Paris or Rome", ["Paris"], True),                           # F1 = 0.5 -> correct; hedging slips through, noted in limitations
    ("1997", ["1998"], False),
    ("Mount Everest", ["K2"], False),
    # numbers and formatting
    ("42", ["42"], True),
    ("forty-two", ["42"], False),                                 # no number-word mapping, by decision
    ("$5 million", ["5 million"], True),                          # "$" is punctuation
    ("U.S.A.", ["USA"], True),                                    # dots removed -> "usa"
    # multiple aliases, best one wins
    ("Bombay", ["Mumbai", "Bombay"], True),
    ("Mumbai (Bombay)", ["Mumbai"], True),                        # F1 = 0.667
    ("Bill Clinton", ["William Jefferson Clinton", "Bill Clinton"], True),
    ("Clinton", ["William Jefferson Clinton"], True),             # F1 = 0.5 (1/1 precision, 1/3 recall) -> boundary -> correct
]


@pytest.mark.parametrize("pred,golds,expected", CASES)
def test_is_correct(pred, golds, expected):
    assert is_correct(pred, golds) is expected, f"F1={max_f1(pred, golds):.3f}"


def test_case_count():
    assert len(CASES) == 30


# week-4 audit (data/label_audit_2026-10-14_reviewed.csv) -------------------
# Real rows from the Qwen 200-question files. The first three were relabelled
# by hand in the audit and the rule turned out to be RIGHT; they stay as
# regression cases so nobody "fixes" article stripping or alias matching.
AUDIT_CASES = [
    ("The groat", ["Groat", "Groat (disambiguation)"], True),                        # article; tqa-dpql_786
    ("the Straits of Florida", ["Florida Straits", "Straits of Florida"], True),      # alias; tqa-qw_14505
    ("New York City", ["Houston", "Houston, Texas", "Space City", "H-Town"], False),  # F1 0.4 via "city"; pop-3946349
]


@pytest.mark.parametrize("pred,golds,expected", AUDIT_CASES)
def test_audit_regressions(pred, golds, expected):
    assert is_correct(pred, golds) is expected, f"F1={max_f1(pred, golds):.3f}"


# The rule's three genuine errors in the audit, all one pattern: a two-token
# wrong answer sharing its generic head noun with a two-token gold lands on
# F1 = 0.5 exactly and the inclusive boundary accepts it. DECISIONS.md
# (2026-10-14) keeps the rule for comparability and reports the rate, so the
# desired label is asserted here as a STRICT xfail: the suite stays green while
# the rule is frozen, and if anyone changes the rule so these pass, the XPASS
# fails the suite until DECISIONS.md is updated too.
KNOWN_FALSE_POSITIVES = [
    ("Loch Lomond", ["LOCH NESS", "Lochness", "Loch Nis"]),      # tqa-odql_3651
    ("Dingley Street", ["Hope Street", "Hope St"]),              # tqa-sfq_20388
    ("Saint Cyriacus", ["SAINT CRISPIN", "St Crispin", "Crispin"]),  # tqa-sfq_11506
]


@pytest.mark.parametrize("pred,golds", KNOWN_FALSE_POSITIVES)
def test_known_false_positives_sit_on_the_boundary(pred, golds):
    assert max_f1(pred, golds) == pytest.approx(0.5)


@pytest.mark.parametrize("pred,golds", [
    pytest.param(p, g, marks=pytest.mark.xfail(strict=True, reason="known FP under the frozen F1 >= 0.5 rule; DECISIONS.md 2026-10-14"))
    for p, g in KNOWN_FALSE_POSITIVES
])
def test_known_false_positives_desired_label(pred, golds):
    assert is_correct(pred, golds) is False


# normalisation -------------------------------------------------------------
@pytest.mark.parametrize("raw,norm", [
    ("The Beatles.", "beatles"),
    ("  An   Apple ", "apple"),
    ("U.S.A.", "usa"),
    ("Jean-Paul Sartre", "jeanpaul sartre"),   # hyphen is punctuation -> joined; consistent on both sides
    ("", ""),
])
def test_normalize(raw, norm):
    assert normalize(raw) == norm


def test_f1_symmetric_and_bounded():
    assert token_f1("a b c", "b c d") == pytest.approx(token_f1("b c d", "a b c"))
    assert 0.0 <= token_f1("x y", "y z w") <= 1.0
    assert token_f1("", "") == 1.0
    assert token_f1("", "x") == 0.0


def test_boundary_value_is_half():
    assert max_f1("1998", ["1 October 1998"]) == pytest.approx(0.5)


# cleaning of raw generations ------------------------------------------------
@pytest.mark.parametrize("raw,clean", [
    ("Paris", "Paris"),
    ("Paris.\nThe capital of France is Paris.", "Paris"),          # first line only
    ("Answer: Paris", "Paris"),
    ("The answer is Paris.", "Paris"),
    ('"Roald Amundsen"', "Roald Amundsen"),
    ("\n\n  Amundsen \n", "Amundsen"),
    ("", ""),
    (None, ""),
])
def test_clean_answer(raw, clean):
    assert clean_answer(raw) == clean


# helpers used by Tier 2 -----------------------------------------------------
def test_exact_and_contains():
    assert exact_match("the beatles", ["Beatles"])
    assert contains_alias("It was Paris, France", ["Paris"])
    assert not contains_alias("Parisian", ["Paris"])


def test_lexical_clusters():
    assert lexical_cluster_ids(["Paris", "paris.", "Rome", "The Paris"]) == [0, 0, 1, 0]


# week-7 blind audit (data/label_audit_2026-11-02_akshar_reviewed.csv) ------
# Real rows from the 2,000-question k = 5 files, reviewed 4 Nov 2026
# (notes/label_audit_2000.md). Eight genuine rule errors, both directions,
# four mechanisms. Same convention as above: desired label as a STRICT xfail
# while the rule stays frozen (DECISIONS.md 2026-11-04).
WEEK7_FALSE_POSITIVES = [
    ("Liverpool Street", ["Hope Street", "Hope St"]),                             # tqa-sfq_20388 (Llama); boundary head noun
    ("The Rocky Mountains", ["Alaska Range", "Alaskan mountains"]),                # tqa-qw_299; boundary head noun via alias
    ("Film", ["science fiction film", "sci-fi film", "scifi film", "scifi"]),      # pop-1643922; head noun above the boundary
    ("Film", ["heist film", "heist movie", "heist", "caper film"]),                # pop-540360
    ("Black", ["BROWN", "Orangeish black", "Black oranges", "Light brown"]),       # tqa-odql_14555; noisy alias list
]
WEEK7_FALSE_NEGATIVES = [
    ("A stitch in time saves nine", ["Nine", "9"]),                               # tqa-qg_2206; verbose correct
    ("Two supercontinents", ["Continents", "Continant", "Seven Continents"]),      # tqa-jp_1350; more specific hypernym
    ("Colombian", ["COLOMBIA", "Republic of Colombia", "Colombiá"]),               # tqa-odql_5184; morphology
]


@pytest.mark.parametrize("pred,golds", WEEK7_FALSE_POSITIVES)
def test_week7_false_positives_are_accepted_by_the_frozen_rule(pred, golds):
    """Documents the current behaviour; the desired label is the xfail below."""
    assert is_correct(pred, golds) is True


@pytest.mark.parametrize("pred,golds", WEEK7_FALSE_NEGATIVES)
def test_week7_false_negatives_are_rejected_by_the_frozen_rule(pred, golds):
    assert is_correct(pred, golds) is False


@pytest.mark.parametrize("pred,golds,desired", [
    pytest.param(p, g, False, marks=pytest.mark.xfail(strict=True, reason="known FP under the frozen F1 >= 0.5 rule; DECISIONS.md 2026-11-04"))
    for p, g in WEEK7_FALSE_POSITIVES
] + [
    pytest.param(p, g, True, marks=pytest.mark.xfail(strict=True, reason="known FN under the frozen F1 >= 0.5 rule; DECISIONS.md 2026-11-04"))
    for p, g in WEEK7_FALSE_NEGATIVES
])
def test_week7_known_errors_desired_label(pred, golds, desired):
    assert is_correct(pred, golds) is desired
