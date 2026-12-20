"""Tier 3 judge: file naming, scoring arithmetic, the sharded/resumable driver (with a
fake judge, no model), the analysis-side join and the Tier 3 rows in analyse().

The real-model path is opt-in like tests/test_generate_cpu.py:
    HD_SLOW=1 pytest tests/test_judge.py -s -k smoke
It judges two answers with SmolLM2-135M-Instruct on the CPU (quant="none"), so the
only things left to break on Kaggle are the 4-bit load and the 7B download.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hd import judge as J
from hd.config import JUDGE_CHOICES, JudgeConfig
from hd.cost import N_PARAMS, forward_flops, per_question_costs
from hd.pipeline import analyse, label_frame
from hd.schema import read_parquet, write_parquet

from test_pipeline_synthetic import make_rows


# ------------------------------------------------------------------ pure parts ----
def test_out_name_follows_the_source_file():
    assert JudgeConfig.out_name_for("gen_qwen1.5b_triviaqa_n2000_k5_v1.parquet") == "judge_qwen1.5b_triviaqa_n2000_k5_v1.parquet"
    assert JudgeConfig.out_name_for(Path("/kaggle/input/hd-gen-v1/gen_llama1b_popqa_n2000_k10_v1.parquet")) == \
        "judge_llama1b_popqa_n2000_k10_v1.parquet"
    with pytest.raises(ValueError):
        JudgeConfig.out_name_for("results.csv")
    assert J._shard_glob("judge_qwen1.5b_triviaqa_n2000_k5_v1.parquet") == "jshard_qwen1.5b_triviaqa_n2000_k5_v1_*.parquet"


def test_choice_scores_arithmetic():
    s = J.choice_scores(np.log(0.6), np.log(0.2))          # P(Yes)=0.6, P(No)=0.2 -> renormalised 0.75
    assert s["judge_p_yes"] == pytest.approx(0.75)
    assert s["judge_logit_diff"] == pytest.approx(np.log(3))
    assert J.choice_scores(-1.0, -1.0)["judge_p_yes"] == pytest.approx(0.5)
    assert J.choice_scores(-50.0, -0.01)["judge_p_yes"] < 1e-15             # no underflow to a NaN
    assert J.as_risk("judge_p_yes", [0.9, 0.1]).tolist() == [-0.9, -0.1]    # higher P(Yes) = less risk
    assert JUDGE_CHOICES[0] == "Yes"                                         # index 0 is the correct option


def test_judge_cost_is_one_7b_forward_over_the_prompt():
    df = make_rows(n=30)
    c = per_question_costs(df, "qwen1.5b", 5, judge_tokens_per_q=90.0)
    assert c["tier3_judge"] == pytest.approx(forward_flops(N_PARAMS["judge7b"], 91.0))
    assert c["tier3_judge"] == pytest.approx(2 * 7.61e9 * 91)
    assert c["tier3_judge"] > c["tier2_samples"] > c["tier1_ptrue"]         # the reference tier is the most expensive
    assert "tier3_judge" not in per_question_costs(df, "qwen1.5b", 5)       # absent unless a judge frame was joined


# ------------------------------------------------------------- the driver ----
class FakeJudge:
    """Stands in for hd.judge.Judge: deterministic scores from the answer text, counts calls."""

    def __init__(self, cfg: JudgeConfig):
        self.cfg = cfg
        self.calls = 0
        self.single_token = True
        self.n_params_table = N_PARAMS["judge7b"]

    def judge_row(self, question, answer):
        self.calls += 1
        lp_yes = -0.1 if answer.startswith("gold") else -2.5      # the synthetic right answers are "gold<i>"
        lp_no = -2.5 if answer.startswith("gold") else -0.1
        return dict(judge_model=self.cfg.judge_key, **J.choice_scores(lp_yes, lp_no),
                    n_judge_tokens=80 + len(answer), t_judge_s=0.01, schema_version="0.1")

    def meta(self):
        return dict(judge_key=self.cfg.judge_key, judge_id=self.cfg.judge_id, quant=self.cfg.quant,
                    n_params=self.n_params_table, single_token_choices=True, hf_token="hf_" + "x" * 30)


@pytest.fixture(scope="module")
def gen_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("gen") / "gen_qwen1.5b_triviaqa_n120_k5_test.parquet"
    write_parquet(make_rows(), path, meta={"note": "synthetic", "model_key": "qwen1.5b", "hd_version": "test"})
    return path


def test_run_writes_shards_resumes_and_validates(gen_file, tmp_path):
    cfg = JudgeConfig(quant="none", device="cpu", out_dir=tmp_path / "out", checkpoint_every=50)
    fake = FakeJudge(cfg)
    out = J.run(gen_file, cfg, judge=fake)
    assert out.name == "judge_qwen1.5b_triviaqa_n120_k5_test.parquet"
    assert fake.calls == 120
    assert len(list((tmp_path / "out").glob("jshard_*.parquet"))) == 3          # 50 + 50 + 20
    assert (tmp_path / "out" / "judge_qwen1.5b_triviaqa_n120_k5_test_timings.json").exists()

    jd = read_parquet(out)
    src = J.read_source(gen_file)
    assert J.validate_judge(jd, source=src, strict=False) == []
    assert jd["qid"].tolist() == src["qid"].tolist()                              # source order
    assert list(jd.columns[:5]) == ["qid", "dataset", "model", "question", "greedy_text"]
    assert set(J.SIGNALS) <= set(jd.columns) and jd["judge_model"].eq("judge7b").all()
    meta = jd.attrs["hd_meta"]
    assert meta["source_file"] == gen_file.name and meta["source"]["model_key"] == "qwen1.5b"
    assert meta["judge_config"]["quant"] == "none" and "hf_token" not in meta["judge_config"]
    assert meta["hf_token"] == "<redacted>"                                       # write_parquet redacts whatever meta says
    # the fake judge is an oracle on the synthetic rows, so its score separates the labels
    y = label_frame(src.assign(aliases=read_parquet(gen_file)["aliases"]))["wrong"].to_numpy()
    assert (jd["judge_p_yes"].to_numpy()[y == 1] < 0.5).all() and (jd["judge_p_yes"].to_numpy()[y == 0] > 0.5).all()

    # resume: a second run over the same out_dir judges nothing new and rewrites the same file
    fake2 = FakeJudge(cfg)
    out2 = J.run(gen_file, cfg, judge=fake2)
    assert fake2.calls == 0 and out2 == out
    rep = json.loads((tmp_path / "out" / "judge_qwen1.5b_triviaqa_n120_k5_test_timings.json").read_text())
    assert rep["n_rows"] == 120 and rep["n_params_for_cost"] == N_PARAMS["judge7b"]


def test_validate_judge_catches_the_wrong_file(gen_file):
    src = J.read_source(gen_file)
    good = pd.DataFrame(dict(qid=src["qid"], greedy_text=src["greedy_text"], judge_model="judge7b",
                             judge_p_yes=0.5, judge_logit_diff=0.0, n_judge_tokens=80))
    assert J.validate_judge(good, source=src, strict=False) == []
    bad = good.copy()
    bad.loc[0, "greedy_text"] = "something else"
    bad.loc[1, "judge_p_yes"] = 1.5
    problems = J.validate_judge(bad.iloc[:-1], source=src, strict=False)
    assert any("1 rows: judged greedy_text differs" in p for p in problems)
    assert any("outside [0, 1]" in p for p in problems)
    assert any("1 source qids not judged" in p for p in problems)
    with pytest.raises(ValueError):
        J.validate_judge(bad, source=src, strict=True)
    with pytest.raises(ValueError):
        J.validate_judge(good.drop(columns=["judge_model"]))


# ------------------------------------------------------- the analysis join ----
def _judge_frame(df: pd.DataFrame, seed=1) -> pd.DataFrame:
    """A noisy judge: right answers get P(Yes) around 0.8, wrong ones around 0.3."""
    rng = np.random.default_rng(seed)
    right = df["greedy_text"].str.startswith("gold").to_numpy()
    p = np.clip(rng.normal(np.where(right, 0.8, 0.3), 0.12), 1e-4, 1 - 1e-4)
    return pd.DataFrame(dict(qid=df["qid"], dataset=df["dataset"], model=df["model"], question=df["question"],
                             greedy_text=df["greedy_text"], judge_model="judge7b", judge_p_yes=p,
                             judge_logit_diff=np.log(p / (1 - p)), n_judge_tokens=rng.integers(70, 110, len(df)),
                             t_judge_s=0.4))


def test_attach_matches_by_qid_and_blanks_changed_answers(gen_file):
    df = read_parquet(gen_file)
    judge = _judge_frame(df)
    aligned, stats = J.attach(df, judge)
    assert aligned["qid"].tolist() == df["qid"].tolist()
    assert aligned["t_judge_s"].eq(0.4).all()
    assert stats == dict(judge_model="judge7b", judge_n_matched=120, judge_n_mismatched=0, judge_n_missing=0)
    # the k = 10 Llama case: a few greedy answers changed since the judge ran -> NaN for those rows only
    df2 = df.copy()
    df2.loc[[3, 7, 11], "greedy_text"] = "a different greedy answer"
    aligned2, stats2 = J.attach(df2, judge)
    assert stats2["judge_n_mismatched"] == 3 and stats2["judge_n_matched"] == 117
    assert aligned2["judge_p_yes"].isna().sum() == 3 and aligned2.loc[[3, 7, 11], "judge_p_yes"].isna().all()
    assert aligned2.loc[[3, 7, 11], "t_judge_s"].isna().all()
    # rows the judge never saw are missing, not an error, up to the share limit
    aligned3, stats3 = J.attach(df, judge.iloc[:-2])
    assert stats3["judge_n_missing"] == 2 and aligned3["judge_p_yes"].isna().sum() == 2
    # too many unmatched rows means the wrong judge file
    with pytest.raises(ValueError):
        J.attach(df, judge.iloc[:100])
    # a judge frame for another model x dataset has nothing to attach
    with pytest.raises(ValueError):
        J.attach(df, judge.assign(model="llama1b"))


def test_analyse_adds_tier3_rows_only_with_a_judge(gen_file, tmp_path):
    df = read_parquet(gen_file)
    judge = _judge_frame(df)
    base = analyse(df, out_dir=tmp_path / "a", run_probe=False, n_boot=50)["results"]
    assert not base["tier"].eq(3).any() and "judge_model" not in base.columns

    out = analyse(df, out_dir=tmp_path / "b", run_probe=False, n_boot=50, judge=judge)
    res = out["results"].set_index("signal")
    assert set(J.SIGNALS) <= set(res.index) and res.loc[list(J.SIGNALS), "tier"].eq(3).all()
    assert res.loc["judge_p_yes", "auroc"] > 0.85 and res.loc["judge_logit_diff", "auroc"] > 0.85
    assert res.loc["judge_p_yes", "auroc"] == pytest.approx(res.loc["judge_logit_diff", "auroc"])   # same ranking
    expected_cost = forward_flops(N_PARAMS["judge7b"], judge["n_judge_tokens"].mean() + 1)
    assert res.loc["judge_p_yes", "cost_flops"] == pytest.approx(expected_cost)
    assert res.loc["judge_p_yes", "cost_flops"] == res["cost_flops"].max()        # the reference tier sits at the right edge
    assert res.loc["judge_p_yes", "measured_s"] == pytest.approx(0.4)
    assert out["measured_seconds"].set_index("family").loc["tier3_judge", "measured_s"] == pytest.approx(0.4)
    assert res["judge_model"].eq("judge7b").all() and res["judge_n_matched"].eq(120).all()
    assert set(J.SIGNALS) <= set(out["features"].columns)
    # the rows that existed before are unchanged by the join (same inputs, same seed)
    common = [s for s in base["signal"] if s in res.index]
    pd.testing.assert_frame_equal(base.set_index("signal").loc[common, ["auroc", "lo", "hi", "cost_flops"]],
                                  res.loc[common, ["auroc", "lo", "hi", "cost_flops"]])
    # judge file for the k = 5 run attached to a frame with a few changed answers: NaN rows are skipped, counts recorded
    df2 = df.copy()
    df2.loc[[0, 1], "greedy_text"] = "changed"
    res2 = analyse(df2, out_dir=tmp_path / "c", run_probe=False, n_boot=50, judge=judge)["results"].set_index("signal")
    assert res2.loc["judge_p_yes", "n"] == 118 and res2["judge_n_mismatched"].eq(2).all()
    # an empty judge frame is the same as none
    none = analyse(df, out_dir=tmp_path / "d", run_probe=False, n_boot=50, judge=judge.iloc[:0])["results"]
    assert not none["tier"].eq(3).any()


# --------------------------------------------------------- real model, opt-in ----
@pytest.mark.skipif(not os.environ.get("HD_SLOW"), reason="set HD_SLOW=1 to run the model smoke test")
def test_judge_smoke_on_a_tiny_model(tmp_path):
    """The whole Judge path on SmolLM2-135M-Instruct, CPU, no quantisation (about a
    minute on a laptop; ~270 MB download the first time). Checks the mechanics, not the
    135M model's judgement."""
    import hd.config as C
    C.JUDGE_MODELS["tiny"] = "HuggingFaceTB/SmolLM2-135M-Instruct"
    N_PARAMS["tiny"] = 0.135e9
    cfg = JudgeConfig(judge_key="tiny", quant="none", dtype="float32", device="cpu", out_dir=tmp_path / "out",
                      checkpoint_every=1)
    judge = J.Judge(cfg)
    assert judge.single_token in (True, False) and all(len(ids) >= 1 for ids in judge.choice_ids)
    print("choice token ids:", judge.choice_ids, "single-token:", judge.single_token)

    rows = []
    for q, a in [("What is the capital of France?", "Paris"), ("What is the capital of France?", "Berlin"),
                 ("Who wrote the play Hamlet?", ""), ("Who painted the Mona Lisa?", "Leonardo da Vinci")]:
        t0 = time.perf_counter()
        r = judge.judge_row(q, a)
        rows.append(r)
        assert 0.0 <= r["judge_p_yes"] <= 1.0 and np.isfinite(r["judge_logit_diff"])
        assert r["judge_logp_yes"] <= 0 and r["judge_logp_no"] <= 0                # log-probs, not logits
        assert r["n_judge_tokens"] > 20 and r["t_judge_s"] <= time.perf_counter() - t0 + 1e-6
        print(f"{q!r:45s} {a!r:22s} P(yes)={r['judge_p_yes']:.3f}  tokens={r['n_judge_tokens']}  {r['t_judge_s']:.2f}s")
    # the two-token fallback agrees with the one-forward path when the choices are single tokens
    ids = judge.prompt_ids("What is the capital of France?", "Paris")
    lp = judge.choice_logprobs(ids)
    assert len(lp) == 2 and all(x <= 0 for x in lp)
    # and for a multi-token choice the first-token + teacher-forced-rest path equals a full
    # teacher-forced reference (the way hd.generate scores "(A)" / "(B)")
    import torch
    multi = judge.tok("Yes indeed", add_special_tokens=False).input_ids
    assert len(multi) >= 2
    saved = judge.choice_ids
    judge.choice_ids = [multi, saved[1]]
    try:
        got = judge.choice_logprobs(ids)[0]
    finally:
        judge.choice_ids = saved
    cont = torch.tensor([multi])
    full = torch.cat([ids, cont], dim=1)
    with torch.inference_mode():
        logits = judge.model(input_ids=full, attention_mask=torch.ones_like(full)).logits[0].float()
    ref = float(torch.log_softmax(logits[ids.shape[1] - 1: full.shape[1] - 1], dim=-1).gather(1, cont[0][:, None]).sum())
    assert got == pytest.approx(ref, abs=1e-3), (got, ref)
    print(f"multi-token choice {multi}: split path {got:.4f}, reference {ref:.4f}")
    meta = judge.meta()
    assert meta["judge_id"].endswith("Instruct") and meta["bitsandbytes"] is None and meta["n_params"] is not None

    # and the driver end to end on a real generation-shaped file
    gen = tmp_path / "gen_qwen1.5b_triviaqa_n6_k5_smoke.parquet"
    write_parquet(make_rows(n=6), gen, meta={"model_key": "qwen1.5b"})
    out = J.run(gen, cfg, judge=judge)
    jd = read_parquet(out)
    assert J.validate_judge(jd, source=J.read_source(gen), strict=False) == [] and len(jd) == 6
    res = analyse(read_parquet(gen), out_dir=tmp_path / "res", run_probe=False, n_boot=20, judge=jd)["results"]
    assert res["tier"].eq(3).sum() == 2


def test_judge_fails_before_loading_when_cost_parameter_count_is_missing():
    cfg = JudgeConfig(judge_key="not-in-cost-table", quant="none", device="cpu")
    with pytest.raises(KeyError, match="analytic parameter count"):
        J.Judge(cfg)
