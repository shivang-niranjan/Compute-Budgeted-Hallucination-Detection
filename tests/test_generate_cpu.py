"""CPU smoke test of the whole Lane A path on a 135M instruct model.

Opt-in because it downloads ~270 MB:  HD_SLOW=1 pytest tests/test_generate_cpu.py -s
Runs in about a minute on a laptop. If this passes, the only things left to
break on Kaggle are the GPU, the HF licence for Llama and the dataset download.
"""
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("HD_SLOW"), reason="set HD_SLOW=1 to run the model smoke test")

QUESTIONS = pd.DataFrame([
    dict(qid="t1", dataset="triviaqa", question="What is the capital of France?", gold="Paris", aliases=["Paris"],
         popularity=np.nan, maybe_time_sensitive=False),
    dict(qid="t2", dataset="triviaqa", question="Who wrote the play Hamlet?", gold="William Shakespeare",
         aliases=["William Shakespeare", "Shakespeare"], popularity=np.nan, maybe_time_sensitive=False),
    dict(qid="t3", dataset="triviaqa", question="Who was the first person to reach the South Pole?",
         gold="Roald Amundsen", aliases=["Roald Amundsen", "Amundsen"], popularity=np.nan, maybe_time_sensitive=False),
])


def test_generate_smoke(monkeypatch):
    import torch
    import hd.config as C
    from hd import generate as G
    from hd.pipeline import analyse
    from hd.schema import read_parquet, unpack_hidden, validate

    C.MODELS["tiny"] = "HuggingFaceTB/SmolLM2-135M-Instruct"
    monkeypatch.setattr(G, "load_questions", lambda dataset, n, seed: QUESTIONS.head(n))

    out_dir = Path(tempfile.mkdtemp()) / "out"
    cfg = C.RunConfig(model_key="tiny", dataset="triviaqa", n_questions=2, n_samples=3, device="cpu",
                      dtype="float32", checkpoint_every=1, out_dir=out_dir, max_new_tokens=12, tag="smoke")
    gen = G.Generator(cfg)
    path = G.run(cfg, gen)
    df = read_parquet(path)

    assert validate(df, strict=False) == []
    assert len(df) == 2 and df["samples_text"].map(len).eq(3).all()
    assert unpack_hidden(df, "tbg").shape == (2, len(gen.layers), gen.hidden_dim)
    for _, r in df.iterrows():
        assert len(r["greedy_logprobs"]) == len(r["greedy_token_ids"]) == len(r["greedy_entropies"])
        assert r["n_greedy_tokens"] <= len(r["greedy_logprobs"])
        assert all(lp <= 0 for lp in r["greedy_logprobs"])            # log-probs, not logits
        assert 0.0 <= r["p_true"] <= 1.0
        for lp, n, eos in zip(r["samples_logprobs"], r["samples_n_tokens"], r["samples_ended_with_eos"]):
            assert len(lp) == n + (1 if eos else 0)
    assert "few_shot" in df.attrs["hd_meta"] and df.attrs["hd_meta"]["model_id"].endswith("Instruct")

    # resume: asking for one more question generates exactly one new row
    cfg2 = C.RunConfig(**{**cfg.__dict__, "n_questions": 3})
    df2 = read_parquet(G.run(cfg2, gen))
    assert df2["qid"].tolist() == ["t1", "t2", "t3"]

    # and Lane B's pipeline accepts the real file (too few rows for a probe; that is fine)
    out = analyse(df2, out_dir=out_dir / "results", run_probe=False, n_boot=20)
    assert {"mean_logprob", "p_true", "agreement", "naive_entropy"} <= set(out["results"]["signal"])
