from pathlib import Path
import pandas as pd
R = str(Path(__file__).resolve().parents[2] / "results/week6") + "/"
mine = pd.read_csv(R + "lane_c_0.3.0/all_results.csv")
hers = pd.read_csv(R + "lane_b_k10_29oct/all_results.csv")

def fmt(r):
    return f"{r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}]"

rows = []
for (m, d), g in mine[mine.k == 5].groupby(["model", "dataset"]):
    g = g.set_index("signal")
    h = hers[(hers.model == m) & (hers.dataset == d)].set_index("signal")
    free = g[(g.tier == 1) & ~g.index.str.startswith(("probe", "p_true"))]
    b1 = free.auroc.idxmax()
    cheap = g.loc[["agreement", "n_distinct", "lexical_entropy", "naive_entropy"]]
    b2 = cheap.auroc.idxmax()
    acc = pd.read_csv(R + f"lane_c_0.3.0/{m}_{d}_k5_accuracy.csv").iloc[0]
    rows.append({
        "file": f"{m} / {d}", "n (k=5)": int(acc.n), "accuracy": f"{acc.accuracy:.1%}",
        "best free Tier 1 (k=5)": f"{b1} {fmt(g.loc[b1])}",
        "P(True) (k=5)": fmt(g.loc["p_true"]),
        "probe middle/SLT, nested CV (k=5)": fmt(g.loc["probe_slt"]),
        "best cheap 5-sample Tier 2 (k=5)": f"{b2} {fmt(g.loc[b2])}",
        "semantic entropy, NLI (her run, k=10)": fmt(h.loc["semantic_entropy"]),
        "discrete SE (her run, k=10)": fmt(h.loc["discrete_semantic_entropy"]),
        "Tier 0 question-only (her run, k=10)": fmt(h.loc["tier0_prob"]),
        "SE vs best free": ("above" if h.loc["semantic_entropy"].lo > g.loc[b1].hi else
                            "below" if h.loc["semantic_entropy"].hi < g.loc[b1].lo else "overlap"),
        "probe vs SE": ("above" if g.loc["probe_slt"].lo > h.loc["semantic_entropy"].hi else
                        "below" if g.loc["probe_slt"].hi < h.loc["semantic_entropy"].lo else "overlap"),
    })
t = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(t.T.to_string())
t.to_csv(R + "headline_table_29oct.csv", index=False)

print("\n== k=5 layer sweep, nested-CV probe (top 3 cells per file) ==")
for (m, d) in [("qwen1.5b", "triviaqa"), ("qwen1.5b", "popqa"), ("llama1b", "triviaqa"), ("llama1b", "popqa")]:
    sw = pd.read_csv(R + f"lane_c_0.3.0/layer_sweep_{m}_{d}_k5.csv").sort_values("auroc", ascending=False)
    print(f"  {m}/{d}: " + " | ".join(f"{r.which}/L{int(r.layer)} {r.auroc:.3f}" for r in sw.head(3).itertuples()) +
          f" ... worst {sw.iloc[-1].which}/L{int(sw.iloc[-1].layer)} {sw.iloc[-1].auroc:.3f}")

print("\n== Qwen k=5 vs k=10 Tier 1 identical? ==")
for d in ("triviaqa", "popqa"):
    a = mine[(mine.model == "qwen1.5b") & (mine.dataset == d) & (mine.k == 5)].set_index("signal").auroc
    b = mine[(mine.model == "qwen1.5b") & (mine.dataset == d) & (mine.k == 10)].set_index("signal").auroc
    t1 = [s for s in a.index if not s.startswith(("agreement", "n_distinct", "lexical", "naive"))]
    print(f"  {d}: max |diff| over Tier 1 + probe = {(a.loc[t1] - b.loc[t1]).abs().max():.2e}; "
          f"cheap Tier 2 k=5 -> k=10: " + ", ".join(f"{s} {a[s]:.3f}->{b[s]:.3f}" for s in ("agreement", "naive_entropy", "lexical_entropy")))
