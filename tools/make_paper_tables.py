"""Write the LaTeX table snippets that paper/main.tex \\input{}s.

Reads ONLY accepted outputs, in place (zip members are read in memory, nothing is extracted or modified):
  results/week9/lane_b_main_16nov/hd_0.3.3_results_20261116_1136.zip   (hd 0.3.3 main bundle)
  results/week9/stacking_16nov/accepted/                              (hd 0.3.4 stacks, accepted)
  results/week9/transfer_16nov/result_6.zip                           (hd 0.3.5 transfer, accepted)
Writes ONLY new files under paper/tables/. No generation, NLI or judge pass is run.

Run: /Users/wsankalp/.kiro/crew/scratch/hdvenv/bin/python tools/make_paper_tables.py
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W9 = ROOT / "results" / "week9"
OUT = ROOT / "paper" / "tables"
MAIN_ZIP = W9 / "lane_b_main_16nov" / "hd_0.3.3_results_20261116_1136.zip"
STACK_DIR = W9 / "stacking_16nov" / "accepted"
TRANSFER_ZIP = W9 / "transfer_16nov" / "result_6.zip"

CELLS = [("qwen1.5b", "triviaqa"), ("qwen1.5b", "popqa"), ("llama1b", "triviaqa"), ("llama1b", "popqa")]
CELL_HEAD = ["Qwen TriviaQA", "Qwen PopQA", "Llama TriviaQA", "Llama PopQA"]
MODEL = {"qwen1.5b": "Qwen2.5-1.5B", "llama1b": "Llama-3.2-1B"}
DATA = {"triviaqa": "TriviaQA", "popqa": "PopQA"}


def read_main(name: str) -> pd.DataFrame:
    with zipfile.ZipFile(MAIN_ZIP) as z:
        return pd.read_csv(io.BytesIO(z.read(f"results/{name}")))


def num(x, nd=3) -> str:
    t = f"{x:.{nd}f}"
    return "$-$" + t[1:] if t.startswith("-") else t


def ci(a, lo, hi, nd=3) -> str:
    return f"{num(a, nd)} [{num(lo, nd)}, {num(hi, nd)}]"


def sci_range(values) -> str:
    vals = [float(v) for v in values]
    lo, hi = min(vals), max(vals)
    if hi == 0:
        return "0"
    import math
    e = int(math.floor(math.log10(hi * 1.005)))
    if lo == hi:
        return f"${hi / 10**e:.2f}\\times10^{{{e}}}$"
    return f"${lo / 10**e:.2f}$--${hi / 10**e:.2f}\\times10^{{{e}}}$"


def sec_range(values) -> str:
    vals = [float(v) for v in values]
    lo, hi = min(vals), max(vals)
    if hi == 0:
        return "0"
    nd = 3 if hi < 0.1 else 2
    if f"{lo:.{nd}f}" == f"{hi:.{nd}f}":
        return f"{hi:.{nd}f}"
    return f"{lo:.{nd}f}--{hi:.{nd}f}"


def write(name: str, body: str, header: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(f"% {header}\n% Written by tools/make_paper_tables.py from accepted results; do not hand-edit.\n{body}\n")


def tabular(spec: str, header_rows: list[str], rows: list[str]) -> str:
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    lines += header_rows
    lines.append("\\midrule")
    lines += rows
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    allr = read_main("all_results.csv")
    k5 = allr[allr.k == 5]
    k10 = allr[allr.k == 10]

    def cell(df, model, ds, sig):
        r = df[(df.model == model) & (df.dataset == ds) & (df.signal == sig)]
        return r.iloc[0] if len(r) else None

    # ---- A: tier table with cost columns -------------------------------------------------------
    spec = [
        (0, "question-only classifier (MiniLM + popularity + type)", "1 encoder pass", k5, "tier0_prob"),
        (1, "log-prob / entropy features of the greedy answer", "0", k5, "sum_logprob"),
        (1, "hidden-state probe (accuracy target; SE target)", "0", k5, "probe_slt"),
        (1, "P(True), zero-shot, single answer", "2 short scoring forwards", k5, "p_true"),
        (2, "agreement, distinct answers, naive entropy ($k{=}5$)", "$k$ generations", k5, "agreement"),
        (2, "semantic entropy, discrete SE, cluster count ($k{=}5$)", "$k$ gen.\\ + NLI", k5, "semantic_entropy"),
        (3, "semantic entropy ($k{=}10$)", "$k$ gen.\\ + NLI", k10, "semantic_entropy"),
        (3, "7B judge", "one 7B forward", k5, "judge_p_yes"),
    ]
    rows = []
    for tier, name, cost, df, sig in spec:
        sub = df[df.signal == sig]
        assert len(sub) == 4, (sig, len(sub))
        rows.append(f"{tier} & {name} & {cost} & {sci_range(sub.cost_flops)} & {sec_range(sub.measured_s)} \\\\")
    body = tabular("@{}llrrr@{}", ["Tier & Signal & Extra cost & FLOPs & Seconds \\\\"], rows)
    write("table_tiers_cost.tex", body, "Tier table: analytic FLOPs and measured T4 seconds per question, min--max over the four model x dataset cells (hd 0.3.3).")

    # ---- B: main AUROC table ----------------------------------------------------------------------
    sig_rows = [
        ("Question-only classifier (0)", "tier0_prob", k5),
        ("Negative log popularity (0)", "neg_log_popularity", k5),
        ("Sum of log-probabilities (1)", "sum_logprob", k5),
        ("Max token entropy (1)", "max_entropy", k5),
        ("P(True) (1)", "p_true", k5),
        ("Hidden-state probe, middle layer (1)", "probe_slt", k5),
        ("Agreement, $k{=}5$ (2)", "agreement", k5),
        ("Naive entropy, $k{=}5$ (2)", "naive_entropy", k5),
        ("Semantic entropy, $k{=}5$ (2)", "semantic_entropy", k5),
        ("Discrete semantic entropy, $k{=}5$ (2)", "discrete_semantic_entropy", k5),
        ("Number of semantic clusters, $k{=}5$ (2)", "n_semantic_clusters", k5),
        ("Semantic entropy, $k{=}10$ (3)", "semantic_entropy", k10),
        ("7B judge (3)", "judge_p_yes", k5),
    ]
    rows = []
    for label, sig, df in sig_rows:
        cells = []
        for m, d in CELLS:
            r = cell(df, m, d, sig)
            cells.append("--" if r is None else ci(r.auroc, r.lo, r.hi))
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    body = tabular("@{}lcccc@{}", ["Signal (tier) & " + " & ".join(CELL_HEAD) + " \\\\"], rows)
    write("table_main_auroc.tex", body, "AUROC [95% bootstrap CI] per signal and cell, hd 0.3.3 (k=5 files; k=10 row from the k=10 files).")

    # ---- C: stacks --------------------------------------------------------------------------------
    st = pd.read_csv(STACK_DIR / "all_stacks.csv")
    rows = []
    for t in range(4):
        sub = st[st.signal == f"stack_tier{t}"]
        assert len(sub) == 4
        cells = []
        for m, d in CELLS:
            r = sub[(sub.model == m) & (sub.dataset == d)].iloc[0]
            cells.append(ci(r.auroc, r.lo, r.hi))
        rows.append(f"Stack, tiers 0--{t} & " + " & ".join(cells) + f" & {sci_range(sub.cost_flops)} & {sec_range(sub.measured_s)} \\\\")
    rows[0] = rows[0].replace("tiers 0--0", "tier 0")
    body = tabular("@{}lccccrr@{}", ["Stack & " + " & ".join(CELL_HEAD) + " & FLOPs & Seconds \\\\"], rows)
    write("table_stacks.tex", body, "Cumulative stacks (hd 0.3.4): AUROC [95% CI], FLOPs and seconds (min--max over cells).")

    # ---- D: transfer ------------------------------------------------------------------------------
    with zipfile.ZipFile(TRANSFER_ZIP) as z:
        tr = pd.read_csv(io.BytesIO(z.read("all_transfer_results.csv")))
    names = {"tier0_transferable": "Tier 0 (transferable)", "probe_slt": "Accuracy probe", "seprobe_slt": "SE-target probe",
             "stack_tier0": "Stack, tier 0", "stack_tier1": "Stack, tiers 0--1", "stack_tier2": "Stack, tiers 0--2", "stack_tier3": "Stack, tiers 0--3"}

    def transfer_rows(sigs):
        out = []
        for m, d in CELLS:
            src = "popqa" if d == "triviaqa" else "triviaqa"
            # the cell (m, d) is the TARGET; the source is the other dataset
            sub = tr[(tr.model == m) & (tr.test_dataset == d)]
            for s in sigs:
                r = sub[sub.signal == s]
                assert len(r) == 1, (m, d, s)
                r = r.iloc[0]
                out.append(f"{MODEL[m]} & {DATA[src]}$\\to${DATA[d]} & {names[s]} & {ci(r.auroc, r.lo, r.hi)} & {r.in_domain_auroc:.3f} & {ci(r.auroc_drop, r.auroc_drop_lo, r.auroc_drop_hi)} \\\\")
            out.append("\\midrule")
        return out[:-1]

    head = ["Model & Transfer & Predictor & Target AUROC [95\\% CI] & In-domain & Drop [95\\% CI] \\\\"]
    write("table_transfer_main.tex", tabular("@{}lllccc@{}", head, transfer_rows(["probe_slt", "seprobe_slt", "stack_tier1", "stack_tier3"])),
          "Transfer (hd 0.3.5, accepted archive SHA-256 5ee3ede6...): selected predictors.")
    write("table_transfer_full.tex", tabular("@{}lllccc@{}", head, transfer_rows(list(names))),
          "Transfer (hd 0.3.5): all 28 rows.")

    # ---- E: AURAC / PRR -----------------------------------------------------------------------------
    pairs = [("Stack, tier 0", st, "stack_tier0"), ("Stack, tiers 0--1", st, "stack_tier1"), ("Stack, tiers 0--2", st, "stack_tier2"),
             ("Stack, tiers 0--3", st, "stack_tier3"), ("Hidden-state probe", k5, "probe_slt"), ("Sum of log-probabilities", k5, "sum_logprob"),
             ("Semantic entropy, $k{=}5$", k5, "semantic_entropy"), ("7B judge", k5, "judge_p_yes")]
    rows = []
    for label, df, sig in pairs:
        cells = []
        for m, d in CELLS:
            r = cell(df, m, d, sig)
            cells.append(f"{r.aurac:.3f} & {r.prr:.3f}")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    h1 = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{c}}}" for c in CELL_HEAD) + " \\\\"
    h2 = "Signal & " + " & ".join("AURAC & PRR" for _ in CELLS) + " \\\\"
    body = tabular("@{}lcccccccc@{}", [h1, "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}", h2], rows)
    write("table_aurac_prr.tex", body, "AURAC and PRR (area under rejection-accuracy curve; prediction rejection ratio).")

    # ---- F: calibration -------------------------------------------------------------------------------
    cal = pd.read_csv(STACK_DIR / "all_stack_calibration.csv")
    rows = []
    for m, d in CELLS:
        r = cal[(cal.model == m) & (cal.dataset == d)].iloc[0]
        rows.append(f"{MODEL[m]} & {DATA[d]} & {r.raw_ece:.4f} & {r.platt_ece:.4f} & {r.raw_brier:.4f} & {r.platt_brier:.4f} \\\\")
    body = tabular("@{}llrrrr@{}", ["Model & Dataset & ECE raw & ECE Platt & Brier raw & Brier Platt \\\\"], rows)
    write("table_calibration.tex", body, "Final (tier 0--3) stack calibration, 10 bins, five-fold cross-fitted Platt scaling on logits (hd 0.3.4).")

    # ---- G: probe layer sweep ---------------------------------------------------------------------------
    frac = {0: "0.50", 1: "0.75", 2: "1.00"}
    pos_name = {"tbg": "token before generation", "mean": "mean over steps", "slt": "last step"}
    sweeps, layers = {}, {}
    for m, d in CELLS:
        s = read_main(f"layer_sweep_{m}_{d}_k5.csv")
        ls = sorted(s.layer.unique())
        assert len(ls) == 3
        layers[(m, d)] = ls
        sweeps[(m, d)] = s
    rows = []
    for i in range(3):
        for w in ["slt", "mean", "tbg"]:
            cells = []
            for m, d in CELLS:
                s = sweeps[(m, d)]
                r = s[(s.layer == layers[(m, d)][i]) & (s.which == w)].iloc[0]
                cells.append(ci(r.auroc, r.lo, r.hi))
            rows.append(f"{frac[i]} & {pos_name[w]} & " + " & ".join(cells) + " \\\\")
        if i < 2:
            rows.append("\\midrule")
    body = tabular("@{}llcccc@{}", ["Depth & Position & " + " & ".join(CELL_HEAD) + " \\\\"], rows)
    lay = "; ".join(f"{MODEL[m]} {DATA[d]}: layers {', '.join(map(str, layers[(m, d)]))}" for m, d in CELLS)
    write("table_layer_sweep.tex", body, f"Probe layer sweep, k=5 files, hd 0.3.3. Layer indices by cell -> {lay}.")

    # ---- H: sample quality --------------------------------------------------------------------------------
    rows = []
    for m, d in CELLS:
        a = read_main(f"{m}_{d}_k5_accuracy.csv").iloc[0]
        rows.append(f"{MODEL[m]} & {DATA[d]} & {int(a.n)} & {a.accuracy:.3f} & {a.exact_match:.3f} & {a.greedy_hit_max_tokens:.4f} & {a.sample_empty_rate:.4f} & {a.sample_hit_max_tokens:.4f} \\\\")
    body = tabular("@{}llrrrrrr@{}", ["Model & Dataset & $n$ & Acc. & EM & Greedy cut & Sample empty & Sample cut \\\\"], rows)
    write("table_sample_quality.tex", body, "Accuracy and generation diagnostics, k=5 files, hd 0.3.3.")

    # ---- I: blind label audit (counts from DECISIONS.md Section 5, week-7 paragraph) ----------------------------
    rows = ["Qwen2.5-1.5B & TriviaQA & 25 & 5 \\\\", "Qwen2.5-1.5B & PopQA & 25 & 2 \\\\",
            "Llama-3.2-1B & TriviaQA & 25 & 1 \\\\", "Llama-3.2-1B & PopQA & 25 & 0 \\\\", "\\midrule", "Total & & 100 & 8 \\\\"]
    body = tabular("@{}llrr@{}", ["Model & Dataset & Audited & Rule errors after review \\\\"], rows)
    write("table_label_audit.tex", body, "Blind label audit counts (DECISIONS.md Section 5; 5 false positives and 3 false negatives in total).")
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
