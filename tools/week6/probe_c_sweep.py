"""Probe regularisation sweep on the four 2,000-row k = 10 files (29 Oct 2026).

For every saved (position, layer) cell and every C in a log grid, the 5-fold out-of-fold AUROC
of StandardScaler + LogisticRegression(C). Same folds, same seed as hd.signals.tier1.probe_oof_risk.
Also a nested-CV variant (LogisticRegressionCV choosing C inside each outer training fold), which is
the honest estimate a reader would expect. Output: results/week6/probe_regularisation_sweep.csv and
results/week6/probe_nested_cv.csv.
"""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hd import schema
from hd.signals import tier1
from hd.pipeline import label_frame, load_drop_list
from hd.metrics import bootstrap_auroc
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=RuntimeWarning)   # macOS Accelerate matmul flag noise; inputs verified finite

K10 = Path.home() / ".cache/kagglehub/datasets/shivangniranjan/hd-gen-v1-1/versions/1"
OUT = REPO / "results/week6"
SEED = 20260928
CS = [1.0, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001]
drops = load_drop_list(REPO / "data/time_sensitive.csv")

def oof(X, y, make):
    o = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        clf = make(); clf.fit(X[tr], y[tr]); o[te] = clf.predict_proba(X[te])[:, 1]
    return o

rows, nested = [], []
for m, d in [("qwen1.5b", "triviaqa"), ("qwen1.5b", "popqa"), ("llama1b", "triviaqa"), ("llama1b", "popqa")]:
    df = schema.read_parquet(K10 / f"gen_{m}_{d}_n2000_k10_v1.parquet")
    df = df[~df.qid.isin(drops)].reset_index(drop=True)
    y = label_frame(df)["wrong"].to_numpy().astype(int)
    layers = list(df["hidden_layers"].iloc[0])
    for which in ("tbg", "mean", "slt"):
        H = tier1.unpack_hidden(df, which)
        for pos, layer in enumerate(layers):
            X = H[:, pos, :].astype(np.float64)
            t0 = time.time()
            for C in CS:
                o = oof(X, y, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)))
                rows.append(dict(model=m, dataset=d, which=which, layer=layer, layer_pos=pos, C=C, auroc=roc_auc_score(y, o)))
            # nested: C chosen by inner 5-fold AUROC within each outer training fold
            o = oof(X, y, lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(
                Cs=CS, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc", max_iter=5000)))
            b = bootstrap_auroc(y, o, seed=SEED, n_boot=1000)
            nested.append(dict(model=m, dataset=d, which=which, layer=layer, layer_pos=pos, **b))
            print(f"{m} {d} {which} L{layer}: C=1 {rows[-len(CS)]['auroc']:.4f} | best-C {max(r['auroc'] for r in rows[-len(CS):]):.4f} | nested {b['auroc']:.4f} [{b['lo']:.3f},{b['hi']:.3f}]  {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "probe_regularisation_sweep.csv", index=False)
    pd.DataFrame(nested).to_csv(OUT / "probe_nested_cv.csv", index=False)
print("DONE")
