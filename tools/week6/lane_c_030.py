"""Lane C pass with hd 0.3.0 over all eight 2,000-row files (k = 5 from hd-gen-v1, k = 10 from hd-gen-v1-1).

No NLI and no Tier 0 (both need Colab); everything else as the notebook does it. Output:
results/week6/lane_c_0.3.0/ with k-aware names, plus layer_sweep_*_k5.csv (nested-CV probe) for the
k = 5 files, which are the paper's main table.
"""
import sys, time, warnings, json
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)   # macOS Accelerate matmul flag noise; inputs verified finite
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import hd
from hd import schema
from hd.pipeline import analyse, load_drop_list, label_frame
from hd.signals.tier1 import probe_all_layers


OUT = REPO / "results/week6/lane_c_0.3.0"; OUT.mkdir(parents=True, exist_ok=True)
SETS = {5: Path.home() / ".cache/kagglehub/datasets/shivangniranjan/hd-gen-v1/versions/1",
        10: Path.home() / ".cache/kagglehub/datasets/shivangniranjan/hd-gen-v1-1/versions/1"}
drops = load_drop_list(REPO / "data/time_sensitive.csv")
print("hd", hd.__version__, "| drops", len(drops))
allr = []
for k, base in SETS.items():
    for m in ("qwen1.5b", "llama1b"):
        for d in ("triviaqa", "popqa"):
            df = schema.read_parquet(base / f"gen_{m}_{d}_n2000_k{k}_v1.parquet")
            t0 = time.time()
            out = analyse(df, out_dir=OUT, run_probe=True, run_nli=False, run_tier0=False, drop_qids=drops)
            allr.append(out["results"])
            print(f"k={k} {m} {d}: n={int(out['accuracy']['n'].iloc[0])} {time.time()-t0:.0f}s", flush=True)
            if k == 5:
                part = df[~df.qid.isin(drops)].reset_index(drop=True)
                y = label_frame(part)["wrong"].to_numpy()
                t0 = time.time()
                sw = probe_all_layers(part, y)
                sw.insert(0, "k", k); sw.insert(0, "dataset", d); sw.insert(0, "model", m)
                sw.to_csv(OUT / f"layer_sweep_{m}_{d}_k{k}.csv", index=False)
                print(f"   sweep {time.time()-t0:.0f}s: top {sw.iloc[0]['which']}/L{int(sw.iloc[0]['layer'])} {sw.iloc[0]['auroc']:.3f}", flush=True)
pd.concat(allr, ignore_index=True).to_csv(OUT / "all_results.csv", index=False)
print("DONE")
