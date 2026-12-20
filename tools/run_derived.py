#!/usr/bin/env python3
"""Run the derived analyses (k = 5 vs 10, label sensitivity, single-cluster share) from the accepted bundle.

Usage (from the repo root):
  python tools/run_derived.py [--bundle PATH] [--k10-parquet-dir DIR] [--out results/derived] [--n-boot 1000]

Reads the accepted Lane-B zip in place (never extracts or edits it) and, for the k = 5 vs k = 10 analysis,
the sample columns of the four k = 10 generation Parquets (pinned by SHA-256 in hd.derived; hidden states are
never read). Writes only under --out.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from hd import derived
from hd.config import SEED


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=derived.ACCEPTED_BUNDLE)
    ap.add_argument("--k10-parquet-dir", default=derived.K10_PARQUET_DIR,
                    help="directory holding gen_{model}_{dataset}_n2000_k10_v1.parquet (default: the pinned hd-gen-v1-1 copies)")
    ap.add_argument("--out", default="results/derived")
    ap.add_argument("--n-boot", type=int, default=derived.N_BOOT)
    args = ap.parse_args()
    res = derived.run(Path(args.bundle), Path(args.out), n_boot=args.n_boot, seed=SEED,
                      k10_parquet_dir=Path(args.k10_parquet_dir))
    for key in ("csvs", "tables", "figures"):
        for p in res[key]:
            print(f"{key[:-1]}: {p}")
    print(f"accepted cross-checks passed: {res['manifest']['accepted_crosschecks']} "
          f"(max abs dev {res['manifest']['accepted_max_abs_dev']:.3e})")
    for cell, info in res["manifest"]["k10_parquets"].items():
        print(f"k10 parquet {cell}: {info['file']} sha256={info['sha256']} rows={info['n_rows_used']} "
              f"se10 dev={info['max_abs_dev_se10']:.1e}")


if __name__ == "__main__":
    main()
