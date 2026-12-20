"""Strip credentials from the metadata of generation files (29 Oct 2026 incident).

The eight 2,000-question files Lane A published on Kaggle (`hd-gen-v1`, k = 5; `hd-gen-v1-1`,
k = 10) carry the Hugging Face token in their `hd_meta.run_config.hf_token` field, because
`hd.generate.run()` wrote `asdict(RunConfig)` into the file metadata. `hd.schema.write_parquet`
now redacts such keys on every write; this tool repairs files that were written before the fix.

Only the file-level metadata changes. The script re-reads both files and asserts that every
column is identical before it reports success, so the scrubbed file can replace the original
on Kaggle without re-running anything. Note that a Kaggle dataset's earlier versions remain
downloadable, so the token itself must still be revoked on huggingface.co; this tool is hygiene,
not the fix.

    python tools/scrub_meta.py <in.parquet> [<in2.parquet> ...] --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hd.schema import META_KEY, _SECRET_VALUE, redact_secrets  # noqa: E402


def scrub(src: Path, out_dir: Path) -> Path:
    table = pq.read_table(src)
    meta = dict(table.schema.metadata or {})
    raw = meta.get(META_KEY)
    before = json.loads(raw) if raw else {}
    after = redact_secrets(before)
    meta[META_KEY] = json.dumps(after, default=str).encode()
    dst = out_dir / src.name
    pq.write_table(table.replace_schema_metadata(meta), dst, compression="zstd")

    check = pq.read_table(dst)
    if not check.replace_schema_metadata(None).equals(table.replace_schema_metadata(None)):
        raise SystemExit(f"{src.name}: data changed during rewrite; refusing to report success")
    blob = b"".join((check.schema.metadata or {}).values())
    if _SECRET_VALUE.search(blob.decode("utf-8", "replace")):
        raise SystemExit(f"{src.name}: a token-shaped string survived redaction")
    changed = before != after
    print(f"{'scrubbed' if changed else 'already clean'}  rows={check.num_rows}  {dst}")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="directory for the scrubbed copies")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.files:
        scrub(f, args.out)


if __name__ == "__main__":
    main()
