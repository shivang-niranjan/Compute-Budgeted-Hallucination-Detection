"""Build the per-person hand-off folders and zips.

    python tools/make_handoff.py [--out DIR] [--only NAME]

For each person: START_HERE (.md and .pdf), their notebook(s), hd-pareto.zip (this repo,
minus caches, private/ and paper/drafts), and reference PDFs. Then zips each folder for
WhatsApp. Re-run after any code change so the zip they receive matches the repo.

Blind graders (Akshar) get no code zip at all: only the public sheet, the instructions and the
study guide, because the repo's results/ feature files and judge parquets carry the program's
cluster count per question and would let the verdict be rebuilt.

PDF rendering uses the `markdown` package plus headless Chrome; if either is missing the
.md is still written and the PDF step is skipped with a note.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROPOSAL = ROOT.parent.parent                      # .../research_proposal
SRC = ROOT / "handoff_src"
SUPERSEDED = PROPOSAL / "handoff_superseded_btp3"   # stale aliases are moved here, never deleted
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".git", "handoff_src", ".venv", "out", "private"}   # private: reviewer-only files (audit keys)
EXCLUDE_PREFIXES = ("paper/drafts/",)   # message drafts to co-authors / supervisor: never for a recipient
# Blind-audit builders: with the public generation files they could rebuild a private key, so they never ship.
EXCLUDE_FILES = {"tools/cluster_audit_sheet.py", "tests/test_cluster_audit.py", "tools/make_paper_bundle.py", "tools/static_check_paper.py"}   # last two: embed private-file leak patterns
EXCLUDE_SUFFIXES = {".pyc", ".bak"}
# Zip names an earlier make_handoff wrote that no current spec produces; moved to SUPERSEDED on rebuild.
STALE_ALIASES = ["Samriddhi_Stacking_0.3.4.zip"]

PEOPLE = {
    "Shivang_LaneA": dict(
        guide="START_HERE_Shivang.md",
        extras=["NEXT_STEPS_Shivang.md"],
        notebooks=["notebooks/A_generate_kaggle.ipynb", "notebooks/C_judge_kaggle.ipynb"],   # C: the Tier 3 judge pass (29 Oct 2026)
        refs=["WORKING_PLAN.pdf", "reading/STUDY_GUIDE.pdf"],
    ),
    "Samriddhi_LaneB": dict(
        guide="STACKING_Samriddhi.md",
        extras=["NEXT_STEPS_Samriddhi.md"],
        notebooks=["notebooks/B_signals_colab.ipynb", "notebooks/D_stacking_colab.ipynb"],
        inputs=["handoff_inputs/hd_0.3.3_results_20261116_1136.zip"],
        aliases=["Samriddhi_Stacking_Current.zip"],
        refs=["WORKING_PLAN.pdf", "reading/STUDY_GUIDE.pdf",
              "reading/05_Kossen2024_SemanticEntropyProbes.pdf", "reading/06_Mallen2023_PopQA_ACL.pdf"],
    ),
    "Samriddhi_Transfer_0.3.5": dict(
        guide="TRANSFER_Samriddhi.md",
        extras=[],
        notebooks=["notebooks/E_transfer_colab.ipynb"],
        inputs=["handoff_inputs/hd_0.3.3_results_20261116_1136.zip"],
        refs=["WORKING_PLAN.pdf", "reading/STUDY_GUIDE.pdf",
              "reading/05_Kossen2024_SemanticEntropyProbes.pdf"],
    ),
    "Akshar_Junior": dict(
        guide="START_HERE_Akshar.md",
        extras=["CLUSTER_AUDIT_Akshar.md"],             # task 3 instructions
        notebooks=[],
        files=["data/cluster_audit_50_todo.csv"],        # the blind sheet, copied as a plain file
        repo_zip=False,                                  # blind grader: no code, results, paper or drafts
        refs=["reading/STUDY_GUIDE.pdf"],
    ),
}

CSS = """
body{font-family:Georgia,serif;font-size:11pt;line-height:1.35;max-width:720px;margin:28px auto;padding:0 16px;color:#111}
h1{font-size:18pt;margin:0 0 8px} h2{font-size:13pt;margin:18px 0 6px;border-bottom:1px solid #999;padding-bottom:2px}
code{font-family:Menlo,monospace;font-size:9.5pt;background:#f3f3f3;padding:0 3px} pre{background:#f3f3f3;padding:8px;font-size:9.5pt}
table{border-collapse:collapse;margin:6px 0;font-size:10pt} td,th{border:1px solid #bbb;padding:3px 7px;vertical-align:top;text-align:left}
li{margin:2px 0}
"""


def ships(rel: Path) -> bool:
    """True if a repo-relative file path may go into a recipient's hd-pareto.zip."""
    posix = rel.as_posix()
    return (not (set(rel.parts) & EXCLUDE_PARTS) and rel.suffix not in EXCLUDE_SUFFIXES
            and posix not in EXCLUDE_FILES and not posix.startswith(EXCLUDE_PREFIXES))


def build_repo_zip(dest: Path) -> Path:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            if p.is_file() and ships(p.relative_to(ROOT)):
                z.write(p, Path("hd-pareto") / p.relative_to(ROOT))
    return dest


def retire_stale_aliases(out: Path) -> list[Path]:
    """Move zips no current spec writes into SUPERSEDED (never delete; they may be what someone received)."""
    moved = []
    for name in STALE_ALIASES:
        src = out / name
        if src.exists():
            SUPERSEDED.mkdir(parents=True, exist_ok=True)
            dst = SUPERSEDED / name
            if dst.exists():        # keep both copies distinguishable rather than overwrite
                dst = SUPERSEDED / f"{src.stem}.moved_{src.stat().st_mtime_ns}{src.suffix}"
            shutil.move(str(src), str(dst))
            moved.append(dst)
            print(f"stale alias {name} -> {dst}")
    return moved


def md_to_pdf(md_path: Path, pdf_path: Path) -> bool:
    try:
        import markdown
    except ImportError:
        print("  (markdown package missing: pip install markdown; PDF skipped)")
        return False
    if not Path(CHROME).exists():
        print("  (Chrome not found; PDF skipped)")
        return False
    html = markdown.markdown(md_path.read_text(), extensions=["tables", "fenced_code"])
    tmp = Path(tempfile.mkdtemp()) / "guide.html"
    tmp.write_text(f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>")
    r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf_path}", tmp.as_uri()], capture_output=True)
    return pdf_path.exists() and r.returncode == 0


def main(out: Path, only: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    if only and only not in PEOPLE:
        raise SystemExit(f"unknown hand-off {only!r}; choose one of {sorted(PEOPLE)}")
    selected = {only: PEOPLE[only]} if only else PEOPLE
    retire_stale_aliases(out)
    repo_zip = None
    if any(spec.get("repo_zip", True) for spec in selected.values()):
        repo_zip = build_repo_zip(Path(tempfile.mkdtemp()) / "hd-pareto.zip")
        print(f"code zip: {repo_zip.stat().st_size // 1024} KB")
    for folder, spec in selected.items():
        dest = out / folder
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        shutil.copy(SRC / spec["guide"], dest / "START_HERE.md")
        ok = md_to_pdf(SRC / spec["guide"], dest / "START_HERE.pdf")
        for extra in spec.get("extras", []):
            shutil.copy(SRC / extra, dest / extra)
            ok = md_to_pdf(SRC / extra, dest / Path(extra).with_suffix(".pdf").name) and ok
        for nb in spec.get("notebooks", []):
            shutil.copy(ROOT / nb, dest / Path(nb).name)
        for item in spec.get("files", []):
            shutil.copy(ROOT / item, dest / Path(item).name)
        for item in spec.get("inputs", []):
            shutil.copy(PROPOSAL / item, dest / Path(item).name)
        if spec.get("repo_zip", True):
            shutil.copy(repo_zip, dest / "hd-pareto.zip")
        for ref in spec["refs"]:
            src = PROPOSAL / ref
            if src.exists():
                shutil.copy(src, dest / Path(ref).name)
            else:
                print(f"  missing reference {src}")
        zpath = out / f"{folder}.zip"
        zpath.unlink(missing_ok=True)
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(dest.rglob("*")):
                z.write(p, Path(folder) / p.relative_to(dest))
        size = zpath.stat().st_size / 1_048_576
        for alias in spec.get("aliases", []):
            shutil.copy(zpath, out / alias)
        print(f"{folder}: {len(list(dest.iterdir()))} files, PDF={'yes' if ok else 'no'} -> {zpath.name} ({size:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROPOSAL / "handoff"))
    ap.add_argument("--only", choices=sorted(PEOPLE), default="")
    args = ap.parse_args()
    main(Path(args.out), only=args.only)
