"""Pins the accepted Experiment 4 (hd 0.3.5 transfer) archive to its recorded SHA-256 (DECISIONS.md 10k)."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "results" / "week9" / "transfer_16nov"
ARCHIVE = ARCHIVE_DIR / "result_6.zip"
EXPECTED_SHA256 = "5ee3ede602a039af99e81dd97f05d9ba8e19ac7e9bdf5f1ba69d32520610de02"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_archived_transfer_zip_hash_matches_recorded_value():
    assert _sha256(ARCHIVE) == EXPECTED_SHA256


def test_sha256sums_file_agrees_with_expected_value():
    line = (ARCHIVE_DIR / "SHA256SUMS").read_text().split()
    assert line[0] == EXPECTED_SHA256 and line[1] == ARCHIVE.name


def test_archived_transfer_zip_is_intact_and_complete():
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        names = set(z.namelist())
        manifest = json.loads(z.read("TRANSFER_MANIFEST.json"))
    assert manifest["hd_version"] == "0.3.5"
    assert manifest["notebook_contract"] == "E-0.3.5-transfer"
    assert manifest["source_results_sha256"] == "fc6be95ee5c21158c977f170ba207d0003b2cbbd138c116cea3f74c62c7f13b0"
    assert names == set(manifest["outputs"]) | {"TRANSFER_MANIFEST.json"}
    assert len(names) == 12


def test_contents_sums_match_archive_members():
    recorded = {}
    for line in (ARCHIVE_DIR / "CONTENTS_SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        recorded[name.strip().lstrip("*")] = digest
    with zipfile.ZipFile(ARCHIVE) as z:
        actual = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    assert actual == recorded
