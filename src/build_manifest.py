#!/usr/bin/env python3
"""Deterministic SHA-256 manifest builder & verifier for PC-4776."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: refusing to run under python3 -O\n")
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "manifest.json"
EXCLUDE = {"manifest.json", "check_output.txt", "src/eos_rpa_solver"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(root: Path):
    items = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        parts = rel.split("/")
        if ".git" in parts or "__pycache__" in parts:
            continue
        if rel.endswith((".pyc", ".pyo", ".o")):
            continue
        if rel in EXCLUDE:
            continue
        items.append((rel, p))
    return items


def build_manifest(root: Path = ROOT):
    entries = {}
    for rel, p in collect_files(root):
        entries[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
    return {
        "schema": "pc-manifest/1",
        "problem_id": "PC-004776",
        "n_files": len(entries),
        "files": entries,
    }


def verify_manifest(root: Path = ROOT, manifest_path: Path = MANIFEST_PATH):
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data.get("schema") == "pc-manifest/1"
    expected = data["files"]
    actual = dict((rel, p) for rel, p in collect_files(root))
    assert set(expected.keys()) == set(actual.keys()), (
        f"File set mismatch: missing={sorted(set(expected)-set(actual))}, "
        f"extra={sorted(set(actual)-set(expected))}"
    )
    ok = 0
    for rel, meta in sorted(expected.items()):
        p = actual[rel]
        got_sha = sha256_file(p)
        got_sz = p.stat().st_size
        assert got_sha == meta["sha256"], f"SHA-256 mismatch on {rel}"
        assert got_sz == meta["bytes"], f"Size mismatch on {rel}"
        ok += 1
    assert ok == data["n_files"]
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.build:
        m = build_manifest(ROOT)
        MANIFEST_PATH.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"MANIFEST_BUILT files={m['n_files']}")
    if args.verify or not args.build:
        ok = verify_manifest(ROOT, MANIFEST_PATH)
        print(f"MANIFEST_OK={ok}/{ok}")


if __name__ == "__main__":
    main()
