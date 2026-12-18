"""Strict comparison for repeat runs on the same numerical stack."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def compare(out, filename):
    def objects(root):
        with (root / filename).open(encoding="utf8") as f:
            if filename.endswith(".jsonl"):
                for line in f:
                    row = json.loads(line)
                    row.pop("generation", None)
                    row.pop("seconds", None)
                    yield row
            else:
                yield from json.load(f)

    changed = 0
    n = 0
    for n, (a, b) in enumerate(zip_longest(objects(ROOT), objects(out)), 1):
        if a != b:
            changed += 1
            if changed <= 3:
                fields = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)) if a and b else ["missing row"]
                print(f"{filename} row {n} differs in {fields}")
    print(f"{filename} records: {n}, differences: {changed}")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="completed rerun directory")
    args = parser.parse_args()
    out = args.directory.resolve()
    if out == ROOT:
        parser.error("Supply a separate rerun directory.")
    files = ("formal/raw.jsonl", "followup/raw.jsonl", "reference_checks.json",
             "policy_checks.jsonl", "boundary_checks.jsonl")
    differences = sum(compare(out, name) for name in files)
    import numpy as np
    pairs = sorted((ROOT / "formal").glob("pair_*.npz"))
    if len(pairs) != 840 or len(list((out / "formal").glob("pair_*.npz"))) != len(pairs):
        raise ValueError("Expected 840 saved pairs per directory")
    mismatch = 0
    for p in pairs:
        with np.load(p, allow_pickle=False) as a, np.load(out / "formal" / p.name, allow_pickle=False) as b:
            if any(not np.array_equal(a[k], b[k]) for k in ("z", "u")):
                mismatch += 1
    print(f"Saved pairs: {len(pairs)}, differences: {mismatch}")
    if differences or mismatch:
        raise SystemExit("Strict match failed. Check versions, BLAS, CPU and the first differing fields.")


if __name__ == "__main__":
    main()
