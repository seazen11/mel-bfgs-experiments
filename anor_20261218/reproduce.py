"""Run from any directory. All recorded experiment inputs are immutable."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = "data/wdbc.data"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    manifest = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    names = set()
    for line in manifest:
        expected, name = line.split("  ", 1)
        require(name not in names, name)
        require(sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)
        names.add(name)
    require(len(names) == 863, "Incomplete experiment manifest")
    counts = {
        "pilot": {"probe": 48, "frozen": 144, "outer": 21},
        "formal": {"probe": 240, "frozen": 2520, "outer": 360},
        "followup": {"replay": 120, "fresh": 2160, "live": 315, "wdbc": 147},
    }
    for batch, expected in counts.items():
        directory = ROOT / batch
        meta = json.loads((directory / "protocol.json").read_bytes())
        for name, digest in meta["hashes"].items():
            if batch == "formal":
                with ZipFile(ROOT / "formal_sources.zip") as archive:
                    data = archive.read(name)
            else:
                data = ((directory if batch == "pilot" else ROOT) / name).read_bytes()
            require(sha256(data).hexdigest() == digest, f"{batch}/{name}")
        with (directory / "raw.jsonl").open(encoding="utf8") as rows:
            actual = Counter(json.loads(r)["task"] for r in rows)
        require(actual == expected, f"{batch} counts {actual}")
        print(batch, dict(actual))
        if batch == "followup":
            require(sha256((ROOT / DATA).read_bytes()).hexdigest() == meta["wdbc"], DATA)
    print(f"Verified {len(names)} archived files, three source snapshots and run counts.", flush=True)


def run(cwd, *args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=cwd, check=True)


def regenerate(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "data").mkdir()
    for source in [*ROOT.glob("*.py"), ROOT / DATA, ROOT / "formal_sources.zip"]:
        if source.name != "reproduce.py":
            shutil.copyfile(source, out / source.relative_to(ROOT))
    dev = out / "development_source"
    dev.mkdir()
    with ZipFile(out / "formal_sources.zip") as archive:
        for filename in ("experiments.py", "model.py"):
            (dev / filename).write_bytes(archive.read(filename))
    run(out, "development_source/experiments.py", "formal")
    run(out, "followup.py", "followup", "--wdbc", DATA)
    run(out, "reference_check.py", "reference_checks.json", "--wdbc", DATA)
    run(out, "ablation.py", "policy_checks.jsonl")
    run(out, "boundary.py", "boundary_checks.jsonl")
    print("Fresh records are in", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "audit", "rerun", "pilot", "figures"])
    parser.add_argument("--out", type=Path, help="new directory, relative to the calling directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O. The numerical audits use assertions.")
    if (args.mode in {"rerun", "pilot"}) != (args.out is not None):
        parser.error("Supply --out only for rerun and pilot. These modes require a new directory.")
    verify()
    if args.mode == "verify":
        return
    if args.mode == "pilot":
        out = args.out.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        run(ROOT, "pilot/experiments.py", str(out), "--pilot")
        return
    if args.mode == "figures":
        import reportlab
        fonts = Path(reportlab.__file__).parent / "fonts"
        if not Path("C:/Windows/Fonts/arial.ttf").is_file():
            os.environ.setdefault("ANOR_FONT", str(fonts / "Vera.ttf"))
            os.environ.setdefault("ANOR_BOLD", str(fonts / "VeraBd.ttf"))
        run(ROOT, "figures.py")
        return
    cwd = ROOT
    if args.mode == "rerun":
        cwd = args.out.resolve()
        regenerate(cwd)
    run(cwd, "audit.py", "formal")
    run(cwd, "summarize.py")
    run(cwd, "spectral_check.py")
    run(cwd, "ablation.py", "policy_checks.jsonl", "--report")
    run(cwd, "boundary.py", "boundary_checks.jsonl", "--report")
    if args.mode == "audit":
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            output = Path(temp) / "repeat.json"
            run(cwd, "reference_check.py", str(output), "--wdbc", DATA)
            rows = json.loads(output.read_bytes())
            stored = json.loads((cwd / "reference_checks.json").read_bytes())
            keys = ("family", "n", "shape", "seed", "mode", "method", "scale", "sigma",
                    "status", "first_excluded", "second_accepted")
            def outcomes(records):
                return Counter(tuple(r.get(k) for k in keys) for r in records)
            require(len(rows) == 960 and outcomes(rows) == outcomes(stored),
                    "Reference case outcomes differ from the archive")
            print("All 960 reference outcomes match the archived cases.")


if __name__ == "__main__":
    main()
