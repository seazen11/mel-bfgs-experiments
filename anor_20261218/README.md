# Certifying Original L-BFGS Subproblems after Moreau Smoothing

[中文复现指南](README.zh-CN.md) · [What the experiments test](SCOPE.md) · [Source and data hashes](SHA256SUMS.txt)

This directory contains the experiments for the December 2026 manuscript. It can be copied out of this repository and run offline once its Python packages are installed. Run the commands **inside this directory**. The parent directory has a different driver for earlier studies.

## Quick start

Use Python 3.12 in a fresh environment. The first command needs only the Python standard library.

```sh
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py audit
python reproduce.py figures
```

- **verify** checks 863 archived files against their SHA-256 digests, verifies three batches against their source snapshots, checks the run counts and validates the data. The scripts for packaging and comparing reruns are additional files.
- **audit** reads the original measurements, checks 840 saved pairs and 360 development solves, prints numerical summaries, runs spectral diagnostics and recomputes the outcomes of 480 path and 480 parameter-change tests in a temporary directory. The second equation shares the metric and penalty routines with the tested solver.
- **figures** creates or replaces `Fig1.pdf` and `Fig2.pdf` here. It uses Arial on Windows and falls back to ReportLab's Vera fonts where Arial is unavailable. Set `ANOR_FONT` and `ANOR_BOLD` to override the TrueType files.

## Rerun from scratch

```sh
python reproduce.py rerun --out runs/repeat01
python compare.py runs/repeat01
python reproduce.py pilot --out runs/pilot01
```

Use a new directory each time. The full run first extracts the exact development version from `formal_sources.zip`, then uses the follow-up version for the next batch. It regenerates the reference solves, both post hoc experiments, checks and summaries. Allow several minutes. The final command runs the smaller, optional pilot separately. To plot a new batch, run `python figures.py` inside its output directory with the font variables set if Arial is unavailable.

`compare.py` is a strict same-environment check. It compares the five result files row by row, omitting only the top-level fields `seconds` and `generation`, and checks each stored pair of arrays. Different CPUs and numerical libraries can change results near thresholds. Inspect any differences before interpreting them. Timings should be compared only within a common batch. Keep Python assertions enabled.

The original environment used Python 3.12.16, NumPy 2.3.5, OpenBLAS 0.3.30 and Windows 11. The solver requests one BLAS thread. Figure generation used ReportLab 4.4.10. Keep original file bytes and line endings for the hash checks.

## Locate a result

| Paper output | Files and commands |
| --- | --- |
| Table 1, Fig. 1 and Table S1 | `formal/raw.jsonl` has 240 SSN probes. `reference_checks.json` has 480 effective-metric path solves. Run `python audit.py formal` and `python summarize.py`. |
| Table 2, Fig. 2 and Tables S2–S3 | `formal/` has 2,520 frozen runs and 840 saved pairs. `followup/` has 120 single replays and 2,160 timed fresh runs. The replays are diagnostic. |
| Table 3 and Tables S4–S5 | `formal/` has 360 development solves. `followup/` includes 315 synthetic solves and 147 WDBC solves. Run `python summarize.py`. |
| Table S6 | Run `python ablation.py policy_checks.jsonl --report` and `python boundary.py boundary_checks.jsonl --report` for 1,080 and 720 post hoc runs. |
| Theoretical diagnostics | `python spectral_check.py` tests 180 extremal cases and 100,000 sampled configurations. These checks can reveal errors but cannot prove the inequalities. |
| Preliminary tests | `pilot/` preserves 213 earlier rows, two source files and the protocol. These results are kept separate. |

Each batch has its own `protocol.json`. Synthetic data are generated from the recorded seeds. The two main timing batches use three repetitions per case, with seven for WDBC. Summaries use medians within a case before comparing methods. Capped runs and unsuccessful attempts remain in the files.

## Data and attribution

The unmodified [Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) is provided in `data/wdbc.data`. Cite W. Wolberg, O. Mangasarian, N. Street and W. Street (1993), UCI Machine Learning Repository, [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The script ignores identifiers and standardizes features in memory. The experiment measures optimization accuracy and runtime. The repository's [MIT license](../LICENSE) covers the code.

When reporting a reproduction, record the Git commit, platform, library versions, seed batch and any deviations from the protocol.
