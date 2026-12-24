# From Agent Attempts to Decoder Layers: Where Isolated TPU Kernel Evaluation Breaks

**Authors:** Hejian Sang (RadixArk, `hejian.sang@radixark.ai`) · Yuanda Xu (Princeton University) · Zhengze Zhou (Cornell University)

Read the [full paper with appendices](tkb-paper-draft.pdf) (38 pages).

An isolated generated activation win reversed from saving 13 microseconds to costing 346 microseconds inside a Qwen3-4B decoder layer. We trace 780 attempts across 52 primary tasks on TPU v7x through raw scoring, frozen re-measurement, exact-shape dispatch, realistic amended shapes, and decoder-layer integration to understand when isolated kernel speedups carry over.

## Contents

- `main.tex`, `neurips_preprint.sty`, `refs.bib`: self-contained arXiv-ready LaTeX root and bibliography style (no `fancyhdr` required).
- `sections/`: the 18 active `.tex` files included by `main.tex` (main body + appendices).
- `figures/`: the 4 compiled vector PDFs (`clock.pdf`, `decisions.pdf`, `optimization.pdf`, `paired_example.pdf`) plus the Python analysis and plotting scripts (`*.py`) for the main study and retest, including shared helper modules `clustered.py`, `paired_study.py`, and `robustness.py` (imported by `unified.py` and sibling checks; only the generator for `clock.pdf`, `make_figures.py`, is absent from this repository).
- `tkb-paper-draft.pdf`: compiled 38-page preprint PDF.
- `BUILD.txt`, `SHA256SUMS`: build instructions and checksums for the 26 LaTeX source files.
- `facts.md`: evidence sheet linking measurements to study records.

## Build

From this directory with Tectonic 0.15.0:

```bash
tectonic -X compile main.tex --reruns 3
```

Or with standard TeX Live / TinyTeX (`pdflatex` + `bibtex`):

```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Verify the 26 LaTeX source files:

```bash
shasum -a 256 -c SHA256SUMS
```

## Reproduce the Study Analyses

To reproduce the historical tables and the retest comparisons on CPU (Python >=3.11, tested on 3.12, and Matplotlib via `pip install -e ".[paper]"` for the three figure scripts, keeping all generated outputs in a scratch directory), run from the repository root:

```bash
study=results/agents-study-2026-12-15
out=$(mktemp -d)
python3 -m paper.figures.replay_study "$study" "$out/trials.json"
python3 paper/figures/medians.py "$out/trials.json" --export "$study" > "$out/medians.json"
python3 paper/figures/medians.py "$out/trials.json" "$out/medians.json"
python3 paper/figures/unified.py "$out/trials.json" > "$out/unified.json"
python3 paper/figures/analyze_study.py --paired "$out/unified.json" "$out"
for check in sensitivity phases margins effects paired_effects
do
    python3 "paper/figures/$check.py" "$out/trials.json" > "$out/$check.json"
done
python3 paper/figures/subsets.py "$out/trials.json" "$out/medians.json" > "$out/subsets.json"
python3 paper/figures/source_audit.py "$out/trials.json" "$study" > "$out/source_audit.json"
python3 -m paper.figures.paired_example "$study" "$out/paired_example.pdf"
fresh=results/retiming-2026-12-20
python3 validation/freeze_choices.py "$out" "$out"
cmp "$out/choices.json" "$fresh/choices.json"
python3 validation/check_calls.py "$fresh/portable.json" "$fresh/calls.json"
python3 validation/paired_checks.py "$fresh/portable.json" > "$out/paired-report.json"
python3 validation/policy_sensitivity.py "$fresh/portable.json" "$out/trials.json" > "$out/sensitivity-report.json"
python3 validation/policy_cost.py "$fresh/portable.json" "$out/trials.json" "$out/medians.json" "$fresh/sweep-data.json" > "$out/policy-sweep.json"
python3 validation/drift.py "$fresh/portable.json" "$out/trials.json" > "$out/drift.json"
python3 validation/dispatch_replay.py "$fresh/portable.json" "$out/trials.json" > "$out/dispatch-replay-report.json"
python3 validation/oneshot.py "$fresh/portable.json" "$out/trials.json" > "$out/oneshot.json"
python3 validation/route_report.py --dispatch "$out/dispatch-replay-report.json" --replay "$fresh/route-data.json" > "$out/route-report.json"
python3 paper/figures/decisions.py "$out/sensitivity-report.json" "$out/decisions.pdf"
```

Use the 150 adjusted probabilities in `unified.json` for the paper; running its component modules alone gives within-module adjustments only. For the optional signature check, supply the extracted replication archive's `benchmark/` as the third argument to `dispatch_replay.py` (the repository root is ambiguous because `validation/quality_overlay/` also holds amended task copies; without the external archive, copy `tasks/` and `dataset/problems/` into a clean temp directory — real copies, not symlinks, since `Path.rglob` ignores symlinks — and pass that directory). To audit single-attempt losses, the largest absolute latency increase for each rule, and remaining mixed decisions, run:

```bash
python3 validation/decision_audit.py "$fresh/portable.json" "$out/trials.json" "$package/benchmark" > "$out/decision-audit.json"
```

with `package` set to the extracted replication directory (or the clean temp directory containing `tasks/` and `dataset/problems/`).

Tectonic/pdfLaTeX builds Figure 1 from [the TikZ diagram](sections/boundary.tex). When given the scratch output paths above, `paired_example.py` writes Figure 2 (`$out/paired_example.pdf`), `decisions.py` writes Figure 3 (`$out/decisions.pdf`), and `analyze_study.py --paired` writes `$out/optimization.pdf` without modifying tracked files under `figures/`. (`clock.pdf` is prebuilt; its generator `make_figures.py` is absent from this repository.) The older staged-layout analysis without `--paired` predates this revision.

Standalone scoring seeds (and embedded JSON `"seed"` keys) and raw transcripts have been stripped from this cleaned repository snapshot; raw process medians and submitted solutions are included for replay. Replaying from process medians needs no task code.
