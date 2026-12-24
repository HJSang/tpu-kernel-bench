# From Agent Attempts to Decoder Layers: Where Isolated TPU Kernel Evaluation Breaks

[![CPU tests](https://github.com/HJSang/tpu-kernel-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/HJSang/tpu-kernel-bench/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)

Project repository for the paper and the **TPU Kernel Bench** (`tpu-kernel-bench`) benchmark.

**Authors:** Hejian Sang (RadixArk, `hejian.sang@radixark.ai`) · Yuanda Xu (Princeton University) · Zhengze Zhou (Cornell University)

[Paper PDF (38 pp.)](paper/tkb-paper-draft.pdf) · [LaTeX Source](paper/) · [Paper & Replay Guide](paper/README.md) · [Study Data](results/README.md) · [Evidence Sheet](paper/facts.md)

**Contents:** [Overview](#overview) · [Build the Paper](#build-the-paper) · [Reproduce Analyses](#reproduce-the-study-analyses) · [Benchmark Quickstart](#benchmark-quickstart-tpu-kernel-bench) · [Repository Layout](#repository-layout) · [Limitations & Privacy](#known-limitations--data-privacy) · [Citation](#citation) · [License](#license)

## Overview

Isolated kernel benchmarks show which generated programs pass and score well on average, yet those signals break down between agent evaluation and library deployment. This repository contains the paper source and compiled PDF, the `tpu-kernel-bench` harness and 60-problem benchmark suite, the compact main-study and retest data, and the Python scripts used to replay the study's scoring and analysis on CPU.

Tracing **780 attempts** across **52 primary tasks** and five harness–model configurations on Google TPU v7x, we audit raw scoring and follow selected programs through frozen re-measurement, exact-shape dispatch (all 38 mixed decisions), and decoder-layer integration (five rejected files):

- **Raw scoring and ranking:** Frontier pass rates saturate and two configurations tie on fallback-diluted geometric mean speedup (`2.078×`), yet risk-adjusted wins diverge sharply in outcome patterns; host timing alone flips **145 of 780** attempts (**24.3%** of device-timed passes).
- **Retesting, dispatch, and realistic shapes:** Ten of 250 mean-selected decisions reproduce `>5%` slowdowns on a fresh reservation (none under a `0.95` floor, at `0.7%` overall / `0.95%` active cost). Static exact-shape wrappers yield zero `>5%` slowdowns across all 38 mixed decisions (`10/10` ABBA disputed retain R3 gains; `27/28` single-process remaining exceed `1×`, with trial `ID 724` at `0.9992×`, trial `ID 648` an R2 tie, and one RMSNorm keeping a `0.6–0.8%` replay gap; see [F14](paper/facts.md#f14-replacement-decisions-and-layer-measurements)). On realistic amended shapes, **3 of 18** selections fail (including a compile-time vector-memory OOM from Codex/Astra).
- **Decoder-layer integration:** Inside a Qwen3-4B decoder layer, an isolated activation win reverses from saving `13 µs` to costing `346 µs` (still `+107.7 µs` dense and `+150.3 µs` under SplashAttention with a pre-fused `gate_up` producer). An isolated Gemma 3 RMSNorm win (`−11.8%`) reverses to `+2.03%` at 4,096 tokens, and QKV gains turn sub-additive under SplashAttention (losing `36–75%` of isolated savings).

## Build the Paper

From `paper/` with Tectonic 0.15.0:

```bash
tectonic -X compile main.tex --reruns 3
```

Or with standard TeX Live / TinyTeX (`pdflatex` + `bibtex`):

```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Verify the 26 tracked LaTeX source files against `paper/SHA256SUMS`:

```bash
cd paper && shasum -a 256 -c SHA256SUMS
```

## Reproduce the Study Analyses

The archived main-study and retest analyses run on CPU (`requires-python = ">=3.11"`, tested on Python 3.12; install `pip install -e ".[paper]"` or `matplotlib` for plotting scripts; no TPU required). From the repository root:

```bash
python -m paper.figures.replay_study results/agents-study-2026-12-15 trials.json
python paper/figures/unified.py trials.json
python paper/figures/sensitivity.py trials.json
```

See [paper/README.md](paper/README.md) for the full replay pipeline (including `retiming-2026-12-20/` checks and Figure 3 generation).

## Benchmark Quickstart (`tpu-kernel-bench`)

The benchmark contains **60 problems** (43 generated in `dataset/problems/`, 17 curated in `tasks/`) across four levels — **L1: 23, L2: 25, L3: 8, L4: 4** — totaling **235 workloads** (**150 timed**). Lean theorem coverage in `dataset/lean_coverage.json` (from `HJSang/tpu-kernel-lean`) stands at **20 checked**, **19 partial**, and **21 none**. The main study evaluated 58 single-device tasks (52 primary + 6 dev); `fp8_block_linear_deepseek` is excluded (baseline off on TPU v7x) and the 8-device expert-parallel MoE task was not run.

Install for CPU checks and development (`pip install -e ".[cpu]"` pins `jax==0.12.1`; on GPU or TPU hosts, set `JAX_PLATFORMS=cpu` so checks stay on CPU):

```bash
pip install -e ".[cpu]"
```

This also installs the console scripts `tkb-harness`, `tkb-score`, and `tkb-lower-check` (equivalent to `python -m tkb.*`).

Run the CPU test suite:

```bash
JAX_PLATFORMS=cpu pytest
```

Check a solution on CPU (small correctness-only workloads):

```bash
python -m tkb.harness <problem dir> --impl my.py --no-time --untimed-only --out check.json
```

Lower a solution for abstract TPU v7x on a CPU machine (catches Pallas TPU lowering errors without a TPU):

```bash
python -m tkb.lower_check <problem dir> --impl my.py
```

Score a solution on a TPU v7x host (install with `pip install -e ".[tpu]"` first):

```bash
./run_task.sh <task dir> my.py
```

`tkb/score.py` combines fresh-process timing files into strict rungs (each requires the one before). The baseline noise threshold per timed workload is the larger of `1.02` and the fastest baseline's slowest-to-fastest fresh-process ratio; R3 must also clear the candidate's own ratio:

- **R0:** fails correctness or execution.
- **R1:** correct on every workload.
- **R2:** R1 and no slower than the fastest baseline, within the noise threshold, on every timed workload.
- **R3:** R2 and faster than the fastest baseline, beyond both thresholds, on at least one timed workload.
- **R4:** faster on every timed workload and passes the composed check (not implemented yet, so never awarded).

To run coding agents in isolated CPU sandboxes, see [agents/README.md](agents/README.md). To add problems or open a PR, see [CONTRIBUTING.md](CONTRIBUTING.md); for dataset details and benchmark design rules, see [dataset/README.md](dataset/README.md) and [docs/rubrics.md](docs/rubrics.md).

## Repository Layout

```text
paper/          LaTeX source (main.tex, sections/, figures/*.pdf, refs.bib,
                neurips_preprint.sty, BUILD.txt, SHA256SUMS), tkb-paper-draft.pdf
                (38 pp.), facts.md, and analysis/figure scripts (figures/*.py)
results/        Compact archived data for the paper: agents-study-2026-12-15/
                (seeds, raw transcripts, sandbox UUIDs, and runner clutter removed)
                and retiming-2026-12-20/
tkb/            Core harness (harness.py), scorer (score.py), and TPU lower check (lower_check.py)
dataset/        43 generated L1–L3 problems, fixtures, manifest (tkb-v0.jsonl), Lean coverage
tasks/          17 curated benchmark tasks
validation/     TPU scoring, retest, stress, dispatch, layer, and AST solution-scan scripts
agents/         Sandboxed coding-agent runner, prompt, baselines, and summarizers
tests/          CPU test suite (self-checks, dataset and mutant checks, Lean cross-checks)
docs/           Design rules (rubrics.md), operator survey (survey.md), and v0 history (history.md)
run_task.sh     Fresh-process TPU scoring wrapper
pyproject.toml  Package metadata, CLI scripts, and optional deps (cpu, tpu, paper, shipped, agents, capture)
```

## Known Limitations & Data Privacy

- **Privacy:** Standalone `seed` files, embedded `"seed"` keys in `results/agents-study-2026-12-15/*.json`, raw agent transcripts, sandbox UUIDs (`sandbox`/`check_sandbox` in `meta.json`), `agent.err`/`codex_last.md`/`*.log` and empty `score.err` clutter, internal endpoints and runner paths, earlier pilots, and historical validation/per-task logs have been stripped or redacted. The repository history was reset to a single clean commit.
- **Scoring & safety:** No composed call-site check (R4 is never awarded), no hidden workloads beyond the per-run input seed (real-activation fixtures are public), and no OS sandbox on the TPU scoring host beyond static AST scanning (`validation/scan_solution.py`) and runtime monkeypatch checks.
- **Excluded / open tasks:** `fp8_block_linear_deepseek` is excluded on TPU v7x (baseline deviates ~2.3% on an outlier row); the 8-device MoE task needs a full host per process and was not scored.

## Citation

```bibtex
@misc{sang2026tpu_kernel_eval,
  title  = {From Agent Attempts to Decoder Layers: Where Isolated {TPU} Kernel Evaluation Breaks},
  author = {Sang, Hejian and Xu, Yuanda and Zhou, Zhengze},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
