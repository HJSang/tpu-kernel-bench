# Retiming, dispatch, stress, and layer measurements (2026-12-20)

Compact archived outputs for the follow-up experiments documented in [paper/facts.md F14](../../paper/facts.md#f14-replacement-decisions-and-layer-measurements). See [paper/README.md](../../paper/README.md#reproduce-the-study-analyses) for the CPU replay commands that regenerate and verify these reports from `portable.json` and `results/agents-study-2026-12-15/`.

## Plan and frozen inputs

- `plan.html`: frozen internal selection plan (2026-12-20) binding the six original policies and first projection experiment.
- `choices.json`, `selection.json`: frozen program choices, file digests, and historical input bindings (`validation/freeze_choices.py`).
- `portable.json`, `calls.json`, `call-summary.json`, `noise.json`: compact timing records (1,442 processes; 3,482 series of 30 samples per clock) and summary checks (`validation/check_calls.py`).
- `historical.json`, `report.json`: original six policy rows before and after retiming.

## Selection, policy sweeps, and drift

- `paired-report.json`, `sensitivity-report.json`, `margins-retest.json`: paired policy comparisons, 10 vs. 0 large slowdowns in 250 pairs, fallback vs. substitution breakdown, and Figure 3 input (`paper/figures/decisions.py`).
- `policy-sweep.json`, `policy-cost.json`, `sweep-data.json`: threshold sweep results (`policy-sweep.json` covers all floors; `policy-cost.json` is the partial sweep prior to the 14 follow-up trials in `sweep-data.json`).
- `influence-report.json`, `phase-cost.json`, `restricted-tasks.json`, `cpu-coverage.json`: family influence ranges, paired-phase call-cost sensitivity, 41-task restriction, and the 27 missing historical CPU checks.
- `drift.json`, `oneshot.json`: 482 paired speedups across sessions and one-attempt selection comparison.

## Dispatch replay and compiled wrappers

- `dispatch.json`, `dispatch-replay-report.json`, `decision-audit.json`: source-line branch audit, arithmetic replay across mixed decisions, and single-attempt loss/crossing audits.
- `route-manifest.json`, `route-data.json`, `route-report.json`: ten post hoc same-chip compiled dispatch pairs (`validation/route_overlay/`, `validation/route_report.py`).

## Amendments, stress tests, and decoder-layer follow-ups

- `cpu/`: CPU checks for nine amended/follow-up tasks (`flash_attention_bwd`, `flash_attention_fwd`, `grouped_matmul_fwd`, `kda_fwd_bwd`, `moe_experts_deepseek_ep_shard`, `moe_experts_qwen3moe`, `mxfp4_linear_gptoss`, `ragged_paged_attention`, `rope_llama3`) plus `rope-witness.json`.
- `stress.json`, `stress-data.json`, `stress-report.json`, `followups.json`, `followup-report.json`: amended-shape retests and follow-up experiments.
- `hidden-masks.json`, `router-audit.json`, `rope-calibration.json`, `rounding-data.json`, `rounding-report.json`: plain-baseline masking/routing audits and explicit rounding checks.
- `layer-report.json`, `layer-repeat.json`, `extension-report.json`, `packing-report.json`: Qwen3-4B projection, SiLU packing, and Gemma 3 decoder-layer integration measurements.
- `operator-data.json`, `operator-report.json`, `hlo-excerpts.json`: 18 additional event traces (540 calls) and HLO excerpts.
