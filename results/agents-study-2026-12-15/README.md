# Main agent study (2026-12-15/16)

Five agents made three attempts on each of 58 single-device tasks. Of **870 attempts**, 787 produced a file and were scored on TPU v7x.
The **52 primary tasks** account for 780 attempts, 706 submitted files and 623 correct submissions. The other six tasks helped develop the prompt and evaluator.

## Reproduce the current analysis

Run the following from the repository root on a CPU devbox with the archived study directory available.
The first command writes `trials.json` in the working directory. The other two commands read that file.

```bash
python3 -m paper.figures.replay_study results/agents-study-2026-12-15 trials.json
python3 paper/figures/unified.py trials.json
python3 paper/figures/sensitivity.py trials.json
```

The replay checks the primary scores against the original timing files and exports one record per attempt, including missing submissions.
It requires no TPU, model calls or transcript extraction. Scoring seeds (standalone files and embedded `"seed"` keys) and raw transcripts have been stripped from this cleaned snapshot.

[The evidence sheet](../../paper/facts.md) distinguishes the original experiment from the subsequent analyses.

- **F11** records the December 15–16 experiment and its initial analysis. `analysis.json` preserves that historical snapshot.
- **F12** replaces the exploratory scoring checks with matched replays that use all recorded process repeats and vary one scoring choice at a time.
- **F13** replaces the original bootstrap decisions with post-hoc exact paired tests across five outcomes. Use F13 for the current pairwise comparisons.

## What was run

| | |
|---|---|
| Agent rounds | 2026-12-15 23:34 - 2026-12-16 01:28 UTC (r1, r2, r3 started 2 min apart, 24 sandboxes in parallel) |
| A/A blocks | 2026-12-15 21:56 - 23:33 UTC (all 58 problems, before any solution was scored) |
| Solution scoring | 2026-12-15 23:56 - 2026-12-16 18:06 UTC |
| Agent sandboxes | AgentENV (E2B-compatible), template `tkb-agent-v3`, CPU only, JAX 0.12.1, no TPU |
| Budget per attempt | 45 minutes wall clock, high reasoning effort |
| TPU | one `tpuq` 2x2x2 v7x slice, 2 hosts x 4 chips, 8 TensorCores |
| Scoring host | 8 scoring processes, one TensorCore each, pinned with `TPU_VISIBLE_CHIPS` |
| Harness | `tkb/` + `validation/score_agents_tpu.sh`; the copy on the pod is byte-identical to the Mac working tree, fingerprint `fdb22c09...bde492` (sha256 of the sorted sha256 list of those files) |
| Driver | `agents/run_agents.py --budget-min 45 --parallel 24` (driver logs omitted from this snapshot) |

### Agents

Harness and model are evaluated together; this study does not separate them.

| dir name | harness | model |
|---|---|---|
| `claude-opus` | Claude Code | `claude-opus-5-5` |
| `claude-fable` | Claude Code | `claude-fable-5-2` |
| `codex-astra` | Codex | `gpt-6.3-astra` (ChatGPT login) |
| `pi-kimi` | pi | `kimi/kimi-k3.1` *(deployment suffix redacted)* |
| `pi-deepseek` | pi | `deepseek/deepseek-v4.1-flash` *(deployment suffix redacted)* |

Two internal endpoints in the planned roster returned 401 for the whole window and were dropped
before the study started, leaving these five.

### What each agent saw

`prompt.md` is the prompt, verbatim. It carries, for every task, the measured TPU time of the
fastest baseline (`baselines.json`, device clock unless a row says host clock). Each sandbox had the
harness, the task directory, and no TPU: the agent could check correctness on small workloads in
interpret mode and lower its kernel for an abstract TPU v7x device. Its only output was
`/work/solution.py`.

### How a solution was scored

Each block uses four fresh processes in the order **baseline, solution, solution, baseline** (ABBA).
The scorer adds a second block if any device sample on any timed workload in the first plain-JAX process (`baseline1.json`) is strictly below 10 microseconds.
This gives four processes per side instead of two. The trigger uses individual device samples and ignores workloads without device samples.
Additional comparators run separately in two processes each. The repeat rule was in place before agent scoring began.

- **R0** fails; **R1** correct on every workload; **R2** = R1 and no timed workload slower than
  1/tau_w; **R3** = R2 and faster than gamma_w on at least one workload.
- tau_w = max(1.02, baseline spread), gamma_w = max(tau_w, solution spread) - per workload.
- Timing uses the **device clock** ("XLA Modules" events on TPU:0 from the JAX profiler) when every
  process of every group reports device times, otherwise host wall time. `score.json` says which.
- Each workload is scored against the **fastest correct comparator** among `baseline.py`,
  `shipped.py` and any `*_xla.py`; `comparators.json` freezes their sha256. A comparator that is
  itself outside tolerance under this study's seed is skipped and logged - this happened for the
  Tokamax KDA backward kernel on `kda_fwd_bwd`.
- Standalone `seed` files, embedded `"seed"` keys in timing JSON files, raw `transcripts/`, sandbox UUIDs (`sandbox`/`check_sandbox` in `meta.json`), and runner clutter (`agent.err`, `codex_last.md`, `*.log`, empty `aa-process-check/**/score.err`) are omitted from this cleaned repository snapshot.

## Layout

```
prompt.md          the prompt every agent received
baselines.json     the baseline timing table embedded in the prompt
comparators.json   sha256 of every comparator used for scoring
comparators/       <task>/ - the timing processes of the non-baseline comparators
                   (shipped.py, *_xla.py), two per comparator, for the 13 single-device tasks (15 non-baseline comparator files)
analysis.json      original F11 summary from paper/figures/analyze_study.py
r1/ r2/ r3/        <task>/<agent>/ - one attempt
aa/                <task>/ - first plain-JAX self-comparison, without extra comparators
aa2/               second plain-JAX self-comparison with the short-workload repeat rule
aa-process-check/  four serial and four parallel self-comparisons on add_rmsnorm
remeasure/         <task>/<agent>__r<k>/ - 40 solutions re-scored in that second session (across 33 non-empty task dirs; 25 of 58 task dirs are empty)
```

(Standalone `seed` files, `transcripts/`, sandbox UUIDs, `agent.err`, `codex_last.md`, `*.log`, and empty `aa-process-check/**/score.err` files were removed from this cleaned repository snapshot.)

Per attempt (`r<N>/<task>/<agent>/`):

| file | what |
|---|---|
| `solution.py` | what the agent submitted (absent on the 83 attempts that produced no file) |
| `NOTES.md` | the agent's own notes |
| `meta.json` | harness, model, start/end, wall-clock minutes, exit code (sandbox UUIDs removed; deployment suffixes redacted) |
| `check.json`, `check.log` | the CPU interpret-mode recheck in a second, fresh sandbox with an untouched harness |
| `baseline1..4.json`, `solution1..4.json` | one timing process each, in the order they ran (`3..4` exist only for the 210 repeated short-workload attempts in `r*`, plus 11 in `remeasure/`; others have `1..2`) |
| `score.json` | the rung, per-workload speedups, thresholds, which clock, which comparator won |

(Driver logs, raw agent transcripts, `agent.err`, `codex_last.md`, and `*.log` files are excluded from this repository snapshot.)

## Results

Each row covers 156 attempts on the 52 primary tasks. The first two rates average attempts within each task and weight tasks equally.
The @3 columns report the share of tasks with at least one qualifying attempt in three.

| agent | P(>=R1) | P(R3) | correct@3 | R3@3 | median min | failures |
|---|---|---|---|---|---|---|
| codex-astra | 0.98 | **0.92** | 1.00 | 1.00 | 6.1 | wrong output 3 |
| claude-fable | 0.96 | 0.69 | 0.98 | 0.85 | 10.4 | wrong output 6, Mosaic 1 |
| claude-opus | 0.94 | 0.58 | 0.98 | 0.77 | 3.8 | VMEM 7, wrong output 2 |
| pi-kimi | 0.65 | 0.28 | 0.85 | 0.54 | 3.5 | Mosaic 23, VMEM 25, runtime 4, wrong output 3 |
| pi-deepseek | 0.47 | 0.17 | 0.69 | 0.38 | 3.6 | no solution 74, VMEM 6, Mosaic 2, wrong output 1 |

- **pi + DeepSeek produced no file in 83 of 174 attempts**, including 74 of 156 primary attempts.
  In 82 of those 83 cases (73 of 74 primary), the final response in `agent_end` recorded 16,384 output tokens, only `thinking` content and `stopReason=length`.
  This count covers one response. An attempt can include several responses.
  The remaining transcript (`r2/scaled_embedding_gemma3/pi-deepseek`) lacks an `agent_end` event. Its `meta.json` records 45.0 minutes against a 45-minute limit.
- The archived analysis reports costs of $104 for Opus and $465 for Fable.
  For pi and Codex, `analysis.json` reports median token counts but leaves `usd_total` null.

### Matched scoring checks

Among 458 correct submissions with geometric mean speedup above one, 39 regressed on at least one workload beyond its measured tolerance.
Eight more had no gain beyond noise. The remaining 411 earned R3.
The mean uses the same per-workload speedups as the recorded grades.

Across 780 primary attempts, switching to host timing changed 145 grades.
Restricting the baseline to plain JAX while keeping each recorded clock changed 19.
Applying the largest baseline threshold in each task to every workload changed two.
These counts include changes between any grades, even when the R3 count stays the same.

### Paired comparisons

Correctness uses all 52 primary tasks. Each performance comparison uses the tasks both agents solved in all three attempts.
We test four performance outcomes on those tasks. A gain requires speedup strictly above the workload’s `gamma_w` threshold.

- **Any gain** counts a gain somewhere, even if another workload regresses.
- **R3** requires a gain somewhere and no regression beyond tolerance anywhere.
- **Selective** counts R3 submissions that improve only some timed workloads.
- **Every** requires a gain on every timed workload.

The post-hoc exact test assumes the two agents’ labels can be exchanged independently for each task under the null, keeping all three attempts together.
One Holm correction covers all 150 exploratory tests, comprising five main outcomes and ten sensitivity checks per pair.
Correctness distinguishes six pairs and R3 distinguishes two. Together they distinguish seven of ten pairs.

On 46 shared tasks, Astra and Opus earned 128 and 87 R3 grades out of 138 attempts each. Requiring a gain on every workload gives 76 and 80.
On 48 shared tasks, Astra and Fable earned 134 and 102 R3 grades out of 144 attempts each. The stricter counts are 76 and 55.

## A/A controls

Both sides ran plain JAX without extra comparators. These controls test the timing procedure with identical implementations.
In the first session, 57 of 58 controls tied at R2. The exception was a false R3 on `add_rmsnorm`, where a shift of about 0.17 microseconds mattered for a 3.2-microsecond decode call.
[Four serial repeats](aa-process-check/README.md) produced two false regressions even on an otherwise idle device.
That observation motivated the second block for short workloads described above.

In a second session on the same node with the same seed and reference cache, all 58 controls tied (`aa2/`).
All 40 resubmitted solutions kept their grades (`remeasure/`), including six R0, 15 R1 and 19 R3.
These repeats do not test sensitivity to a fresh seed or different hardware.

During validation, the `qwen3_30b_a3b_layer_decode` baseline failed its numerical check because a fixed logit gap of 0.01 was smaller than one bfloat16 step above 2.
We changed its tie rule to a gap under two bfloat16 steps and verified that deliberately incorrect implementations still failed.
The archive contains the rescored task under this corrected rule.

## Caveats

- Standalone `seed` files, embedded `"seed"` keys in timing JSON files, sandbox UUIDs, and runner clutter (`agent.err`, `codex_last.md`, `*.log`, empty `score.err`) were removed from this snapshot.
- In the external unredacted archive, transcripts are raw model output containing whatever the models wrote, unreviewed (`transcripts/` is excluded here).
- The eight-device expert-parallel MoE problem was not run (it needs a whole host per scoring
  process) and `fp8_block_linear_deepseek` is excluded (its own baseline is 2.3% off on an outlier
  row).
