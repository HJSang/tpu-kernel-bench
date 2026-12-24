# Experiment data

The dates in directory names refer to the original runs. [The evidence sheet](../paper/facts.md) links measurements to the paper.
For the main study, F11 documents the original experiment and analysis, F12 supersedes its exploratory scoring checks, and F13 supersedes the original pairwise inference.
The [reproduction instructions](agents-study-2026-12-15/README.md#reproduce-the-current-analysis) use the archived timings and require no TPU.

The [fixed selection plan](retiming-2026-12-20/plan.html) and [retest guide](../paper/README.md) distinguish the new measurements from the historical trial archive.

## Included studies

| directory | what | facts |
|---|---|---|
| [`retiming-2026-12-20/`](retiming-2026-12-20/README.md) | 206 frozen submissions from the original pool, 66 self-comparisons, amended tasks, and compiled layer experiments. Supplementary thresholds, event traces, the one-attempt analysis, and ten compiled dispatch pairs are post hoc. | F14 |
| [`agents-study-2026-12-15/`](agents-study-2026-12-15/README.md) | **Main study.** Five agents made 870 attempts over 58 tasks in three rounds. TPU v7x scored 787 submissions. The primary analysis uses 780 attempts on 52 tasks. All 58 tasks have plain-JAX self-comparisons. Standalone `seed` files and raw `transcripts/` were removed from this repository snapshot. | F11–F13 |

Earlier pilots (`agents-pilot-2026-11-28/`, `agents-pilot2-2026-12-12/`), the clock-check smoke run (`smoke-v3-2026-12-14/`), historical validation sweeps (`validation-*/`), and per-task bring-up logs were removed when cleaning this repository for the paper.

## Conventions

- A timing run writes one JSON per process. `baselineN.json` / `solutionN.json` are fresh processes in the order they ran; `score.json` is the rung the scorer gave.
- For a single grade, supply `tkb.score` with every baseline and solution process plus any eligible comparator files. The main study replay collects these automatically.
- **Privacy:** Standalone `seed` files, embedded `"seed"` keys in timing JSON files, raw transcripts, and internal runner paths/slice IDs have been removed.
