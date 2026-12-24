# Is the short-workload noise per process or per node?

The A/A block of `add_rmsnorm` scored R3 in the first pass (`../aa/add_rmsnorm/`), which a baseline
scored against itself must never do. Its decode workload runs 3.2 microseconds, so a fraction of a
microsecond decides the rung. The question was whether that came from chips sharing a node - eight
scoring processes on one slice - or from the process itself.

So the same block was run eight more times with **two processes per side**, the rule in force at the
time: four runs serially, one core at a time with nothing else on the node (`aacheck-ser-*`), and
four in parallel on four cores (`aacheck-par-*`).

| run | decode b64 | prefill 8192 | rung |
|---|---|---|---|
| ser-0 | 0.974 | 1.001 | **R1** |
| ser-1 | 1.007 | 0.998 | R2 |
| ser-2 | 0.973 | 1.000 | **R1** |
| ser-3 | 1.001 | 0.999 | R2 |
| par-c0 | 1.001 | 1.000 | R2 |
| par-c1 | 1.002 | 0.997 | R2 |
| par-c2 | 1.024 | 1.000 | R2 |
| par-c3 | 0.994 | 0.997 | R2 |

It appears **in both**: serially, two of four runs land outside the 2% band (a baseline 2.7% slower
than itself), and in parallel one run reaches 1.024. An idle node does not fix it, so it is a
property of a process, not of chips sharing a node - about one process in seven runs roughly
0.17 microseconds slower than the rest for its whole life.

The fix is not isolation but more processes: every task with a timed workload under 10 microseconds
is scored with two interleaved blocks, four processes per side, which is what `../aa2/` and every
solution in this bundle use. Under that rule `add_rmsnorm` scores R2.

Only the scores are kept here; the timing processes' own result files are in each run's
`add_rmsnorm/aa-baseline/`.
