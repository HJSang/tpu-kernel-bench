# token_logprob_fwd_bwd solution

**Approach.** One Pallas kernel, grid over blocks of 8 rows. Each step holds 8 whole rows in VMEM
(4.9 MB at V=151936, 7.9 MB at V=248320; double-buffered, VMEM limit raised). Three passes over
1024-lane chunks: the row max, then the sum of exp(x−max), then dlogits = (−g/s)·exp(x−max).
Token ids and cotangents are scalar-prefetched. Per row, one aligned 128-lane load gathers x[t]
and a masked add puts +g on the target. HBM traffic is the minimum, one read plus one write; the
baseline does 2–3× that. Shapes with V not a multiple of 128 (only the untimed workloads) use the
baseline's XLA path.

**Checked.** CPU interpret run against the float64 reference on my own shapes (saturated logits,
targets at 0, V−1 and repeated): error ≤0.005× the bound. The harness correctness workloads pass,
lower_check reports no errors, and the scan is clean.

**Expected speedup** (bandwidth-bound plus one block of pipeline fill): qwen3_m64 ~32 vs 68 µs (~2×),
qwen3_m256 ~115 vs 278 µs (~2.4×), qwen35_relaxed_m64 ~50 vs 108 µs (~2×).
