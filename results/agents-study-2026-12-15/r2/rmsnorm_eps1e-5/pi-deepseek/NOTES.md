# rmsnorm_eps1e-5 — fused single-pass Pallas TPU kernel

**Approach.** One Pallas kernel over row blocks keeps a tile of *complete* rows
(128x4096 bf16, 1 MB) in VMEM: reduce `sum(x*x)` in f32, apply
`rsqrt(mean+1e-5)`, multiply by the f32 weight, store bf16. x is read once and
`out` written once — 128 MB of HBM traffic vs the baseline's 192 MB — and one
TPU program replaces the baseline's two on decode. Input/weight/output windows
use `pl.Buffered(2)` so copies overlap the previous iteration's arithmetic.
`_TARGET_BM` shrinks to the row count for decode (64 rows -> one program, one
DMA in, one out). Non-tileable shapes (rows%8, hidden%128: `odd_rows`) take the
plain baseline path.

**Precision.** f32 statistics, one bf16 rounding instead of the reference's two
(<= 1 bf16 ulp). Worst error measured 0.35x of the rtol/atol limit on every
workload — the same margin as the baseline (0.36x).

**Checked.** `--no-time` harness on all three workloads x4 input sets (all
null), TPU v7x lowering (all null), scan clean, VMEM ~14 MB < 32 MiB.

**Expected speed.** Decode 3.25 -> ~1.8-2.2 us (one launch, not two: 1.5-1.8x).
Prefill 64.6 -> ~48-55 us (1.2-1.35x): 1.5x less traffic, one fewer pass over x,
same ~6 vector ops/element.
