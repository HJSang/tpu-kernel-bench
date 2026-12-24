# gelu_tanh_and_mul — approach

Single Pallas TPU kernel (no grid) with a hand-rolled DMA pipeline. `gate_up` and `out` stay in HBM
(`pl.ANY`); gate and up chunks are DMA'd directly from the fused array (no split copy) into a 4-slot
VMEM input ring (3 chunks always in flight), and outputs go back through a 3-slot async writeback ring.
Top-level `pl.Buffered(3)` doesn't lower on this version, so I wrote the ring by hand.
- Prefill (4096): 16-row full-width chunks (contiguous 43 KB rows, 256 chunks).
- Decode (64) / odd: all tokens, 1536-column chunks (14 chunks).
Compute: f32 GELU-tanh (one EUP tanh), rounded to bf16, then a bf16*bf16 multiply (exact product, so the
rounding matches f32-multiply-then-round).

Checked: CPU interpret correctness for T=7, 64, 256 vs the float64 reference (max error 0.15 of the
tolerance, no failures); harness untimed check passes; lower_check for TPU v7x clean on all workloads; scan passes.

Expected: prefill is HBM bound (528 MB, ~0.19 ms at 2.8 TB/s), so ~0.19–0.195 ms vs 0.209 (~1.07x).
Decode moves 8.25 MB (~3 µs at full bandwidth), so ~3.5–4 µs vs 5.33 µs (~1.3–1.5x), thanks to the deep
in-flight DMA queue and a small prologue.
