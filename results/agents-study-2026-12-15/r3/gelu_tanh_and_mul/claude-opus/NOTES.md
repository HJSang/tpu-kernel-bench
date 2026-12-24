# gelu_tanh_and_mul — approach

One fused Pallas TPU kernel. `gate_up` is passed in twice, with two BlockSpecs: the gate block
uses column-block index `j` and the up block uses `j + 21504/bc`. That way the split never
makes a copy and every byte goes through HBM exactly once (read 2·T·21504 bf16, write T·21504 bf16).
Inside a block, a fori_loop works through (16 rows × 896 lanes) chunks so the f32 temporaries stay
in vregs. Per element: gelu-tanh in f32 (tanh on the EUP), rounded to bf16, times `up` in bf16,
rounded to bf16. This follows the contract.

Tiling:
- prefill 4096: blocks of (256, 5376), grid 16×4, about 16.5 MiB double-buffered, VMEM limit 48 MiB.
- decode 64: blocks of (64, 2688), grid 1×8, so DMA overlaps compute and the exposed prologue is small.
- odd T ≤ 256: one full-row block, no inner loop.

Checks: CPU interpret correctness on odd_tokens, T=32 and T=512 (the looped path). Max error was
0.003 of the tolerance. lower_check gave null errors for all workloads, and scan_solution passed.

Expected speed (not measured, there is no TPU here):
- prefill: about 528 MB of traffic, roughly 0.19 ms at 2.8 TB/s, against 0.209 ms → about 1.05–1.1×.
- decode: about 8.3 MB, roughly 3 µs plus pipeline overhead, against 5.3 µs → about 1.3–1.6×.
