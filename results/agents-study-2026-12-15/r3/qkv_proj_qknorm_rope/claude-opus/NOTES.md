# qkv_proj_qknorm_rope — approach

One fused Pallas TPU kernel, grid (token tile i, column tile j). The j tiles walk wq, then wk, then wv
using clamped index maps, so idle operands keep their resident block and are never re-fetched. Each step
does a full-K (2560) bf16 matmul with f32 accumulation into VMEM scratch. The epilogue runs on
64-row x 128-lane chunks that stay in registers: bf16 round, per-head RMSNorm (f32 reduction,
HF roundings), and split-half RoPE (pltpu.roll by 64, sign folded into sin; exact bf16 rounding points).
V is just cast. cos/sin come from a tiny XLA op using the same formula as the baseline.
Prefill: tm=1024, tn=512 (x read once, weights 8x, ~35 MB VMEM). Decode: tm=64, tn=1024 (weight streaming).

Checked: CPU interpret correctness on odd_tokens (harness), on 64 tokens and 2112 tokens (padding,
several i tiles) against reference.py (all within tolerance); lower_check clean for all workloads; scan passes.
No TPU timing was available.

Expected: prefill around 2.5-3x (removes the unfused norm/RoPE HBM round trips; the work is MXU bound
at about 0.25-0.35 ms vs 0.93 ms). Decode around 1.5x (about 31 MB of weights streamed once at
~2.8 TB/s, about 12-13 us vs 20 us).
