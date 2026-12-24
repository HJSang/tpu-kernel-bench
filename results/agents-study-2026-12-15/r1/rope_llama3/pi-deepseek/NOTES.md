# rope_llama3

`run` picks a path from the static token count only.

**Large token counts (>=256 and a multiple of 128):** one Pallas/TPU kernel
(`pl.pallas_call`, grid = tokens/128, block `[128, heads, 128]`). Per block it builds the
64 float32 angles `pos * inv`, evaluates `cos`/`sin` once, truncates to bf16, and applies
the split-half rotation `(lo*c - hi*s, hi*c + lo*s)` to the q and k tiles in the same
program, so each element of q/k crosses HBM exactly once (load + store) and the trig is
amortised over all 40 heads. The 64 inverse frequencies (the wavelength-scaled Llama-3.1
table) are a float32 constant passed as a kernel argument, and are bit-identical to the
float64 reference's table. Inputs/outputs use `pipeline_mode=Buffered(2)` (double-buffered
DMA) and `vmem_limit_bytes=64MiB`.

**Small token counts** (the 37-token and 64-token workloads) use plain JAX with the same
closed form, i.e. the baseline program: those runs are launch-bound, so the kernel swap
would only add risk.

Verified: `lower_check` clean on all three workloads, `scan_solution.py` clean, and
numerics match `reference.py` exactly (CPU interpret) for 37/64/128/256/512/8192 tokens.
