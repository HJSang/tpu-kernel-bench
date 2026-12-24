## Approach

Kept XLA’s bf16 projections, norms, RoPE, output projection, and MLP. Replaced padded-cache concatenation and dense attention with a Pallas streaming GQA kernel. One program per request loads contiguous 256-token K/V tiles for all KV heads, uses double-buffered asynchronous HBM DMA, and reads only ceil(seq_len/256) tiles. It maintains online float32 softmax state for all 32 query heads, initializes with the always-visible new token, masks only the final partial tile, and leaves both caches untouched.

## Checks

- `scan_solution.py`: clean.
- TPU v7x lowering: all three workloads returned `null` errors.
- CPU correctness harness: passed with seeds 0 and 17, covering empty, partial, and full caches.
- Scoped VMEM: approximately 2 MiB for K/V double buffers plus small activations, below 32 MiB.

## Expected speed

Approximately **1.3–1.6x** on batch 8/context 8192 and **1.6–2.0x** on batch 64/context 4096. The latter avoids roughly half the valid-cache traffic and all full-capacity cache concatenation/traffic; the former has less padding waste but still avoids concatenation and dense poisoned-slot attention. Unchanged projection/MLP work limits end-to-end gains.
