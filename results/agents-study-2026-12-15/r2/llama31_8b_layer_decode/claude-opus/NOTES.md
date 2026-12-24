# llama31_8b_layer_decode: approach

- **Projections and MLP** stay in XLA with the same bf16/f32 rounding points as the baseline. They stream about 436 MB of weights, are bandwidth-bound and are already close to the roofline.
- **Attention** is a single-step Pallas kernel (`grid=(1,)`, caches left in HBM via `pl.ANY`):
  - A manual 3-deep ring of DMAs fetches 256-token K/V chunks, only for chunks below `seq_lens[b]`.
  - Prefetch runs across request boundaries and skips empty requests.
  - Unlike the baseline, there is no concat copy and no read of the full capacity.
- **Per chunk**, the `(256, 8, 128)` buffer is reshaped to `(2048, 128)`, the same pattern ragged-paged-attention uses. Then:
  - one NT matmul `q(32,128)·Kᵀ` gives `(32, 2048)`;
  - a mask keeps column `t*8+h` only where `h == hq//4` and `t < len`;
  - online softmax in f32, with scores rounded bf16 → scale → bf16 as the contract requires;
  - `p(bf16)·V` lands directly in `(32,128)`.
- **The new token** starts the online softmax, so p = 1 for it.

**Checks:**
- CPU interpret run of the harness: odd workload passes.
- Standalone attention test (wraparound, empty requests, partial chunks): max error 0.002 against a float64 oracle.
- `lower_check`: all workloads `null`.
- `scan_solution`: clean.

**Expected speedups (HBM bound):**
- b1: about 1.05×. Weights dominate; the gain is skipping the concat and the tail.
- b8: about 2×. Reads 37k valid tokens (152 MB) instead of copying and reading 65k.
- b64: about 3.5×. Reads about 545 MB of KV instead of over 1 GiB plus the concat copy.
