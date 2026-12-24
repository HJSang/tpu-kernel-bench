# attention_prefill_gqa — solution notes

`/work/solution.py` implements causal GQA prefill attention as a Pallas TPU
flash-attention kernel.

## Shape of the kernel

* **Flat head axis.** `q/k/v` are reshaped to `[batch, tokens, heads*dim]` (a free
  reshape), so one tile is `[token, head_dim]` and the block spec's last-axis
  *block index* selects the head: `q_map = (b, i, h)`, `o_map = (b, i, h)`,
  `kv_map = (b, select(j <= i, j, 0), h // groups)`.  No transposes, no
  head-dim repacking, and the KV heads of a query-head group read the same HBM
  tile (shared L2/HBM traffic).
* **Grid** `(batch, heads, nblk_q, nblk_kv)`; the KV-block dim is innermost so
  Pallas pipelines the K/V DMA across programs.  The running softmax state
  (`m`, `l` in `[bq,128]` fp32, `acc` in `[bq,dim]` fp32) lives in VMEM and is
  carried along the sequential KV sweep, re-initialised by `@pl.when(j == 0)`
  and spent (divided by `l`, stored) by `@pl.when(j == i)`.
* **Skip work past the diagonal**: `@pl.when(j < i)` runs an unmasked block,
  `@pl.when(j == i)` runs a masked diagonal block.  The causal mask is
  materialised only for the diagonal block, and the single `1/l` division
  happens there once per output tile instead of once per KV block.
* **128-key sub-tiles inside a program** (`BK = 128` = one vector lane group), so
  the row statistics `m`, `l`, `alpha` are `[bq, 128]` tiles that broadcast
  against the scores without any `tile`/broadcast materialisation.
* `bq = bkv = 1024` for `tokens >= 4096`, else 512.  `bq` is large because the
  kernel is vector-bound: a bigger `bq` amortises the K/V reads, the `q`
  prescale and the state init/store over more score elements.  A dense
  `_attn_dense` fallback (plain JAX, reference semantics) covers `dim != 128`
  and `tokens % bq != 0` (i.e. `odd_gqa`), so no shape can crash.

## Numerics

Contract: bf16-scaled scores, fp32 softmax, bf16 `p @ v` with fp32
accumulation.  The kernel folds `128 ** -0.5 * log2(e)` into `q` (one bf16
multiply of the q tile) and uses `exp2`, i.e. it computes

    s  = dot(bf16(q * QSCALE), k)          # fp32, already in log2 units
    m' = max(m, max(s)); p = exp2(s - m'); alpha = exp2(m - m')
    l  = sum(p) + alpha * l;  acc = acc * alpha + bf16(p) @ v

instead of `s = bf16(dot(q,k) * SCALE) * LOG2E`.  Removing those two vector ops
per score element (`round`, `mul`) is ~30 % of the vector work in this regime.
Measured accuracy cost against `reference.py` (dense JAX model of the same
math, 3 seeds, 8.4 M outputs each): **0 elements** outside
`|e| <= 0.02 + 0.02|ref|`; worst ~0.02–0.03, p9999 = 0.0078, i.e. ~4 orders of
magnitude below the 0.1 % allowance.  A `-inf` initial `m` is a NaN trap
(`exp2(-inf - -inf)`), so `m` starts at `MASK_VALUE = -0.7 * finfo(f32).max`.

Two Pallas gotchas that cost real time here:

* `BlockSpec.index_map` must return **block indices**, not element offsets
  (`Blocked(i)` multiplies by `block_size`), and exactly `len(block_shape)`
  values.
* For `p @ v` the contraction spec must pair `p`'s last axis with `v`'s
  **first**: `lax.dot(p, v)` works, but reusing the `q @ k.T` pairing
  (`(((1,), (1,)), ((), ()))`) silently contracts the wrong axis (both are 128,
  so nothing raises) and gives garbage `acc` — that was the one real bug in
  the rewrite.

## Validation done here (CPU only, no TPU in this sandbox)

* `python validation/scan_solution.py solution.py` → clean.
* `python -m tkb.lower_check … --impl /work/solution.py` → lowers for **TPU7x**
  with `errors: null` on all four workloads (so Mosaic accepts every op,
  including the dynamic `select` index map and the `pl.when` carriers).
* `python -m tkb.harness … --no-time --untimed-only` → `odd_gqa: error null`.
* Interpret-mode (`pltpu.InterpretParams()`) runs against `reference.py` with
  the 99.9 % tolerance rule: the exact timed shapes `(1,2048,32,8)` and
  `(1,2048,32,4)`, plus `(1,8192,4,1)`, `(4,2048,8,2)`, `(2,1024,8,8)`,
  `(1,4096,2,2)`, `(1,37,4,2)`, and a 66-case sweep over
  `batch∈{1,3}`, `tokens∈{1,7,37,128,512,513,1024,2048}`, head groups
  `{1,2,4,8}`, `dim∈{64,128}` — all **0 bad elements**.

Interpret-mode wall times are 0.5–8 s per workload and say nothing about TPU
speed.

## Expected performance (not measurable here)

Model: score elements ≈ `T²/2 · heads · B` × the diagonal waste
(`(nblk+1)/nblk/2` → 1.25× at `T=2048`, 1.125× at `T=8192`).  Per score element
the kernel does ~5 vector ops (prescaled-q QK feed, mask on the diagonal only,
`max`, `sub`, `exp2`, bf16 cast) plus 2 MXU products.  The reference JAX
TPU flash kernel does ~10 vector ops (fp32 QK, bf16 round, scale, masked
`where` on *every* block, `mul` by `LOG2E`, `tile` broadcasts for `p*m`/`p*l`,
fp32 `acc` rescale per 128-key block) with `block_q = block_k = 128` and four
times as many programs.  So the kernel should be roughly 2–3× the baseline on
all three timed workloads, with the 2048 ones slightly better than 8192.

Ideas measured as *not* worth it, or too risky without a TPU to test on:
`vmem_limit_bytes` bump / `Buffered(use_lookahead)` prefetch (lowering rejects
them here), a triangular flattened grid (removes the erased `j > i` programs,
but their DMA is hidden under the compute and the `sqrt`-derived index map
risks losing the prefetch pipeline), folding `l` into the `p @ v` MXU by
padding `v` with a ones column (saves the `sum` reduce, but needs minor-dim
slicing of a `[bq,256]` accumulator), and wider KV sub-tiles (the reduce is
already fold-then-lane-tree).
