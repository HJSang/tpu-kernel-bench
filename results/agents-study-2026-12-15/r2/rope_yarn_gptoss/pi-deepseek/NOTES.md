# rope_yarn_gptoss — approach

**What I shipped** (`/work/solution.py`): plain JAX, one fused elementwise expression.
`phase = positions[:,None] * INV_FREQ`, `cos/sin` in f32 x attention factor, **rounded to
bf16 then widened**, then `rotate(x) = concat(x1*cos - x2*sin, x2*cos + x1*sin)` computed
in **f32 with a single bf16 rounding of the result** instead of the baseline's bf16
rounding of every product and sum.

**Why faster:** identical memory traffic (151 MB at 8192 tokens; each byte read and written
once), but per element the arithmetic drops from ~10 ops (4 bf16 muls + 2 bf16 add/sub, each
legalized with f32<->bf16 converts) to ~4 (convert-in, mul, fma, convert-out) — a ~2.5x
cut in vector-unit work, which is what a 1.54 TB/s (55% of copy peak) elementwise kernel
most plausibly runs into. Small decode (64 tokens) is latency/instruction bound, so the
shorter op chain should help there too.

**Checked:** CPU harness `--no-time` on all three workloads (4 input sets each,
`error: null`); the full f64 oracle on 37/64/8192 tokens for 5 seeds — worst element at
0.76x of the rtol/atol limit, zero elements out; `tkb.lower_check` for TPU7x: all null;
`scan_solution.py` passes. No Pallas/kernel tricks, nothing compiled or timed at run time.

**Expected:** ~1.2-1.5x on prefill_8192, ~1.1-1.4x on decode_b64; no workload slower.
