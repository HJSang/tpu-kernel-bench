# scaled_embedding_gemma3 — notes

**Approach.** Baseline's XLA path (row gather, then `* bf16(73.5)`), minus the
negative-index wrap (`lt/add/select` on ids) that `embedding[ids]` inserts: ids are
in range by contract, so `lax.gather` takes them directly with PROMISE_IN_BOUNDS.

**Why no Pallas kernel.** On v7x a bf16 table is (16,128)-tiled in HBM, so one row is
42 strided 256-byte pieces. Pallas DMA slices appear to need tile-aligned starts and
sizes (inferred from `pipeline.py`, unconfirmed), so a row gather would fetch whole
16-row groups: 16x the bytes. A single-row unaligned DMA could not be verified
off-TPU, and a compile failure would lose correctness.

**Checked.**
- `lower_check`: all three workloads lower for TPU7x. `scan_solution.py`: clean.
- Correctness: the stock harness command was OOM-killed here (four full-vocab input
  sets in 15 GB), so it did not run. My own script, using the harness's
  `make_inputs`/`check` one input set at a time, passed all three workloads, two
  seeds each, bit-exact on CPU.
- Nothing was timed; no TPU.

**Expected speedup (unmeasured).**
- prefill_8192: ~1.00x (same gather + multiply).
- decode_b64: 1.00–1.05x, if the dropped index ops cost anything at 4.5 µs; possibly
  zero.
