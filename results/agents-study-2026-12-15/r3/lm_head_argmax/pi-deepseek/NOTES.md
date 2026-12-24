# lm_head_argmax — fused streaming LM head

`/work/solution.py` is one Pallas/Mosaic TPU kernel. One program streams all of
`lm_head` out of HBM once (in `[hidden, 1024]` column tiles, async double
buffered via `emit_pipeline` + `pl.Buffered(2)`) and keeps a running
`(max logit, token id)` in VMEM scratch, so the `[batch, vocab]` fp32 logit
matrix never round-trips through memory — the write+read plus a second launch
is the baseline's only extra cost (10% of its bytes).

Details that matter:
- logits accumulate in float32 (`preferred_element_type`) and the max is taken
  before any rounding; ties resolve to the lowest token id (strict `>` across
  tiles, `min(where(logits == tmax, lane, BIG))` in-tile).
- batch is padded to a multiple of 8 (MXU subrows); extra rows are dropped.
- the vocab tile is capped by a 24 MiB VMEM budget for the double buffer and
  the ragged tail is a multiple of 128, so no DMA goes out of bounds (a column
  mask covers other vocab sizes).
- host (`interpret`) runs pass `Tiling.SPARSE_CORE` (that query needs a real
  device).

Validated: scan OK, all four workloads correct under `tkb.harness --no-time`
(host interpret), `tkb.lower_check` clean on TPU7x at every shape. Expected
win: b64 (fewer bytes); b1 is bandwidth bound like the baseline.
