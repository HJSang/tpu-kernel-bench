# scaled_embedding_gemma3

**Approach.** Plain XLA, cut to the two ops the math needs: one `lax.gather` of rows
(promise-in-bounds, as in the baseline) and one bf16 multiply by 73.5. The baseline's
`embedding[ids]` additionally emits a NumPy negative-index wrap (compare/add/select on the
ids) before the gather; ids are valid in-range token ids by contract, so it is dropped.
The HLO is otherwise identical to the baseline's.

I did not ship a Pallas kernel (per-row DMA gather + in-VMEM multiply): with no TPU here its
per-DMA cost could not be measured, the baseline already runs at ~19 ns/row, and a slowdown
on either workload forfeits R2.

**Checked.**
- `scan_solution.py`: clean. `lower_check`: all three workloads `null`.
- The official CPU harness check was OOM-killed here (four 2.8 GB tables, 15 GB RAM), so it
  did **not** run. Instead: one table from the harness's `make_inputs`, two id sets per
  workload (incl. ids 0 and vocab-1), checked with `harness.check` against `reference.py`:
  all pass, and outputs are bit-identical to the baseline on all three shapes.

**Expected speed (unmeasured guess).**
- decode_b64 (4.47 µs): maybe 0–20% faster, only if the id wrap is its own program step;
  if XLA fuses it into the gather, ~1.00x.
- prefill_8192 (0.156 ms): ~1.00x (same gather + multiply; the saved step is <1%).
