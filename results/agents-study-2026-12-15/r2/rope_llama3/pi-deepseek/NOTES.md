# rope_llama3 — fast TPU v7x implementation

## Approach
`/work/solution.py` is a single Pallas TPU kernel (one `tpu_custom_call` per
call, no other XLA kernels, no host work at runtime).

* Grid over token blocks (128 tokens for 8192, one program for 37/64). All six
  HBM<->VMEM copies use `pl.Buffered(2)`, so DMA of block *i+1* overlaps math
  of block *i*.
* Per block: fp32 angle = `positions[:,None] * inv_freqs[None,:]`, `cos/sin`,
  rounded to bf16 and widened back — bit-identical table to the baseline.
* `inv_freqs` is computed in NumPy float32 exactly like `reference.py` (JAX's
  table differed in 13/64 entries) and is indexed per program so its load has a
  moving window and is prefetched.
* Rotation keeps the two 64-wide head halves as separate values
  (`a*cos - b*sin`, `b*cos + a*sin`), avoiding full-width lane shuffles;
  the concatenate happens only at the bf16 store.

## Checks
`scan_solution.py` clean; `tkb.lower_check` no errors on all three workloads;
full CPU harness passes (all three shapes); abstract-TPU lowering inspected.

## Expected speedup
Prefill: baseline is ALU-bound at ~24% of peak bandwidth; removing the
materialised table and the mask/pad work gives ~1.4-2x. Decode: 1 kernel
instead of ~3, ~1.5-2x.
