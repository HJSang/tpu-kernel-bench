# ragged_paged_attention — notes

**Not run on a TPU.** Speedups are estimates; Mosaic's backend compile is untested.

## Approach
One `pallas_call` (grid of 1), `while_loop` over sequences. Per sequence it DMAs only the pages `kv_len` needs (double-buffered, next sequence prefetched), then runs online-softmax over 256-token KV chunks with f32 state. All 8 query heads share one matmul per KV head (selected by row). Decode sequences use a 2-token (16-row) query block; multi-query sequences use 32 tokens. The shipped kernel instead fetches every page and computes 128 rows × the whole cache per sequence. Shapes that are not tile-aligned (the two tiny workloads) take a dense f32 XLA path.

## Checked
- `scan_solution`: clean. Harness tiny check: both null. `lower_check`: all five null.
- Pallas path in interpret mode vs float64 reference on all five shapes plus extra ragged cases (0/1/2-query sequences): max abs error ≤ 0.008.
- Lowered MLIR compared with the shipped kernel: same op set and matmul signatures.
- Untested: the TPU-only strided uint32 K/V load (interpreter cannot run it; mirrors shipped).

## Expected (estimates)
- decode_s128_kv1024: ~3× (half the pages, 16 rows not 128)
- decode_s128_kv2048: ~3×, same reason
- mixed_s8_t128_kv1024: ~2× (fewer rows)
