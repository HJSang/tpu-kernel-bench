**Approach.** Absorbed MLA. The baseline expands the latent cache through `w_kvb` for each head, over the
whole 4097-slot capacity: about 1.1 / 4.4 TFLOP for b8 / b32. Instead:
- `q_lat = W_k[h] @ q_nope` (Pallas kernel reading `w_kvb` in its native layout).
- A Pallas flash-decode kernel with grid (batch, 1024-slot blocks) and online softmax in f32. It starts from
  the new token, masks with `where`, and clamps its index_map using
  the scalar-prefetched `seq_lens`. Blocks past `seq_len` are never DMA'd or computed.
- Value up-projection in a second Pallas kernel, using a hi/lo bf16 split of the f32 latent output.
- Projections and the MLP are plain XLA GEMVs.

**Checked.** The CPU harness passes. lower_check gives null errors on all workloads. scan_solution is clean.
On the real b8 workload (seq_len 0 to 4096), worst hidden error is 0.69x the tolerance; the baseline gets
0.71x on similar inputs. `new_c_kv`/`new_k_pe` match exactly.

**Expected speed.** About 1.17 GB of weights is about 0.42 ms at 2.8 TB/s. Attention reads at most about
40/150 MB of cache. Expect about 0.5 ms (b8) and about 0.55 ms (b32), against
5.17 / 18.3 ms: roughly 10x and 30x. Not measured on a TPU.
