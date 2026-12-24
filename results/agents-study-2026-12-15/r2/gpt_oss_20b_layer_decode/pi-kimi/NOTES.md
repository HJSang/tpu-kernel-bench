Implemented two main optimizations in `/work/solution.py`:

- Replaced dense all-token/all-expert MoE evaluation with expert-sorted grouped matmuls using JAX’s Pallas Megablox GMM. Small row tiles avoid the large padded compute of dense evaluation, and empty experts skip weight processing. Routing, bf16 rounding, biases, activation, and weighted accumulation follow the baseline.
- Added a fused Pallas decode-attention kernel over 128-position cache blocks. It processes only visible cached positions, includes the new K/V token and attention sink, uses online softmax, and avoids materializing full score/probability tensors.

The implementation passes the four-set CPU correctness check on `odd_batch_cache`, the solution scanner, and TPU7x lowering for all three workloads.

Expected speedup: roughly 1.4–1.8x on `decode_b8_ctx8192`, where many experts are unused and the average visible context is much shorter than capacity; roughly 1.1–1.35x on `decode_b64_ctx4096`, primarily from fused/ragged attention and reduced MoE compute. Exact gains depend on GMM tiling and routing distribution, but neither workload retains the full dense attention path.
