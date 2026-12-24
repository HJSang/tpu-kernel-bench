The prefill Pallas kernel streams 128 tokens per block. It processes 16 rows at a time, keeps the float32 activations and row scales in VMEM, and broadcasts each adjusted weight once per block. It rounds the post-attention norm to bf16 before the residual add. The second norm reads the stored bf16 sum on chip. Double-buffered blocks and scratch total about 13.4 MiB before compiler overhead.

The scanner, small CPU harness check, and TPU7x lowering for all shapes passed. I also checked the kernel in TPU interpret mode using the small inputs rearranged into two 32-row blocks. Both outputs passed against the float64 reference for all four cases.

Estimated speedups, without TPU measurements

- Decode B64 — 1.0×. The JAX path produced identical StableHLO to the baseline locally.
- Prefill 8192 — about 1.1–1.3×. One read of each activation input and one write of each output move 352 MB. At an assumed effective 2.0–2.4 TB/s with overlapped transfers, that takes 147–176 µs versus 190.5 µs. Vector reductions and VMEM traffic are the main uncertainties.
