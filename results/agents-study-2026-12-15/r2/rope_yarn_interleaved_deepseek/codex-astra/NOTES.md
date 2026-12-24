The prefill Pallas kernel processes 16 tokens per block. A 32-bit word holds the same feature of two adjacent bf16 heads. One lane gather expands each row to [a, b, b, a]. Multiplying by [cos, cos, −sin, sin] uses all 128 lanes. Adding the two halves produces the required output directly. Angles and the shared key use the baseline JAX arithmetic.

Double-buffered query, output and coefficient blocks total about 2.01 MiB including lane padding. The kernel requests no scratch.

The static scan and TPU7x lowering passed for all shapes. The 37-token CPU interpret check passed all four input sets. An additional 37-token case including positions 0, 4096 and 160000 matched the JAX baseline exactly.

Estimated speedups without TPU measurements

- Prefill 8192 — 2–4×. The kernel streams queries once in and once out, keeping the expanded products in registers. Even with 128-lane padding, the bandwidth floor is about 0.19 ms against 1.454 ms baseline. Permutation throughput and scheduling are uncertain.
- Decode 64 — 1.0×. The baseline path produces identical TPU StableHLO operations.
