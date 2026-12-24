Decode (64 tokens) should run at 1.0× the baseline speed. It uses the same JAX operations, as does the 37-token workload.

For prefill (8,192 tokens), I expect roughly 2–4× speedup. The bf16 logit bits and reversed expert ID fit in one exactly representable float32 integer key. Transposing tiles puts 1,024 independent tokens in each vector. A Pallas sorting network combines sorted groups of eight, discarding the lower half at each merge. This takes 1,088 vector min/max operations per tile with no cross-lane reductions. Softmax runs only on the eight winners because the original denominator cancels. Double-buffered kernel inputs and outputs use about 1.06 MiB of VMEM.

The scanner, untimed CPU harness and TPU7x lowering for all shapes passed. I also checked all finite bf16 encodings, exhaustively tested the sort and merge on binary inputs, and verified one padded block in TPU interpret mode, including ties.

No TPU was available. The prefill estimate depends on transpose cost and compiler scheduling.
