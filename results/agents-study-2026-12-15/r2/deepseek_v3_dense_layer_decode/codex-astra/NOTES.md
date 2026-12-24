# Dense MLA decode

The Pallas kernel groups eight heads and visits only 512-token tiles containing visible rows, including the prepended current token. Block-diagonal queries turn eight independent QK products into one matrix multiplication. Keys and values expand separately in VMEM and round to bf16. A full float32 softmax separates the two passes. PV uses bf16 probabilities and float32 accumulation, and the output takes the diagonal head blocks. Double-buffered inputs, outputs and explicit scratch use about 13.5 MiB. XLA handles the shared positional scores and dense layers.

The source scan passed. TPU7x lowering passed all three shapes. The CPU harness passed all four small input sets. A separate eight-head test at lengths 0, 511, 512 and 1024 agreed with direct attention within 0.000008.

I estimate **1.7× for batch 8** and **2.1× for batch 32**. Tiling reduces expansion to 52% and 45% of baseline positions, respectively, and avoids streaming expanded KV through HBM. These estimates assume roughly a quarter of peak MXU throughput for expansion including attention overhead. TPU compilation and timing remain unverified.
