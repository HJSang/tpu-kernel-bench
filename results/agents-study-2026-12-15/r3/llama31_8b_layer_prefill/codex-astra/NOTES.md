# Llama 3.1 8B prefill

I split queries into static blocks and restricted each block to the KV prefix ending at its last query. Each row gets one complete float32 softmax before bf16 rounding. Four query heads share each KV head through batched dots. The projections and MLP stay in XLA.

The scanner, four CPU harness input sets for odd_tokens, and TPU7x lowering for all three shapes passed. Small multi-block CPU tests matched dense GQA exactly, including partial final blocks. I checked the timed dot shapes in TPU StableHLO.

## Estimated whole-layer speedups (no TPU measurements)

* **2,048 tokens — 1.07×.** Four blocks of 512 remove 37.5% of score entries and the corresponding value products.
* **8,192 tokens — 1.30×.** Eight blocks of 1,024 remove 43.75% of entries. Quadratic attention accounts for more of this run.

Fitting linear and quadratic costs to the supplied timings gives about 0.43 and 6.84 ms of quadratic work respectively. The estimates allow for extra slicing, KV reads and smaller dots.
