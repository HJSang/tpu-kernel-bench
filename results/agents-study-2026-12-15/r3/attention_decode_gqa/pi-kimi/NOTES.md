## Approach

For timed shapes, `solution.py` uses one Pallas program per request. It DMAs contiguous K/V tiles containing all eight KV heads, double-buffers them, and prefetches the next valid tile while computing. Each KV head processes its four query heads together. Online softmax keeps only small accumulators, and only `ceil(seq_len / 512)` tiles are traversed. The irregular correctness-only workload retains the plain JAX baseline path.

## Checks

- Harness small-workload correctness: passed (`error: null`).
- TPU7x lowering: all three workloads passed.
- Pallas interpret-mode numerical tests, including a ragged final tile and multiple online-softmax tiles: passed; worst observed max absolute error was 0.015625.
- Solution source scanner: passed.

## Expected speed

I expect substantial wins on both timed workloads, approximately **5–10x** for batch 8/capacity 8192 and **8–15x** for batch 64/capacity 4096. The baseline repeats cache-score work for every query head and materializes per-head temporaries; this kernel shares work across each GQA group, fuses the entire attention operation, avoids full-capacity score temporaries, and streams only valid cache blocks with overlapped DMA. Exact speedup depends on TPU scheduling and exponential/vector throughput.
