Implemented a vendored, shape-static Pallas SparseCore pipeline: physical-page resolution, four-stream indirect packed-cache gather, DSV4 FP8 dequantization, and pipelined BF16 TensorCore QK/PV attention with float32 softmax/SWA/sink state. CPU checks use the equivalent materialized-XLA path; TPU lowering uses the Pallas path.

The timed shapes retain the full 128-token chunking. Mixed prefill uses attention batches of 30 rather than 15, halving attention grid/program overhead while staying within the 64 MiB VMEM budget. Page-table resolution uses 16-token blocks rather than 8. Decode keeps its effective batch of 12 and the shipped four-stream gather.

Checked `scan_solution.py` (clean), all three untimed CPU workloads (all `error: null`), and TPU7x lowering for every workload (all errors `null`).

Expected decode performance is parity to a small gain (roughly 1.0–1.05x), since its main attention schedule is unchanged. Expected mixed performance is about 1.1–1.25x from fewer attention and page-resolution program steps; gathered bytes and arithmetic are otherwise unchanged.