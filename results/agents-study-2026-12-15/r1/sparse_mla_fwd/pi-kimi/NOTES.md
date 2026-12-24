## Approach

I adapted the shipped Tokamax TPU pipeline directly into `solution.py`: SparseCore performs the paged FP8/BF16 cache gather, and a double-buffered Pallas TensorCore kernel performs QK, softmax/SWA/sink merging, PV, and output DMA. Page-table construction and valid-length handling remain unchanged. CPU-only validation uses the contract-equivalent materialized XLA path.

The main TPU optimization removes the redundant `[topk, 512]` validity mask on every gathered KV tile. Invalid scores are still masked before softmax, so their probabilities underflow to zero; masking the KV vectors as well only adds vector work for the finite packed-cache inputs. Full-retrieval batches retain the shipped no-score-mask fast path.

## Checks

- `scan_solution.py`: passed.
- CPU correctness on `merged_tiny`, `empty_retrieval`, and `partial_pages`: all passed.
- TPU v7x lowering: all five workloads returned `null` errors.
- Scoped attention scratch is well below the 64 MiB limit.

## Expected speedup

Approximately **3–7% on decode_h64_topk512** and **2–5% on mixed_h32_topk512**. Decode applies the eliminated KV mask to its partial-retrieval batch; mixed applies it to its partial batch while preserving the cheaper full-batch path. No TPU timing was available locally.
