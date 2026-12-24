## Approach

Implemented one fused Pallas TPU kernel over eight-row blocks. Each program loads its FP32 logits once, computes a stable row maximum and sum of exponentials, gathers the target logit, produces the log-probability, and writes the analytic VJP directly. The target cotangent is added with a vocabulary-index mask. Per-row scaling (`-dlogprob / normalizer`) avoids a full-vocabulary division. The kernel raises scoped VMEM to 64 MiB to accommodate wide blocks and pipelining.

## Checks

- Both correctness-only workloads pass all four harness input sets.
- TPU v7x lowering reports `null` errors for every workload, including both wide vocabularies and M=256.
- The solution scanner passes.

## Expected speed

Expect roughly 2–2.5x on all three timed workloads. The baseline materializes log-softmax and VJP intermediates, causing several full-tensor HBM passes; this implementation has only the compulsory logits read and gradient write plus tiny vectors. The same fused path applies to Qwen3 M=64/M=256 and relaxed Qwen3.5 M=64. Actual speed may be lower if exponential evaluation rather than HBM bandwidth dominates.
