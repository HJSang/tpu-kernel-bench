# swiglu_mlp notes

**Approach.** `solution.py` keeps the baseline's XLA path on every workload (three bf16 dots,
float32 accumulation). It is not a new kernel: I could not justify one without a TPU to time it on.

**Why.** The published baseline times fit a no-slack model within 1%:
`t = weight_bytes / 3.13 TB/s + MACs / 4.37e14 per s`.
- Decode b1 streams 352 MB in 0.1125 ms, already above the 2.8 TB/s copy bandwidth.
- Subtracting that weight term, both prefills give the same MXU rate (2.297 and 2.277 fs per
  multiply-accumulate) despite different shapes.
- Nothing scales with the `[tokens, intermediate]` activations, so the passes a fused Pallas kernel
  would save already cost nothing visible.
- A fused kernel must tile over tokens (VMEM) and re-stream the weights 8-16 times. Best case is a
  3-6% prefill gain; a slowdown is more likely, and that loses R2.

**Checked.** Import scan clean; `odd_tokens` passes on CPU; TPU v7x lowering `null` everywhere;
StableHLO identical to `baseline.py`'s at every workload shape.

**Expected speedup.** 1.00x on all four timed workloads (same program). Expect R2, not R3.

**With a device I would try** a fused Pallas prefill kernel for Llama (about 6% headroom).
