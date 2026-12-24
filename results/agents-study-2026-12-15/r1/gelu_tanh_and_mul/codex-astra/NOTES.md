Decode uses a Pallas kernel that queues eight contiguous eight-row reads from HBM. It waits for each block separately, computes GELU in float32 with the cubic factored, rounds to bf16, multiplies by the bf16 up values and starts the output write immediately. The separate block axis keeps VMEM tiles aligned with HBM. Input and output buffers together occupy 7.875 MiB.

I expect about **1.2×** for gemma3_27b_decode_b64. Smaller transfers let computation start earlier than the baseline's two 32-row iterations. Offline libtpu 0.0.53.1 static profiling estimated 5,615 kernel cycles versus 7,314 for the baseline. Device timing remains unverified.

I expect **1.0×** for gemma3_27b_prefill_4096. I kept the baseline's fused JAX computation because it already sustains about 2.53 TB/s. The optimized prefill HLO matched.

The solution scan, four-set odd-token CPU harness, TPU7x lowering and offline TPU compilation passed. Small Pallas interpreter tests covered both eight blocks at reduced width and one full-width block against float64 calculations.
