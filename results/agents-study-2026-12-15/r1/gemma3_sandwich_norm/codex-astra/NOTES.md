# Gemma 3 sandwich norms

One Pallas call fuses both RMSNorms and the residual add. It accumulates squares in float32 across 21 groups of 256 features before reducing each row. The first norm and residual sum each round to bf16. Decode processes 64 rows at once. Prefill double-buffers 256 rows and computes 64 at a time.

The scanner passed, as did the CPU interpret harness on all four odd-token inputs. All workloads passed TPU7x lowering and offline compilation with libtpu 0.0.53.1. Peak reported scoped VMEM was 22.2 MiB.

I expect about **1.3× for decode** from eliminating separate reduction and scaling programs, and **1.4× for prefill** from reducing activation traffic from six full tensor transfers to four. Offline compiler estimates fell from roughly 5,900 to 3,400 cycles for decode and 239,000 to 150,000 for prefill. These estimates omit some program overhead and may mispredict memory stalls. I had no TPU to measure speed or check the timed outputs.
