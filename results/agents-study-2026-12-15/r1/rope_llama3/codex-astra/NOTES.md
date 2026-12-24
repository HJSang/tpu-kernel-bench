# Llama-3.1 RoPE

I compute the 64 model frequencies in float32 at trace time. Negating the first copy makes sine carry the rotation sign while cosine stays unchanged. Each call builds bf16 tables from the supplied positions. A Pallas kernel shares the tables across Q and K, swaps halves with a 64-lane roll, and uses bf16 products and addition. Prefill streams 128-token blocks in two 64-token steps. Decode fits in one step.

The scanner and four odd-token CPU checks passed. I also checked the prefill tile on the odd inputs. All three shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1. The compiler reported 5.4 MiB of scoped VMEM for the prefill kernel.

I expect roughly **2× prefill** because the roll eliminates the baseline's 128 MiB of temporary HBM storage. I expect **1.2–1.5× decode** because one kernel handles both rotations and the frequency calculation is static. Fixed overhead makes decode less certain. These estimates use compiler diagnostics. I had no TPU for execution or timing.
