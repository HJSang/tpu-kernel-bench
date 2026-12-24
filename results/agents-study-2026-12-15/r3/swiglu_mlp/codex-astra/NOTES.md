Both decode batches and the odd shape use the baseline JAX expression. For prefill, one Pallas kernel computes gate and up from the same 1,024-token input tile. It reuses 512-column weight panels across token tiles and writes only the SwiGLU product. Dots accumulate in float32 with bf16 rounding at the linear outputs. Llama’s down projection accumulates seven 2,048-wide panels in VMEM. Qwen uses XLA for its uneven final reduction.

The scanner, untimed CPU harness and TPU7x lowering passed. I also compiled the timed shapes offline with libtpu 0.0.53.1. Peak scoped VMEM was 43.9 MiB. Smaller tiles in TPU interpret mode matched plain JAX within tolerance on four padded odd-token inputs.

## Estimated speedups without hardware measurements

- Llama decode b1 and b64 each 1.00×, unchanged weight streaming.
- Llama prefill 1.10–1.16×, from halving temporary storage and replacing XLA’s 640-wide reduction tiles with aligned panels.
- Qwen prefill 1.04–1.09×, from halving temporary storage and covering 9,728 gate/up columns in 19 equal tiles without padding.
