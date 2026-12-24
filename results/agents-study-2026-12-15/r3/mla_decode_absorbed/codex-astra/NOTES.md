# Absorbed MLA decode

XLA handles both per-head projections with float32 accumulation. One Pallas program handles all 128 heads of a request. It stages the cache once and reuses it for the weighted sum. The three passes compute masked scores and maxima, exponentials and sums, then normalized bf16 probabilities and a float32 latent. Max and sum each reduce across lanes once per request. Scores and exponentials share a VMEM buffer. The largest case needs about 25.1 MiB including double buffering and padding the RoPE width to 128.

The scanner passed. The untimed CPU harness passed with seeds 0 and 9673. All three workloads lowered for TPU v7x. I had no TPU to verify compilation or timing.

I estimate **1.4× for batch 8 / 8192** and **1.5× for batch 64 / 4096**. Full cache windows still transfer, but the lengths limit computation to 75 of 128 and 291 of 512 tiles respectively. Keeping intermediates on chip avoids large score and probability transfers. Batch 64 amortizes weight reads over more requests.
