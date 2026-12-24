Each layer builds a list of distinct routed experts. A Pallas grid uses that list in scalar memory to double-buffer contiguous gate, up and down matrices directly from the stacked weights. All tokens share each load. The weighted sum stays in VMEM. The largest grid needs about 19.3 MiB for double-buffered blocks before compiler scratch.

Each float32 activation is split into three bf16 terms stacked along the row dimension. This reuses the MXU weight tile while retaining all significand bits. Products accumulate and recombine in float32. Attention handles the rounded new token separately to keep cache contractions aligned.

The scanner passed, both small CPU harness workloads passed, and all five shapes lowered for TPU7x. I also checked single-token and shared-route variants and exact reconstruction across all mantissas at one exponent.

I estimate **5× at batch 1**, **3× at batch 8**, and **3× at batch 32**. With independent routing, roughly 8, 52 and 112 expert reads per layer replace 8, 64 and 256 materialized gathers. These estimates allow for attention and imperfect overlap. TPU compilation and timings remain unverified.
