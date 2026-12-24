# Grouped sigmoid router

One Pallas program routes 128 tokens. Transposing scores puts tokens in TPU lanes. Float32 reductions find each group's best two experts, then 28 pairwise comparisons rank the groups. Eight rounds select experts by biased score and lowest matching index. Each selection mask also extracts the unbiased sigmoid weight. The kernel normalizes weights before writing two 8 × 128 tiles.

Double-buffered input and output blocks require under 0.3 MiB per core, with no explicit scratch.

The scanner passed. The 37-token CPU harness passed with two seeds, as did seven additional cases covering ties and bias. All three workloads lowered for TPU v7x.

I estimate **2× for decode** and **6× for prefill**. Fusion removes the group scatter and separate weight gather. Decode uses half a tile and pays fixed overhead. Prefill fills all 64 tiles and amortizes that overhead. No TPU was available to verify compilation or measure speed.
