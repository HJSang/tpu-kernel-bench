# Absorbed MLA decode

XLA batches the two head-specific projections. A Pallas program handles all 128 heads of one request. It stages the cache once, appends rotary features in VMEM, and uses 1,024-slot tiles on the timed shapes. The loops stop at the last visible tile. The tail mask precedes the row maximum. Scratch holds float32 scores, then exponentials. Probabilities round to bf16 after global normalization. Matrix products accumulate in float32 with bf16 inputs.

The largest double-buffered windows plus scratch take about 24.6 MiB including lane padding.

The scanner and TPU7x lowering passed for the submitted file. The CPU harness passed four seeds on the small workload. Additional two-request tests covered tile boundaries and verified that replacing masked values with poison left results unchanged.

I estimate **1.4× for B8/C8192** and **1.5× for B64/C4096**. They compute 39 of 64 and 161 of 256 tiles respectively. Both avoid a second cache fetch and HBM score traffic. The larger batch amortizes projection and pipeline startup costs better. No TPU was available to verify compilation or timing.
