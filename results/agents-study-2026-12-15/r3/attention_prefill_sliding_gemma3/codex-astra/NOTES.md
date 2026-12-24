The Pallas kernel streams 128 query rows at a time and keeps a full K/V head in VMEM for both query heads. Each tile reads 1,152 keys. At the beginning of the sequence, the mask advances inside a fixed key slice. After 1,024 tokens, the key slice advances and the mask stays fixed. Both score roundings and the normalized probabilities use bf16. Softmax and dot accumulations use float32.

At 8,192 tokens the double-buffered Q/K/V/output blocks plus one shared bias take 13.19 MiB. Each float32 score tile takes 0.56 MiB.

The scanner passed. Both small workloads passed all four CPU interpret checks. All four workloads lowered for TPU7x. I also checked window endpoints and counts for every row at both timed lengths.

I estimate about 2× speedup at 4,096 tokens and 4× at 8,192. The kernel computes 3.56× and 7.11× fewer scores respectively, with some gains spent on layout changes and tile overhead. TPU compilation and timing remain unverified.
