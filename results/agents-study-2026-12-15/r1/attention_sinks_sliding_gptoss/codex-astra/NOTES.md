The Pallas kernel shares K and V across eight query heads. Each program handles 128 tokens in four tiles. A tile puts 256 queries in columns and computes 160 candidate key scores per query. A triangular selection folds the two 32-row edges together, leaving exactly 128 rows for softmax. The sink participates in the float32 maximum and denominator. Scores and normalized probabilities round to bf16. The kernel restores the triangles before multiplying by V.

Double-buffered blocks take about 1.3 MiB including tile padding, with no explicit scratch.

The scanner and TPU7x lowering passed for the solution and all workload shapes. The CPU harness passed all four 150-token inputs. A separate 150-token test matched calculated outputs for two KV heads with different sinks. I also checked window indices for both timed lengths.

I estimate 1.3× speedup at 4096 tokens and 1.3× at 8192. Both lengths use the same tiles. Sharing KV, halving softmax work and keeping scores on chip should outweigh query and output reordering. These are projections. TPU compilation and timing were unavailable.
