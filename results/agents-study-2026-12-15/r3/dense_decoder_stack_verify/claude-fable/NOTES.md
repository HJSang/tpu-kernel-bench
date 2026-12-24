# dense_decoder_stack_verify — notes

**Approach (pure JAX/XLA, no Pallas).** The baseline multiplies f32 activations by bf16 weights with
`Precision.HIGHEST`, which on TPU means a weight upcast plus multi-pass bf16 MXU work over 2.5 GB of weights.
I instead split every f32 activation exactly into three bf16 pieces (hi+mid+lo == x bit for bit), stack
them as extra rows, and run one native bf16 x bf16 -> f32 matmul per weight, then add the three partial
results. Same full-f32 precision, one MXU pass, no f32 weight copies. Attention reads the KV cache directly
(no concat with the new rows; cache and new-row scores share one softmax), with operand order chosen so no
large transposes are emitted.

**Checked (CPU only, no TPU here).** Harness `tiny`/`boundary` pass; TPU lowering clean for all five
workloads; error vs the float64 reference is at or below the baseline's (hidden ~1e-6 rel) on
three shapes; split verified bit-exact.

**Not measured:** any TPU timing. Expectation, unverified: ~1.3–1.8x on the two b1 workloads (weight
streaming dominates; baseline is ~2x the HBM floor), less on q8_b4 (maybe 1.1–1.5x) because my cache
scores are written 3x wide. Main risk: XLA's HIGHEST path is already near single-pass, giving a tie.
