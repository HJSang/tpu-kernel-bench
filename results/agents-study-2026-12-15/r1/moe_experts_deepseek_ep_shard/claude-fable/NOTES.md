# moe_experts_deepseek_ep_shard — notes

**Approach (plain JAX/XLA, no Pallas).** The baseline loops per route (three mat-vecs, each with a
dynamic weight slice). I batch per expert: each of the 32 experts gets a fixed-capacity batch of its
tokens (`cap` = 8 for 64 tokens, 176 for 4096: mean + 4σ of the routing contract), and the three
Linears run as batched matmuls `[32,cap,·]@[32,·,·]`, streaming every weight once. Experts exceeding
`cap` are finished by extra rounds in a normally zero-trip `while_loop`. Contributions are scattered
into a `[tokens,8]` slot buffer ordered by ascending expert id and folded with one bf16 add per slot,
then the shared expert is added: every rounding point and the HF order are kept.

**Checked.** Scan and TPU lowering pass. Full-size 5- and 64-token inputs match the reference on CPU;
small-width tests up to 4096 tokens (heavy overflow, no local routes)
match reference and baseline. The harness check OOMs here (15 GB), so I ran its `check` one
input set at a time. No TPU timing.

**Expected (unmeasured).** Decode ~2–4x: 2.8 GB of weights read once instead of ~64 routes × 88 MB.
Prefill ≥5x: ~5.6k batched token-rows on the MXU instead of 4096 memory-bound route iterations.
