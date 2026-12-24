# gdn_prefill solution

**Approach.** I replaced the baseline's per-token `lax.scan`, which runs 4096 or 1024 serial steps, with a chunked (C=64) WY-form gated delta rule in one Pallas kernel. The grid is (batch, key head, chunk), with chunks running in order. Each step handles the 3 value heads that share a key head, so q, k and their Gram matrices load once. The f32 state (128×384) stays in VMEM scratch across chunks. `(I+L)^-1` is computed exactly by block doubling (`X ← X − X·E·X`). f32 matmuls are bf16 hi/lo splits: 3 passes, or 2 when one operand is an exact raw bf16 input. The kk/qk Gram matrices are exact single-pass.

**Checked.** It passes the harness CPU check on `odd_tokens`, and `lower_check` gives null errors on all workloads. Against the float64 reference with B,T = (2,200), (3,300) and (1,1024): worst out error is 0.092× tolerance (bf16 output rounding, same as the baseline) and worst state error is 4e-4× tolerance. Not run on a TPU.

**Expected.** About 1024 grid steps per workload, each around 100 MFLOP of small bf16 matmuls. I estimate 1–3 ms against the baseline's 48.2 ms and 33.4 ms, so roughly 15–30× on b1_4096 and 10–20× on b4_1024.
