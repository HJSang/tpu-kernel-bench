# DeepSeek-V3 dense MLA decode layer: TPU v7x solution

**Approach — latent absorption (associativity), one jitted program, no autotuning.**
The baseline materializes every head's expanded KV (`latent @ w_kvb[:,h*256:(h+1)*256]`) over the whole
cache: O(batch·capacity·512·32768) ≈ 1.1 TFLOP (b8) / 4.4 TFLOP (b32) plus ~4 GB of f32 temporaries — that
is essentially the whole baseline time. I keep the same math but never expand KV:

* `q_nope·k_nope = (w_kvb_k[h] @ q_nope)·latent` → q is absorbed into the 512-d latent space
  (`einsum("bhd,lhd->bhl")`, 8 MiB of weights), so scores cost `batch·heads·capacity·512`.
* `probs·V = (probs·latent) @ w_kvb_v[h]` → PV in latent space, then a small per-head 512×128 projection.

Everything else is the contract's rounding chain (f32 RMSNorm → bf16, bf16 operands with f32 accumulation
matmuls, scores/probs rounded to bf16, YaRN RoPE with the given inv-freq ramp, float32 softmax masked with
`-inf`, poison slots never contribute). The new token is a virtual extra key column, so no cache concat/copy.
Traffic is then ~1.17 GB of streamed weights + the cache read twice: ~1.35 GB (b8) / 1.75 GB (b32).

**Checked:** scan_solution (clean), `--untimed-only` correctness (error null), TPU7x lowering for all three
workloads (null), and the harness's own `check()` on decode_b8/b32 with 4 seeds each: no element outside
rtol=atol=0.03 (`hidden` worst ≈ 0.9× the limit, dominated by bf16 output quantization; `new_c_kv`/`new_k_pe`
bit-exact). A NumPy emulation with identical rounding points was diffed against `reference.py` at b8/b32.

**Expected speedup** (bandwidth-bound, ~2.0 TB/s of the 2.8 TB/s peak): b8 ≈ 0.7 ms vs 5.17 ms (≈7×),
b32 ≈ 0.9 ms vs 18.3 ms (≈20×).
