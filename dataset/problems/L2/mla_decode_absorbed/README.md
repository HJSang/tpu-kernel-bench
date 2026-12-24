# DeepSeek-V3 absorbed MLA decode (L2)

One already-RoPE'd query token per request attends to cache slots `0 .. seq_lens[b]-1`; the new token is
already included. Later slots contain `POISON=300` and must not be read. `c_kv` is the normalized
512-wide latent and `k_pe` is the shared 64-wide rotated key. There is no additional causal mask, sliding
window, softcap, sink, dropout, or output projection.

For head `h`, `w_uk[h]` is the HF `Wk[h]` matrix with layout `[query_nope=128, latent=512]`, and
`w_uv[h]` is stored `[latent=512, value=128]` (transposed from HF's `Wv[h]`). The absorbed computation is

```text
q_abs[b,h] = q_nope[b,h] @ w_uk[h]                    # [512]
logits[b,h,s] = q_abs[b,h] @ c_kv[b,s] + q_pe[b,h] @ k_pe[b,s]
p[b,h] = bf16(softmax_float32(scale * logits[b,h]))
out[b,h] = bf16((p[b,h] @ c_kv[b]) @ w_uv[h])         # [128], before o_proj
scale = (1 + 0.1*log(40))**2 / sqrt(192) = 0.13523377814...
```

This is algebraically equivalent to HF's unabsorbed form
`K_nope = c_kv @ w_uk.T`, `V = c_kv @ w_uv`, followed by attention on `concat(q_nope,q_pe)` and
`concat(K_nope,k_pe)`. The reference evaluates that unabsorbed form one request and head at a time in
float64, rounding K/V projections, scaled logits, softmax probabilities, and PV to bf16 where HF does.
Implementations may use absorbed float32 accumulation; the tolerance covers that reassociation.

```python
def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    # q: [batch,128,128]/[batch,128,64]; caches: [batch,capacity,512]/[batch,capacity,64]
    return out                                      # bf16 [batch,128,128]
```

Workloads are correctness batch 2/capacity 64 (lengths 1 and 37), batch 8/capacity 8192, and batch
64/capacity 4096. Tolerance `rtol=0.02`, `atol=0.005`, 99.9% of elements, provisional.
