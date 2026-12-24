# DeepSeek-V3 dense MLA decoder layer, decode (L3)

Run a layer-0/1/2-type DeepSeek-V3 decoder layer: multi-head latent attention (MLA) followed by the dense
SwiGLU MLP, not the MoE used from layer 3 onward. Weights are `[in,out]`, all tensors are bf16 except
`seq_lens`, and caches are not modified in place.

```python
def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    return hidden, new_c_kv, new_k_pe
```

`x`/`hidden` are `[batch,7168]`. The normalized latent cache is `[batch,capacity,512]`, the post-RoPE
shared positional-key cache is `[batch,capacity,64]`, and outputs `new_c_kv`/`new_k_pe` append one row.
Request `b` sees cached positions below `seq_lens[b]` plus the new token at position `seq_lens[b]`;
slots at or beyond that length contain 300 and must not affect outputs.

1. RMSNorm has epsilon `1e-6`: normalize in float32, cast the normalized value to bf16, then multiply by
   the bf16 weight. Apply `input_norm` first.
2. Compute `q_a = x @ w_qa` (7168 to 1536), apply `q_norm`, then `w_qb` to 128 heads of 192 dims.
   Split each head into 128 NoPE and 64 RoPE dimensions.
3. Compute `w_kva` to 576 dims, split into 512 latent and 64 shared positional dims, and apply `kv_norm`
   only to the latent. Return this normalized latent as `new_c_kv`.
4. YaRN RoPE uses theta 10000 and factor 40. For `j=0..31`, define
   `c(b)=64*ln(4096/(2*pi*b))/(2*ln(10000))`, `lo=max(floor(c(32)),0)=10`,
   `hi=min(ceil(c(1)),63)=23`, and `r=clip((j-lo)/(hi-lo),0,1)`. Then
   `inv[j]=(1-r)*10000^(-2j/64)+r*10000^(-2j/64)/40`; angle is `position*inv[j]`, with cosine/sine
   factor 1. Only the 64 rotary dims rotate. Consume adjacent even/odd pairs but return concatenated
   rotated halves (HF interleaved-input RoPE). Return rotated shared K as `new_k_pe`.
5. Use unabsorbed attention. For each head, `kv = latent @ w_kvb[:,head*256:(head+1)*256]`; split into
   128 NoPE K and 128 V. Concatenate NoPE K with the shared positional K, then attend over valid cache
   plus the new token. QK scale is `(1+0.1*ln(40))^2/sqrt(192)`; softmax is float32 and probabilities
   round to bf16 before PV. Concatenate 128 V outputs and apply `wo` (16384 to 7168), then residual.
6. Apply `post_attention_norm`, compute `down(silu(gate(z))*up(z))` with intermediate width 18432, and
   add the second residual. There are no biases, router, shared expert, sliding window, or sinks.

Every matmul uses bf16 operands and float32 accumulation, with bf16 rounding at HF linear/elementwise
points. The reference loops over requests and heads to bound expanded-KV memory. Workloads are batch
2/capacity 64 correctness-only, batch 8/capacity 4096, and batch 32/capacity 4096. Tolerance is provisional
`rtol=atol=0.03`, 99.9% of elements.
