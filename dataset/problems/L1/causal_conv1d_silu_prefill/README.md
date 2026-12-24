# Qwen3.5 GDN causal depthwise convolution + SiLU, prefill (L1)

Apply the Qwen3.5-27B linear-attention width-4 depthwise causal convolution independently to each of
10240 packed-QKV channels. There is no bias and no cross-channel mixing. `conv_state[b]` contains the
three previous raw projected inputs, oldest first. It is stored in float32 but its values are previous
bf16 activations. Form `raw = bf16(concat(conv_state, x, axis=token))`, then for each current token `t`
and channel `c`:

```text
conv[b,t,c] = sum(weight[c,r] * raw[b,t+r,c] for r in 0..3)
out = bf16(silu(bf16(conv)))
new_conv_state = float32(raw[:, -3:, :])
```

The four raw values are `[x[t-3],x[t-2],x[t-1],x[t]]`; no zero padding is added between the supplied
history and `x`. For `tokens < 3`, the oldest entries of `new_conv_state` therefore come from the old
history. The cache stores **pre-convolution, pre-SiLU** projected inputs, never activated outputs.
SiLU is applied to all packed Q, K, and V channels, but this primitive does not split them.

```python
def run(x, conv_state, weight):  # x [B,T,10240] bf16, state [B,3,10240] f32, weight [10240,4] bf16
    return out, new_conv_state   # [B,T,10240] bf16 and [B,3,10240] f32
```

The correctness case has batch 3, two tokens, and nonzero history. Timed cases are batch 1 x 8192 and
batch 8 x 2048. Tolerance `rtol=atol=0.02` on 99.99% of elements, provisional.
