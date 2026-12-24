# DeepSeek-V3 interleaved YaRN RoPE (L1)

Rotate only the supplied 64-wide positional parts. `q_pe` has 128 independent heads; `k_pe` is one shared
rotary key. For `j = 0..31`, all frequency and trigonometric work starts in float32:

```text
correction(b) = 64*log(4096/(b*2*pi)) / (2*log(10000))
low = floor(correction(32)) = 10
high = ceil(correction(1)) = 23
r[j] = clip((j-low)/(high-low), 0, 1)
inv[j] = 10000**(-2*j/64) * (r[j]/40 + 1-r[j])
theta[t,j] = float32(position[t]) * inv[j]
cos = bf16(cos(theta))                 # YaRN attention_factor is exactly 1
sin = bf16(sin(theta))
a, b = x[..., 0::2], x[..., 1::2]
out = concat(a*cos - b*sin, b*cos + a*sin, axis=-1)
```

Thus the input is even/odd interleaved but the output is **concatenated rotated halves**. Apply the same
angles to every query head and to the shared key. The rotary elementwise operations and output are bf16,
as in HF; there is no additional `mscale` on cos/sin.

```python
def run(q_pe, k_pe, positions):  # [tokens,128,64], [tokens,64] bf16; [tokens] int32
    return q_pe_out, k_pe_out    # same shapes, bf16
```

The correctness workload includes positions above 4096. Timed workloads are an 8192-token prefill and
64-token decode with positions through 160000. Tolerance `rtol=atol=0.02` on 99.9% of elements, none beyond 10x (TPU cos/sin near position 160k puts 2.4e-4 of k_pe elements just outside), calibrated on TPU v7x (see `task.json` coverage).
