# Notes for flash_attention_bwd

## Upstream source and line references

The source read in full was the saved copy of
`jax/experimental/pallas/ops/tpu/flash_attention.py` named in the task prompt.

- Lines 113-126: default forward and backward block sizes are all 128. Lines 140-202: the public
  `flash_attention(q, k, v, ..., causal=..., sm_scale=...)` call and its forwarding to the custom-VJP
  implementation. `shipped.py` uses this public call with `causal=True` and
  `sm_scale=q.shape[-1] ** -0.5`, exactly as the forward template does.
- Lines 254-315: `_flash_attention_bwd`; line 273 computes `di = sum(o * do)`, lines 277-313 call the
  dkv and dq kernels, and line 315 returns `dq, dk, dv, ds, None`. With no attention bias, the public
  three-argument VJP yields only `dq, dk, dv`.
- Lines 796-935: dkv kernel. Lines 883-887 apply `col <= row` for the causal mask, lines 894-901
  reconstruct normalized probabilities, line 900 computes `dv`, lines 903-918 compute `ds` and `dk`.
- Lines 1146-1284: dq kernel. Lines 1219-1223 apply the same causal mask, lines 1227-1243 reconstruct
  probabilities and `ds`, and lines 1257-1261 accumulate `dq`.
- Lines 1707-1715: block dimensions must divide their corresponding sequence dimensions. Therefore
  every workload uses `seq` divisible by 128 and `head_dim=128`.

The forward template's `baseline.py` was copied into `_forward` in this task's `baseline.py`; the two
implementations differ only by the VJP wrapper. Neither implementation imports the other task.

## Points to check on a real TPU

- The tolerance is not calibrated. The shipped backward kernel deliberately mixes float32 and
  bfloat16: its `di` uses the rounded forward output (lines 273-275), and its dkv/dq contractions cast
  probabilities or `ds` to bfloat16 (lines 900, 918, and 1257). The reference is the exact float64
  mathematical VJP. Check all four input sets and all outputs before treating `rtol=atol=0.01` as
  final; near-zero gradients may need a different absolute tolerance.
- Confirm that the installed JAX version matches the saved upstream API and that `jax.vjp` through the
  public, already-jitted `flash_attention` wrapper compiles under the harness's outer `jax.jit` on the
  target TPU. Also confirm that the returned gradients are bfloat16 as declared (the explicit final
  casts enforce the contract).
- All workload shapes are placeholders, not profiled shapes. The largest float64 reference workload
  is expensive in host memory and time because it materializes `seq x seq` arrays for each batch/head.
  No code was executed while drafting this task, so reference runtime and TPU compilation remain
  unvalidated.

## Finite-difference check for the analytic reference

Run this later from the task directory on a machine where execution is allowed. It checks selected
entries of all three float64 gradients against central differences of `L = sum(forward * do)`. This
checks the mathematical reference, not the shipped kernel's bfloat16 rounding.

```python
import numpy as np
import reference

rng = np.random.default_rng(7)
args = [rng.standard_normal((1, 1, 4, 8)) for _ in range(3)]
do = rng.standard_normal((1, 1, 4, 8))


def forward(q, k, v):
    scores = (q.shape[-1] ** -0.5) * np.einsum("bhqd,bhkd->bhqk", q, k)
    visible = np.tril(np.ones(scores.shape[-2:], dtype=bool))
    scores = np.where(visible, scores, -np.inf)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return np.einsum("bhqk,bhkd->bhqd", p, v)


def objective(values):
    return np.sum(forward(*values) * do)


gradients = reference.run(*args, do)
eps = 1e-5
indices = [(0, 0, 1, 0), (0, 0, 3, 5)]
for arg_index, gradient in enumerate(gradients):
    for index in indices:
        plus = [x.copy() for x in args]
        minus = [x.copy() for x in args]
        plus[arg_index][index] += eps
        minus[arg_index][index] -= eps
        numerical = (objective(plus) - objective(minus)) / (2 * eps)
        np.testing.assert_allclose(gradient[index], numerical, rtol=1e-4, atol=1e-6)
```

## Known-wrong variants the checker must reject

1. **Dropped causal mask.** In `reference.py`, omit `scores[future] = -np.inf` and
   `dscores[future] = 0.0`, so every query attends to every key and the VJP uses the resulting full
   softmax. Keep all three matrix formulas unchanged. This is wrong even though the diagonal outputs
   can look plausible; the multi-block workload must expose gradients contaminated by future keys.
2. **Missing softmax normalization term.** Replace `dscores = p * (dp - delta)` with
   `dscores = p * dp` (equivalently, set `delta = 0`), while retaining the causal mask and the same
   `dq`, `dk`, and `dv` formulas. This omits `-p * sum_j(p * dp)` and must produce incorrect `dq` and
   `dk`; `dv` alone remains correct and is not sufficient to catch this variant.
