"""gpt-oss router: fused Pallas kernel (bf16 GEMM -> bf16 logits -> top-4 -> softmax over the 4)."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

K = 4
E = 32


def _kernel(x_ref, w_ref, b_ref, ids_ref, wts_ref, wpad_ref):
    @pl.when(pl.program_id(0) == 0)
    def _():
        wpad_ref[...] = jnp.zeros(wpad_ref.shape, wpad_ref.dtype)
        wpad_ref[:, :E] = w_ref[...]

    acc = jnp.dot(x_ref[...], wpad_ref[...], preferred_element_type=jnp.float32)  # [TM, 128]
    acc_t = acc.T[:E]  # [32, TM]: experts on sublanes, tokens on lanes (aligned transpose)
    lt = (acc_t + b_ref[...]).astype(jnp.bfloat16).astype(jnp.float32)
    tm = lt.shape[1]
    row = jax.lax.broadcasted_iota(jnp.int32, lt.shape, 0)
    neg = jnp.float32(-jnp.inf)
    vals, idxs = [], []
    cur = lt
    for k in range(K):
        m = jnp.max(cur, axis=0, keepdims=True)  # [1, TM]
        idx = jnp.min(jnp.where(cur == m, row, E), axis=0, keepdims=True)  # lowest index on ties
        vals.append(m)
        idxs.append(idx)
        if k + 1 < K:
            cur = jnp.where(row == idx, neg, cur)
    e = [jnp.exp(v - vals[0]) for v in vals]
    s = e[0] + e[1] + e[2] + e[3]
    inv = 1.0 / s
    pad_f = jnp.zeros((8 - K, tm), jnp.float32)
    wts = jnp.concatenate([ei * inv for ei in e] + [pad_f], axis=0)  # [8, TM]
    ids = jnp.concatenate([i.astype(jnp.float32) for i in idxs] + [pad_f], axis=0)  # [8, TM]
    wts_t = wts.T  # [TM, 8]
    ids_t = ids.T
    ids_ref[...] = ids_t[:, :K].astype(jnp.int32)
    wts_ref[...] = wts_t[:, :K].astype(jnp.bfloat16)


def _pick_tm(n):
    for tm in (512, 256, 128):
        if n % tm == 0:
            return tm
    return n


def _xla(x, w, b):
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, K)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights


@jax.jit
def run(x, w, b):
    n, d = x.shape
    tm = _pick_tm(n)
    if n % 8:
        return _xla(x, w, b)
    b2 = b.astype(jnp.float32).reshape(E, 1)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ids, wts = pl.pallas_call(
        _kernel,
        grid=(n // tm,),
        in_specs=[
            pl.BlockSpec((tm, d), lambda i: (i, 0)),
            pl.BlockSpec((d, E), lambda i: (0, 0)),
            pl.BlockSpec((E, 1), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tm, K), lambda i: (i, 0)),
            pl.BlockSpec((tm, K), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((n, K), jnp.int32),
            jax.ShapeDtypeStruct((n, K), jnp.bfloat16),
        ],
        scratch_shapes=[pltpu.VMEM((d, 128), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(x, w, b2)
    return ids, wts
