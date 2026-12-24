"""gpt-oss routed MoE block for TPU v7x.

Decode-sized batches keep the plain-XLA dense path (it is HBM-bound on the expert weights).
Large batches (prefill) run each expert only on the tokens routed to it: per expert, a
`lax.switch` on the expert's token count picks a statically shaped bucket; the bucket's rows
are compacted with an exact one-hot MXU matmul (no gather/sort), pushed through the expert,
and expanded back with the transposed one-hot matmul.  Accumulation stays bf16 in ascending
expert order, exactly as in the dense formulation.
"""
import jax
import jax.numpy as jnp
from jax import lax

ALPHA = 1.702
LIMIT = 7.0
BF16 = jnp.bfloat16

# Routed path is used from this many tokens up; bucket capacities are fractions of the batch.
ROUTED_MIN_TOKENS = 1024
BUCKET_FRACTIONS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 3 / 8)


def _linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(BF16)


def _expert(xs, w_gu, b_gu, w_dn, b_dn):
    gate_up = _linear(xs, w_gu, b_gu)
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    gated = ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(BF16)
    return _linear(gated, w_dn, b_dn)


def _route(x, w_router, b_router):
    logits = _linear(x, w_router, b_router)
    top, ids = lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(BF16)
    return ids, weights


def _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    ids, weights = _route(x, w_router, b_router)
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        expert_out = _expert(x, w_gate_up[expert], b_gate_up[expert],
                             w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(BF16)
        out = (out + weighted).astype(BF16)
    return out


def _routed(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down, buckets):
    n = x.shape[0]
    n_exp = w_gate_up.shape[0]
    ids, weights = _route(x, w_router, b_router)

    # Dense [tokens, experts] routing weight (0 where not routed) and membership.
    hit = ids[:, :, None] == jnp.arange(n_exp, dtype=ids.dtype)[None, None, :]
    route_w = jnp.sum(jnp.where(hit, weights[:, :, None], jnp.zeros((), BF16)), axis=1)
    member = jnp.any(hit, axis=1)

    # Rank of each token among its expert's tokens: exact strict-prefix count on the MXU.
    row = lax.broadcasted_iota(jnp.int32, (n, n), 0)
    col = lax.broadcasted_iota(jnp.int32, (n, n), 1)
    before = (col < row).astype(BF16)
    rank = jnp.dot(before, member.astype(BF16),
                   preferred_element_type=jnp.float32).astype(jnp.int32)
    rank = jnp.where(member, rank, -1)                       # [n, experts]
    counts = jnp.sum(member.astype(jnp.int32), axis=0)       # [experts]

    caps = jnp.asarray(buckets, jnp.int32)
    # 0: no tokens, 1..len(buckets): compacted bucket, len(buckets)+1: dense.
    branch = (jnp.sum((counts[:, None] > caps[None, :]).astype(jnp.int32), axis=1)
              + (counts > 0).astype(jnp.int32))

    out = jnp.zeros_like(x)
    for expert in range(n_exp):
        r_e = rank[:, expert]
        w_e = route_w[:, expert]

        def skip(out):
            return out

        def dense(out, expert=expert, w_e=w_e):
            y = _expert(x, w_gate_up[expert], b_gate_up[expert],
                        w_down[expert], b_down[expert])
            weighted = (y * w_e[:, None]).astype(BF16)
            return (out + weighted).astype(BF16)

        def compact(out, cap, expert=expert, r_e=r_e, w_e=w_e):
            slot = jnp.arange(cap, dtype=jnp.int32)
            pick = (r_e[None, :] == slot[:, None]).astype(BF16)   # [cap, n] one-hot rows
            put = (r_e[:, None] == slot[None, :]).astype(BF16)    # [n, cap]
            xs = jnp.dot(pick, x)                                 # exact row selection
            y = _expert(xs, w_gate_up[expert], b_gate_up[expert],
                        w_down[expert], b_down[expert])
            y_tok = jnp.dot(put, y)                               # exact; 0 for unrouted tokens
            weighted = (y_tok * w_e[:, None]).astype(BF16)
            return (out + weighted).astype(BF16)

        branches = [skip]
        for cap in buckets:
            branches.append(lambda out, cap=cap, compact=compact: compact(out, cap))
        branches.append(dense)
        out = lax.switch(branch[expert], branches, out)
    return out


def _buckets(n):
    caps = sorted({min(n, max(8, -(-int(n * f) // 8) * 8)) for f in BUCKET_FRACTIONS})
    return tuple(c for c in caps if c < n)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    n = x.shape[0]
    if n >= ROUTED_MIN_TOKENS:
        return _routed(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down,
                       _buckets(n))
    return _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down)
