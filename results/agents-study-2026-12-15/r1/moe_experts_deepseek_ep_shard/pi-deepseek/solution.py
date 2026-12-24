"""DeepSeek-V3 EP8 shard MoE: grouped (per-expert padded) routed experts + shared expert in one program.

The whole forward pass is one jit program:
  * routes are grouped by local expert with a single sort of (expert, route) keys,
  * each expert runs one batched [C, 7168] x [7168, 2048] / [C, 2048] x [2048, 7168] MLP on its
    padded route block (C chosen from the token count so a binomial overflow is hopeless),
  * contributions are weighted, rounded to bf16, scattered back and (for small batches) summed in
    ascending expert order with the reference's per-step bf16 rounding,
  * the shared expert is a dense MLP on all tokens, then one bf16 add.

Every weight matrix is streamed exactly once; the padded blocks keep MXU rows/cols tile aligned.
"""
import jax
import jax.numpy as jnp

BF16 = jnp.bfloat16
F32 = jnp.float32


def _mm(a, w):
    """bf16 matmul with float32 accumulation, rounded to bf16 (the HF Linear contract)."""
    return jnp.matmul(a, w, preferred_element_type=F32).astype(BF16)


def _swiglu(gate, up):
    gs = jax.nn.silu(gate.astype(F32)).astype(BF16)
    return (gs.astype(F32) * up.astype(F32)).astype(BF16)


def _capacity(tokens, experts):
    """Per-expert route capacity: a route count is Binomial(tokens, 1/32), so ~1.5x the mean plus slack
    stays far in the tail; the count can never exceed `tokens`."""
    c = int(1.5 * tokens / experts) + 8
    c = max(c, 16)
    c = (c + 7) // 8 * 8
    return min(c, tokens)


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    tokens, width = x.shape
    experts, slots = w_gate.shape[0], local_ids.shape[1]
    routes = tokens * slots

    # --- group routes by local expert ------------------------------------------------------------
    flat = local_ids.reshape(routes)
    key = jnp.where(flat >= 0, flat, experts)          # -1 routes sort last and are masked out
    order = jnp.sort(key * routes + jnp.arange(routes, dtype=jnp.int32)) % routes
    counts = jnp.bincount(key, length=experts + 1)[:experts]
    offs = jnp.cumsum(counts) - counts

    cap = _capacity(tokens, experts)
    lanes = jnp.arange(cap, dtype=jnp.int32)
    pos = jnp.minimum(offs[:, None] + lanes[None, :], routes - 1)
    live = lanes[None, :] < counts[:, None]
    route = order[pos]                                  # [experts, cap]
    tok = route // slots
    wmat = jnp.where(live, weights.reshape(routes)[route], jnp.float32(0.0))

    # --- routed experts: one batched MLP over padded per-expert blocks ---------------------------
    xg = x[tok]                                         # [experts, cap, width]
    hidden = _swiglu(_mm(xg, w_gate), _mm(xg, w_up))
    y = _mm(hidden, w_down)                             # [experts, cap, width]
    contrib = (y.astype(F32) * wmat[:, :, None]).astype(BF16)

    if tokens <= 512:
        # small batches: ascending expert order with the reference's bf16 rounding per addition
        acc = jnp.zeros((tokens, width), BF16)
        for e in range(experts):
            upd = jnp.zeros((tokens, width), BF16).at[tok[e]].add(contrib[e])
            acc = (acc.astype(F32) + upd.astype(F32)).astype(BF16)
        routed = acc.astype(F32)
    else:
        routed = jnp.zeros((tokens, width), BF16).at[tok.reshape(-1)].add(
            contrib.reshape(-1, width)).astype(F32)

    # --- shared expert ---------------------------------------------------------------------------
    shared = _mm(_swiglu(_mm(x, w_shared_gate), _mm(x, w_shared_up)), w_shared_down)
    return (routed + shared.astype(F32)).astype(BF16)
