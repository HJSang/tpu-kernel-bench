"""Materialized-XLA EP baseline: gather, dense local experts, sum, scatter."""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, PartitionSpec as P


def run(x, w1, w2, gating, *, topk=4, renormalize=True, ep=8, **_):
    mesh = Mesh(np.asarray(jax.devices()[:ep]), ("d",))
    if mesh.size != ep:
        raise ValueError(f"task requires exactly {ep} TPU devices, found {jax.device_count()}")
    local_experts = w1.shape[0] // ep
    intermediate = w2.shape[1]
    local_tokens = x.shape[0] // ep

    def local(x_local, w1_local, w2_local, gating_local):
        # Every rank evaluates its owned experts for the whole logical batch.
        # The fused implementation overlaps this transport with expert compute;
        # this baseline deliberately keeps the operations materialized.
        x_all = lax.all_gather(x_local, "d", axis=0, tiled=True).astype(jnp.float32)
        gating_all = lax.all_gather(gating_local, "d", axis=0, tiled=True).astype(jnp.float32)
        scores = jax.nn.softmax(gating_all, axis=-1)
        weights, selected = lax.top_k(scores, topk)
        if renormalize:
            weights = weights / jnp.sum(weights, axis=-1, keepdims=True)
        rank = lax.axis_index("d")
        first_expert = rank * local_experts

        def expert(index, acc):
            w1e = lax.dynamic_index_in_dim(w1_local, index, 0, keepdims=False).astype(jnp.float32)
            w2e = lax.dynamic_index_in_dim(w2_local, index, 0, keepdims=False).astype(jnp.float32)
            selected_here = selected == first_expert + index
            weight = jnp.sum(jnp.where(selected_here, weights, 0.0), axis=-1)[:, None]
            projected = x_all @ w1e
            activated = jax.nn.silu(projected[:, :intermediate]) * projected[:, intermediate:]
            return acc + weight * (activated @ w2e)

        out_all = lax.fori_loop(
            0, local_experts, expert, jnp.zeros_like(x_all, dtype=jnp.float32)
        )
        out_all = lax.psum(out_all, "d")
        return lax.dynamic_slice(out_all, (rank * local_tokens, 0), (local_tokens, x.shape[1]))

    mapped = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P("d"), P("d"), P("d"), P("d")),
        out_specs=P("d"),
        check_vma=False,
    )
    return mapped(x, w1, w2, gating).astype(x.dtype)
