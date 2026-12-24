"""Tokamax's shipped fused eight-way expert-parallel MoE v2 layer."""
import numpy as np
import jax
from jax.sharding import Mesh
from tokamax._src.ops.experimental.fused_moe.host import WeightFormat
from tokamax._src.ops.experimental.fused_moe.layer import fused_ep_moe_v2


def run(x, w1, w2, gating, *, topk=4, renormalize=True, ep=8, capacity=128, **_):
    mesh = Mesh(np.asarray(jax.devices()[:ep]), ("d",))
    if mesh.size != ep:
        raise ValueError(f"task requires exactly {ep} TPU devices, found {jax.device_count()}")
    return fused_ep_moe_v2(
        x,
        w1,
        w2,
        None,
        None,
        gating,
        topk=topk,
        renormalize=renormalize,
        mesh=mesh,
        capacity=capacity,
        weight_format=WeightFormat.BF16,
        act_fn="silu",
    )
