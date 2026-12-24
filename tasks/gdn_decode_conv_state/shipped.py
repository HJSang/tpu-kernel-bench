"""Tokamax Pallas/Mosaic TPU fused causal convolution and GDN kernel."""

from tokamax._src.ops.causal_conv1d_gated_delta_rule import pallas_mosaic_tpu


_OP = pallas_mosaic_tpu.PallasMosaicTpuCausalConv1dGatedDeltaRule()


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    num_v_heads, d_k, d_v = recurrent_state.shape[1:]
    n_kq = (qkv.shape[1] - num_v_heads * d_v) // (2 * d_k)
    (new_conv_state, new_recurrent_state), output = _OP(
        qkv=qkv,
        b=b,
        a=a,
        conv_state=conv_state,
        recurrent_state=recurrent_state,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        distribution=distribution,
        seq_lens=seq_lens,
        n_kq=n_kq,
        n_v=num_v_heads,
        d_k=d_k,
        d_v=d_v,
        kernel_size=conv_weight.shape[-1],
        num_spec_tokens=0,
        kernel_conv_weight_dtype=conv_weight.dtype,
    )
    return output, new_conv_state, new_recurrent_state
