"""Plausible MLA decode mistakes, including reading poisoned cache slots."""


def scale_without_yarn_mscale(ref, q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    return ref._run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens, scale=192.0 ** -0.5)


def ignore_rope_part(ref, q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    return ref._run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens, use_rope=False)


def attend_to_poison_slots(ref, q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    return ref._run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens, full_cache=True)


MUTANTS = [scale_without_yarn_mscale, ignore_rope_part, attend_to_poison_slots]
