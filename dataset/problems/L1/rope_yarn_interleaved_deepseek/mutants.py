"""Plausible RoPE mistakes; each fails on the long-position correctness workload."""


def no_yarn_ramp(ref, q_pe, k_pe, positions):
    # A common incomplete implementation: interpolate every frequency, but omit the correction ramp.
    return ref._run(q_pe, k_pe, positions, mode="linear_only")


def rotate_half_layout(ref, q_pe, k_pe, positions):
    return ref._run(q_pe, k_pe, positions, layout="rotate_half")


def theta_1e4_without_scaling(ref, q_pe, k_pe, positions):
    return ref._run(q_pe, k_pe, positions, mode="unscaled")


MUTANTS = [no_yarn_ramp, rotate_half_layout, theta_1e4_without_scaling]
