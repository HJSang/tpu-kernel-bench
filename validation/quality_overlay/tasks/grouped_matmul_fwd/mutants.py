"""Compress empty groups without adjusting the right-hand matrix indices."""
import numpy as np


def compact_empty_groups(ref, lhs, rhs, group_sizes):
    sizes = group_sizes[group_sizes > 0]
    return ref.run(lhs, rhs, np.pad(sizes, (0, len(group_sizes) - len(sizes))))


MUTANTS = [compact_empty_groups]
