"""Confuse segment-local recurrence with a single recurrent state."""
import numpy as np


def merge_segments(ref, segment_ids, **inputs):
    merged = np.minimum(segment_ids, 1)
    return ref.run(segment_ids=merged, **inputs)


MUTANTS = [merge_segments]
