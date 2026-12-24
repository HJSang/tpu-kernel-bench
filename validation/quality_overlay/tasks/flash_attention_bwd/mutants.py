"""Return the gradient tensors in an incorrect but shape-compatible order."""


def swapped_gradients(ref, **inputs):
    dq, dk, dv = ref.run(**inputs)
    return dk, dq, dv


MUTANTS = [swapped_gradients]
