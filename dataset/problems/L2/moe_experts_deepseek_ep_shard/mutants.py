"""Plausible EP-shard MoE mistakes."""


def drop_shared_expert(ref, x, local_ids, weights, w_gate, w_up, w_down,
                       w_shared_gate, w_shared_up, w_shared_down):
    return ref._run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down,
                    include_shared=False)


def count_minus_one_as_expert_31(ref, x, local_ids, weights, w_gate, w_up, w_down,
                                 w_shared_gate, w_shared_up, w_shared_down):
    return ref._run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down,
                    invalid_as_expert=True)


def missing_route_weights(ref, x, local_ids, weights, w_gate, w_up, w_down,
                          w_shared_gate, w_shared_up, w_shared_down):
    return ref._run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down,
                    use_weights=False)


MUTANTS = [drop_shared_expert, count_minus_one_as_expert_31, missing_route_weights]
