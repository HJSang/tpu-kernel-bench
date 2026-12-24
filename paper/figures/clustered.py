"""Post hoc family swaps for two kinds of R3 win. Run python3 clustered.py trials.json."""

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from paired_study import AGENTS, ROUNDS, exact_p, metrics
from robustness import FAMILIES


def analyze(records):
    family = {t: name for name, group in FAMILIES.items() for t in group.split()}
    if len(family) != 52 or sum(len(group.split()) for group in FAMILIES.values()) != 52:
        raise ValueError("Expected one family per primary task")
    keys = {(r["agent"], r["task"], r["round"]) for r in records}
    if keys != set(product(AGENTS, family, ROUNDS)) or len(keys) != len(records):
        raise ValueError("Incomplete or duplicate trial grid")
    counts, sources = defaultdict(Counter), defaultdict(set)
    for r in records:
        t = r["task"]
        counts[r["agent"], t].update(metrics(r))
        if len(r["source"]) != len(r["ratio"]):
            raise ValueError("Missing or extra workload source")
        sources[t].update(r["source"])
    # Restrict by the recorded winner. Do not rescore against another baseline.
    plain = {t for t in family if sources[t] == {"baseline"}}
    if len(plain) != 44:
        raise ValueError("Unexpected plain-JAX population")

    def summarize(a, b, tasks, outcome):
        deltas = Counter()
        for t in sorted(tasks):
            deltas[family[t]] += counts[a, t][outcome] - counts[b, t][outcome]
        d = list(deltas.values())
        n = len(tasks) * len(ROUNDS)
        x, y = (sum(counts[agent, t][outcome] for t in tasks) for agent in (a, b))
        return dict(a=a, b=b, outcome=outcome, tasks=len(tasks), n=n, hits_a=x, hits_b=y,
                    diff=(x-y)/n if n else None, units=len(d), family_deltas=dict(deltas),
                    wins=sum(v > 0 for v in d), ties=d.count(0), losses=sum(v < 0 for v in d))

    tests, restricted = [], []
    for a, b in combinations(AGENTS, 2):
        shared = {t for t in family if counts[a, t]["correct"] == counts[b, t]["correct"] == len(ROUNDS)}
        for outcome in ("selective", "every"):
            row = summarize(a, b, shared, outcome)
            row["p"] = exact_p(list(row["family_deltas"].values())) if shared else None
            row["p_holm"] = None
            tests.append(row)
            restricted.append(summarize(a, b, shared & plain, outcome))

    # One separate Holm correction over the 20 tests. Keep empty slots in the count.
    bound = 0
    for i, row in enumerate(sorted(tests, key=lambda r: r["p"] if r["p"] is not None else 2)):
        if row["p"] is not None:
            bound = max(bound, (len(tests) - i) * row["p"])
            row["p_holm"] = float(min(1, bound))
            row["p"] = float(row["p"])
    return dict(tests=tests, plain=sorted(plain), restricted=restricted)


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
