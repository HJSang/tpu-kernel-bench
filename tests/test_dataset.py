"""CPU-only checks for every dataset problem: schema, reference self-consistency, and that zeros and
each listed mutant fail on the correctness-only workloads. NumPy only, no JAX."""
import pathlib

import numpy as np
import pytest

from tkb import harness

PROBLEMS = pathlib.Path(__file__).parent.parent / "dataset" / "problems"
DIRS = sorted(p.parent for p in PROBLEMS.glob("L*/*/task.json"))
REQUIRED = {"name", "level", "op", "phase", "models", "direction", "inputs", "outputs", "tolerance", "workloads", "sources"}
FILES = {"task.json", "README.md", "reference.py", "baseline.py", "mutants.py"}


def cast(task, outputs):
    # a solution writes ordinary values where the reference marks "not compared" (NaN)
    return [np.nan_to_num(np.asarray(o), nan=0.0).astype(spec["dtype"]) for o, spec in zip(outputs, task["outputs"].values())]


@pytest.mark.parametrize("path", DIRS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_problem(path):
    task = harness.load_task(path)
    assert REQUIRED <= task.keys(), REQUIRED - task.keys()
    assert FILES <= {f.name for f in path.iterdir()}, FILES - {f.name for f in path.iterdir()}
    assert task["name"] == path.name and f"L{task['level']}" == path.parent.name
    assert any(w["timed"] for w in task["workloads"]) and not task["workloads"][0]["timed"]
    reference = harness.load_impl(path / "reference.py")
    mutants = harness.load_impl(path / "mutants.py").MUTANTS
    assert mutants, "at least one mutant"
    caught = set()
    for w, workload in enumerate(task["workloads"]):
        if workload["timed"]:
            continue  # production sizes are checked by validation/check_dataset.sh on a devbox
        inputs = harness.make_inputs(task, workload["axes"], np.random.default_rng([0, w]))
        refs = harness.as_tuple(reference.run(**inputs))
        assert harness.check(cast(task, refs), refs, task) is None
        assert harness.check(cast(task, [np.zeros_like(r) for r in refs]), refs, task)
        for mutant in mutants:
            out = harness.as_tuple(mutant(reference, **inputs))
            if harness.check(cast(task, out), refs, task):
                caught.add(mutant.__name__)
    # each mutant must fail on at least one correctness workload (a workload may target one mistake)
    assert caught == {m.__name__ for m in mutants}, f"mutants that pass every correctness workload: {set(m.__name__ for m in mutants) - caught}"
