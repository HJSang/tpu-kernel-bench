"""From the repository root, run python paper/figures/source_audit.py TRIALS ARCHIVE.

Compare syntax only. Neither a conditional nor a matching block proves which code ran.
"""

import ast
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from paired_study import AGENTS, DEV, ROUNDS, metrics


def statements(body):
    # Ignore standalone constants, including docstrings. Keep identifiers and statement order.
    return [ast.dump(s) for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]


def contains(tree, target):
    for node in ast.walk(tree):
        for field in ("body", "orelse"):
            block = getattr(node, field, None)
            if isinstance(block, list):
                seq = statements(block)
                if any(seq[i:i + len(target)] == target for i in range(len(seq))):
                    return True
    return False


def inspect(solution, baseline):
    tree = ast.parse(solution)
    run = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run")
    plain = next(n for n in ast.parse(baseline).body if isinstance(n, ast.FunctionDef) and n.name == "run")
    branch = any(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(run))
    matches = contains(tree, statements(plain.body))
    return dict(branch=branch, matches=matches, both=branch and matches)


def audit(rows, archive):
    patterns = ("tasks/*/task.json", "dataset/problems/*/*/task.json")
    baselines = {p.parent.name: p.with_name("baseline.py") for pat in patterns for p in Path(".").glob(pat)}
    tasks = {r["task"] for r in rows}
    keys = {(r["task"], r["agent"], r["round"]) for r in rows}
    if len(tasks) != 52 or not tasks <= baselines.keys() - DEV:
        raise ValueError("Expected 52 primary tasks with local task files")
    if len(keys) != len(rows) or keys != set(product(tasks, AGENTS, ROUNDS)):
        raise ValueError("Expected one record for each task, agent and round")
    counts, details = Counter(), {}
    agents = {a: Counter() for a in AGENTS}
    for i, r in enumerate(rows):
        flags = metrics(r)
        if flags["missing"]:
            continue
        task = r["task"]
        src = archive / f"r{r['round']}" / task / r["agent"] / "solution.py"
        try:
            details[i] = inspect(src.read_text(), baselines[task].read_text())
        except (OSError, SyntaxError, StopIteration, UnicodeError) as error:
            raise ValueError(f"Cannot inspect trial {i} ({type(error).__name__})") from None
        agents[r["agent"]].update(files=1, **details[i])
        if flags["selective"]:
            counts.update(selective=1, **details[i])
    return dict(counts=counts, agents=agents, details=details)


if __name__ == "__main__":
    trials, archive = map(Path, sys.argv[1:])
    print(json.dumps(audit(json.loads(trials.read_text()), archive), indent=2))
