"""Check fixed bounds and negative controls. Run python -m validation.quality --help."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from validation.score_parallel import pinned_env, task_dir

TASKS = (
    "moe_experts_deepseek_ep_shard", "moe_experts_qwen3moe",
    "flash_attention_bwd", "flash_attention_fwd", "mxfp4_linear_gptoss",
    "ragged_paged_attention", "grouped_matmul_fwd", "kda_fwd_bwd", "rope_llama3",
)


def read_seed(path):
    value = path.read_text().strip()
    if not value.isascii() or not value.isdecimal() or len(value) > 20:
        raise ValueError("Expected an unsigned decimal seed file")
    return int(value)


def check_task(name, seed, out, cpu):
    # Import JAX only in the child after assigning its chip.
    import jax
    import numpy as np
    from tkb import harness
    from validation.calibrate_errors import output_errors

    platform = "cpu" if cpu else "tpu"
    if jax.default_backend() != platform:
        raise RuntimeError(f"Expected {platform} backend")
    path = task_dir(name)
    task = harness.load_task(path)
    reference = harness.load_impl(path / "reference.py")
    baseline = jax.jit(harness.load_impl(path / "baseline.py").run)
    mutants = harness.load_impl(path / "mutants.py").MUTANTS
    rejected = {m.__name__: [] for m in mutants}
    records = []
    for w, workload in enumerate(task["workloads"]):
        for s in range(harness.INPUT_SETS):
            row = dict(impl="baseline", workload=workload["id"], input_set=s)
            records.append(row)
            inputs, refs = harness.inputs_and_references(task, workload["axes"], [seed, w, s], reference.run)
            if not workload["timed"]:
                for mutant in mutants:
                    wrong = harness.as_tuple(mutant(reference, **inputs))
                    cast = [v.astype(spec["dtype"]) for v, spec in zip(wrong, task["outputs"].values(), strict=True)]
                    if harness.check(cast, refs, task):
                        rejected[mutant.__name__].append([workload["id"], s])
            actual = tuple(np.asarray(v) for v in harness.as_tuple(baseline(**inputs)))
            row["outputs"] = output_errors(task, actual, refs)
            if error := harness.check(actual, refs, task):
                row["error"] = error
            print(name, workload["id"], s, row.get("error", "pass"), flush=True)
            del inputs, refs, actual

    ok = bool(rejected) and all(rejected.values()) and not any("error" in r for r in records)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [path / "task.json", *sorted(path.glob("*.py"))]}
    report = dict(task=name, platform=platform, devices=[str(d) for d in jax.devices()], jax=jax.__version__,
                  sha256=hashes, records=records, rejected=rejected, passed=ok)
    tmp = out / "error-calibration.json.tmp"
    tmp.write_text(json.dumps(report, indent=1, allow_nan=False))
    tmp.replace(out / "error-calibration.json")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Validate unchanged numerical bounds on four inputs per workload.")
    parser.add_argument("--seed-file", type=Path, required=True, help="Private calibration seed in decimal")
    parser.add_argument("--score-seed-file", type=Path, required=True, help="Separate scoring seed to check for reuse")
    parser.add_argument("--out", type=Path, required=True, help="New report directory shared by the hosts")
    parser.add_argument("--chips", default="0", help="Comma-separated local chip indices")
    parser.add_argument("--host-index", type=int, default=0)
    parser.add_argument("--hosts", type=int, default=1)
    parser.add_argument("--cpu", action="store_true", help="CPU smoke check only, never TPU calibration")
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--worker", choices=TASKS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    seed = read_seed(args.seed_file)
    if seed == read_seed(args.score_seed_file):
        parser.error("Calibration and scoring require distinct seeds")
    if args.worker:
        return check_task(args.worker, seed, args.out / args.worker, args.cpu)

    chips = [int(x) for x in args.chips.split(",")]
    if min(chips) < 0 or len(set(chips)) != len(chips):
        parser.error("Chip indices must be nonnegative and distinct")
    if not 0 <= args.host_index < args.hosts or len(set(args.tasks)) != len(args.tasks):
        parser.error("Invalid host index or repeated task")
    todo = list(args.tasks[args.host_index::args.hosts])
    if not todo:
        parser.error("This host has no assigned tasks")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in todo:
        (args.out / name).mkdir()

    running = {}
    failed = []
    while todo or running:
        for chip in chips:
            if chip in running or not todo:
                continue
            name = todo.pop(0)
            env = dict(os.environ, JAX_PLATFORMS="cpu") if args.cpu else pinned_env(chip)
            env.pop("TKB_REF_CACHE", None)
            cmd = [sys.executable, "-m", "validation.quality", *sys.argv[1:], "--worker", name]
            running[chip] = (name, subprocess.Popen(cmd, env=env))
        for chip, (name, process) in list(running.items()):
            try:
                rc = process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
            if rc:
                failed.append(name)
            del running[chip]
    print("Failed tasks:", failed, flush=True)
    return not failed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
