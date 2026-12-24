"""Replay the SiLU packing blocks. Latency change is split relative to each named baseline."""
import argparse
import json
from pathlib import Path

from layer_report import JAX, ORDER, PHASES, Invalid, read, samples, timing, validate


def process(row, variant):
    if (row["variant"], row["jax"], row["device"]) != (variant, JAX, "TPU7x"):
        raise Invalid("wrong_variant_or_runtime")
    if set(row["workloads"]) != set(PHASES.values()):
        raise Invalid("wrong_workloads")
    out = {}
    for phase, name in PHASES.items():
        entry = row["workloads"][name]
        error = entry["error"]
        if error is not None and (not isinstance(error, str) or not error):
            raise Invalid("malformed_error")
        host, device = samples(entry, "samples_ms"), samples(entry, "device_samples_ms")
        if host is None and (error is None or device is not None):
            raise Invalid("missing_host_samples")
        if entry.get("complete_device_trace", device is not None) is not (device is not None):
            raise Invalid("inconsistent_trace")
        stats = {k: entry[k] for k in ("temp_bytes", "packed_ops")}
        if any(type(v) is not int or v < 0 for v in stats.values()):
            raise Invalid("invalid_compiler_stat")
        out[phase] = dict(host=host, device=device, failed=error is not None, **stats)
    return out


def block(folder, baseline):
    if folder.is_symlink() or not folder.is_dir():
        raise Invalid("missing_or_linked_block")
    paths = [folder / f"{leg}.json" for leg in ORDER]
    score = folder / "score.json"
    if set(folder.glob("*.json")) - {*paths, score}:
        raise Invalid("unexpected_result_file")
    runs = [process(read(path), baseline if leg.startswith("baseline") else "split")
            for path, leg in zip(paths, ORDER)]
    clock = "host" if any(w["host"] and w["device"] is None for r in runs for w in r.values()) else "device"
    phases = {}
    for phase in PHASES:
        legs = [r[phase] for r in runs]
        phases[phase] = timing(legs, clock)
        for key in ("temp_bytes", "packed_ops"):
            phases[phase][key] = [leg[key] for leg in legs]
    report = dict(baseline=baseline, candidate="split", clock=clock, phases=phases)
    failed = {leg for p in phases.values() for leg in p["failed"]}
    if any(leg.startswith("baseline") for leg in failed):
        return dict(report, status="invalid_baseline", grade=None, unexpected_score=score.exists())
    outcomes = {p["outcome"] for p in phases.values() if not p["failed"]}
    grade = 0 if failed else 1 if "regression" in outcomes else 3 if "gain" in outcomes else 2
    validate(read(score), phases, clock, grade)
    return dict(report, status="candidate_failed" if failed else "verified", grade=grade)


def summarize(root):
    blocks = {}
    for baseline in ("packed", "plain"):
        for host in (0, 1):
            name = f"{host}-{baseline}"
            try:
                result = block(root / name, baseline)
                json.dumps(result, allow_nan=False)
            except Invalid as exc:
                result = dict(status=str(exc), grade=None)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError):
                result = dict(status="malformed_record", grade=None)
            blocks[name] = result
    return dict(expected_jax=JAX, process_order=ORDER, samples_per_process=30, blocks=blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(summarize(parser.parse_args().out), indent=2, allow_nan=False))
