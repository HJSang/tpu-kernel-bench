"""Read a private layer directory with --out DIR and emit a shareable JSON summary.

Run on the original tree or preserve file modification times. The times can disprove
the driver's ABBA order, but the files carry no run identifier or execution log.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

VARIANTS = ("plain", "r2-claude-opus", "r3-codex-astra", "r1-claude-fable", "r1-pi-kimi", "r2-codex-astra")
ORDER = ("baseline1", "solution1", "solution2", "baseline2")
PHASES = {"decode": "qwen3_4b_decode_b64_ctx4096", "prefill": "qwen3_4b_prefill_8192"}
JAX = "0.12.1"


class Invalid(Exception):
    """A fixed reason safe to publish without raw archive text."""


def unique(fields):
    record = dict(fields)
    if len(record) != len(fields):
        raise Invalid("duplicate_json_field")
    return record


def read(path):
    if path.is_symlink() or not path.is_file():
        raise Invalid("missing_or_linked_file")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def samples(entry, key):
    if key not in entry:
        return None
    values = entry[key]
    if not isinstance(values, list) or len(values) != 30:
        raise Invalid("wrong_sample_count")
    if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values):
        raise Invalid("invalid_sample")
    return median(values)


def process(row, impl, chip):
    if row["impl"] != impl or row["chip"] != chip or row["jax"] != JAX:
        raise Invalid("wrong_arm_chip_or_jax")
    devices = row["devices"]
    if not isinstance(devices, list) or not row["device"].startswith("TPU") or len(devices) not in (1, 2) or not all(
            d.split("(")[0] == f"TPU_{i}" for i, d in enumerate(devices)):
        raise Invalid("invalid_tpu_inventory")
    workloads = row["workloads"]
    if set(workloads) != set(PHASES.values()):
        raise Invalid("wrong_workloads")
    out = {}
    for phase, name in PHASES.items():
        entry = workloads[name]
        error = entry["error"]
        host, device = samples(entry, "samples_ms"), samples(entry, "device_samples_ms")
        if error is not None and (not isinstance(error, str) or not error):
            raise Invalid("malformed_error")
        if host is None and (error is None or device is not None):
            raise Invalid("missing_host_samples")
        out[phase] = dict(failed=error is not None, host=host, device=device)
    return out


def timing(legs, clock):
    failed = [role for role, leg in zip(ORDER, legs) if leg["failed"]]
    medians = {c: [1000 * leg[c] if leg[c] and not leg["failed"] else None for leg in legs]
               for c in ("host", "device")}
    out = dict(failed=failed, medians_us=medians)
    if any(role.startswith("baseline") for role in failed):
        return out
    b1, s1, s2, b2 = (leg[clock] for leg in legs)
    base = median([b1, b2])
    tau = max(1.02, max(b1, b2) / min(b1, b2))
    out.update(baseline_us=1000 * base, tau=tau)
    if failed:
        return out
    candidate = median([s1, s2])
    gamma = max(tau, max(s1, s2) / min(s1, s2))
    speed = base / candidate
    out.update(selected_us=1000 * candidate, speedup=speed,
               latency_change_pct=100 * (candidate / base - 1), gamma=gamma,
               outcome="regression" if speed < 1 / tau else "gain" if speed > gamma else "within")
    return out


def validate(saved, phases, clock, grade):
    if type(saved["rung"]) is not int or saved["rung"] != grade or saved["clock"] != clock:
        raise Invalid("score_mismatch")
    if (grade == 0 and not (isinstance(saved["error"], str) and saved["error"])) or (grade and saved["error"] is not None):
        raise Invalid("error_mismatch")
    if saved["fastest_baseline"] != dict.fromkeys(PHASES.values(), "baseline"):
        raise Invalid("comparator_mismatch")
    for key, field in (("fastest_baseline_ms", "baseline_us"), ("solution_ms", "selected_us"),
                       ("speedup", "speedup"), ("noise_threshold", "tau"), ("faster_threshold", "gamma")):
        if grade == 0 and key != "fastest_baseline_ms":
            if key in saved:
                raise Invalid("unexpected_failed_timing")
            continue
        if set(saved[key]) != set(PHASES.values()):
            raise Invalid("wrong_score_workloads")
        factor = 1000 if key.endswith("_ms") else 1
        for p, name in PHASES.items():
            value = saved[key][name]
            if type(value) not in (int, float) or value * factor != phases[p][field]:
                raise Invalid("timing_mismatch")
    every = all(t.get("outcome") == "gain" for t in phases.values())
    if saved.get("faster_on_every_workload") is not (every if grade == 3 else None):
        raise Invalid("gain_flag_mismatch")


def variant(folder, name, chip):
    if folder.is_symlink() or not folder.is_dir():
        raise Invalid("missing_or_linked_variant")
    paths = [folder / f"{role}.json" for role in ORDER]
    score = folder / "score.json"
    if set(folder.glob("*.json")) - {*paths, score}:
        raise Invalid("unexpected_result_file")
    rows = [read(path) for path in paths]
    runs = [process(row, "plain" if role.startswith("baseline") else name, chip)
            for row, role in zip(rows, ORDER)]
    if any((r["device"], r["devices"]) != (rows[0]["device"], rows[0]["devices"]) for r in rows):
        raise Invalid("inconsistent_tpu_inventory")
    times = [p.stat().st_mtime_ns for p in paths + ([score] if score.exists() else [])]
    if times != sorted(times):
        raise Invalid("stale_file_order")
    clock = "host" if any(w["host"] and w["device"] is None for r in runs for w in r.values()) else "device"
    phases = {p: timing([run[p] for run in runs], clock) for p in PHASES}
    failed = {role for t in phases.values() for role in t["failed"]}
    report = dict(clock=clock, phases=phases, logical_devices=len(rows[0]["devices"]),
                  tied_mtimes=len(set(times)) != len(times))
    if any(role.startswith("baseline") for role in failed):
        return dict(**report, status="invalid_baseline", grade=None, unexpected_score=score.exists())
    outcomes = {t["outcome"] for t in phases.values() if not t["failed"]}
    grade = 0 if failed else 1 if "regression" in outcomes else 3 if "gain" in outcomes else 2
    validate(read(score), phases, clock, grade)
    return dict(**report, status="candidate_failed" if failed else "verified", grade=grade)


def summarize(root):
    results = {}
    for i, name in enumerate(VARIANTS):
        try:
            result = variant(root / name, name, str(i % 3))
            json.dumps(result, allow_nan=False)
        except Invalid as exc:
            result = dict(status=str(exc), grade=None)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError):
            result = dict(status="malformed_record", grade=None)
        results[name] = result
    unexpected = sum(p.is_dir() and p.name not in VARIANTS for p in root.iterdir()) if root.is_dir() else 0
    return dict(expected_jax=JAX, median_order=ORDER, samples_per_process=30,
                unexpected_directories=unexpected, variants=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Existing private layer result directory")
    print(json.dumps(summarize(parser.parse_args().out), indent=2, allow_nan=False))
