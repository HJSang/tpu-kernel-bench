"""Replay the eight extension blocks from --out DIR without importing JAX or executing submissions."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

ORDER = ("baseline1", "solution1", "solution2", "baseline2")
CASES = {"gemma": (585, 597), "qwen": (722,)}
TIMED = {"gemma": ("prefill_4096", "prefill_8192"), "qwen": ("qwen3_4b_decode_b64_ctx4096", "qwen3_4b_prefill_8192")}
JAX = "0.12.1"


class Invalid(Exception):
    """Only fixed diagnostic codes may leave the reader."""


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Invalid("duplicate_key")
    return obj


def read(path):
    if path.is_symlink() or not path.is_file():
        raise Invalid("missing_or_linked_file")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def samples(entry, key):
    values = entry.get(key)
    if not isinstance(values, list) or len(values) != 30:
        raise Invalid("wrong_sample_count")
    if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values):
        raise Invalid("invalid_sample")
    return median(values)


def block(folder, model, trial):
    if folder.is_symlink() or not folder.is_dir():
        raise Invalid("missing_or_linked_block")
    score = folder / "score.json"
    if set(folder.glob("*.json")) - {folder / f"{leg}.json" for leg in ORDER} - {score}:
        raise Invalid("unexpected_result_file")
    names = TIMED[model]
    expected = set(names) | ({"odd_tokens_window"} if model == "gemma" else set())
    times = {name: [] for name in names}
    errors, devices = {}, set()
    for leg in ORDER:
        row = read(folder / f"{leg}.json")
        if type(row["trial"]) is not int or (row["leg"], row["model"], row["trial"], row["jax"]) != (leg, model, trial, JAX):
            raise Invalid("wrong_run")
        devices.add(row["device"])
        if not row["device"].startswith("TPU") or len(devices) > 1 or set(row["workloads"]) != expected:
            raise Invalid("wrong_device_or_workloads")
        for name, entry in row["workloads"].items():
            error = entry["error"]
            if error is not None:
                if not isinstance(error, str) or not error:
                    raise Invalid("malformed_error")
                errors.setdefault(leg, f"{name}: {error}")
            host, device = "samples_ms" in entry, "device_samples_ms" in entry
            if name not in names:
                if host or device:
                    raise Invalid("timed_correctness_case")
                continue
            if (not host and (device or not error)) or entry.get("complete_device_trace", device) is not device:
                raise Invalid("incomplete_timing_record")
            times[name].append((samples(entry, "samples_ms") if host else None,
                                samples(entry, "device_samples_ms") if device else None))
    result = dict(control=trial == 0, failed_legs=list(errors))
    if "baseline1" in errors or "baseline2" in errors:
        if score.exists() or score.is_symlink():
            raise Invalid("score_with_failed_baseline")
        return dict(result, status="invalid_baseline", grade=None)
    use_device = all(d is not None for legs in times.values() for h, d in legs if h is not None)
    clock = "device" if use_device else "host"
    medians = {w: [pair[int(use_device)] for pair in legs] for w, legs in times.items()}
    base = {w: median([a, b]) for w, (a, _, _, b) in medians.items()}
    saved = dict(clock=clock, fastest_baseline=dict.fromkeys(names, "baseline"), fastest_baseline_ms=base,
                 error=next(iter(errors.values()), None), rung=0)
    phases = {w: dict(medians_us=[1000 * x if x else None for x in legs], baseline_us=1000 * base[w])
              for w, legs in medians.items()}
    if not errors:
        tau, gamma, candidate, speedup = {}, {}, {}, {}
        for w, (a, x, y, b) in medians.items():
            candidate[w] = median([x, y])
            tau[w] = max(1.02, max(a, b) / min(a, b))
            gamma[w] = max(tau[w], max(x, y) / min(x, y))
            speedup[w] = base[w] / candidate[w]
            phases[w].update(selected_us=1000 * candidate[w], speedup=speedup[w], tau=tau[w], gamma=gamma[w],
                             latency_change_pct=100 * (candidate[w] / base[w] - 1))
        gains = [speedup[w] > gamma[w] for w in names]
        grade = 1 if any(speedup[w] < 1 / tau[w] for w in names) else 3 if any(gains) else 2
        saved.update(solution_ms=candidate, speedup=speedup, noise_threshold=tau, faster_threshold=gamma, rung=grade)
        if grade == 3:
            saved["faster_on_every_workload"] = all(gains)
    if json.dumps(saved, sort_keys=True) != json.dumps(read(score), sort_keys=True):
        raise Invalid("score_mismatch")
    status = "candidate_failed" if errors else "control_not_tied" if not trial and saved["rung"] != 2 else "verified"
    return dict(result, status=status, grade=saved["rung"], clock=clock, phases=phases)


def summarize(root):
    blocks = {}
    for host in (0, 1):
        for model, trials in CASES.items():
            for trial in trials + ((0,) if model == ("gemma", "qwen")[host] else ()):
                name = f"{host}-{model}-{trial}"
                try:
                    report = block(root / name, model, trial)
                    json.dumps(report, allow_nan=False)
                except Invalid as exc:
                    report = dict(status=str(exc), grade=None)
                except (OSError, KeyError, ValueError, AttributeError, TypeError, ArithmeticError, RecursionError):
                    report = dict(status="malformed_record", grade=None)
                blocks[name] = report
    return dict(expected_jax=JAX, median_order=ORDER, samples_per_process=30, blocks=blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(summarize(parser.parse_args().out), indent=2, allow_nan=False))
