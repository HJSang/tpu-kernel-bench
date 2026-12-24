"""Replay post hoc measurements separately. Run python audit_followups.py --replay followups.json."""

import argparse
import json
from math import isfinite
from pathlib import Path

if Path(__file__).with_name("analyze_fresh.py").is_file():
    from analyze_fresh import inspect, read, require
else:
    from validation.analyze_fresh import inspect, read, require

QKV, FLASH, PAGED = "qkv_proj_qknorm_rope", "flash_attention_fwd", "ragged_paged_attention"
EXPECTED = {
    "extra": {(QKV, 487)},
    "repeats": {(FLASH, 145), (FLASH, "baseline"),
                *((PAGED, key) for key in (542, 544, 546, 552, "baseline", "shipped"))},
}
TIMED = {
    QKV: {"qwen3_4b_prefill_8192", "qwen3_4b_decode_b64"},
    FLASH: {"llama2_7b_tp2_b4_s1024", "llama2_7b_tp2_b2_s2048", "llama2_7b_tp2_b1_s4096", "llama2_7b_tp1_b1_s4096"},
    PAGED: {"qwen3_4b_tp4_decode_s64_t64_kv4096", "qwen3_4b_tp4_decode_s32_t32_kv8192", "qwen3_4b_tp4_mixed_s8_t256_kv4096"},
}


def summarize(row):
    task, unit = row["task"], row["unit"]
    labels = ["baseline"] if task == QKV else ["baseline", "shipped"]
    if "label" in row:
        labels = [row["label"]]
    require(unit and unit["labels"] == labels, "Missing score or wrong comparator set")
    for runs in unit["runs"].values():
        for run in runs:
            times = run["times"]
            require(type(run["failed"]) is bool and times.keys() <= TIMED[task]
                    and (run["failed"] or times.keys() == TIMED[task]), "Incomplete timed workloads")
            for host, device, _ in times.values():
                require(isfinite(host) and host > 0 and (device is None or isfinite(device) and device > 0),
                        "Invalid process median")
    grade, result = inspect(row, [], {})
    speedup = result.get("speedup")
    worst_pct = 100 * (1 / min(speedup.values()) - 1) if speedup else None
    baseline = result.get("fastest_baseline_ms")
    baseline_us = {w: ms * 1000 for w, ms in baseline.items()} if baseline else None
    field = "id" if "id" in row else "label"
    return {"task": task, field: row[field], "grade": grade, "clock": result["clock"],
            "worst_pct": worst_pct, "speedup": speedup, "baseline_us": baseline_us}


def analyze(data):
    require(data.keys() == EXPECTED.keys(), "Expected separate extra and repeats groups")
    for group, expected in EXPECTED.items():
        rows = data[group]
        for r in rows:
            require(("id" in r) != ("label" in r) and
                    (type(r["id"]) is int if "id" in r else isinstance(r["label"], str)),
                    "Expected a trial ID or a control label")
        keys = {(r["task"], r.get("id", r.get("label"))) for r in rows}
        require(keys == expected and len(rows) == len(expected), f"Wrong or duplicated rows in {group}")
    return {group: [summarize(r) for r in data[group]] for group in EXPECTED}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(read(args.replay)), indent=2, allow_nan=False))
