"""Run from the repository root with PYTHONPATH=. python validation/layer/test_layer_report.py."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from tkb.score import score

if __package__:
    from .layer_report import ORDER, PHASES, VARIANTS, summarize
else:
    from layer_report import ORDER, PHASES, VARIANTS, summarize

PRIVATE = "synthetic-private-marker"


def save(path, record, position):
    path.write_text(json.dumps(record))
    os.utime(path, (100 + position, 100 + position))


def fixture(root, index, *, decode=1, prefill=16, no_trace=False, failure=None):
    name = VARIANTS[index]
    folder = root / name
    folder.mkdir()
    for i, role in enumerate(ORDER):
        control = role.startswith("baseline")
        row = dict(impl="plain" if control else name, jax="0.12.1", chip=str(index % 3), device="TPU v7x",
                   devices=["TPU_0(process=0)", "TPU_1(process=0)"], seed=PRIVATE, workloads={})
        for phase, w in PHASES.items():
            ms = (1 if control else decode) if phase == "decode" else (16 if control else prefill)
            entry = dict(error=None, samples_ms=[ms + 1] * 30)
            if not (no_trace and i == 1 and phase == "decode"):
                entry["device_samples_ms"] = [ms] * 29 + [ms * 10]
            row["workloads"][w] = dict(error=PRIVATE) if failure == (role, phase) else entry
        save(folder / f"{role}.json", row, i)
    if failure is None or not failure[0].startswith("baseline"):
        paths = [folder / f"{role}.json" for role in ORDER]
        result = score([paths[0], paths[3]], paths[1:3])
        save(folder / "score.json", result, 4)
    return folder


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_complete_inventory(self):
        fixture(self.root, 0)
        fixture(self.root, 1, decode=1.25, prefill=8)
        fixture(self.root, 2, prefill=8)
        fixture(self.root, 3, decode=0.5, prefill=8)
        fixture(self.root, 4, failure=("solution1", "prefill"))
        fixture(self.root, 5, failure=("baseline2", "decode"))
        report = summarize(self.root)
        self.assertNotIn(PRIVATE, json.dumps(report, allow_nan=False))
        rows = list(report["variants"].values())
        self.assertEqual([r["grade"] for r in rows], [2, 1, 3, 3, 0, None])
        self.assertEqual(rows[1]["phases"]["decode"]["latency_change_pct"], 25)
        self.assertEqual(rows[2]["phases"]["prefill"]["speedup"], 2)
        self.assertEqual(rows[3]["phases"]["decode"]["medians_us"]["device"], [1000, 500, 500, 1000])
        self.assertEqual(rows[4]["status"], "candidate_failed")
        self.assertEqual(rows[5]["status"], "invalid_baseline")
        self.assertEqual(rows[5]["phases"]["decode"]["failed"], ["baseline2"])

    def test_fallback_and_stale_files(self):
        folder = fixture(self.root, 0, no_trace=True)
        row = summarize(self.root)["variants"]["plain"]
        self.assertEqual(row["clock"], "host")
        self.assertEqual(row["phases"]["prefill"]["baseline_us"], 17000)
        os.utime(folder / "solution1.json", (99, 99))
        self.assertEqual(summarize(self.root)["variants"]["plain"]["status"], "stale_file_order")

    def test_spreads_and_score_replay(self):
        folder = fixture(self.root, 1)
        paths = [folder / f"{role}.json" for role in ORDER]
        for i, ms in enumerate([1, 0.8, 1.04, 1.2]):
            row = json.loads(paths[i].read_text())
            row["workloads"][PHASES["decode"]]["device_samples_ms"] = [ms] * 30
            save(paths[i], row, i)
        result = score([paths[0], paths[3]], paths[1:3])
        save(folder / "score.json", result, 4)
        item = summarize(self.root)["variants"][VARIANTS[1]]
        self.assertEqual(item["grade"], 2)
        self.assertAlmostEqual(item["phases"]["decode"]["tau"], 1.2)
        self.assertAlmostEqual(item["phases"]["decode"]["gamma"], 1.3)
        result["faster_threshold"][PHASES["decode"]] = 1.02
        save(folder / "score.json", result, 4)
        self.assertEqual(summarize(self.root)["variants"][VARIANTS[1]]["status"], "timing_mismatch")

    def test_untrusted_results(self):
        folder = fixture(self.root, 1)
        path = folder / "solution1.json"
        original = json.loads(path.read_text())
        for k, bad in (("jax", PRIVATE), ("impl", "plain"), ("chip", "0"), ("devices", ["cpu:0"])):
            save(path, dict(original, **{k: bad}), 1)
            report = summarize(self.root)
            self.assertNotIn(PRIVATE, json.dumps(report))
            self.assertIsNone(report["variants"][VARIANTS[1]]["grade"])
        for bad in ([True] * 30, [-1] * 30, [1] * 29, [float("nan")] * 30):
            row = json.loads(json.dumps(original))
            row["workloads"][PHASES["decode"]]["samples_ms"] = bad
            save(path, row, 1)
            self.assertIsNone(summarize(self.root)["variants"][VARIANTS[1]]["grade"])
        save(path, original, 1)
        save(folder / "score.json", dict(rung=3, clock="device", error=PRIVATE), 4)
        self.assertEqual(summarize(self.root)["variants"][VARIANTS[1]]["status"], "score_mismatch")
        path.write_text(PRIVATE)
        self.assertNotIn(PRIVATE, json.dumps(summarize(self.root)))
        path.write_text('{"impl":"a","impl":"b"}')
        self.assertEqual(summarize(self.root)["variants"][VARIANTS[1]]["status"], "duplicate_json_field")


if __name__ == "__main__":
    unittest.main()
