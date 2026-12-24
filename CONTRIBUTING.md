# Contributing

## Adding a problem

1. **Follow `dataset/CONVENTIONS.md`**: create the problem directory under
   `dataset/problems/L<level>/<name>/` (or `tasks/<name>/` for curated tasks) with `task.json`,
   `README.md`, `reference.py`, `baseline.py`, `mutants.py` (required for dataset problems), and optional `inputs.py`.
2. **Add a Lean coverage entry**: add the task to `dataset/lean_coverage.json`.
   `tests/test_lean_crosscheck.py` requires an entry for every task (use
   `{"status": "none", "theorems": []}` when no Lean theorem covers the operator).
3. **Register curated tasks**: if the task lives under `tasks/`, also add an entry to `CURATED` in
   `dataset/build_manifest.py`.
4. **Regenerate the manifest**:

   ```bash
   python dataset/build_manifest.py
   ```

   This updates `dataset/tkb-v0.jsonl`.
5. **Keep tolerances uncalibrated until measured on TPU**: leave `"calibrated": false` in `task.json`
   until the problem is calibrated on a TPU v7x with `validation/calibrate_errors.py`.

## Before opening a PR

Run these checks from the repository root on a CPU devbox (never a laptop for `validation/check_dataset.sh`, which runs full production sizes):

```bash
JAX_PLATFORMS=cpu pytest
validation/check_dataset.sh <out> 4 <problem dir>
python -m tkb.lower_check <problem dir> --impl baseline
```

If you edit any tracked source file under `paper/`, update `paper/SHA256SUMS` and verify:

```bash
cd paper && shasum -a 256 -c SHA256SUMS
```

## Secrets

Never commit API keys, tokens, or credential files. Agent scripts read keys from environment variables.
