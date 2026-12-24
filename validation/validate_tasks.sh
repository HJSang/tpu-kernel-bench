#!/bin/bash
# Validate tasks on a TPU pod, from the repo root: correctness of baseline and shipped, error
# calibration, then fresh-process timing. One output directory per run; each task's steps are logged.
# usage: PY=<python with jax/tokamax> validation/validate_tasks.sh <out_dir> <task> [<task> ...]
set -u
out=${1:?out dir}; shift
PY=${PY:-python3}
PY_BIN=$(command -v "$PY") || { echo "error: PY interpreter not found: $PY" >&2; exit 1; }
mkdir -p "$out"
# run_task.sh calls python3: put the interpreter's own bin dir first on PATH (a symlink to a venv
# python elsewhere does not activate the venv), and the repo root on PYTHONPATH for validation/*.py
export PATH="$(dirname "$PY_BIN"):$PATH" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -c "import jax, numpy; print('jax', jax.__version__, 'numpy', numpy.__version__, jax.devices())" > "$out/environment.txt" 2>&1
"$PY" -m pip freeze >> "$out/environment.txt" 2>/dev/null
for task in "$@"; do
  t=tasks/$task; d=$out/$task; mkdir -p "$d"
  for impl in baseline shipped; do
    [ "$impl" = shipped ] && [ ! -f "$t/shipped.py" ] && continue
    timeout 3600 "$PY" -m tkb.harness "$t" --impl $impl --no-time --out "$d/$impl-correctness.json" > "$d/$impl-correctness.log" 2>&1
    echo "$task $impl-correctness exit $?" >> "$out/progress.txt"
  done
  timeout 3600 "$PY" validation/calibrate_errors.py "$t" --out "$d/error-calibration.json" > "$d/error-calibration.log" 2>&1
  echo "$task calibration exit $?" >> "$out/progress.txt"
  timeout 5400 ./run_task.sh "$t" > "$d/timing.log" 2>&1
  echo "$task timing exit $? run $(ls -d results/$task/* 2>/dev/null | tail -1)" >> "$out/progress.txt"
done
echo ALL >> "$out/progress.txt"
