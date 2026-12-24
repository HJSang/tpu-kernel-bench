#!/bin/bash
# Correctness of every dataset problem's plain-JAX baseline against its float64 reference, on all
# workloads (production sizes included), on CPU JAX. Run from the repo root on a devbox, never a laptop.
# usage: validation/check_dataset.sh <out_dir> [parallel=6] [problem_dir ...]
set -u
out=${1:?out dir}; par=${2:-6}; shift; shift 2>/dev/null
mkdir -p "$out"
export JAX_PLATFORMS=cpu PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
problems=("$@"); [ ${#problems[@]} -eq 0 ] && problems=(dataset/problems/L*/*/)
printf '%s\n' "${problems[@]%/}" | xargs -P "$par" -I{} bash -c '
  out=$1; prob=$2
  name=$(basename "$prob"); level=$(basename "$(dirname "$prob")")
  t0=$(date +%s)
  timeout 3600 nice -n 19 python3 -m tkb.harness "$prob" --impl baseline --no-time --out "$out/$level-$name.json" \
    > "$out/$level-$name.log" 2>&1
  echo "$level/$name exit $? $(( $(date +%s) - t0 ))s" >> "$out/progress.txt"
' _ "$out" {}
python3 - "$out" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
ran = {}
progress = out / "progress.txt"
if progress.exists():
    for line in progress.read_text().splitlines():
        parts = line.split()
        if parts:
            ran[parts[0].replace("/", "-", 1)] = line
problems = sorted(set(ran) | {f.stem for f in out.glob("L*-*.json")})
rows = []
for problem in problems:
    f = out / f"{problem}.json"
    if not f.exists():
        rows.append({"problem": problem, "pass": False, "errors": {"_missing": ran.get(problem, "no result JSON")}})
        continue
    r = json.loads(f.read_text())
    workloads = r.get("workloads") or {}
    bad = {w: e["error"] for w, e in workloads.items() if e.get("error")}
    if not workloads:
        bad = {"_empty": "no workloads in result JSON"}
    rows.append({"problem": problem, "pass": not bad, "errors": bad})
(out / "summary.json").write_text(json.dumps(rows, indent=1))
print(f"{sum(r['pass'] for r in rows)} of {len(rows)} pass")
failed = [r for r in rows if not r["pass"]]
for r in failed:
    print("FAIL", r["problem"], json.dumps(r["errors"])[:400])
sys.exit(1 if failed else 0)
PY
