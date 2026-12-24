#!/bin/bash
# Score agent solutions on a TPU pod, from the repo root. Per task: two fresh processes of each extra baseline
# (shipped.py, *_xla.py), and an A/A block (the plain baseline scored as agent "aa-baseline"; any rung but R2 is
# the evaluator's own error). Per solution: four fresh processes in the order baseline, solution, solution,
# baseline (a second such round for tasks with a workload under 10 us), then tkb.score against the fastest
# baseline. validation/scan_solution.py refuses a solution that imports or calls what a kernel does not need
# before it runs: agent code is untrusted. Inputs come from a secret
# seed drawn once per out_dir (out_dir/seed). Steps whose results exist are skipped (resume).
# usage: PY=<venv python> validation/score_agents_tpu.sh <runs_dir> <out_dir> [<task> [<agent> | -]]
#   runs_dir/<task>/<agent>/solution.py, as written by agents/run_agents.py
#   with <task>: only that task; "-" as agent: only its baselines and A/A block; an agent: only that solution
#   (validation/score_parallel.py runs these units on pinned chips)
set -u
runs=${1:?runs dir}; out=${2:?out dir}; only_task=${3:-}; only_agent=${4:-}
PY=${PY:-python3}
PY_BIN=$(command -v "$PY") || { echo "error: PY interpreter not found: $PY" >&2; exit 1; }
export PATH="$(dirname "$PY_BIN"):$PATH" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"
[ -s "$out/seed" ] || (umask 077; od -An -N4 -tu4 /dev/urandom | tr -d ' ' > "$out/seed")
seed=$(cat "$out/seed")
export TKB_REF_CACHE=${TKB_REF_CACHE:-$out/.ref-cache}  # keyed by seed: the secret seed's references, once per run
log() { echo "$(date -u +%FT%TZ) $(hostname) ${TPU_VISIBLE_CHIPS:-all} $*" >> "$out/progress.txt"; }
# harness <log tag> <args...>: one fresh process; a crash or timeout leaves no JSON and is logged
harness() {
  local tag=$1; shift
  timeout 1800 "$PY" -m tkb.harness "$@" --seed "$seed" || log "$tag exit $?"
}
# extra baselines of a task: shipped.py and *_xla.py, by name (shipped, chunked_xla, scan_xla)
comparators() { local t=$1 f; for f in "$t"/shipped.py "$t"/*_xla.py; do [ -f "$f" ] && basename "$f" .py; done; }
# usable <log tag> <name> <json1> <json2>: true when both processes of a comparator ran correctly; a comparator that
# is wrong under this out_dir's seed (kda_fwd_bwd's shipped kernel, 2026-12-16) cannot be the bar, and tkb.score
# refuses to score against it at all
usable() {
  "$PY" -c 'import json, sys
for f in sys.argv[1:]:
    w = json.load(open(f))["workloads"]
    assert not any(e["error"] for e in w.values())' "$3" "$4" 2>/dev/null && return 0
  log "$1 $2 not usable as a baseline"; return 1
}
# run_one <log tag> <task dir> <impl> <dir> <baselineN|solutionN>: one fresh process of the baseline or the solution
run_one() { local impl=$3; [ "${5%[0-9]}" = baseline ] && impl=baseline; harness "$1 $5" "$2" --impl "$impl" --out "$4/$5.json" > "$4/$5.log" 2>&1; }
# abba <log tag> <task dir> <impl> <dir> [score args]: baseline, solution, solution, baseline in fresh processes,
# so drift over time (later processes ran 7-10% faster on 2026-12-14) cancels instead of favouring the solution;
# then tkb.score against this block's own baseline processes
abba() {
  local tag=$1 t=$2 impl=$3 s=$4 i short base=() sol=() order=(baseline1 solution1 solution2 baseline2); shift 4
  rm -f "$s"/baseline[1-4].json "$s"/solution[1-4].json  # never score a stale result
  for i in "${order[@]}"; do run_one "$tag" "$t" "$impl" "$s" $i; done
  # an occasional process runs ~0.17 us slower (2026-12-15 A/A): under 10 us that moves a two-process median past
  # the 2% floor, so short tasks get a second ABBA round and a four-process median per side
  short=$("$PY" -c 'import json, sys; w = json.load(open(sys.argv[1]))["workloads"].values()
print(any(min(e.get("device_samples_ms") or [1]) < 0.01 for e in w))' "$s/baseline1.json" 2>/dev/null)
  if [ "$short" = True ]; then
    order+=(baseline3 solution3 solution4 baseline4)
    for i in "${order[@]:4}"; do run_one "$tag" "$t" "$impl" "$s" $i; done
  fi
  for i in "${order[@]}"; do [ "${i%[0-9]}" = baseline ] && base+=("$s/$i.json") || sol+=("$s/$i.json"); done
  if "$PY" -m tkb.score --baseline "${base[@]}" "$@" --solution "${sol[@]}" > "$s/score.json.tmp" 2> "$s/score.err"; then
    mv "$s/score.json.tmp" "$s/score.json"
    log "$tag scored exit 0"
  else
    local rc=$?
    rm -f "$s/score.json.tmp"
    log "$tag score failed exit $rc"
  fi
}
setup_task() {  # <task> <task dir>: extra baselines, then the A/A block
  local task=$1 t=$2 d=$out/$1 c p impl
  mkdir -p "$d/aa-baseline"
  for c in $(comparators "$t"); do
    impl=$t/$c.py; [ "$c" = shipped ] && impl=shipped
    for p in 1 2; do
      [ -s "$d/$c$p.json" ] || harness "$task $c$p" "$t" --impl "$impl" --out "$d/$c$p.json" > "$d/$c$p.log" 2>&1
    done
  done
  [ -s "$d/aa-baseline/score.json" ] || abba "$task aa-baseline" "$t" baseline "$d/aa-baseline"
}
score_solution() {  # <task> <task dir> <agent>
  local task=$1 t=$2 agent=$3 d=$out/$1 s=$out/$1/$3 c sol=$runs/$1/$3/solution.py extra=()
  [ -f "$sol" ] || return 0
  [ -s "$s/score.json" ] && ! grep -qF '"refused": true' "$s/score.json" && return 0
  mkdir -p "$s"
  cp "$sol" "$s/solution.py"
  if ! "$PY" validation/scan_solution.py "$sol" > "$s/refused.txt" 2>&1; then
    echo '{"refused": true}' > "$s/score.json"; log "$task $agent refused"; return 0
  fi
  rm -f "$s/refused.txt"
  for c in $(comparators "$t"); do
    usable "$task $agent" "$c" "$d/${c}1.json" "$d/${c}2.json" || continue
    if [ "$c" = shipped ]; then extra+=(--shipped "$d/shipped1.json" "$d/shipped2.json")
    else extra+=(--extra-baseline "$d/${c}1.json" "$d/${c}2.json"); fi
  done
  abba "$task $agent" "$t" "$s/solution.py" "$s" ${extra[@]+"${extra[@]}"}
}
for task_runs in "$runs"/*/; do
  [ -d "$task_runs" ] || continue
  task=$(basename "$task_runs")
  [ -n "$only_task" ] && [ "$task" != "$only_task" ] && continue
  t=$(ls -d dataset/problems/L*/"$task" tasks/"$task" 2>/dev/null | head -1)
  if [ -z "$t" ]; then
    echo "warning: unknown task '$task', skipping" >&2
    continue
  fi
  if [ -z "$only_agent" ] || [ "$only_agent" = - ]; then setup_task "$task" "$t"; fi
  [ "$only_agent" = - ] && continue
  for sol in "$task_runs"*/solution.py; do
    [ -f "$sol" ] || continue
    agent=$(basename "$(dirname "$sol")")
    [ -n "$only_agent" ] && [ "$agent" != "$only_agent" ] && continue
    score_solution "$task" "$t" "$agent"
  done
done
[ -z "$only_task" ] && log ALL
