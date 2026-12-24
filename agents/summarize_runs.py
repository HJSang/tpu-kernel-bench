"""Table of an agent run: per task and agent, whether a solution exists and passes the CPU correctness check,
and the minutes taken. usage: python agents/summarize_runs.py <runs_dir>"""
import argparse
import json
import pathlib


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_dir", type=pathlib.Path)
    runs = p.parse_args().runs_dir
    tasks = sorted(d.name for d in runs.iterdir() if d.is_dir())
    agents = sorted({a.name for t in tasks for a in (runs / t).iterdir() if a.is_dir()})
    print("| task | " + " | ".join(agents) + " |")
    print("|---|" + "---|" * len(agents))
    totals = dict.fromkeys(agents, 0)
    for t in tasks:
        cells = []
        for a in agents:
            d = runs / t / a
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            if not (d / "solution.py").exists():
                cells.append("no file")
                continue
            try:
                check = json.loads((d / "check.json").read_text())["workloads"]
                ok = bool(check) and all(e.get("error") is None for e in check.values())
            except Exception:
                ok = None
            totals[a] += bool(ok)
            cells.append(f"{'pass' if ok else 'FAIL' if ok is False else 'no check'} {meta.get('minutes', '?')}m")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("| CPU pass | " + " | ".join(f"{totals[a]}/{len(tasks)}" for a in agents) + " |")


if __name__ == "__main__":
    main()
