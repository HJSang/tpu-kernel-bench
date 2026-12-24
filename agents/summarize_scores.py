"""Table of TPU scores from validation/score_agents_tpu.sh: per task and agent, the rung and the geometric-mean
speedup over the fastest baseline (or why there is none). usage: python agents/summarize_scores.py <scores_dir>"""
import argparse
import json
import math
import pathlib


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores_dir", type=pathlib.Path)
    out = p.parse_args().scores_dir
    tasks = sorted(d.name for d in out.iterdir() if d.is_dir() and not d.name.startswith("."))  # .ref-cache
    agents = sorted({a.name for t in tasks for a in (out / t).iterdir() if a.is_dir()})
    print("| task | " + " | ".join(agents) + " |")
    print("|---|" + "---|" * len(agents))
    for t in tasks:
        cells = []
        for a in agents:
            f = out / t / a / "score.json"
            if not f.exists():
                cells.append("no file")
                continue
            try:
                s = json.loads(f.read_text())
            except json.JSONDecodeError:
                cells.append("score error")
                continue
            if s.get("refused"):
                cells.append("refused")
            elif s.get("error"):
                err = s["error"].replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "/")
                cells.append("wrong: " + err[:40])
            else:
                sp = list((s.get("speedup") or {}).values())
                if not sp:
                    cells.append(f"R{s['rung']} -" if "rung" in s else "no speedup")
                else:
                    cells.append(f"R{s['rung']} {math.exp(sum(map(math.log, sp)) / len(sp)):.2f}x")
        print(f"| {t} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
