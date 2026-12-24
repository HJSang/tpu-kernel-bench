"""Plot the two Qwen3-4B submissions from the second round of the main study.

Usage: python3 -m paper.figures.paired_example STUDY [OUT_PDF]
"""
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from matplotlib import rcParams
from matplotlib.figure import Figure

task = Path(sys.argv[1]) / "r2" / "qkv_proj_qknorm_rope"
workloads = ("qwen3_4b_prefill_8192", "qwen3_4b_decode_b64")
rows = [
    (1, "claude-opus", "Claude Code + Opus", "#0072B2", "o"),
    (0, "codex-astra", "Codex + Astra", "#008260", "s"),
]

rcParams["pdf.fonttype"] = 42
fig = Figure(figsize=(6.3, 1.4))
axes = fig.subplots(1, 3)
fig.subplots_adjust(left=0.235, right=0.995, bottom=0.19, top=0.75, wspace=0.16)
for ax, title in zip(axes, ("Prefill (8,192 tokens)", "Decode (batch 64)", "Geometric mean")):
    ax.set_title(title, fontsize=9, weight="bold")
    ax.set(xlim=(0, 3.3), ylim=(-0.5, 1.5), yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_xticks([1, 2], ["1×", "2×"])
    ax.tick_params(length=0, labelsize=8)
    ax.axvline(1, color="0.35", lw=1)
    ax.axvline(2, color="0.85", lw=0.6)

for y, agent, name, color, marker in rows:
    score = json.loads((task / agent / "score.json").read_text())
    if score["clock"] != "device" or set(score["speedup"]) != set(workloads):
        raise ValueError(f"Check device timings and workload names for {agent}")
    speeds = [score["speedup"][w] for w in workloads]
    axes[0].text(0, y, name, ha="right", va="center", fontsize=9)
    for ax, w, speed in zip(axes, (*workloads, None), (*speeds, geometric_mean(speeds))):
        loss = w is not None and speed < 1 / score["noise_threshold"][w]
        ax.plot([1, speed], [y, y], color=color, lw=2, marker=marker, ms=5, markevery=[1])
        ax.annotate(f"{speed:.2f}×", (speed, y), xytext=(-5 if loss else 5, 0),
                    textcoords="offset points", ha="right" if loss else "left", va="center",
                    fontsize=8, weight="bold" if loss else "normal", color=color)

out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("paired_example.pdf")
fig.savefig(out)
