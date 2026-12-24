"""Plot all ten changed choices. Run python decisions.py sensitivity-report.json decisions.pdf."""
import json
from pathlib import Path
import sys

from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

tasks = {
    "llama31_8b_layer_prefill": "Llama 3.1 prefill",
    "qkv_proj_qknorm_rope": "QKV, QK norm, RoPE",
    "ragged_gather_reduce": "Ragged gather",
    "rmsnorm_one_plus_w_gemma3": "Gemma 3 RMSNorm",
    "rope_partial_qwen35": "Qwen3.5 RoPE",
    "silu_and_mul": "SiLU and multiply",
}
agents = {"B": "CC/Fable", "C": "CC/Opus", "D": "pi/Kimi", "E": "pi/DeepSeek"}
rows = json.loads(Path(sys.argv[1]).read_text())["discordant"]
rows.sort(key=lambda r: (r["action"] != "fallback", -r["best"]["fresh"]["worst_pct"]))
if [r["action"] for r in rows] != ["fallback"] * 7 + ["alternative"] * 3:
    raise ValueError("Expected seven baseline fallbacks and three alternative submissions")
if len({(r["task"], r["agent"]) for r in rows}) != 10 or any(r["fresh_clock"] != "device" for r in rows):
    raise ValueError("Expected ten distinct task and agent pairs with device measurements")

rcParams.update({"pdf.fonttype": 42, "font.size": 8, "text.color": "#20252A"})
fig = Figure(figsize=(6.45, 3.3))
gm, latency = (fig.add_axes([x, .075, .34, .70]) for x in (.308, .66))
table = blended_transform_factory(fig.transFigure, gm.transData)
mean = dict(marker="o", ms=4.6, color="#006EA1", mew=0)
floor = dict(marker="s", ms=4.3, color="#AC4700", mfc="white", mew=1.2)
threshold = dict(color="0.3", lw=1, ls=(0, (3, 2)))
handles = [Line2D([], [], ls="none", label=label, **style)
           for label, style in [("Mean policy", mean), ("Floor policy", floor)]]
handles.append(Line2D([], [], label="5% latency increase", **threshold))
fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(.5, .958),
           frameon=False, handletextpad=.5, fontsize=8.5)

def text(x, y, label, **style):
    fig.text(x, y, label, transform=table, va="center", zorder=4, **style)

for x, label in [(.005, "Task"), (.19, "Agent"), (.478, "Geometric mean speedup"), (.83, "Worst latency change")]:
    text(x, 12, label, ha="left" if x < .3 else "center", weight="bold", fontsize=8.5)
for y, label in [(11, "Floor keeps the baseline (1× speedup, 0% latency change)"),
                 (3, "Floor selects another submission")]:
    fig.add_artist(Rectangle((0, y - .45), 1, .9, transform=table, color="#E8EDF0", lw=0, zorder=3))
    text(.005, y, label, weight="bold")

for ax, limits, ticks, unit, parity in [(gm, (.765, 1.81), [1, 1.2, 1.4, 1.6], "×", 1),
                                       (latency, (-26, 41), [-10, 0, 10, 20, 30], "%", 0)]:
    ax.set(xlim=limits, ylim=(-.5, 10.5), yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_xticks(ticks, [f"{v:g}{unit}".replace("-", "−") for v in ticks])
    ax.tick_params(length=0, pad=3)
    for v in ticks:
        ax.axvline(v, color="0.56" if v == parity else "0.87", lw=.7, zorder=0)
latency.axvline(5, **threshold, zorder=0)

for i, row in enumerate(rows):
    y = 10 - i - (i >= 7)
    text(.005, y, tasks[row["task"]])
    text(.19, y, agents[row["agent"]])
    for ax, metric in [(gm, "gm"), (latency, "worst_pct")]:
        a, b = (row[k]["fresh"][metric] for k in ("best", "simple"))
        if not all(ax.get_xlim()[0] < x < ax.get_xlim()[1] for x in (a, b)):
            raise ValueError("Check the panel limits against the retest values")
        offset = .21 if ax is gm and abs(a - b) < .04 else 0
        ax.plot([a, b], [y + offset, y - offset], color="0.55", lw=1, zorder=1)
        direction = 1 if a >= b else -1
        for x, dy, style, side in [(a, offset, mean, direction), (b, -offset, floor, -direction)]:
            ax.plot(x, y + dy, **style, zorder=2)
            if style is floor and row["action"] == "fallback":
                continue
            label = f"{x:.3f}×" if ax is gm else f"{x:.2f}%" if abs(x) < .1 else f"{x:.1f}%"
            ax.annotate(label.replace("-", "−"), (x, y + dy), xytext=(5 * side, 0),
                        textcoords="offset points", va="center", ha="left" if side > 0 else "right")

fig.savefig(sys.argv[2], format="pdf")
