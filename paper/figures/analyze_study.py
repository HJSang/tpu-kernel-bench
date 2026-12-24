"""Analyse the main agent study and draw the results figures.

Paper figure mode (writes optimization.pdf; defaults to paper/figures/):
  python3 paper/figures/analyze_study.py --paired UNIFIED_JSON [OUT_DIR]

Legacy full-study mode (pre-release runs/ + scores/ layout, not results/agents-study-2026-12-15/r<k>/):
  python3 paper/figures/analyze_study.py <study> [--test-no-dev]
  Writes <study>/analysis.json and {leaderboard,optimization,heatmap,reliability}.pdf in paper/figures/.
"""
import itertools
import json
import math
import pathlib
import random
import re
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tkb.score import TAU_FLOOR, across, load, spread  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
DEV = ["rmsnorm_eps1e-6", "router_softmax_topk_renorm", "attention_decode_gqa", "swiglu_mlp",
       "qwen3_4b_layer_decode", "dense_decoder_stack_decode"]
AGENTS = {"claude-opus": "Claude Code + Opus 5.5", "claude-fable": "Claude Code + Fable 5.2",
          "codex-astra": "Codex + gpt-6.3-astra", "pi-deepseek": "pi + DeepSeek V4.1 Flash",
          "pi-kimi": "pi + Kimi K3.1"}
COLORS = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#d55e00", "#999999"]  # fixed order, by AGENTS
RUNG_COLORS = {0: "#b8b8b8", 1: "#e69f00", 2: "#56b4e9", 3: "#00695c"}
P_LIST = [1, 1.1, 1.25, 1.5, 2, 5]
B = 2000


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    return matplotlib, plt, Patch, Rectangle


def gmean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


# ---------------------------------------------------------------- loading
def cause(score, meta, has_solution):
    """One failure cause per attempt; None when the attempt reached R1 or higher."""
    if not has_solution:
        err = (meta.get("runner_error") or "") + (meta.get("agent_error") or "")
        return "infra" if re.search(r"rate|429|overload|5\d\d|Connection|Sandbox|timeout creating", err, re.I) \
            and not meta.get("exit_code") == 0 else "no solution"
    if score is None:
        return "not scored"
    if score.get("refused"):
        return "refused"
    if score.get("rung", 0) >= 1:
        return None
    e = score.get("error") or ""
    if re.search(r"vmem|scoped", e, re.I):
        return "VMEM"
    if re.search(r"mosaic", e, re.I):
        return "Mosaic compile"
    if re.search(r"lower|divisib|block shape|NotImplemented", e, re.I):
        return "lowering"
    if re.search(r"outside|tolerance|mismatch|max err|wrong|exact", e, re.I):
        return "wrong output"
    return "runtime"


def tokens(path):
    """(input+cache tokens, output tokens, USD or None) summed over a transcript; zeros when unreadable."""
    tin = tout = 0
    usd = None
    if not path.exists():
        return 0, 0, None
    for line in path.open(errors="ignore"):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result" and "usage" in ev:  # Claude Code stream-json: totals
            u = ev["usage"]
            tin = u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
            tout, usd = u.get("output_tokens", 0), ev.get("total_cost_usd")
        elif ev.get("type") == "turn.completed" and "usage" in ev:  # Codex: per turn
            tin += ev["usage"].get("input_tokens", 0)
            tout += ev["usage"].get("output_tokens", 0)
        else:  # pi: usage on each assistant message
            m = ev.get("message") if isinstance(ev.get("message"), dict) else None
            u = (m or {}).get("usage") if ev.get("type") == "message_end" else None
            if u:
                tin += u.get("input", 0) + u.get("cacheRead", 0)
                tout += u.get("output", 0)
    return tin, tout, usd


def load_study(study):
    rows = []
    for rdir in sorted((study / "runs").glob("r*")):
        k = rdir.name
        for adir in sorted(rdir.glob("*/*")):
            task, agent = adir.parent.name, adir.name
            meta = json.loads((adir / "meta.json").read_text()) if (adir / "meta.json").exists() else {}
            sdir = study / "scores" / task / f"{agent}__{k}"
            score = json.loads((sdir / "score.json").read_text()) if (sdir / "score.json").exists() else None
            has = (adir / "solution.py").exists()
            c = cause(score, meta, has)
            tin, tout, usd = tokens(adir / "transcript.jsonl")
            rows.append({"task": task, "agent": agent, "round": k, "rung": (score or {}).get("rung", 0) if c != "infra" else None,
                         "cause": c, "score": score, "dir": str(sdir), "minutes": meta.get("minutes"),
                         "tokens_in": tin, "tokens_out": tout, "usd": usd})
    return rows


# ---------------------------------------------------------------- metrics
def fast_p(row, p):
    s = row["score"]
    return bool(s and s.get("rung", 0) >= 2 and any(v > max(p, s["faster_threshold"][w]) for w, v in s["speedup"].items()))


def outcomes(rows, agents, tasks):
    """{agent: {task: [attempt dicts]}} over valid (non-infra) attempts."""
    o = {a: {t: [] for t in tasks} for a in agents}
    for r in rows:
        if r["agent"] in o and r["task"] in o[r["agent"]] and r["rung"] is not None:
            o[r["agent"]][r["task"]].append({"rung": r["rung"], "R1": r["rung"] >= 1, "R2": r["rung"] >= 2, "R3": r["rung"] >= 3,
                                             **{f"F{p}": fast_p(r, p) for p in P_LIST}})
    return o


def macro(per_task, key):
    vals = [statistics.mean(x[key] for x in att) for att in per_task.values() if att]
    return statistics.mean(vals) if vals else float("nan")


def bootstrap(o, agents, tasks, stat, seed=0):
    """stat(o_resampled) -> {name: value}; paired over tasks, attempts resampled within agent x task."""
    rng = random.Random(seed)
    draws = []
    for _ in range(B):
        ts = [rng.choice(tasks) for _ in tasks]
        res = {a: {f"{t}#{i}": [rng.choice(o[a][t]) for _ in o[a][t]] for i, t in enumerate(ts)} for a in agents}
        draws.append(stat(res))
    return draws


def ci(xs):
    xs = sorted(x for x in xs if not math.isnan(x))
    return [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]] if xs else [None, None]


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pvals[k]))
        adj[k] = run
    return adj


def tau_b(x, y):
    n = c = d = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        a, b = x[i] - x[j], y[i] - y[j]
        if a == 0 and b == 0:
            continue
        if a == 0:
            tx += 1
        elif b == 0:
            ty += 1
        elif a * b > 0:
            c += 1
        else:
            d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else float("nan")


def pass_at_k(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k) if n >= k else float("nan")


# ---------------------------------------------------------------- alternative scorings from the raw result files
def rescore(sdir, mode):
    """Rung under a variant rule from the ABBA files: "taskwide" (one threshold per task), "host" (host clock),
    and the plain-JAX geometric-mean speedup on the device clock (the JAXBench-style number)."""
    sdir = pathlib.Path(sdir)
    task_dir = sdir.parent
    base_f = [str(sdir / "baseline1.json"), str(sdir / "baseline2.json")]
    sol_f = [str(sdir / "solution1.json"), str(sdir / "solution2.json")]
    extra = [[str(f), str(f.with_name(f.name.replace("1.json", "2.json")))] for f in sorted(task_dir.glob("*1.json"))]
    key = "samples_ms" if mode == "host" else "device_samples_ms"
    base, err = load(base_f, key)
    sol, serr = load(sol_f, key)
    if err or serr or not base or not sol or not base[0] or base[0].keys() != sol[0].keys():
        return None  # this clock was not recorded, or the files disagree
    best = across(base)
    plain = dict(best)
    groups = [base]
    for files in extra:
        g, gerr = load(files, key)
        if not gerr and g and g[0].keys() == best.keys():
            groups.append(g)
            best = {w: min(best[w], across(g)[w]) for w in best}
    ms = across(sol)
    if mode == "plain_gmean":
        return gmean([plain[w] / ms[w] for w in plain])
    s = {w: best[w] / ms[w] for w in best}
    if mode == "taskwide":
        tau = {w: max(TAU_FLOOR, max(spread(base, v) for v in best)) for w in best}
    else:
        tau = {w: max(TAU_FLOOR, spread(base, w)) for w in best}
    if not all(s[w] >= 1 / tau[w] for w in s):
        return 1
    return 3 if any(s[w] > max(tau[w], spread(sol, w)) for w in s) else 2


# ---------------------------------------------------------------- figures
def fig_leaderboard(res, agents):
    _, plt, Patch, _ = _mpl()
    order = sorted(agents, key=lambda a: res["agents"][a]["P_R3"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 0.32 * len(agents) + 0.9), sharey=True,
                               gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.08})
    for i, ag in enumerate(order):
        left = 0
        for k in range(4):
            v = res["agents"][ag]["rung_share"][k]
            a.barh(i, v, left=left, color=RUNG_COLORS[k], edgecolor="white", lw=1)
            left += v
        r = res["agents"][ag]
        b.errorbar(r["P_R3"], i, xerr=[[r["P_R3"] - r["P_R3_ci"][0]], [r["P_R3_ci"][1] - r["P_R3"]]],
                   fmt="o", color="#333333", ms=5, capsize=2, lw=1)
        b.text(1.02, i, f"{r['valid']}/{r['attempted']}", va="center", fontsize=7, transform=b.get_yaxis_transform())
    a.set_yticks(range(len(order)), [AGENTS.get(x, x) for x in order])
    a.set_xlim(0, 1)
    a.set_xlabel("share of attempts (task-macro)")
    a.set_title("(a) Rung of each attempt", loc="left")
    a.legend(handles=[Patch(color=RUNG_COLORS[k], label=f"R{k}") for k in range(4)], frameon=False, ncol=4,
             loc="lower center", bbox_to_anchor=(0.5, 1.08), fontsize=7)
    b.set_xlim(0, max(r["P_R3_ci"][1] for r in res["agents"].values()) * 1.15 + 0.01)
    b.set_xlabel("P(R3), 95% interval")
    b.set_title("(b) Optimization rate", loc="left")
    fig.savefig(OUT / "leaderboard.pdf")
    plt.close(fig)


def fig_optimization(res, agents, out_dir=OUT):
    matplotlib, plt, _, _ = _mpl()
    pairs = res["pairs"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.8, 0.22 * len(pairs) + 1.2),
                                  gridspec_kw={"width_ratios": [1, 1, 0.95], "wspace": 0.62})
    names = list(pairs)
    prefixes = {"claude": "CC", "codex": "Codex", "pi": "pi"}
    labels = {}
    for agent in agents:
        harness, model = agent.split("-", 1)
        labels[AGENTS[agent]] = prefixes[harness] + "/" + model.title().replace("Deepseek", "DeepSeek")
    for ax, key, title in ((a, "d_correct", "(a) Correct rate"), (b, "d_r3_common", "(b) R3 on common tasks")):
        for i, n in enumerate(names):
            p = pairs[n][key]
            if p["diff"] is None:
                continue
            sig = p["p_holm"] < 0.05
            ax.errorbar(p["diff"], i, xerr=[[p["diff"] - p["ci"][0]], [p["ci"][1] - p["diff"]]], fmt="o",
                        color="#0072b2" if sig else "#999999", mfc="#0072b2" if sig else "white", ms=4, capsize=2, lw=1)
            if key == "d_r3_common":
                ax.text(1.03, i, f"n={p['n_tasks']}", transform=ax.get_yaxis_transform(), fontsize=6, va="center")
        ax.axvline(0, color="black", lw=0.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel("difference (first - second)")
    pair_labels = [" vs ".join(labels[agent] for agent in name.split(" vs ")) for name in names]
    a.set_yticks(range(len(names)), pair_labels, fontsize=7)
    b.set_yticks(range(len(names)), [""] * len(names))
    for i, ag in enumerate(agents):
        c.plot(P_LIST, [res["agents"][ag]["fast_p"][str(p)] for p in P_LIST], "-o", color=COLORS[list(AGENTS).index(ag)],
               ms=3, lw=1.5, label=labels[AGENTS[ag]])
    c.set_xscale("log")
    c.set_xticks([1, 1.5, 2, 5], ["1", "1.5", "2", "5"])
    c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    c.set_xlabel("speedup threshold p")
    c.set_ylabel("TKBFast$_p$")
    c.set_title("(c) Faster than p", loc="left")
    c.legend(frameon=False, fontsize=6.5, loc="upper right", borderaxespad=0.1)
    fig.savefig(pathlib.Path(out_dir) / "optimization.pdf")
    plt.close(fig)


def fig_heatmap(rows, agents, tasks, levels):
    _, plt, Patch, Rectangle = _mpl()
    tasks = sorted(tasks, key=lambda t: (levels.get(t, 9), t))
    rounds = sorted({r["round"] for r in rows})
    fig, ax = plt.subplots(figsize=(5.0, 0.147 * len(tasks) + 0.9))
    for j, ag in enumerate(agents):
        for i, t in enumerate(tasks):
            for k, rnd in enumerate(rounds):
                r = next((r for r in rows if r["agent"] == ag and r["task"] == t and r["round"] == rnd), None)
                x = j * (len(rounds) + 1) + k
                if r is None or r["rung"] is None:
                    ax.add_patch(Rectangle((x, i), 0.92, 0.86, fill=False, hatch="xxx", ec="#999999", lw=0.2))
                else:
                    ax.add_patch(Rectangle((x, i), 0.92, 0.86, color=RUNG_COLORS[r["rung"]], lw=0))
    w = len(agents) * (len(rounds) + 1)
    ax.set_xlim(-0.3, w)
    ax.set_ylim(len(tasks), -0.2)
    ax.set_xticks([j * (len(rounds) + 1) + len(rounds) / 2 for j in range(len(agents))],
                  [AGENTS.get(a, a).replace(" + ", "\n") for a in agents], fontsize=6)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.43 for i in range(len(tasks))],
                  [f"L{levels.get(t, '?')} {t}{' *' if t in DEV else ''}" for t in tasks], fontsize=6.8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(handles=[Patch(color=RUNG_COLORS[k], label=f"R{k}") for k in range(4)]
              + [Patch(fill=False, hatch="xxx", ec="#999999", label="no valid attempt")],
              frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.005), fontsize=7)
    fig.savefig(OUT / "heatmap.pdf")
    plt.close(fig)


def fig_reliability(res):
    _, plt, _, _ = _mpl()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.8, 2.0), gridspec_kw={"wspace": 0.5})
    rt = res["rank_stability"]["between_rounds"]
    a.bar(range(len(rt)), [v for v in rt.values()], color="#0072b2", width=0.6)
    a.set_xticks(range(len(rt)), list(rt), fontsize=7)
    a.set_ylim(-1, 1)
    a.axhline(0, color="black", lw=0.5)
    a.set_ylabel("Kendall $\\tau_b$")
    a.set_title("(a) Ranking between rounds", loc="left")
    sub = res["rank_stability"]["task_subsets"]
    xs = sorted(int(k) for k in sub)
    b.errorbar(xs, [sub[str(x)]["median"] for x in xs], yerr=[[sub[str(x)]["median"] - sub[str(x)]["p10"] for x in xs],
                                                            [sub[str(x)]["p90"] - sub[str(x)]["median"] for x in xs]],
               fmt="-o", color="#0072b2", ms=3, capsize=2, lw=1)
    b.set_ylim(-1, 1)
    b.set_xlabel("tasks per subset")
    b.set_ylabel("Kendall $\\tau_b$")
    b.set_title("(b) Two disjoint subsets", loc="left")
    sens = res["sensitivity"]
    names = list(sens)
    c.bar(range(len(names)), [sens[n]["tau_vs_tkb"] for n in names], color="#e69f00", width=0.6)
    short = {"taskwide_threshold": "task-wide\nthreshold", "host_clock": "host\nclock",
             "without_large_headroom": "no large\nheadroom", "plain_gmean_speedup": "gmean\nspeedup"}
    c.set_xticks(range(len(names)), [short.get(n, n) for n in names], fontsize=5.5)
    c.set_ylim(-1, 1)
    c.axhline(0, color="black", lw=0.5)
    c.set_title("(c) Ranking vs. TKB rule", loc="left")
    fig.savefig(OUT / "reliability.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    study = pathlib.Path(sys.argv[1]).resolve()
    if "--test-no-dev" in sys.argv:  # pilot data, whose tasks are all development tasks
        DEV.clear()
    repo = pathlib.Path(__file__).resolve().parents[2]
    levels = {json.loads(l)["id"].rsplit("/", 1)[-1]: json.loads(l)["level"]
              for l in open(repo / "dataset/tkb-v0.jsonl")}
    for t in DEV + ["dense_decoder_stack_decode"]:
        levels.setdefault(t, 4)
    rows = load_study(study)
    agents = [a for a in AGENTS if any(r["agent"] == a for r in rows)]
    all_tasks = sorted({r["task"] for r in rows})
    primary = [t for t in all_tasks if t not in DEV]
    res = {"tasks": {"primary": len(primary), "dev": len([t for t in all_tasks if t in DEV])}, "agents": {}, "pairs": {}}
    o = outcomes(rows, agents, primary)
    for ag in agents:
        mine = [r for r in rows if r["agent"] == ag and r["task"] in primary]
        valid = [r for r in mine if r["rung"] is not None]
        per = o[ag]
        res["agents"][ag] = {
            "attempted": len(mine), "valid": len(valid),
            "rung_counts": [sum(r["rung"] == k for r in valid) for k in range(4)],
            "rung_share": [macro({t: [{"x": x["rung"] == k} for x in att] for t, att in per.items()}, "x") for k in range(4)],
            "P_R1": macro(per, "R1"), "P_R2": macro(per, "R2"), "P_R3": macro(per, "R3"),
            "fast_p": {str(p): macro(per, f"F{p}") for p in P_LIST},
            "causes": {c: sum(r["cause"] == c for r in mine) for c in sorted({r["cause"] for r in mine if r["cause"]})},
            "correct_at_k": {k: statistics.mean(pass_at_k(len(att), sum(x["R1"] for x in att), k)
                                                for att in per.values() if len(att) >= k) for k in (1, 2, 3)},
            "r3_at_k": {k: statistics.mean(pass_at_k(len(att), sum(x["R3"] for x in att), k)
                                           for att in per.values() if len(att) >= k) for k in (1, 2, 3)},
            "minutes_median": statistics.median([r["minutes"] for r in mine if r["minutes"] is not None] or [0]),
            "tokens_in_median": statistics.median([r["tokens_in"] for r in mine] or [0]),
            "tokens_out_median": statistics.median([r["tokens_out"] for r in mine] or [0]),
            "usd_total": sum(r["usd"] or 0 for r in mine) or None,
        }
    draws = bootstrap(o, agents, primary, lambda rs: {a: (macro(rs[a], "R1"), macro(rs[a], "R3")) for a in agents})
    for ag in agents:
        res["agents"][ag]["P_R1_ci"] = ci([d[ag][0] for d in draws])
        res["agents"][ag]["P_R3_ci"] = ci([d[ag][1] for d in draws])
    # pairwise: correctness over all tasks; R3 on tasks both agents solve in every valid attempt
    raw_p = {}
    for x, y in itertools.combinations(agents, 2):
        name = f"{AGENTS[x]} vs {AGENTS[y]}"
        dc = [d[x][0] - d[y][0] for d in draws]
        common = [t for t in primary if o[x][t] and o[y][t] and all(a["R1"] for a in o[x][t]) and all(a["R1"] for a in o[y][t])]
        entry = {"d_correct": {"diff": res["agents"][x]["P_R1"] - res["agents"][y]["P_R1"], "ci": ci(dc)}}
        if len(common) >= 3:
            sub = {x: {t: o[x][t] for t in common}, y: {t: o[y][t] for t in common}}
            cd = bootstrap(sub, [x, y], common, lambda rs: macro(rs[x], "R3") - macro(rs[y], "R3"), seed=1)
            diff = macro(sub[x], "R3") - macro(sub[y], "R3")
            entry["d_r3_common"] = {"diff": diff, "ci": ci(cd), "n_tasks": len(common),
                                    "se": statistics.pstdev(cd), "mdd80": 2.8 * statistics.pstdev(cd)}
            raw_p[(name, "d_r3_common")] = min(1.0, 2 * min(sum(v <= 0 for v in cd), sum(v >= 0 for v in cd)) / len(cd))
        else:
            entry["d_r3_common"] = {"diff": None, "ci": [None, None], "n_tasks": len(common)}
        raw_p[(name, "d_correct")] = min(1.0, 2 * min(sum(v <= 0 for v in dc), sum(v >= 0 for v in dc)) / len(dc))
        res["pairs"][name] = entry
    for (name, key), p in holm(raw_p).items():
        res["pairs"][name][key]["p_holm"] = p
    for e in res["pairs"].values():
        e["d_r3_common"].setdefault("p_holm", 1.0)
    res["distinguishable"] = {k: sum(e[k]["p_holm"] < 0.05 for e in res["pairs"].values())
                              for k in ("d_correct", "d_r3_common")}
    res["n_pairs"] = len(res["pairs"])
    # rank stability between rounds and between disjoint task subsets (ranking by P(R3))
    rounds = sorted({r["round"] for r in rows})
    by_round = {k: [macro({t: [{"R3": r["rung"] >= 3} for r in rows if r["agent"] == a and r["task"] == t
                               and r["round"] == k and r["rung"] is not None] for t in primary}, "R3") for a in agents]
                for k in rounds}
    res["rank_stability"] = {"between_rounds": {f"{p}-{q}": tau_b(by_round[p], by_round[q])
                                                for p, q in itertools.combinations(rounds, 2)}, "task_subsets": {}}
    rng = random.Random(2)
    for m in sorted({m for m in (5, 10, 15, 20, len(primary) // 2) if 0 < m <= len(primary) // 2}):
        taus = []
        for _ in range(500):
            ts = rng.sample(primary, 2 * m)
            u, v = ts[:m], ts[m:]
            taus.append(tau_b([macro({t: o[a][t] for t in u}, "R3") for a in agents],
                              [macro({t: o[a][t] for t in v}, "R3") for a in agents]))
        taus = sorted(x for x in taus if not math.isnan(x))
        res["rank_stability"]["task_subsets"][str(m)] = {"mean": statistics.mean(taus), "median": statistics.median(taus), "p10": taus[len(taus) // 10],
                                                         "p90": taus[9 * len(taus) // 10]}
    # per task: who solves it, who optimizes it
    res["per_task"] = {}
    for t in all_tasks:
        per_agent = {a: [r for r in rows if r["agent"] == a and r["task"] == t and r["rung"] is not None] for a in agents}
        r3 = [statistics.mean(r["rung"] >= 3 for r in v) for v in per_agent.values() if v]
        res["per_task"][t] = {"agents_correct": sum(any(r["rung"] >= 1 for r in v) for v in per_agent.values()),
                              "share_r3": statistics.mean(r3) if r3 else None,
                              "r3_spread_across_agents": statistics.pstdev(r3) if len(r3) > 1 else None}
    # scoring sensitivity: rankings by P(R3) under other rules, and the plain-JAX geometric-mean ranking
    tkb_rank = [res["agents"][a]["P_R3"] for a in agents]
    alt = {"taskwide_threshold": "taskwide", "host_clock": "host"}
    res["sensitivity"] = {}
    for name, mode in alt.items():
        changed = 0
        per = {a: {t: [] for t in primary} for a in agents}
        for r in rows:
            if r["agent"] in per and r["task"] in primary and r["rung"] is not None:
                v = rescore(r["dir"], mode) if r["rung"] >= 1 else 0
                v = r["rung"] if v is None else v
                changed += v != r["rung"]
                per[r["agent"]][r["task"]].append({"R3": v >= 3})
        res["sensitivity"][name] = {"changed": changed, "P_R3": {a: macro(per[a], "R3") for a in agents},
                                    "tau_vs_tkb": tau_b(tkb_rank, [macro(per[a], "R3") for a in agents])}
    big = {t for t in primary if any(r["task"] == t and r["score"] and r["score"].get("speedup")
                                     and gmean(list(r["score"]["speedup"].values())) > 5 for r in rows)}
    keep = [t for t in primary if t not in big]
    res["sensitivity"]["without_large_headroom"] = {
        "tasks_removed": sorted(big), "P_R3": {a: macro({t: o[a][t] for t in keep}, "R3") for a in agents},
        "tau_vs_tkb": tau_b(tkb_rank, [macro({t: o[a][t] for t in keep}, "R3") for a in agents])}
    gm = {a: [] for a in agents}
    hidden = 0
    for r in rows:
        if r["agent"] in gm and r["task"] in primary and r["rung"] and r["rung"] >= 1:
            g = rescore(r["dir"], "plain_gmean")
            if g:
                gm[r["agent"]].append(g)
                hidden += g > 1 and r["rung"] == 1
    res["sensitivity"]["plain_gmean_speedup"] = {
        "mean_gmean": {a: statistics.mean(v) if v else None for a, v in gm.items()},
        "faster_by_gmean_but_R1": hidden,
        "tau_vs_tkb": tau_b(tkb_rank, [statistics.mean(gm[a]) if gm[a] else 0 for a in agents])}
    # evaluator: A/A passes and the remeasurement panel
    res["evaluator"] = {"aa": {}, "remeasure": {}}
    for d in sorted([study / "scores", *study.glob("aa*")]):
        rungs = [json.loads(f.read_text()).get("rung") for f in d.glob("*/aa-baseline/score.json")]
        res["evaluator"]["aa"][d.name] = {k: rungs.count(k) for k in (0, 1, 2, 3)}
    agree = []
    for f in (study / "remeasure").glob("*/*/score.json"):
        g = study / "scores" / f.parent.parent.name / f.parent.name / "score.json"
        if g.exists():
            agree.append((json.loads(g.read_text()).get("rung"), json.loads(f.read_text()).get("rung")))
    res["evaluator"]["remeasure"] = {"n": len(agree), "same_rung": sum(a == b for a, b in agree),
                                     "pairs": [list(p) for p in agree]}
    (study / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    fig_leaderboard(res, agents)
    fig_optimization(res, agents)
    fig_heatmap(rows, agents, all_tasks, levels)
    fig_reliability(res)
    print(json.dumps({k: res[k] for k in ("tasks", "distinguishable", "n_pairs")}, indent=1))
    for a in agents:
        r = res["agents"][a]
        print(f"{a:14s} valid {r['valid']}/{r['attempted']} R1 {r['P_R1']:.2f} {r['P_R1_ci']} R3 {r['P_R3']:.2f} "
              f"{r['P_R3_ci']} causes {r['causes']}")


def plot_paired(report, out_dir=OUT):
    """Use the current task-level intervals and adjusted tests in the paper figure."""
    report = report["paired"]
    pairs = {}
    for pair in report["pairs"]:
        name = f"{AGENTS[pair['a']]} vs {AGENTS[pair['b']]}"
        pairs[name] = {"d_correct": pair["correct"],
                       "d_r3_common": dict(pair["r3"], n_tasks=pair["r3"]["tasks"])}
    fig_optimization({"pairs": pairs, "agents": report["agents"]}, list(report["agents"]), out_dir=out_dir)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--paired"]:
        out_dir = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else OUT
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_paired(json.loads(pathlib.Path(sys.argv[2]).read_text()), out_dir=out_dir)
    else:
        main()
