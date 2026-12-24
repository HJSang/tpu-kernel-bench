"""Run coding agents (pi, Claude Code, Codex) on benchmark tasks, one CPU sandbox per (task, agent).

Each sandbox gets the harness and the task under /work/bench, the prompt in /work/PROMPT.md, and the
agent writes /work/solution.py. The runner downloads solution, notes and transcript into
<out>/<task>/<agent>/, then re-checks the solution on the small correctness workloads (CPU) in a second,
fresh sandbox with an untouched bench: the agent ran as root and could have changed anything in its own.
Scoring on a TPU is a separate step.

usage (devbox, with the key file exported): python agents/run_agents.py --out <dir> --tasks t1,t2 --agents a1,a2
"""
import argparse
import concurrent.futures
import io
import json
import os
import pathlib
import tarfile
import time
import traceback

from e2b import Sandbox

BENCH = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE = "tkb-agent-v3"
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
AGENTS = {  # name: (harness, model)
    "pi-opus": ("pi", "anthropic/claude-opus-5-5"),
    "pi-fable": ("pi", "anthropic/claude-fable-5-2"),
    "pi-deepseek": ("pi", "deepseek/<deepseek-model-id>"),
    "pi-glm": ("pi", "glm/glm-5.3-flash"),
    "pi-kimi": ("pi", "kimi/<kimi-model-id>"),
    "pi-qwen": ("pi", "qwen/<qwen-model-id>"),
    "pi-taurus": ("pi", "taurus/<taurus-model-id>"),
    "claude-opus": ("claude", "claude-opus-5-5"),
    "claude-fable": ("claude", "claude-fable-5-2"),
    # Codex speaks only the Responses API, and the sglang endpoints reject its follow-up input after a
    # real tool call ("ResponseInput"), so Codex runs only against Kimi; pi covers DeepSeek and GLM.
    "codex-kimi": ("codex", "kimi"),
    # OpenAI model on the built-in provider, signed in with the ChatGPT login file named by CODEX_AUTH_FILE
    "codex-astra": ("codex", "gpt-6.3-astra"),
}
CODEX_LOGIN = "CODEX_AUTH_FILE"
PULL = ["solution.py", "NOTES.md", "transcript.jsonl", "agent.err", "codex_last.md"]
CHECK_PULL = ["check.json", "check.log"]


def load_endpoints():
    """OpenAI-compatible endpoints: {provider: {base_url, model, key_env or null}}."""
    path = pathlib.Path(os.environ.get("TKB_AGENT_ENDPOINTS") or (BENCH / "agents" / "endpoints.json"))
    return json.loads(path.read_text())


ENDPOINTS = load_endpoints()


def agent_key_env(agent):
    """The one env var holding the key this agent needs (None: its endpoint has no key)."""
    harness, model = AGENTS[agent]
    if harness == "claude" or model.startswith("anthropic/"):
        return "ANTHROPIC_API_KEY"
    if harness == "codex" and model not in ENDPOINTS:
        return CODEX_LOGIN
    return ENDPOINTS[model.split("/", 1)[0]].get("key_env")


def task_dir(name):
    hits = [p.parent for p in BENCH.glob(f"dataset/problems/L*/{name}/task.json")] + [BENCH / "tasks" / name]
    match = next((p for p in hits if (p / "task.json").exists()), None)
    if match is None:
        raise ValueError(f"unknown task: {name}")
    return match.relative_to(BENCH)


def bundle(rel):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        paths = ["tkb", "validation/scan_solution.py", str(rel)]
        if "fixtures" in ((BENCH / rel / "inputs.py").read_text() if (BENCH / rel / "inputs.py").exists() else ""):
            paths.append("dataset/fixtures")  # real-activation workloads read it
        for path in paths:
            tar.add(BENCH / path, arcname=path, filter=lambda t: None if "__pycache__" in t.name else t)
    return buf.getvalue()


def prompt(name, rel, budget_min):
    baselines = json.loads((BENCH / "agents" / "baselines.json").read_text())
    base = baselines[name]  # every scored task has measured times; a missing one is a setup error
    table = "\n".join(["| workload | fastest baseline ms | which baseline |", "|---|---:|---|"]
                      + [f"| {w} | {v['ms']} | {v['source']} |" for w, v in base.items()])
    return (BENCH / "agents" / "prompt.md").read_text().format(
        name=name, task_dir=rel, baseline_table=table, budget_min=budget_min, baselines_date=baselines["_date"])


def configs(sb, home):
    """pi provider list and Codex providers for the OpenAI-compatible endpoints (keys stay in env vars)."""
    providers = {p: {"baseUrl": ep["base_url"], "api": "openai-completions",
                     "apiKey": f"${ep['key_env']}" if ep.get("key_env") else "none",
                     "models": [{"id": ep["model"], "name": ep["model"], "reasoning": True}]}
                 for p, ep in ENDPOINTS.items()}
    sb.files.write(f"{home}/.pi/agent/models.json", json.dumps({"providers": providers}, indent=1))
    toml = ['model_reasoning_effort = "high"', 'web_search = "disabled"']
    for p, ep in ENDPOINTS.items():
        toml += [f"[model_providers.{p}]", f'name = "{p}"', f'base_url = "{ep["base_url"]}"', 'wire_api = "responses"']
        toml += [f'env_key = "{ep["key_env"]}"'] if ep.get("key_env") else []
    sb.files.write(f"{home}/.codex/config.toml", "\n".join(toml) + "\n")


def agent_command(agent):
    harness, model = AGENTS[agent]
    p = '"$(cat /work/PROMPT.md)"'
    if harness == "pi":
        provider = model.split("/", 1)[0]
        target = f"{provider}/{ENDPOINTS[provider]['model']}" if provider in ENDPOINTS else model
        return f"pi -p --mode json --no-session --thinking high --model {target} {p}"
    if harness == "claude":
        return (f"claude -p {p} --model {model} --effort high --dangerously-skip-permissions "
                f"--output-format stream-json --verbose")
    target = f"-c model_provider={model} -m {ENDPOINTS[model]['model']}" if model in ENDPOINTS else f"-m {model}"
    return (f"codex exec --json --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --disable multi_agent -C /work "
            f"{target} -o /work/codex_last.md {p}")


def _is_not_found(exc):
    if isinstance(exc, FileNotFoundError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "notfound" in name or "not found" in msg or "no such file" in msg


def open_sandbox(rel, minutes):
    """A new sandbox with the bench for task `rel` unpacked under /work/bench."""
    sb = Sandbox.create(TEMPLATE, timeout=minutes * 60)
    try:
        sb_meta = sb.get_info().metadata or {}
        if sb_meta.get("_sandbox_url"):
            sb = Sandbox.connect(sb.sandbox_id, sandbox_url=sb_meta["_sandbox_url"])
        sb.files.write("/work/bench.tgz", bundle(rel))
        sb.commands.run("mkdir -p /work/bench && tar xzf /work/bench.tgz -C /work/bench && rm /work/bench.tgz")
    except Exception:
        sb.kill()  # the caller never gets sb, so it cannot clean up
        raise
    return sb


def pull(sb, files, dest):
    """Copy /work/<f> for each f that exists into dest; {file: error} for the ones that failed."""
    errors = {}
    for f in files:
        try:
            data = sb.files.read(f"/work/{f}", format="bytes")
        except Exception as e:
            if not _is_not_found(e):
                errors[f] = f"{type(e).__name__}: {e}"[:300]
            continue
        try:
            (dest / f).write_bytes(data)
        except Exception as e:
            errors[f] = f"{type(e).__name__}: {e}"[:300]
    return errors


def kill(sb, meta):
    try:
        sb.kill()
    except Exception as e:
        meta["kill_error"] = f"{type(e).__name__}: {e}"[:300]


def run_one(name, agent, out, budget_min, env):
    dest = out / name / agent
    dest.mkdir(parents=True, exist_ok=True)
    meta = {"task": name, "agent": agent, "harness": AGENTS[agent][0], "model": AGENTS[agent][1],
            "budget_min": budget_min, "start": time.time()}
    sb = None
    try:
        rel = task_dir(name)
        sb = open_sandbox(rel, budget_min + 30)
        meta["sandbox"] = sb.sandbox_id
        sb.files.write("/work/PROMPT.md", prompt(name, rel, budget_min))
        home = sb.commands.run("echo $HOME").stdout.strip()
        configs(sb, home)
        # sandbox commands run as root; IS_SANDBOX=1 lets Claude Code skip permission prompts there
        key = agent_key_env(agent)
        envs = {"PATH": PATH, "IS_SANDBOX": "1"}
        if key == CODEX_LOGIN:
            sb.files.write(f"{home}/.codex/auth.json", pathlib.Path(env[key]).read_text())
        elif key:
            envs[key] = env[key]
        cmd = f"cd /work && {agent_command(agent)} < /dev/null > /work/transcript.jsonl 2> /work/agent.err"
        try:
            r = sb.commands.run(cmd, envs=envs, timeout=budget_min * 60)
            meta["exit_code"] = r.exit_code
        except Exception as e:  # a timeout or a non-zero exit is a result
            meta["agent_error"] = f"{type(e).__name__}: {e}"[:500]
        pull_errors = pull(sb, PULL, dest)
        kill(sb, meta)
        sb = None
        if (dest / "solution.py").exists():
            sb = open_sandbox(rel, 30)
            meta["check_sandbox"] = sb.sandbox_id
            sb.files.write("/work/solution.py", (dest / "solution.py").read_bytes())
            check = (f"cd /work/bench && timeout 1200 python -m tkb.harness {rel} --impl /work/solution.py "
                     f"--no-time --untimed-only --out /work/check.json > /work/check.log 2>&1")
            try:
                sb.commands.run(check, envs={"PATH": PATH}, timeout=1300)
            except Exception as e:
                meta["check_error"] = f"{type(e).__name__}: {e}"[:300]
            pull_errors |= pull(sb, CHECK_PULL, dest)
        if pull_errors:
            meta["pull_errors"] = pull_errors
    except Exception:
        meta["runner_error"] = traceback.format_exc()[-1500:]
    finally:
        if sb is not None:
            kill(sb, meta)
    meta["end"] = time.time()
    meta["minutes"] = round((meta["end"] - meta["start"]) / 60, 1)
    (dest / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--agents", default=",".join(AGENTS))
    p.add_argument("--budget-min", type=int, default=45)
    p.add_argument("--parallel", type=int, default=20)
    a = p.parse_args()
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    agents = [ag.strip() for ag in a.agents.split(",") if ag.strip()]
    if not tasks:
        raise SystemExit("no tasks specified")
    if not agents:
        raise SystemExit("no agents specified")
    bad_agents = [ag for ag in agents if ag not in AGENTS]
    if bad_agents:
        raise SystemExit(f"unknown agent(s): {', '.join(bad_agents)} (known: {', '.join(AGENTS)})")
    bad_tasks = []
    for t in tasks:
        try:
            task_dir(t)
        except ValueError:
            bad_tasks.append(t)
    if bad_tasks:
        raise SystemExit(f"unknown task(s): {', '.join(bad_tasks)}")
    bad_providers = sorted({
        AGENTS[ag][1].split("/", 1)[0]
        for ag in agents
        if AGENTS[ag][0] == "pi" and not AGENTS[ag][1].startswith("anthropic/")
        and AGENTS[ag][1].split("/", 1)[0] not in ENDPOINTS
    })
    if bad_providers:
        raise SystemExit(f"unknown endpoint(s) in endpoints config: {', '.join(bad_providers)}")
    needed_keys = sorted({k for ag in agents if (k := agent_key_env(ag))})
    missing = [k for k in needed_keys if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"missing required environment variable(s): {', '.join(missing)}")
    env = {k: os.environ[k] for k in needed_keys}
    out = pathlib.Path(a.out)
    jobs = [(t, ag) for t in tasks for ag in agents]
    with concurrent.futures.ThreadPoolExecutor(a.parallel) as pool:
        futures = {pool.submit(run_one, t, ag, out, a.budget_min, env): (t, ag) for t, ag in jobs}
        for f in concurrent.futures.as_completed(futures):
            m = f.result()
            print(json.dumps({k: m.get(k) for k in ("task", "agent", "minutes", "exit_code", "agent_error",
                                                    "check_error", "runner_error")}), flush=True)


if __name__ == "__main__":
    main()
