# Coding agents on benchmark tasks

Everything here runs on a Linux devbox (never on a laptop), against the internal E2B-compatible sandbox
service; each (task, agent) pair gets its own CPU sandbox.

- `build_template.py`: the sandbox template `tkb-agent-v3` (Node LTS, system Python with JAX 0.12.1 on CPU,
  Claude Code 2.1.319, Codex 0.177.4, pi 1.6.0). Python is the system one on purpose: sandbox commands
  run in login shells, which reset PATH.
- `endpoints.json`: OpenAI-compatible model endpoints (`base_url`, `model`, `key_env` or `null`), read by
  `run_agents.py` and `probe.py`; set `TKB_AGENT_ENDPOINTS` to override its path.
- `probe.py`: start one sandbox and check tools and network (model endpoints, Anthropic, npm, PyPI).
- `prompt.md`: the task prompt (contract paths, deliverable, TPU baseline times, the CPU correctness check
  and `tkb.lower_check`, rules); `baselines.json` holds the baseline times it quotes.
- `run_agents.py`: one sandbox per (task, agent); uploads `tkb/` and the task (plus `dataset/fixtures` if
  the task reads them), runs the agent with a time budget, re-checks `/work/solution.py` on the
  correctness workloads, and pulls solution, notes, transcript and check into `<out>/<task>/<agent>/`.
- `summarize_runs.py` (CPU check table) and `summarize_scores.py` (TPU rung and speedup table).
- Scoring on TPU: `../validation/score_agents_tpu.sh` (refuses solutions flagged by
  `../validation/scan_solution.py` before running them).

Setup on the devbox: a key file exporting `E2B_API_KEY`, `E2B_API_URL`, and the model API keys needed by
the selected agents (`ANTHROPIC_API_KEY` for Anthropic/Claude agents, the endpoint's `key_env` such as
`INFERENCE_ENDPOINT_API_KEY` for keyed endpoints, none for unkeyed endpoints; mode 600); `pip install
"e2b>=2.12"`. Each sandbox receives only the API key its agent needs. The SDK reaches a sandbox through its
`_sandbox_url` metadata (`Sandbox.connect(id, sandbox_url=...)`), not through `E2B_API_URL`.

Agents and endpoints:
- pi: Opus 5.5 and Fable 5.2 (Anthropic API), DeepSeek v4.1 and GLM 5.3 (sglang endpoints on the tailnet),
  Kimi K3.1 (RadixArk inference endpoint); thinking `high`.
- Claude Code: Opus 5.5 and Fable 5.2, effort `high`; `IS_SANDBOX=1` because sandbox commands run as root.
- Codex: Kimi (RadixArk endpoint) and gpt-6.3-astra (ChatGPT login file in `CODEX_AUTH_FILE`, written to the
  sandbox as `~/.codex/auth.json`). Codex speaks only the Responses API (`wire_api = "chat"` was removed), and the
  sglang endpoints reject its follow-up input after a real tool call; `--disable multi_agent` and
  `web_search = "disabled"` remove tool types sglang does not accept.

```bash
python agents/run_agents.py --out <runs>/pilot --tasks rmsnorm_eps1e-6,swiglu_mlp --budget-min 45 --parallel 20
python agents/summarize_runs.py <runs>/pilot
```
