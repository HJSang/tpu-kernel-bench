"""Start one CPU sandbox and check what it can reach (model endpoints, Anthropic, npm, PyPI)."""
from e2b import Sandbox

if __package__:
    from .run_agents import ENDPOINTS, TEMPLATE
else:
    from run_agents import ENDPOINTS, TEMPLATE  # same directory

EXTRA_CHECKS = {
    "anthropic": "https://api.anthropic.com/v1/models",
    "npm": "https://registry.npmjs.org/",
    "pypi": "https://pypi.org/simple/jax/",
}


if __name__ == "__main__":
    checks = {**{name: f"{ep['base_url'].rstrip('/')}/models" for name, ep in ENDPOINTS.items()}, **EXTRA_CHECKS}
    sb = Sandbox.create(TEMPLATE, timeout=600)
    try:
        meta = sb.get_info().metadata or {}
        print("metadata keys", sorted(meta))
        if meta.get("_sandbox_url"):
            sb = Sandbox.connect(sb.sandbox_id, sandbox_url=meta["_sandbox_url"])
        print("sandbox", sb.sandbox_id)
        print(sb.commands.run(
            'nproc; free -g | head -2; python3 --version; node --version; '
            'claude --version; codex --version; pi --version; echo PATH=$PATH; '
            'python3 -c "import jax; print(jax.__version__)"'
        ).stdout)
        for name, url in checks.items():
            r = sb.commands.run(f'curl -s -m 15 -o /dev/null -w \'%{{http_code}}\' "{url}" || true')
            print(name, r.stdout.strip())
    finally:
        sb.kill()
