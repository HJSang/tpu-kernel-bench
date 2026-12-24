"""Build the CPU sandbox template the agents run in: JAX 0.12.1 on CPU plus Claude Code, Codex and pi.
usage (devbox, env from the key file): python agents/build_template.py"""
from e2b import Template

TEMPLATE = "tkb-agent-v3"
CLIS = ["@anthropic-ai/claude-code@2.1.319", "@openai/codex@0.177.4", "@earendil-works/pi-coding-agent@1.6.0"]

template = (
    Template().from_node_image()
    .apt_install(["python3", "python3-pip", "python-is-python3", "git", "curl", "ripgrep", "ca-certificates", "procps"])
    # system Python, so every shell (login shells reset PATH) finds `python` with JAX
    .run_cmd("pip3 install -q --break-system-packages jax==0.12.1 numpy ml_dtypes pytest", user="root")
    .run_cmd("npm install -g " + " ".join(CLIS), user="root")
    .run_cmd("mkdir -p /work && chmod 777 /work", user="root")
)

if __name__ == "__main__":
    info = Template.build(template, alias=TEMPLATE, cpu_count=8, memory_mb=16384,
                          on_build_logs=lambda e: print(str(e)[:200], flush=True))
    print("built", info)
