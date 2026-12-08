# Clean-Room Quantum Framework Benchmark

This module compares three agent architectures under equal token and wall-clock budgets:

1. `solo`: one Codex worker (`gpt-6.2-sol`, effort `max`) with unrestricted native subagent spawning.
2. `ga_map_elites`: four-island MAP-Elites over Python solver scripts, with Antigravity (`gemini-4-neon-xhigh`) ideation and migration.
3. `deepmind_conf`: four parallel Codex teams, a verifier-gated Git wiki (5% cost-improvement gate, arXiv:2611.09822), and periodic 3-round forum conferences moderated by Antigravity (`gemini-4-neon-xhigh`).

## Isolation rules

Every worker session runs inside a Linux `bwrap` mount namespace with a clean `/home` tmpfs.
The agent cannot read the host repository, `artifacts/`, `notebooks/private/`, `~/.claude`, or saved `~/.codex` histories.
Codex shell commands run with `sandbox_workspace_write.network_access=false`, which blocks access to `qarena.ai`.
Every submission crosses a file mailbox to the host verifier daemon and enters an immutable append-only ledger outside `/work`.

## Connect Antigravity (`gemini-4-neon` `xhigh`) through CLIProxy

CLIProxyAPI v8.0.63 already configures `antigravity` in `oauth.providers`. Complete the one-time OAuth login and start the proxy:

```bash
~/cliproxyapi/cli-proxy-api -antigravity-login
bash ~/cliproxyapi/start-proxy.sh
```

Verify readiness:

```bash
.venv/bin/python -m tools.framework_bench doctor
```

## Prepare frozen specs and run

```bash
PY=.venv/bin/python
$PY -m tools.framework_bench prepare-specs
$PY -m tools.framework_bench run \
  --output artifacts/framework_bench/pilot_01 \
  --problem bruzda60 --problem qrom --problem croute \
  --arm solo --arm ga_map_elites --arm deepmind_conf \
  --seed 0 --max-tokens 2000000 --max-wall-seconds 14400
```

Generate or refresh reports at any time:

```bash
$PY -m tools.framework_bench report artifacts/framework_bench/pilot_01
```
