"""Clean-room benchmark pipeline for comparing quantum agent frameworks.

Compares three orchestration architectures under equalized token and compute budgets:
- Arm A (solo): one autonomous worker agent with unrestricted subagent spawning.
- Arm B (ga_map_elites): OpenEvolve MAP-Elites with agent sessions and orchestrator ideation.
- Arm C (deepmind_conf): four agent teams with a verifier-gated shared wiki and conferences.
"""

DEFAULT_WORKER_MODEL = "gpt-6.2-sol"
DEFAULT_WORKER_EFFORT = "max"
DEFAULT_ORCHESTRATOR_MODEL = "gemini-4-neon-xhigh"
DEFAULT_ORCHESTRATOR_EFFORT = "high"
DEFAULT_PROXY_BASE = "http://127.0.0.1:8317/v1"
