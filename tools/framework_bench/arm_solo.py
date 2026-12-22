"""Arm A: Solo autonomous agent with unrestricted subagent spawning.

Runs Codex (`gpt-6.2-sol`, effort `max`, `features.multi_agent=true`) in a single
clean-room workspace across continuous slices until the token or wall-clock budget ends.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .llm import BudgetLedger, CodexWorker, OrchestratorClient
from .sandbox import VerifierDaemon, install_submit_helper

SOLO_PROMPT = """# Task
Solve the optimization benchmark described in `/spec/PROBLEM.md`.

## Environment
- Read the frozen problem files from `/spec` (read-only).
- Work only inside `/work`. You have no internet access.
- Time limit for this slice: {seconds} seconds.
- Check remaining seconds with `echo $((BENCH_DEADLINE_EPOCH - $(date +%s)))` before you start a long command.
- Submit a valid artifact early, then improve it.
- Update `/work/HANDOFF.md` after each verified improvement. Do not wait until the end of the slice.
- Stop starting new long runs when fewer than 60 seconds remain. Finalize `/work/HANDOFF.md` before timeout.
- You may write scripts, compile code, run local experiments, and spawn subagents inside your budget.
- Submit candidate artifacts for official external verification with:
    $BENCH_SUBMIT /work/<artifact.json> within-team
- The host verifier checks correctness strictly and records official scores.
- Keep `/work/HANDOFF.md` structured (under 14000 characters) with your best method, verified score, dead ends, and next steps.

## Current status
{status}

## Prior handoff
{handoff}

## Problem specification
{problem_md}
"""


def _read_handoff(path: Path, limit: int = 16000) -> str:
    """Read HANDOFF.md while keeping both the top summary and latest tail."""
    if not path.is_file():
        return "(none yet)"
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= limit:
        return text
    head = int(limit * 0.58)
    tail = max(0, limit - head - 80)
    return text[:head] + "\n\n...[middle omitted, read /work/HANDOFF.md for full file]...\n\n" + text[-tail:]


def run_solo(
    *,
    problem: str,
    spec_dir: Path,
    run_dir: Path,
    ledger: BudgetLedger,
    worker: CodexWorker,
    orchestrator: OrchestratorClient | None = None,
    use_orchestrator: bool = False,
    slice_seconds: float = 1200.0,
    max_slices: int = 20,
    seed_dir: Path | None = None,
    qarena_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Arm A until budget exhaustion or max_slices."""
    run_dir = Path(run_dir).resolve()
    work_dir = run_dir / "work"
    helper_dir = run_dir / "host_helpers"
    work_dir.mkdir(parents=True, exist_ok=True)
    install_submit_helper(helper_dir)

    daemon = VerifierDaemon(
        problem=problem,
        spec_dir=spec_dir,
        ledger_path=run_dir / "ledger" / "submissions.jsonl",
        work_dirs=[work_dir],
        arm="solo",
        token_counter=ledger.current_tokens,
        started_monotonic=ledger.started,
        qarena_dir=qarena_dir,
    )
    extra_ro: dict[Path, str] | None = None
    seed_note = ""
    if seed_dir is not None:
        seed_dir = Path(seed_dir).resolve()
        extra_ro = {seed_dir: "/seed"}
        if not any(r.get("actor") == "seed" for r in daemon.records):
            daemon.verify_host_file(seed_dir / "artifact.json", actor="seed", origin="seed")
        seed_note = (
            "\n## Warm-start seed\n"
            "- `/seed` (read-only) contains the verified baseline artifact (`/seed/artifact.json`), "
            "notes (`/seed/SEED.md`), and winning source code (`/seed/src/`).\n"
            "- Copy any needed files from `/seed/src/` into `/work/` and strictly beat the current best score.\n"
        )
    daemon.start()
    problem_md = (Path(spec_dir) / "PROBLEM.md").read_text(encoding="utf-8") + seed_note
    slices: list[dict[str, Any]] = []
    try:
        for slice_idx in range(1, max_slices + 1):
            if f"solo_slice_{slice_idx}" in ledger.completed_actors:
                continue
            if ledger.is_exhausted():
                break
            handoff_path = work_dir / "HANDOFF.md"
            if handoff_path.is_file():
                handoff = _read_handoff(handoff_path, limit=16000)
            elif seed_dir is not None and (seed_dir / "SEED.md").is_file():
                handoff = _read_handoff(seed_dir / "SEED.md", limit=16000)
            else:
                handoff = "(none yet)"
            best = daemon.best
            status = (
                f"Slice {slice_idx}/{max_slices}. Remaining tokens: {ledger.remaining_tokens()}. "
                + (
                    f"Current best verified cost: {best['primary_cost']} (secondary: {best['secondary_cost']})."
                    if best
                    else "No accepted submission yet."
                )
            )
            if use_orchestrator and orchestrator is not None and slice_idx > 1 and not ledger.is_exhausted():
                guidance = orchestrator.ask(
                    "Review progress on a quantum optimization run. Write 5 short bullet points of strategic guidance.",
                    f"{status}\n\nHandoff:\n{handoff}",
                    actor=f"solo_orchestrator_slice_{slice_idx}",
                    max_tokens=65536,
                )
                handoff = f"{handoff}\n\n## Orchestrator review\n{guidance}"

            effective_sec = int(min(slice_seconds, max(10.0, ledger.remaining_wall_seconds())))
            prompt = SOLO_PROMPT.format(seconds=effective_sec, status=status, handoff=handoff, problem_md=problem_md)
            res = worker.run_session(
                actor=f"solo_slice_{slice_idx}",
                prompt=prompt,
                work_dir=work_dir,
                spec_dir=spec_dir,
                helper_dir=helper_dir,
                log_dir=run_dir / "logs" / f"slice_{slice_idx:02d}",
                timeout_seconds=float(effective_sec),
                extra_ro_binds=extra_ro,
            )
            slices.append({
                "slice": slice_idx,
                "exit_code": res.exit_code,
                "timed_out": res.timed_out,
                "rate_limited": res.rate_limited,
                "wall_seconds": round(res.wall_seconds, 3),
                "tokens": res.input_tokens + res.output_tokens,
                "subagent_spawns": res.subagent_spawns,
            })
            if res.rate_limited:
                break
    finally:
        daemon.stop()

    summary = {
        "arm": "solo",
        "problem": problem,
        "slices": slices,
        "total_tokens": ledger.current_tokens(),
        "total_subagent_spawns": ledger.subagent_spawns,
        "submissions": len(daemon.records),
        "best": daemon.best,
        # A quota-skipped slice writes no ledger row, so the slice list counts too.
        "rate_limited": bool(ledger.rate_limited_actors or any(s["rate_limited"] for s in slices)),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
