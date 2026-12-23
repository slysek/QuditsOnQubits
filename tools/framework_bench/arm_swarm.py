"""Arm D: Coordinator-led Agent Swarm without a MAP-Elites genetic archive.

Coordinator (`gemini-4-neon-xhigh` via CLIProxy) plans concrete parallel workstreams each round
and synthesizes verified outcomes across rounds. Sub-agents (`gpt-6.2-astra`, effort `xhigh`,
via CLIProxy) run in isolated bwrap sandboxes, build on the current verified best workspace,
and submit candidate artifacts to the external host verifier.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import threading
from typing import Any

from .llm import BudgetLedger, CodexWorker, OrchestratorClient
from .problems import verify_artifact
from .sandbox import VerifierDaemon, install_submit_helper, run_isolated_script

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_COPY_EXTS = {".py", ".cpp", ".c", ".h", ".hpp", ".md", ".json"}
_MAX_COPY_BYTES = 512 * 1024

PLAN_SYSTEM = (
    "Coordinate a parallel team of quantum-circuit optimization sub-agents. "
    "Return a JSON list only. Each item needs keys 'name' and 'strategy'. "
    "Assign concrete, non-overlapping approaches."
)

SYNTHESIS_SYSTEM = (
    "Synthesize one completed swarm round in at most 10 concise lines: "
    "what improved the verified score, which sub-agent strategy failed, and what to try next."
)

WORKER_PROMPT = """# Swarm Sub-Agent Assignment (Round {round_idx}, Worker {worker_idx}: {task_name})

Solve or strictly improve the benchmark in `/spec/PROBLEM.md`.

## Coordinator assignment
{strategy}

## Contract and workspace
- Time limit for this session: {seconds} seconds.
- Check remaining seconds with `echo $((BENCH_DEADLINE_EPOCH - $(date +%s)))` before long runs.
- `/spec` holds the frozen problem specification (read-only).
- `/work` is your writable workspace. Current best verified artifact (if any) is copied to `/work/best_artifact.json`.
- Submit every verified improvement immediately with:
    $BENCH_SUBMIT /work/artifact.json swarm
- Save your clean reproducible script to `/work/solution.py` (taking `sys.argv[1]=/spec` and `sys.argv[2]=/work/artifact.json`) when practical.
- Stop starting new long runs when fewer than 60 seconds remain.
- Write at most 6 short lines starting with `DISCOVERY:` or `DEAD_END:` into `/work/notes.txt`.

## Current swarm record
{record_summary}

## Coordinator synthesis and recent notes
{notes}

## Problem specification
{problem_md}
"""


def _parse_tasks(raw: str, count: int) -> list[dict[str, str]]:
    """Parse coordinator JSON task assignments with a clean fallback."""
    strategies = [
        "Exploit algebraic symmetries, local-basis reductions, and exact block decompositions.",
        "Build a fast constructive compiler or targeted layout/routing search in Python or C++.",
        "Run structured local search, pruning, and continuous angle refits around the current best.",
        "Hybridize the best subroutines, fuse SWAP/CZ pairs, and eliminate bottleneck layers.",
    ]
    # Cycle the strategies so that every worker gets a task, also for more than 4 workers.
    fallback = [
        {"name": f"worker_{i}", "strategy": strategies[i % len(strategies)]} for i in range(max(count, 1))
    ]
    match = _JSON_BLOCK.search(raw or "")
    text = match.group(1) if match else (raw or "")
    try:
        items = json.loads(text)
    except ValueError:
        return fallback[:count]
    if not isinstance(items, list):
        return fallback[:count]
    parsed: list[dict[str, str]] = []
    for idx, item in enumerate(items[:count]):
        if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("strategy"), str):
            parsed.append({"name": item["name"][:120], "strategy": item["strategy"][:3000]})
        else:
            parsed.append(fallback[idx % len(fallback)])
    while len(parsed) < count:
        parsed.append(fallback[len(parsed) % len(fallback)])
    return parsed


def _append_notes(session_dir: Path, discoveries_path: Path, dead_ends_path: Path, tag: str) -> None:
    notes_file = session_dir / "notes.txt"
    if not notes_file.is_file():
        return
    disc_lines, dead_lines = [], []
    for line in notes_file.read_text(encoding="utf-8", errors="replace").splitlines():
        clean = line.strip()[:600]
        if clean.startswith("DISCOVERY:"):
            disc_lines.append(f"- [{tag}] {clean}\n")
        elif clean.startswith("DEAD_END:"):
            dead_lines.append(f"- [{tag}] {clean}\n")
    if disc_lines:
        with discoveries_path.open("a", encoding="utf-8") as stream:
            stream.writelines(disc_lines[:6])
    if dead_lines:
        with dead_ends_path.open("a", encoding="utf-8") as stream:
            stream.writelines(dead_lines[:6])


def _read_tail(path: Path, limit: int = 8000) -> str:
    if not path.is_file():
        return "(none)"
    return path.read_bytes()[-limit:].decode("utf-8", errors="replace")


def _snapshot_best_workspace(src_dir: Path, best_ws: Path, artifact_src: Path | None) -> None:
    """Copy verified best source files and artifact into a shared read-only-for-next-round snapshot."""
    tmp_dir = best_ws.with_name(best_ws.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if src_dir.is_dir():
        for item in sorted(src_dir.iterdir()):
            if (
                item.is_file()
                and not item.name.startswith(".")
                and item.name not in ("notes.txt", "artifact.json", "meta.json")
                and item.suffix in _COPY_EXTS
                and item.stat().st_size <= _MAX_COPY_BYTES
            ):
                shutil.copy2(item, tmp_dir / item.name)
    if artifact_src is not None and artifact_src.is_file():
        shutil.copy2(artifact_src, tmp_dir / "best_artifact.json")
    if best_ws.exists():
        shutil.rmtree(best_ws)
    tmp_dir.rename(best_ws)


def _seed_worker_dir(session_dir: Path, best_ws: Path, seed_dir: Path | None) -> None:
    """Populate a fresh worker directory from the current swarm best snapshot or initial seed."""
    if best_ws.is_dir():
        for item in sorted(best_ws.iterdir()):
            if item.is_file():
                shutil.copy2(item, session_dir / item.name)
        return
    if seed_dir is not None:
        seed_art = seed_dir / "artifact.json"
        if seed_art.is_file():
            shutil.copy2(seed_art, session_dir / "best_artifact.json")
        seed_sol = seed_dir / "solution.py"
        if seed_sol.is_file():
            shutil.copy2(seed_sol, session_dir / "solution.py")


def _format_record(best: dict[str, Any] | None) -> str:
    if not best:
        return "No verified solution yet. Submit a valid baseline artifact first, then reduce its cost."
    return (
        f"Best verified primary_cost={best.get('primary_cost')}, "
        f"secondary_cost={best.get('secondary_cost')}, "
        f"actor={best.get('actor')}, metrics={json.dumps(best.get('metrics') or {}, sort_keys=True)}"
    )


def run_swarm(
    *,
    problem: str,
    spec_dir: Path,
    run_dir: Path,
    ledger: BudgetLedger,
    worker: CodexWorker,
    orchestrator: OrchestratorClient,
    num_workers: int = 4,
    rounds: int = 3,
    session_seconds: float = 1200.0,
    eval_timeout_seconds: float = 240.0,
    parallel_workers: int = 4,
    seed_dir: Path | None = None,
    qarena_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Coordinator-led Agent Swarm: Neon coordinator plans rounds for parallel Astra workers."""
    run_dir = Path(run_dir).resolve()
    helper_dir = run_dir / "host_helpers"
    sessions_root = run_dir / "sessions"
    best_ws = run_dir / "best_workspace"
    sessions_root.mkdir(parents=True, exist_ok=True)
    install_submit_helper(helper_dir)

    extra_ro: dict[Path, str] | None = None
    seed_md_text = ""
    seed_note = ""
    if seed_dir is not None:
        seed_dir = Path(seed_dir).resolve()
        extra_ro = {seed_dir: "/seed"}
        seed_md_path = seed_dir / "SEED.md"
        if seed_md_path.is_file():
            seed_md_text = seed_md_path.read_text(encoding="utf-8", errors="replace")[:8000]
        seed_note = (
            "\n## Warm-start seed\n"
            "- `/seed` (read-only) contains the verified baseline artifact (`/seed/artifact.json`), "
            "notes (`/seed/SEED.md`), and source code (`/seed/src/`).\n"
            "- Strictly beat the verified baseline cost.\n"
        )

    problem_md = (Path(spec_dir) / "PROBLEM.md").read_text(encoding="utf-8") + seed_note
    discoveries_path = run_dir / "discoveries.md"
    dead_ends_path = run_dir / "dead_ends.md"

    cached_orch: dict[str, str] = {}
    orch_log = run_dir / "ledger" / "orchestrator_calls.jsonl"
    if orch_log.is_file():
        for raw in orch_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(raw)
                if rec.get("actor") and isinstance(rec.get("response"), str):
                    cached_orch[str(rec["actor"])] = rec["response"]
            except ValueError:
                pass

    best_lock = threading.Lock()
    notes_lock = threading.Lock()
    best_key_holder: list[tuple[float, float] | None] = [None]

    def _on_accepted(rec: dict[str, Any], art_path: Path) -> None:
        key = (float(rec["primary_cost"]), float(rec.get("secondary_cost") or 0.0))
        with best_lock:
            if best_key_holder[0] is None or key < best_key_holder[0]:
                best_key_holder[0] = key
                src_dir = art_path.parent
                if src_dir.is_dir() and src_dir != best_ws:
                    _snapshot_best_workspace(src_dir, best_ws, art_path)

    daemon = VerifierDaemon(
        problem=problem,
        spec_dir=spec_dir,
        ledger_path=run_dir / "ledger" / "submissions.jsonl",
        work_dirs=[],
        arm="swarm",
        token_counter=ledger.current_tokens,
        started_monotonic=ledger.started,
        qarena_dir=qarena_dir,
        on_accepted=_on_accepted,
    )
    if daemon.best is not None and daemon.best.get("primary_cost") is not None:
        best_key_holder[0] = (
            float(daemon.best["primary_cost"]),
            float(daemon.best.get("secondary_cost") or 0.0),
        )
    if seed_dir is not None:
        seed_art = seed_dir / "artifact.json"
        if not any(r.get("actor") == "seed" for r in daemon.records):
            daemon.verify_host_file(seed_art, actor="seed", origin="seed")
        if not discoveries_path.is_file() and seed_md_text:
            discoveries_path.write_text(f"{seed_md_text[:4000]}\n", encoding="utf-8")

    daemon.start()
    round_plans: list[dict[str, Any]] = []

    def run_one_worker(round_idx: int, worker_idx: int, task: dict[str, str], synthesis: str) -> dict[str, Any]:
        tag = f"r{round_idx}_w{worker_idx}"
        actor = f"swarm_{tag}"
        session_dir = sessions_root / tag
        if actor in ledger.completed_actors and session_dir.is_dir():
            return {"tag": tag, "resumed": True}
        if session_dir.exists():
            shutil.rmtree(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        with best_lock:
            _seed_worker_dir(session_dir, best_ws, seed_dir)
        daemon.add_work_dir(session_dir)

        with notes_lock:
            notes_text = (
                (f"### Latest coordinator synthesis\n{synthesis}\n\n" if synthesis else "")
                + "### Discoveries\n" + _read_tail(discoveries_path, 6000)
                + "\n### Dead ends\n" + _read_tail(dead_ends_path, 6000)
            )
        effective_sec = int(min(session_seconds, max(10.0, ledger.remaining_wall_seconds())))
        prompt = WORKER_PROMPT.format(
            round_idx=round_idx,
            worker_idx=worker_idx,
            task_name=task["name"],
            strategy=task["strategy"],
            seconds=effective_sec,
            record_summary=_format_record(daemon.best),
            notes=notes_text,
            problem_md=problem_md,
        )
        res = worker.run_session(
            actor=actor,
            prompt=prompt,
            work_dir=session_dir,
            spec_dir=spec_dir,
            helper_dir=helper_dir,
            log_dir=run_dir / "logs" / tag,
            timeout_seconds=float(effective_sec),
            extra_ro_binds=extra_ro,
        )
        with notes_lock:
            _append_notes(session_dir, discoveries_path, dead_ends_path, tag)

        # Verify final artifact or reproducible solution.py if the worker did not already submit the exact hash.
        sol_file = session_dir / "solution.py"
        art_file = session_dir / "artifact.json"
        if sol_file.is_file():
            ok, _ = run_isolated_script(
                sol_file,
                work_dir=session_dir,
                spec_dir=spec_dir,
                out_artifact=art_file,
                helper_dir=helper_dir,
                extra_ro_binds=extra_ro,
                timeout_seconds=eval_timeout_seconds,
                cpu_seconds=int(eval_timeout_seconds),
                python_exe=worker.python_exe,
            )
            if ok and art_file.is_file():
                checked = verify_artifact(problem, art_file, spec_dir, qarena_dir=qarena_dir)
                if not (checked.status == "accepted" and daemon.has_accepted(actor, checked.artifact_sha256)):
                    daemon.verify_host_file(art_file, actor=actor, origin="swarm")
        elif art_file.is_file():
            checked = verify_artifact(problem, art_file, spec_dir, qarena_dir=qarena_dir)
            if not (checked.status == "accepted" and daemon.has_accepted(actor, checked.artifact_sha256)):
                daemon.verify_host_file(art_file, actor=actor, origin="swarm")
        return {
            "tag": tag,
            "task": task["name"],
            "exit_code": res.exit_code,
            "timed_out": res.timed_out,
            "rate_limited": res.rate_limited,
            "last_message": res.last_message[-800:],
        }

    try:
        synthesis = ""
        for round_idx in range(1, rounds + 1):
            if ledger.is_exhausted():
                break
            plan_path = run_dir / f"round_{round_idx}_plan.json"
            if plan_path.is_file():
                saved_plan = json.loads(plan_path.read_text(encoding="utf-8"))
                tasks = saved_plan.get("tasks") or _parse_tasks(saved_plan.get("raw", ""), num_workers)
            else:
                plan_actor = f"swarm_plan_r{round_idx}"
                if plan_actor in cached_orch:
                    plan_raw = cached_orch[plan_actor]
                else:
                    plan_prompt = (
                        f"Plan round {round_idx}/{rounds} for {num_workers} parallel sub-agents.\n\n"
                        f"Current record:\n{_format_record(daemon.best)}\n\n"
                        f"Previous synthesis:\n{synthesis or '(first round)'}\n\n"
                        f"Discoveries:\n{_read_tail(discoveries_path, 4000)}\n\n"
                        f"Dead ends:\n{_read_tail(dead_ends_path, 4000)}\n\n"
                        f"{problem_md}"
                    )
                    plan_raw = orchestrator.ask(PLAN_SYSTEM, plan_prompt, actor=plan_actor, max_tokens=65536)
                tasks = _parse_tasks(plan_raw, num_workers)
                plan_path.write_text(json.dumps({"raw": plan_raw, "tasks": tasks}, indent=2) + "\n", encoding="utf-8")
            round_plans.append({"round": round_idx, "tasks": tasks})

            max_w = max(1, min(parallel_workers, num_workers))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futures = [
                    pool.submit(run_one_worker, round_idx, w_idx, tasks[w_idx], synthesis)
                    for w_idx in range(num_workers)
                ]
                round_outcomes = [fut.result() for fut in futures]

            if round_idx < rounds and not ledger.is_exhausted():
                synth_actor = f"swarm_synth_r{round_idx}"
                if synth_actor in cached_orch:
                    synthesis = cached_orch[synth_actor]
                else:
                    synth_prompt = (
                        f"Round {round_idx} completed.\n"
                        f"Current record: {_format_record(daemon.best)}\n\n"
                        f"Worker outcomes:\n{json.dumps(round_outcomes, indent=2)}\n\n"
                        f"Discoveries:\n{_read_tail(discoveries_path, 6000)}\n\n"
                        f"Dead ends:\n{_read_tail(dead_ends_path, 6000)}"
                    )
                    synthesis = orchestrator.ask(SYNTHESIS_SYSTEM, synth_prompt, actor=synth_actor, max_tokens=65536)
    finally:
        daemon.stop()

    summary = {
        "arm": "swarm",
        "problem": problem,
        "rounds": round_plans,
        "total_tokens": ledger.current_tokens(),
        "total_subagent_spawns": ledger.subagent_spawns,
        "submissions": len(daemon.records),
        "best": daemon.best,
        "stopped_by_quota": bool(ledger.quota_guard and ledger.quota_guard.stop_triggered),
        "rate_limited": bool(ledger.rate_limited_actors),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
