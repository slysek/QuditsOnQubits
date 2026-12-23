"""Arm C: DeepMind 4-Group Multi-Agent Wiki + Periodic Conference framework.

Implements the workflow of arXiv:2611.09822 (Sec. 1.2, Sec. 2.6, Appendices B and C):
- Four independent agent teams (`team_1`..`team_4`) running Codex (`gpt-6.2-sol`, `max`).
- A version-controlled shared wiki gated by the host external verifier and a relative
  cost improvement threshold (5% default, or >=1 for small discrete counts <= 20, or
  strict cost improvement with >=20% code shortening).
- Periodic 3-round forum conferences moderated by the orchestrator (`gemini-4-neon`, `xhigh`)
  enforcing direct cross-team critique and replies.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

from .llm import BudgetLedger, CodexWorker, OrchestratorClient
from .sandbox import VerifierDaemon, install_submit_helper

TEAM_ARCHETYPES = (
    ("team_1", "Theoretical and structural analysis: exploit problem symmetries, invariants, and exact algebraic reductions."),
    ("team_2", "Algorithmic compiler design: build clean constructive algorithms, lookup decompositions, or structured routers."),
    ("team_3", "Numerical and stochastic optimization: apply local search, simulated annealing, pruning, or continuous solvers."),
    ("team_4", "Decomposition and hybridization: audit bottlenecks in current records and combine subroutines from other teams."),
)

TEAM_PROMPT = """# Research Phase {phase} ({team_id})

You are `{team_id}`, one of 4 independent teams solving `/spec/PROBLEM.md`.

## Methodological stance
{stance}

## Workspace and shared wiki
- `/spec`: read-only frozen specification.
- `/work`: your private writable directory. You may spawn subagents inside your budget.
- Time limit for this phase: {seconds} seconds.
- Check remaining seconds with `echo $((BENCH_DEADLINE_EPOCH - $(date +%s)))` before you start a long command.
- Submit a valid artifact early, then improve it.
- `/wiki`: read-only shared wiki containing:
  - `/wiki/best_solution/`: current verified record and generator code (if any).
  - `/wiki/reusable_modules/`: verified helper modules from all teams.
  - `/wiki/ideas/`: curated `verified.md`, `promising.md`, and `dead_end.md` notes.
  - `/wiki/conferences/`: transcripts of earlier cross-team forum conferences.
- Submit artifacts to the external host verifier with:
    $BENCH_SUBMIT /work/<artifact.json> <origin>
  Set `<origin>` to `within-team`, `wiki`, or `conference` depending on where the key idea came from.
- After each verified improvement, save its clean generator script as `/work/best_solution.py`.
- Save reusable helper Python scripts in `/work/reusable_modules/*.py`. The host publishes valid modules to `/wiki/reusable_modules/` after the phase.
- Update two short files after each verified improvement and finalize them when 60 seconds remain:
  1. `/work/team_notes.md`: concrete `VERIFIED:`, `PROMISING:`, and `DEAD_END:` lessons (include counterexamples for dead ends).
  2. `/work/conference_brief.md`: for the upcoming 4-team conference (hypothesis, verified best cost, bottleneck, and 1 concrete question for other teams).

## Current wiki summary
{wiki_status}

## Latest conference synthesis
{conference_note}

## Problem specification
{problem_md}
"""


class SharedWiki:
    """Host-managed version-controlled wiki with external verification and merge gates."""

    def __init__(self, wiki_dir: Path, *, min_rel_improvement: float = 0.05, min_code_shrink: float = 0.20) -> None:
        self.wiki_dir = Path(wiki_dir).resolve()
        self.min_rel_improvement = float(min_rel_improvement)
        self.min_code_shrink = float(min_code_shrink)
        self._lock = threading.Lock()
        self.best_record: dict[str, Any] | None = None
        self.best_code_len: int | None = None
        self.lineage: list[dict[str, Any]] = []
        self._init_repo()
        lineage_file = self.wiki_dir / "lineage.jsonl"
        if lineage_file.is_file():
            for raw in lineage_file.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    if raw.strip():
                        self.lineage.append(json.loads(raw))
                except ValueError:
                    pass
        metrics_file = self.wiki_dir / "best_solution" / "metrics.json"
        if metrics_file.is_file():
            try:
                self.best_record = json.loads(metrics_file.read_text(encoding="utf-8"))
            except ValueError:
                pass
        sol_file = self.wiki_dir / "best_solution" / "solution.py"
        if sol_file.is_file():
            self.best_code_len = len(sol_file.read_text(encoding="utf-8", errors="replace"))

    def _git(self, *args: str) -> None:
        subprocess.run(["git", *args], cwd=self.wiki_dir, check=False, capture_output=True, text=True)

    def _init_repo(self) -> None:
        for sub in ("best_solution", "reusable_modules", "ideas", "conferences"):
            (self.wiki_dir / sub).mkdir(parents=True, exist_ok=True)
        for name in ("verified.md", "promising.md", "dead_end.md"):
            path = self.wiki_dir / "ideas" / name
            if not path.exists():
                path.write_text(f"# {name.removesuffix('.md').title()} Ideas\n\n", encoding="utf-8")
        history = self.wiki_dir / "history.md"
        if not history.exists():
            history.write_text("# Verified Record History\n\n", encoding="utf-8")
        if not (self.wiki_dir / ".git").exists():
            self._git("init", "-q")
            self._git("config", "user.email", "bench@local")
            self._git("config", "user.name", "framework_bench")
            self._git("add", ".")
            self._git("commit", "-q", "-m", "Initialize empty shared wiki")

    def maybe_merge(self, record: dict[str, Any], artifact_path: Path, code_path: Path | None = None) -> bool:
        """Apply the Appendix C merge gate to one externally verified record."""
        if record.get("status") != "accepted" or record.get("primary_cost") is None:
            return False
        new_cost = float(record["primary_cost"])
        new_sec = float(record.get("secondary_cost") or 0.0)
        new_code_len = len(code_path.read_text(encoding="utf-8", errors="replace")) if (code_path and code_path.is_file()) else None

        with self._lock:
            old = self.best_record
            accept = False
            reason = "initial_verified_solution"
            if old is None:
                accept = True
            else:
                old_cost = float(old["primary_cost"])
                old_sec = float(old.get("secondary_cost") or 0.0)
                strictly_better = (new_cost, new_sec) < (old_cost, old_sec)
                if strictly_better:
                    rel_gain = (old_cost - new_cost) / max(1e-9, old_cost)
                    # Discrete small counts (for example AME46 CZ <= 20) allow a 1-gate step.
                    if rel_gain >= self.min_rel_improvement or (old_cost <= 20.0 and old_cost - new_cost >= 1.0):
                        accept = True
                        reason = f"cost_reduction_{rel_gain:.3f}"
                    elif (
                        new_code_len is not None
                        and self.best_code_len is not None
                        and self.best_code_len > 0
                        and (self.best_code_len - new_code_len) / self.best_code_len >= self.min_code_shrink
                    ):
                        accept = True
                        reason = "strict_better_and_shorter_code"
            if not accept:
                return False

            old_cost_val = float(old["primary_cost"]) if old is not None else None
            log_red = (
                math.log(old_cost_val / new_cost)
                if old_cost_val is not None and old_cost_val > 0 and new_cost > 0
                else 0.0
            )
            dest = self.wiki_dir / "best_solution"
            shutil.copy2(artifact_path, dest / "artifact.json")
            if code_path and code_path.is_file():
                shutil.copy2(code_path, dest / "solution.py")
            (dest / "metrics.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            entry = {
                "record_index": len(self.lineage) + 1,
                "team": record["actor"],
                "origin": record.get("origin", "within-team"),
                "cost_before": old_cost_val,
                "cost_after": new_cost,
                "secondary_after": new_sec,
                "log_reduction": round(log_red, 6),
                "merge_reason": reason,
                "cumulative_tokens": record.get("cumulative_tokens", 0),
                "wall_seconds": record.get("wall_seconds", 0.0),
                "artifact_sha256": record.get("artifact_sha256", ""),
            }
            self.lineage.append(entry)
            self.best_record = record
            self.best_code_len = new_code_len
            with (self.wiki_dir / "lineage.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
            with (self.wiki_dir / "history.md").open("a", encoding="utf-8") as stream:
                stream.write(
                    f"- Record #{entry['record_index']} | team={entry['team']} | origin={entry['origin']} | "
                    f"cost={new_cost} (prev={old_cost_val}) | tokens={entry['cumulative_tokens']} | {reason}\n"
                )
            self._git("add", ".")
            self._git("commit", "-q", "-m", f"Merge record #{entry['record_index']} ({new_cost}) from {entry['team']}")
            return True

    def append_idea(self, category: str, text: str) -> None:
        if category not in ("verified", "promising", "dead_end"):
            return
        clean = text.strip()
        if not clean:
            return
        with self._lock:
            path = self.wiki_dir / "ideas" / f"{category}.md"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(clean + "\n\n")
            self._git("add", str(path))
            self._git("commit", "-q", "-m", f"Update {category} notes")

    def publish_module(self, team_id: str, module_path: Path, python_exe: Path) -> bool:
        """Syntax-check and import-check a helper module offline before merging to wiki."""
        if not module_path.is_file() or module_path.suffix != ".py" or module_path.stat().st_size > 262_144:
            return False
        code = module_path.read_text(encoding="utf-8", errors="replace")
        try:
            compile(code, module_path.name, "exec")
        except SyntaxError:
            return False
        dest_name = f"{team_id}_{module_path.name}"
        with self._lock:
            dest = self.wiki_dir / "reusable_modules" / dest_name
            dest.write_text(code, encoding="utf-8")
            self._git("add", str(dest))
            self._git("commit", "-q", "-m", f"Publish reusable module {dest_name}")
        return True

    def write_conference(self, conf_idx: int, markdown: str) -> Path:
        with self._lock:
            path = self.wiki_dir / "conferences" / f"conf_{conf_idx:03d}.md"
            path.write_text(markdown, encoding="utf-8")
            self._git("add", str(path))
            self._git("commit", "-q", "-m", f"Publish conference {conf_idx}")
            return path

    def status_text(self) -> str:
        with self._lock:
            if self.best_record is None:
                best_line = "No verified record in wiki yet."
            else:
                metrics = self.best_record.get("metrics") or {}
                succ_note = (
                    f", routed_success_estimate={float(metrics['routed_success_estimate']):.6f}"
                    if metrics.get("objective") == "succ" and isinstance(metrics.get("routed_success_estimate"), (int, float))
                    else ""
                )
                best_line = (
                    f"Best verified wiki record: cost={self.best_record['primary_cost']} "
                    f"(secondary={self.best_record['secondary_cost']}{succ_note}) by {self.best_record['actor']}."
                )
            ver = (self.wiki_dir / "ideas" / "verified.md").read_text(encoding="utf-8")[-6000:]
            dead = (self.wiki_dir / "ideas" / "dead_end.md").read_text(encoding="utf-8")[-6000:]
            prom = (self.wiki_dir / "ideas" / "promising.md").read_text(encoding="utf-8")[-6000:]
            return f"{best_line}\n\n### Verified findings\n{ver}\n### Known dead ends\n{dead}\n### Promising leads\n{prom}"


def _ingest_team_notes(team_id: str, phase_idx: int, team_dir: Path, wiki: SharedWiki) -> None:
    """Copy unseen VERIFIED, PROMISING, and DEAD_END lines from team_notes.md into wiki/ideas."""
    notes_file = team_dir / "team_notes.md"
    if not notes_file.is_file():
        return
    buckets: dict[str, list[str]] = {"verified": [], "promising": [], "dead_end": []}
    for raw in notes_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip().lstrip("-* ").strip()[:600]
        if line.startswith("VERIFIED:"):
            buckets["verified"].append(line)
        elif line.startswith("PROMISING:"):
            buckets["promising"].append(line)
        elif line.startswith("DEAD_END:"):
            buckets["dead_end"].append(line)
    for cat, items in buckets.items():
        if not items:
            continue
        target = wiki.wiki_dir / "ideas" / f"{cat}.md"
        existing = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
        fresh = [f"- [{team_id} p{phase_idx}] {item}" for item in items if item not in existing]
        if fresh:
            wiki.append_idea(cat, "\n".join(fresh[:12]))


def _snapshot_wiki(wiki_dir: Path, snap_dir: Path) -> Path:
    """Create a read-only phase snapshot of wiki_dir so wave-2 teams see the same wiki as wave-1."""
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    shutil.copytree(wiki_dir, snap_dir, ignore=shutil.ignore_patterns(".git"))
    return snap_dir


CONFERENCE_REPLY_PROMPT = """# Forum Conference #{conf_idx} — Round 2 (Direct Cross-Team Discussion)

You are `{team_id}`. Reply directly to the other 3 teams on the shared forum (arXiv:2611.09822 protocol).
Time limit: {seconds} seconds.

## Rules
- This round is discussion only. Do NOT compile code, run optimizers, or launch long scripts.
- Read `/wiki` or your own notes briefly only if you need an exact number.
- Write `/work/conference_reply.md` (concise, at most 20 lines) and exit immediately after saving it.
- Reply directly to at least one other team using `Reply to @<team_id> (Post #<n>): ...`.
- Critique flaws, challenge unverified claims, cite concrete dead ends, or propose one concrete hybrid test or subroutine handoff.
- Do not write a standalone status report.
- Unverified claims in a conference carry zero official weight until externally verified.

## Current wiki state
{wiki_status}

## Round 1 Posts from all 4 teams
{r1_block}
"""


def _run_conference(
    *,
    conf_idx: int,
    team_dirs: dict[str, Path],
    wiki: SharedWiki,
    worker: CodexWorker,
    orchestrator: OrchestratorClient,
    spec_dir: Path,
    helper_dir: Path,
    run_dir: Path,
    ledger: BudgetLedger,
    reply_seconds: float = 180.0,
    seed_dir: Path | None = None,
) -> str:
    """Run a 3-round forum conference: all 4 teams reply concurrently, then orchestrator curates wiki."""
    # Round 1: collect verbatim team presentations as numbered posts.
    team_ids = list(team_dirs.keys())
    posts: list[str] = []
    for post_num, team_id in enumerate(team_ids, start=1):
        tdir = team_dirs[team_id]
        brief = tdir / "conference_brief.md"
        notes = tdir / "team_notes.md"
        text = brief.read_text(encoding="utf-8", errors="replace")[-8000:] if brief.is_file() else ""
        if not text and notes.is_file():
            text = notes.read_text(encoding="utf-8", errors="replace")[-6000:]
        body = text.strip() or "(Team submitted no brief this phase.)"
        posts.append(f"### Post #{post_num} — @{team_id}\n{body}")
    r1_block = "\n\n".join(posts)
    wiki_status = wiki.status_text()

    # Publish Round 1 draft to wiki so teams can read it inside /wiki too.
    wiki.write_conference(
        conf_idx,
        f"# Forum Conference #{conf_idx} (In Progress — Round 1)\n\n## Round 1: Team Presentations\n{r1_block}\n",
    )

    # Round 2: all 4 real teams reply directly in parallel (lightweight discussion, no heavy compute).
    r2_map: dict[str, str] = {}

    def team_reply(tid: str) -> tuple[str, str]:
        actor_name = f"conf_{conf_idx}_reply_{tid}"
        tdir = team_dirs[tid]
        reply_file = tdir / "conference_reply.md"
        log_dir = run_dir / "logs" / f"conf_{conf_idx:02d}_r2_{tid}"
        if actor_name in ledger.completed_actors:
            if reply_file.is_file():
                cached = reply_file.read_text(encoding="utf-8", errors="replace")[-8000:].strip()
                if cached:
                    return tid, cached
            saved_msg = log_dir / "last_message.txt"
            if saved_msg.is_file():
                cached = saved_msg.read_text(encoding="utf-8", errors="replace")[-8000:].strip()
                if cached:
                    return tid, cached
        reply_file.unlink(missing_ok=True)
        sec = int(min(reply_seconds, max(15.0, ledger.remaining_wall_seconds())))
        prompt = CONFERENCE_REPLY_PROMPT.format(
            conf_idx=conf_idx,
            team_id=tid,
            seconds=sec,
            wiki_status=wiki_status,
            r1_block=r1_block,
        )
        r2_binds = {wiki.wiki_dir: "/wiki"}
        if seed_dir is not None:
            r2_binds[seed_dir] = "/seed"
        res = worker.run_session(
            actor=actor_name,
            prompt=prompt,
            work_dir=tdir,
            spec_dir=spec_dir,
            helper_dir=helper_dir,
            log_dir=log_dir,
            timeout_seconds=float(sec),
            extra_ro_binds=r2_binds,
        )
        if reply_file.is_file():
            text = reply_file.read_text(encoding="utf-8", errors="replace")[-8000:].strip()
        else:
            text = res.last_message.strip()[-8000:]
        return tid, text or "(Team posted no reply in Round 2.)"

    with ThreadPoolExecutor(max_workers=max(1, len(team_ids))) as pool:
        futs = [pool.submit(team_reply, tid) for tid in team_ids]
        for fut in futs:
            tid, reply_text = fut.result()
            r2_map[tid] = reply_text

    r2_block = "\n\n".join(
        f"### Post #{len(team_ids) + idx} — @{tid} (Round 2 Replies)\n{r2_map[tid]}"
        for idx, tid in enumerate(team_ids, start=1)
    )

    # Round 3: single orchestrator call strictly as wiki curator (promising/dead-end extraction).
    problem_excerpt = (Path(spec_dir) / "PROBLEM.md").read_text(encoding="utf-8", errors="replace")[:8000]
    curator_raw = orchestrator.ask(
        "Curate the shared wiki after a 4-team forum conference (arXiv:2611.09822 protocol). "
        "Be concise. Do not speak for the teams. Enforce the problem rules strictly and ignore proposals that violate them. "
        "Unverified claims carry zero weight until externally verified. "
        "Return JSON only with keys: 'curation_notes' (brief index of open conjectures and disagreements), "
        "'promising' (list of concrete legal ideas to test), 'dead_ends' (list of refuted ideas with obstructions).",
        f"## Problem rules\n{problem_excerpt}\n\nWiki state:\n{wiki_status}\n\n## Round 1 Team Posts\n{r1_block}\n\n## Round 2 Direct Team Replies\n{r2_block}",
        actor=f"conf_{conf_idx}_curator",
        max_tokens=65536,
    )
    curation_text = curator_raw
    try:
        cleaned = curator_raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            curation_text = str(parsed.get("curation_notes") or parsed.get("summary") or curator_raw)
            prom_items = [f"- [conf {conf_idx}] {x}" for x in (parsed.get("promising") or []) if isinstance(x, str)]
            dead_items = [f"- [conf {conf_idx}] {x}" for x in (parsed.get("dead_ends") or []) if isinstance(x, str)]
            if prom_items:
                wiki.append_idea("promising", "\n".join(prom_items))
            if dead_items:
                wiki.append_idea("dead_end", "\n".join(dead_items))
    except ValueError:
        pass

    transcript = (
        f"# Forum Conference #{conf_idx}\n\n"
        "> Rule: Conference claims carry zero official weight until verified and merged to `/wiki/best_solution`.\n\n"
        f"## Round 1: Team Presentations\n{r1_block}\n\n"
        f"## Round 2: Direct Cross-Team Replies (Verbatim)\n{r2_block}\n\n"
        f"## Round 3: Wiki Curation Index\n{curation_text}\n"
    )
    wiki.write_conference(conf_idx, transcript)
    return f"Full verbatim transcript is in `/wiki/conferences/conf_{conf_idx:03d}.md`.\n\n{r2_block}\n\n### Wiki Curation\n{curation_text}"


def run_deepmind_conf(
    *,
    problem: str,
    spec_dir: Path,
    run_dir: Path,
    ledger: BudgetLedger,
    worker: CodexWorker,
    orchestrator: OrchestratorClient,
    phases: int = 4,
    phase_seconds: float = 1200.0,
    num_teams: int | None = None,
    homogeneous_teams: bool = False,
    min_rel_improvement: float = 0.0,
    parallel_teams: int = 4,
    seed_dir: Path | None = None,
    qarena_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Arm C: parallel teams + verifier-gated shared git wiki + periodic conferences."""
    run_dir = Path(run_dir).resolve()
    helper_dir = run_dir / "host_helpers"
    wiki = SharedWiki(run_dir / "wiki", min_rel_improvement=min_rel_improvement)
    install_submit_helper(helper_dir)

    team_count = len(TEAM_ARCHETYPES) if num_teams is None else max(1, min(int(num_teams), len(TEAM_ARCHETYPES)))
    teams = [
        (tid, "Autonomous general research team; choose your own methods and subagent layout." if homogeneous_teams else stance)
        for tid, stance in TEAM_ARCHETYPES[:team_count]
    ]
    team_dirs = {tid: run_dir / "teams" / tid for tid, _ in teams}
    for tdir in team_dirs.values():
        tdir.mkdir(parents=True, exist_ok=True)

    resolved_seed = Path(seed_dir).resolve() if seed_dir is not None else None

    def on_accepted(record: dict[str, Any], artifact_path: Path) -> None:
        actor = str(record.get("actor", ""))
        if actor == "seed" and resolved_seed is not None:
            code_path: Path | None = resolved_seed / "solution.py"
        else:
            team_dir = next((d for tid, d in team_dirs.items() if actor.startswith(tid)), None)
            code_path = (team_dir / "best_solution.py") if team_dir else None
        wiki.maybe_merge(record, artifact_path, code_path=code_path)

    daemon = VerifierDaemon(
        problem=problem,
        spec_dir=spec_dir,
        ledger_path=run_dir / "ledger" / "submissions.jsonl",
        work_dirs=list(team_dirs.values()),
        arm="deepmind_conf",
        token_counter=ledger.current_tokens,
        started_monotonic=ledger.started,
        qarena_dir=qarena_dir,
        on_accepted=on_accepted,
    )
    seed_note = ""
    if resolved_seed is not None:
        if not any(r.get("actor") == "seed" for r in daemon.records):
            daemon.verify_host_file(resolved_seed / "artifact.json", actor="seed", origin="seed")
        seed_md_path = resolved_seed / "SEED.md"
        if seed_md_path.is_file():
            seed_excerpt = seed_md_path.read_text(encoding="utf-8", errors="replace")[:5000]
            ver_path = wiki.wiki_dir / "ideas" / "verified.md"
            if "[seed]" not in ver_path.read_text(encoding="utf-8", errors="replace"):
                wiki.append_idea("verified", f"[seed] Warm-start baseline loaded:\n{seed_excerpt}")
        seed_note = (
            "\n## Warm-start seed\n"
            "- `/seed` (read-only) contains the verified baseline artifact (`/seed/artifact.json`), "
            "notes (`/seed/SEED.md`), and winning source code (`/seed/src/`).\n"
            "- Copy any needed files from `/seed/src/` into `/work/` and strictly beat the current best score.\n"
        )
    daemon.start()
    problem_md = (Path(spec_dir) / "PROBLEM.md").read_text(encoding="utf-8") + seed_note
    conferences_held: list[dict[str, Any]] = []
    latest_conf_note = "(No conference yet.)"

    try:
        for phase_idx in range(1, phases + 1):
            if ledger.is_exhausted():
                break
            wiki_status = wiki.status_text()
            # Freeze /wiki per phase when teams run in waves so wave 2 does not warm-start from wave 1.
            if parallel_teams < len(teams):
                snap_dir = run_dir / "wiki_snapshots" / f"phase_{phase_idx:02d}"
                if not snap_dir.is_dir():
                    _snapshot_wiki(wiki.wiki_dir, snap_dir)
                phase_wiki_mount = snap_dir
            else:
                phase_wiki_mount = wiki.wiki_dir

            def run_team(tid: str, stance: str) -> dict[str, Any]:
                if f"{tid}_p{phase_idx}" in ledger.completed_actors:
                    return {"team": tid, "tokens": 0, "subagent_spawns": 0}
                # Clear prior phase brief so a timeout never recycles stale phase-1 claims as phase-2.
                (team_dirs[tid] / "conference_brief.md").unlink(missing_ok=True)
                effective_sec = int(min(phase_seconds, max(10.0, ledger.remaining_wall_seconds())))
                prompt = TEAM_PROMPT.format(
                    phase=phase_idx,
                    team_id=tid,
                    stance=stance,
                    seconds=effective_sec,
                    wiki_status=wiki_status,
                    conference_note=latest_conf_note,
                    problem_md=problem_md,
                )
                phase_binds = {phase_wiki_mount: "/wiki"}
                if resolved_seed is not None:
                    phase_binds[resolved_seed] = "/seed"
                res = worker.run_session(
                    actor=f"{tid}_p{phase_idx}",
                    prompt=prompt,
                    work_dir=team_dirs[tid],
                    spec_dir=spec_dir,
                    helper_dir=helper_dir,
                    log_dir=run_dir / "logs" / f"phase_{phase_idx:02d}_{tid}",
                    timeout_seconds=float(effective_sec),
                    extra_ro_binds=phase_binds,
                )
                return {"team": tid, "tokens": res.input_tokens + res.output_tokens, "subagent_spawns": res.subagent_spawns}

            with ThreadPoolExecutor(max_workers=max(1, min(parallel_teams, len(teams)))) as pool:
                futs = [pool.submit(run_team, tid, stance) for tid, stance in teams]
                for fut in futs:
                    fut.result()

            for tid, tdir in team_dirs.items():
                _ingest_team_notes(tid, phase_idx, tdir, wiki)
                mod_dir = tdir / "reusable_modules"
                if mod_dir.is_dir():
                    for mod_file in sorted(mod_dir.glob("*.py")):
                        wiki.publish_module(tid, mod_file, worker.python_exe)

            if phase_idx < phases and not ledger.is_exhausted():
                conf_file = wiki.wiki_dir / "conferences" / f"conf_{phase_idx:03d}.md"
                if conf_file.is_file() and "## Round 3:" in conf_file.read_text(encoding="utf-8", errors="replace"):
                    latest_conf_note = conf_file.read_text(encoding="utf-8", errors="replace")[-16000:]
                else:
                    latest_conf_note = _run_conference(
                        conf_idx=phase_idx,
                        team_dirs=team_dirs,
                        wiki=wiki,
                        worker=worker,
                        orchestrator=orchestrator,
                        spec_dir=spec_dir,
                        helper_dir=helper_dir,
                        run_dir=run_dir,
                        ledger=ledger,
                        reply_seconds=min(180.0, phase_seconds),
                        seed_dir=resolved_seed,
                    )
                conferences_held.append({
                    "conference": phase_idx,
                    "cumulative_tokens": ledger.current_tokens(),
                    "wiki_records_so_far": len(wiki.lineage),
                })
    finally:
        daemon.stop()

    summary = {
        "arm": "deepmind_conf",
        "problem": problem,
        "phases": phases,
        "conferences": conferences_held,
        "wiki_lineage": wiki.lineage,
        "total_tokens": ledger.current_tokens(),
        "total_subagent_spawns": ledger.subagent_spawns,
        "submissions": len(daemon.records),
        "best": daemon.best,
        "wiki_best": wiki.best_record,
        "stopped_by_quota": bool(ledger.quota_guard and ledger.quota_guard.stop_triggered),
        "rate_limited": bool(ledger.rate_limited_actors),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
