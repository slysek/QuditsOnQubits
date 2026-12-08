"""Arm: one interactive Claude Code lead per trial that runs an agent team (teammates).

Claude Code agent teams do not spawn under `claude -p`, so the lead is an interactive
`claude` process in a detached tmux session inside a bwrap jail. Every candidate artifact
goes through the same host VerifierDaemon as the other arms.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .llm import BudgetLedger, _parse_retry_after_seconds
from .sandbox import VerifierDaemon, _artifact_file_for_record, bwrap_command, install_submit_helper

DEFAULT_LEAD_MODEL = "claude-opus-5-5"
DEFAULT_LEAD_EFFORT = "xhigh"
DEFAULT_MATE_MODEL = "claude-opus-5-5"
DEFAULT_MATE_EFFORT = "high"
GUEST_HOME = "/home/claude"
STOP_GRACE_SECONDS = 8.0
FINISH_MARGIN_SECONDS = 120.0
TMUX_SESSION_PREFIX = "cteam_"

ROLES = (
    "theory / structure analyst",
    "numeric optimizer",
    "circuit builder",
    "critic-verifier",
    "second numeric optimizer",
    "second circuit builder",
)

LEAD_PROMPT = """# Task: lead of an agent team
Solve the optimization benchmark described below. You are the team lead.

## Environment
- Frozen problem files are in `/spec` (read-only). Work only in `/work`. Do not use the internet.
- Wall-clock deadline: epoch {deadline_epoch} ({seconds} seconds from start).
  Check the remaining seconds with `echo $((BENCH_DEADLINE_EPOCH - $(date +%s)))`.
- Finish all work at least {margin} seconds before the deadline.

## Team
- Create a team of {team_size} teammates now. Spawn each one with the Agent tool, subagent type
  `bench-teammate`, and a distinct `name`. Suggested roles: {roles}.
- Teammates work in parallel and share the `/work` directory. Give each one a separate sub-directory
  (`/work/<name>/`) for scratch files.
- Coordinate with SendMessage and the shared task list (TaskCreate, TaskList, TaskUpdate).
- Do not stop while teammates still work. Collect their results before you finish.

## Submission
- Submit a valid artifact early, then improve it. Submit often:
    $BENCH_SUBMIT /work/<artifact.json> within-team
- The host verifier checks the artifact strictly and records the official score.
- Keep `/work/HANDOFF.md` current (under 14000 characters): best method, verified score, dead ends, next steps.
- When you finish, or when the time margin is reached, write the file `/work/DONE`.

## Problem specification
{problem_md}
"""

TEAMMATE_DEFINITION = """---
name: bench-teammate
description: Teammate of the benchmark team. Works on one role of the optimization problem in /work.
model: {model}
effort: {effort}
---
You are a teammate in a benchmark team. Work in /work and the sub-directory named after you.
Submit artifacts with `$BENCH_SUBMIT /work/<artifact.json> within-team` when you have a valid candidate.
Report results to the lead with SendMessage. Respect the deadline in BENCH_DEADLINE_EPOCH.
"""

_RATE_LIMIT_RE = re.compile(
    r"usage limit reached|hit your (?:[\w-]+ )?limit|limit will reset|rate[ _]limit(?:ed| exceeded| reached)",
    re.IGNORECASE,
)
_RESET_CLOCK = re.compile(
    r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*\(([\w/+_-]+)\)", re.I
)


def _retry_at(message: str) -> float:
    now = time.time()
    delay = _parse_retry_after_seconds(message)
    if delay:
        return now + delay
    clock = _RESET_CLOCK.search(message)
    if clock:
        hour, minute, half, zone = clock.groups()
        try:
            local = datetime.fromtimestamp(now, ZoneInfo(zone))
            if 1 <= int(hour) <= 12:
                target = local.replace(hour=int(hour) % 12 + 12 * (half.lower() == "pm"),
                                       minute=int(minute or 0), second=0, microsecond=0)
                if target < local:
                    target += timedelta(days=1)
                return target.timestamp() + 1
        except (ValueError, ZoneInfoNotFoundError):
            pass
    return now + 300


_USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


# ---------------------------------------------------------------------------
# Transcript usage parser
# ---------------------------------------------------------------------------

def parse_claude_transcripts(projects_dir: Path) -> dict[str, Any]:
    """Sum token usage over every Claude Code transcript (lead and teammates) below projects_dir.

    Messages repeat across JSONL lines (one line per content block), so usage is deduplicated by
    message id. `input_tokens` counts fresh input plus cache writes; cache reads are kept apart.
    """
    by_model: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    spawn_ids: set[str] = set()
    limit_message = ""
    files = sorted(Path(projects_dir).rglob("*.jsonl")) if Path(projects_dir).is_dir() else []
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw in lines:
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            msg = row.get("message") if isinstance(row.get("message"), dict) else {}
            if row.get("isApiErrorMessage"):
                message = json.dumps(msg.get("content", ""))
                if row.get("error") == "rate_limit" or _RATE_LIMIT_RE.search(message):
                    limit_message = message
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") in ("Agent", "Task"):
                        spawn_ids.add(str(block.get("id") or len(spawn_ids)))
            usage = msg.get("usage")
            if row.get("type") != "assistant" or not isinstance(usage, dict):
                continue
            model = str(msg.get("model") or "unknown")
            if model == "<synthetic>":
                continue
            key = str(msg.get("id") or row.get("uuid") or "")
            if key:
                if key in seen:
                    continue
                seen.add(key)
            slot = by_model.setdefault(model, dict.fromkeys(_USAGE_KEYS, 0))
            for name in _USAGE_KEYS:
                slot[name] += int(usage.get(name) or 0)
    fresh_in = sum(m["input_tokens"] + m["cache_creation_input_tokens"] for m in by_model.values())
    return {
        "by_model": by_model,
        "input_tokens": fresh_in,
        "cached_input_tokens": sum(m["cache_read_input_tokens"] for m in by_model.values()),
        "output_tokens": sum(m["output_tokens"] for m in by_model.values()),
        "subagent_spawns": len(spawn_ids),
        "rate_limited": bool(limit_message),
        "limit_message": limit_message,
        "files": len(files),
    }


# ---------------------------------------------------------------------------
# Jail home, launcher, tmux helpers
# ---------------------------------------------------------------------------

def prepare_claude_home(
    claude_home: Path,
    *,
    mate_model: str,
    mate_effort: str,
    work_dir: Path,
    host_home: Path | None = None,
) -> None:
    """Create a private ~/.claude and ~/.claude.json for the jail with all first-start dialogs pre-accepted."""
    host_home = Path(host_home or Path.home())
    cdir = claude_home / ".claude"
    cdir.mkdir(parents=True, exist_ok=True)
    cred = host_home / ".claude" / ".credentials.json"
    if cred.is_file():
        shutil.copy2(cred, cdir / ".credentials.json")
        os.chmod(cdir / ".credentials.json", 0o600)
    settings = {
        "permissions": {"defaultMode": "bypassPermissions"},
        "skipDangerousModePermissionPrompt": True,
        "teammateMode": "in-process",
        "theme": "dark",
    }
    (cdir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    agents = work_dir / ".claude" / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / "bench-teammate.md").write_text(
        TEAMMATE_DEFINITION.format(model=mate_model, effort=mate_effort), encoding="utf-8"
    )
    host_cfg: dict[str, Any] = {}
    try:
        host_cfg = json.loads((host_home / ".claude.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    cfg = {k: host_cfg[k] for k in ("oauthAccount", "userID", "lastOnboardingVersion") if k in host_cfg}
    cfg.update({
        "hasCompletedOnboarding": True,
        "theme": "dark",
        "bypassPermissionsModeAccepted": True,
        "projects": {"/work": {
            "allowedTools": [], "hasTrustDialogAccepted": True, "hasCompletedProjectOnboarding": True,
            "hasClaudeMdExternalIncludesApproved": True, "hasClaudeMdExternalIncludesWarningShown": True,
        }},
    })
    (claude_home / ".claude.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _sync_credentials_back(claude_home: Path, host_home: Path | None = None) -> None:
    """Copy refreshed OAuth credentials back to the host so a token rotation in the jail is not lost."""
    host_cred = Path(host_home or Path.home()) / ".claude" / ".credentials.json"
    jail_cred = claude_home / ".claude" / ".credentials.json"
    try:
        if jail_cred.is_file() and host_cred.is_file() and jail_cred.read_bytes() != host_cred.read_bytes():
            json.loads(jail_cred.read_text(encoding="utf-8"))
            if jail_cred.stat().st_mtime > host_cred.stat().st_mtime:
                shutil.copyfile(jail_cred, host_cred)
    except (OSError, ValueError):
        pass


def _tmux(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["tmux", *args], capture_output=True, text=True, timeout=20, check=False)


def launch_lead(
    *,
    session: str,
    lead_cmd: list[str],
    work_dir: Path,
    spec_dir: Path,
    helper_dir: Path,
    claude_home: Path,
    run_dir: Path,
    env: dict[str, str],
    extra_ro_binds: dict[Path, str] | None = None,
) -> int:
    """Start the jailed interactive lead in a detached tmux session. Return the pane process id."""
    argv = bwrap_command(
        lead_cmd,
        work_dir=work_dir,
        spec_dir=spec_dir,
        unshare_net=False,
        extra_ro_binds={Path(helper_dir): "/opt/bench", **(extra_ro_binds or {})},
        extra_rw_binds={Path(claude_home): GUEST_HOME},
        python_exe=Path(sys.executable),
        chdir="/work",
        env=env,
    )
    script = run_dir / "launch_lead.sh"
    script.write_text("#!/bin/bash\nexec " + shlex.join(argv) + "\n", encoding="utf-8")
    os.chmod(script, 0o700)
    res = _tmux("new-session", "-d", "-s", session, "-x", "200", "-y", "50", f"bash {shlex.quote(str(script))}")
    if res.returncode != 0:
        raise RuntimeError(f"tmux new-session failed: {res.stderr.strip()}")
    pane = _tmux("list-panes", "-t", session, "-F", "#{pane_pid}")
    return int(pane.stdout.split()[0]) if pane.stdout.split() else 0


def _capture_pane(session: str) -> str:
    return _tmux("capture-pane", "-p", "-t", session).stdout


def _session_alive(session: str) -> bool:
    return _tmux("has-session", "-t", session).returncode == 0


def _answer_dialogs(session: str) -> bool:
    """Fallback for first-start dialogs the pre-accepted settings did not cover. Return True if a key was sent."""
    pane = _capture_pane(session)
    if "trust this folder" in pane or "Yes, proceed" in pane:
        _tmux("send-keys", "-t", session, "Enter")
        return True
    if "Bypass Permissions mode" in pane and "Yes, I accept" in pane:
        _tmux("send-keys", "-t", session, "2")
        _tmux("send-keys", "-t", session, "Enter")
        return True
    return False


def _descendants(root: int) -> list[int]:
    """Return pids whose parent chain reaches root (via /proc), including root."""
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(entry.name))
    out, stack = [], [root]
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(children.get(pid, []))
    return out


def stop_lead(session: str, pane_pid: int, grace: float = STOP_GRACE_SECONDS) -> list[int]:
    """Send /exit, wait, then kill the tmux session and every process below the pane. Return leftover pids."""
    pids = _descendants(pane_pid) if pane_pid else []
    if _session_alive(session):
        _tmux("send-keys", "-t", session, "Escape")
        _tmux("send-keys", "-t", session, "/exit", "Enter")
        end = time.monotonic() + grace
        while time.monotonic() < end and _session_alive(session):
            time.sleep(0.5)
        pids = sorted(set(pids) | set(_descendants(pane_pid) if pane_pid else []))
        _tmux("kill-session", "-t", session)
    for sig in (15, 9):
        alive = [p for p in pids if Path(f"/proc/{p}").exists()]
        for pid in alive:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if not alive:
            break
        time.sleep(1.0)
    return [p for p in pids if Path(f"/proc/{p}").exists()]


# ---------------------------------------------------------------------------
# Arm entry point
# ---------------------------------------------------------------------------

def run_claude_team(
    *,
    problem: str,
    spec_dir: Path,
    run_dir: Path,
    ledger: BudgetLedger,
    seed_dir: Path | None = None,
    qarena_dir: Path | None = None,
    lead_model: str = DEFAULT_LEAD_MODEL,
    lead_effort: str = DEFAULT_LEAD_EFFORT,
    mate_model: str = DEFAULT_MATE_MODEL,
    mate_effort: str = DEFAULT_MATE_EFFORT,
    team_size: int = 4,
    poll_seconds: float = 30.0,
    launcher: Callable[..., int] = launch_lead,
    usage_parser: Callable[[Path], dict[str, Any]] = parse_claude_transcripts,
    stopper: Callable[[str, int], list[int]] = stop_lead,
    prepare_home: Callable[..., None] = prepare_claude_home,
) -> dict[str, Any]:
    """Run one Claude Code agent-team trial until DONE, wall deadline, or token exhaustion."""
    if team_size < 1:
        raise ValueError("team_size must be at least 1")
    run_dir = Path(run_dir).resolve()
    summary_path = run_dir / "summary.json"
    previous = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    while True:
        if previous.get("rate_limited"):
            if ledger.is_exhausted():
                previous.update(rate_limited=False, retry_at=None, stop_reason="budget")
                _save_summary(summary_path, previous)
                return previous
            delay = previous.get("retry_at", 0) - time.time()
            if delay > 0:
                print(f"[claude-team] {run_dir.name} waits {delay:.0f} seconds for Claude.", flush=True)
                start = time.monotonic()
                time.sleep(delay)
                ledger.started += time.monotonic() - start
        previous = _run_attempt(
            problem=problem, spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, seed_dir=seed_dir,
            qarena_dir=qarena_dir, lead_model=lead_model, lead_effort=lead_effort, mate_model=mate_model,
            mate_effort=mate_effort, team_size=team_size, poll_seconds=poll_seconds,
            launcher=launcher, usage_parser=usage_parser, stopper=stopper, prepare_home=prepare_home,
        )
        _save_summary(summary_path, previous)
        if not previous["rate_limited"]:
            return previous


def _save_summary(path: Path, summary: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run_attempt(
    *, problem: str, spec_dir: Path, run_dir: Path, ledger: BudgetLedger, seed_dir: Path | None,
    qarena_dir: Path | None, lead_model: str, lead_effort: str, mate_model: str, mate_effort: str,
    team_size: int, poll_seconds: float, launcher: Callable[..., int],
    usage_parser: Callable[[Path], dict[str, Any]], stopper: Callable[[str, int], list[int]],
    prepare_home: Callable[..., None],
) -> dict[str, Any]:
    work_dir = run_dir / "work"
    helper_dir = run_dir / "host_helpers"
    claude_home = run_dir / "attempts" / uuid.uuid4().hex / "claude_home"
    work_dir.mkdir(parents=True, exist_ok=True)
    claude_home.mkdir(parents=True, exist_ok=True)
    install_submit_helper(helper_dir)
    projects_dir = claude_home / ".claude" / "projects"
    (work_dir / "DONE").unlink(missing_ok=True)

    live_tokens = [0]
    daemon = VerifierDaemon(
        problem=problem,
        spec_dir=spec_dir,
        ledger_path=run_dir / "ledger" / "submissions.jsonl",
        work_dirs=[work_dir],
        arm="claude_team",
        token_counter=lambda: ledger.total_tokens + live_tokens[0],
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
    problem_md = (Path(spec_dir) / "PROBLEM.md").read_text(encoding="utf-8") + seed_note

    if (run_dir / "summary.json").is_file():
        problem_md += "\nContinue from the files in /work. Read HANDOFF.md if it exists.\n"
        best_file = _artifact_file_for_record(run_dir, daemon.best) if daemon.best else None
        if best_file:
            extra_ro = {**(extra_ro or {}), best_file: "/best.json"}
            problem_md += "The best verified circuit from this trial is in /best.json.\n"

    wall = max(10.0, ledger.remaining_wall_seconds())
    deadline_epoch = int(time.time() + wall)
    margin = int(min(FINISH_MARGIN_SECONDS, wall * 0.2))
    prompt = LEAD_PROMPT.format(
        deadline_epoch=deadline_epoch, seconds=int(wall), margin=margin, team_size=team_size,
        roles="; ".join(ROLES[:team_size]), problem_md=problem_md,
    )
    (work_dir / "LEAD_PROMPT.md").write_text(prompt, encoding="utf-8")
    prepare_home(claude_home, mate_model=mate_model, mate_effort=mate_effort, work_dir=work_dir)

    session = f"{TMUX_SESSION_PREFIX}{uuid.uuid4().hex[:10]}"
    env = {
        "HOME": GUEST_HOME,
        "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "1",
        "CLAUDE_CODE_SUBAGENT_MODEL": mate_model,
        "DISABLE_AUTOUPDATER": "1",
        "TERM": "xterm-256color",
        "BENCH_WORK": "/work",
        "BENCH_SPEC": "/spec",
        "BENCH_ACTOR": "claude_team",
        "BENCH_SUBMIT": f"{sys.executable} /opt/bench/submit.py",
        "BENCH_DEADLINE_EPOCH": str(deadline_epoch),
        "BENCH_TIMEOUT_SECONDS": str(int(wall)),
        "PYTHONPATH": "/opt/bench",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    lead_cmd = [
        "claude", "--model", lead_model, "--effort", lead_effort,
        "--permission-mode", "bypassPermissions", "--dangerously-skip-permissions",
        "Read /work/LEAD_PROMPT.md completely and follow it exactly.",
    ]
    stop_reason = "wall"
    retry_at = None
    usage: dict[str, Any] = usage_parser(projects_dir)
    leftover: list[int] = []
    started = time.monotonic()
    daemon.start()
    pane_pid = 0
    try:
        pane_pid = launcher(
            session=session, lead_cmd=lead_cmd, work_dir=work_dir, spec_dir=Path(spec_dir), helper_dir=helper_dir,
            claude_home=claude_home, run_dir=run_dir, env=env, extra_ro_binds=extra_ro,
        )
        while True:
            time.sleep(poll_seconds)
            usage = usage_parser(projects_dir)
            live_tokens[0] = usage["input_tokens"] + usage["output_tokens"]
            _sync_credentials_back(claude_home)  # a token refresh in the jail reaches the host within one poll
            if (work_dir / "DONE").exists():
                stop_reason = "done"
                break
            if ledger.is_exhausted() or ledger.total_tokens + live_tokens[0] >= ledger.max_tokens:
                stop_reason = "budget"
                break
            if usage.get("rate_limited"):
                retry_at = _retry_at(usage.get("limit_message", ""))
                stop_reason = "rate_limited"
                break
            if launcher is launch_lead:
                if not _session_alive(session):
                    stop_reason = "lead_exited"
                    break
                pane = _capture_pane(session)
                if _RATE_LIMIT_RE.search(pane):
                    retry_at = _retry_at(pane)
                    stop_reason = "rate_limited"
                    break
                if time.monotonic() - started < 120:
                    _answer_dialogs(session)
    finally:
        try:
            leftover = stopper(session, pane_pid)
        finally:
            daemon.stop()
        usage = usage_parser(projects_dir)
        live_tokens[0] = 0
        _sync_credentials_back(claude_home)
        # The OAuth token must not stay in the artifacts directory after the trial.
        (claude_home / ".claude" / ".credentials.json").unlink(missing_ok=True)

    wall_used = time.monotonic() - started
    ledger.record(
        arm="claude_team", actor="claude_team_lead", role="team", model=f"{lead_model}+{mate_model}",
        input_tokens=usage["input_tokens"], cached_input_tokens=usage["cached_input_tokens"],
        output_tokens=usage["output_tokens"], wall_seconds=wall_used,
        subagent_spawns=usage["subagent_spawns"],
        extra={"tokens_by_model": usage["by_model"], "stop_reason": stop_reason},
    )
    teams = sorted(p.name for p in (claude_home / ".claude" / "teams").glob("*")) if (claude_home / ".claude" / "teams").is_dir() else []
    summary = {
        "arm": "claude_team",
        "problem": problem,
        "stop_reason": stop_reason,
        "rate_limited": stop_reason == "rate_limited",
        "retry_at": retry_at,
        "lead_model": lead_model, "lead_effort": lead_effort,
        "mate_model": mate_model, "mate_effort": mate_effort,
        "team_size": team_size,
        "teams": teams,
        "transcript_files": usage["files"],
        "leftover_pids": leftover,
        "tokens_by_model": usage["by_model"],
        "wall_seconds": round(wall_used, 3),
        "total_tokens": ledger.current_tokens(),
        "total_subagent_spawns": ledger.subagent_spawns,
        "submissions": len(daemon.records),
        "best": daemon.best,
    }
    return summary
