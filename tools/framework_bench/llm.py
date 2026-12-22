"""Model clients, Codex clean-room runner, and token-budget accounting.

Workers run Codex (`gpt-6.2-sol`, effort `max`) inside a bwrap mount namespace.
Orchestrators call Antigravity (`gemini-4-neon`, effort `xhigh`) through CLIProxy,
an external command backend, or a deterministic offline mock for tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from time import monotonic, sleep, time
from typing import Any, Callable
import urllib.error
import urllib.request

from qudits_on_qubits.evolution.codex_quota import backoff_delay, is_quota_error

from . import (
    DEFAULT_ORCHESTRATOR_EFFORT,
    DEFAULT_ORCHESTRATOR_MODEL,
    DEFAULT_PROXY_BASE,
    DEFAULT_WORKER_EFFORT,
    DEFAULT_WORKER_MODEL,
)
from .sandbox import bwrap_command

KILL_GRACE_SECONDS = 8.0
# A retry after an API limit needs this much wall time left on top of its wait.
RETRY_MARGIN_SECONDS = 60.0
SETTINGS_PATH = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "qoq-evolution" / "settings.json"


def _clean_key(value: str) -> str:
    value = value.strip().strip("'\"").strip()
    return value[len("bearer "):].strip() if value.lower().startswith("bearer ") else value


def resolve_proxy_settings() -> tuple[str, str]:
    """Read CLIProxy base URL and key from environment or saved qoq-evolution settings."""
    base = os.environ.get("QOQ_PROXY_BASE", "").strip()
    key = os.environ.get("QOQ_PROXY_KEY", "").strip()
    if SETTINGS_PATH.is_file():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                base = base or str(saved.get("proxy_base", "")).strip()
                key = key or str(saved.get("proxy_key", "")).strip()
        except (OSError, ValueError):
            pass
    return (base or DEFAULT_PROXY_BASE).rstrip("/"), _clean_key(key)


def check_antigravity_proxy(
    model: str = DEFAULT_ORCHESTRATOR_MODEL,
    *,
    extra_models: list[str] | None = None,
) -> dict[str, Any]:
    """Check whether CLIProxy answers and exposes the requested model list."""
    base, key = resolve_proxy_settings()
    if not key:
        return {"ok": False, "base": base, "reason": "QOQ_PROXY_KEY is missing", "models_count": 0, "has_model": False}
    req = urllib.request.Request(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read(1_000_000).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return {"ok": False, "base": base, "reason": f"CLIProxy unreachable: {exc}", "models_count": 0, "has_model": False}
    ids = [item.get("id", "") for item in (data.get("data") or []) if isinstance(item, dict)]
    required = [model, *(extra_models or [])]
    missing = [m for m in required if m not in ids]
    has_model = model in ids
    ok = not missing
    return {
        "ok": ok,
        "base": base,
        "models_count": len(ids),
        "has_model": has_model,
        "missing_models": missing,
        "matching_models": [m for m in ids if any(t in m for t in ("neon", "gemini-4", "sol", "astra"))][:16],
        "reason": "" if ok else f"Model(s) {missing!r} not listed by CLIProxy.",
    }


class BudgetLedger:
    """Thread-safe append-only token and behavioral telemetry ledger."""

    def __init__(
        self,
        path: Path,
        *,
        max_tokens: int,
        max_wall_seconds: float,
        resume: bool = False,
        quota_guard: CodexQuotaGuard | None = None,
    ) -> None:
        self.path = Path(path)
        self.max_tokens = int(max_tokens)
        self.max_wall_seconds = float(max_wall_seconds)
        self.quota_guard = quota_guard
        self.started = monotonic()
        self._lock = threading.Lock()
        self.total_tokens = 0
        self.by_role: dict[str, int] = {}
        self.subagent_spawns = 0
        self.completed_actors: set[str] = set()
        self.rate_limited_actors: set[str] = set()
        self._active_sessions: set[Path] = set()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume and self.path.is_file():
            max_wall = 0.0
            for raw in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    row = json.loads(raw)
                except ValueError:
                    continue
                tok = int(row.get("total_tokens", 0))
                role = str(row.get("role", ""))
                self.total_tokens += tok
                self.by_role[role] = self.by_role.get(role, 0) + tok
                self.subagent_spawns += int(row.get("subagent_spawns", 0))
                self._note_row(row)
                max_wall = max(max_wall, float(row.get("wall_seconds", 0.0)))
            # Keep wall_seconds monotonic if an interrupted run wrote submissions after the last usage row.
            subs_path = self.path.parent / "submissions.jsonl"
            if subs_path.is_file():
                for raw in subs_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        sub_row = json.loads(raw)
                    except ValueError:
                        continue
                    max_wall = max(max_wall, float(sub_row.get("wall_seconds", 0.0)))
            self.started = monotonic() - max_wall

    def _note_row(self, row: dict[str, Any]) -> None:
        """Update the actor sets from one row. A failed session is not completed, so a resume repeats it."""
        actor = row.get("actor")
        if not actor:
            return
        actor = str(actor)
        code = row.get("exit_code")
        if row.get("timed_out") or code in (None, 0):
            self.completed_actors.add(actor)
        if row.get("rate_limited"):
            self.rate_limited_actors.add(actor)
        else:
            self.rate_limited_actors.discard(actor)

    def register_sessions_dir(self, sessions_dir: Path) -> None:
        """Track an active worker sessions directory for live token accounting."""
        with self._lock:
            self._active_sessions.add(Path(sessions_dir))

    def unregister_sessions_dir(self, sessions_dir: Path) -> None:
        """Stop tracking a worker sessions directory."""
        with self._lock:
            self._active_sessions.discard(Path(sessions_dir))

    def record(
        self,
        *,
        arm: str,
        actor: str,
        role: str,
        model: str,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int = 0,
        wall_seconds: float = 0.0,
        subagent_spawns: int = 0,
        extra: dict[str, Any] | None = None,
        unregister_sessions_dir: Path | None = None,
    ) -> dict[str, Any]:
        total = max(0, int(input_tokens)) + max(0, int(output_tokens))
        entry = {
            "wall_seconds": round(monotonic() - self.started, 3),
            "call_seconds": round(float(wall_seconds), 3),
            "arm": arm,
            "actor": actor,
            "role": role,
            "model": model,
            "input_tokens": int(input_tokens),
            "cached_input_tokens": int(cached_input_tokens),
            "output_tokens": int(output_tokens),
            "reasoning_tokens": int(reasoning_tokens),
            "total_tokens": total,
            "subagent_spawns": int(subagent_spawns),
            **(extra or {}),
        }
        with self._lock:
            if unregister_sessions_dir is not None:
                self._active_sessions.discard(Path(unregister_sessions_dir))
            self.total_tokens += total
            self.by_role[role] = self.by_role.get(role, 0) + total
            self.subagent_spawns += int(subagent_spawns)
            self._note_row(entry)
            entry["cumulative_tokens"] = self.total_tokens
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def current_tokens(self) -> int:
        with self._lock:
            live = 0
            for sess_dir in self._active_sessions:
                rollout = parse_codex_rollouts(sess_dir)
                live += rollout["main"]["input_tokens"] + rollout["main"]["output_tokens"]
                live += rollout["subagent"]["input_tokens"] + rollout["subagent"]["output_tokens"]
            return self.total_tokens + live

    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.current_tokens())

    def remaining_wall_seconds(self) -> float:
        return max(0.0, self.max_wall_seconds - (monotonic() - self.started))

    def is_exhausted(self) -> bool:
        if self.quota_guard is not None and not self.quota_guard.check_can_launch():
            return True
        return self.current_tokens() >= self.max_tokens or self.remaining_wall_seconds() <= 0.0


# ---------------------------------------------------------------------------
# Codex weekly quota guard and orchestrator ping-pong failover
# ---------------------------------------------------------------------------

_HMS_RE = re.compile(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m(?:in)?)?\s*(?:(\d+)\s*s(?:ec)?)?", re.IGNORECASE)
_IN_TIME_RE = re.compile(
    r"(?:resets?\s+in|retry\s+after|try\s+again\s+in|wait\s+)\s*([0-9]+\s*[hms][0-9hms\s]*|[0-9]+(?:\.[0-9]+)?\s*(?:hours?|hrs?|minutes?|mins?|seconds?|secs?))",
    re.IGNORECASE,
)


def _parse_retry_after_seconds(text: str, header_value: str | None = None) -> float | None:
    """Parse a retry or reset delay in seconds from an HTTP header or error text."""
    if header_value:
        try:
            val = float(header_value.strip())
            if val > 0:
                return val
        except ValueError:
            pass
    m = _IN_TIME_RE.search(text or "")
    if not m:
        return None
    frag = m.group(1).strip().lower()
    unit_m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)$", frag)
    if unit_m:
        qty = float(unit_m.group(1))
        unit = unit_m.group(2)
        if unit.startswith("h"):
            return qty * 3600.0
        if unit.startswith("m"):
            return qty * 60.0
        return qty
    hms = _HMS_RE.fullmatch(frag)
    if hms and any(hms.groups()):
        h = int(hms.group(1) or 0)
        mins = int(hms.group(2) or 0)
        secs = int(hms.group(3) or 0)
        total = h * 3600 + mins * 60 + secs
        return float(total) if total > 0 else None
    return None


class _QuotaLimitError(RuntimeError):
    """Raised when one orchestrator endpoint hits a quota, rate, or auth-cooldown limit."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def discover_codex_auth_files(explicit: Path | None = None) -> list[Path]:
    """Locate active Codex auth JSON files (CLIProxy ~/.cli-proxy-api/codex-*.json or ~/.codex/auth.json)."""
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        return [p] if p.is_file() else []
    found: list[Path] = []
    proxy_dir = Path.home() / ".cli-proxy-api"
    if proxy_dir.is_dir():
        found.extend(sorted(proxy_dir.glob("codex-*.json")))
    codex_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    auth_json = codex_home / "auth.json"
    if auth_json.is_file() and auth_json not in found:
        found.append(auth_json)
    return found


def _read_single_codex_quota(auth_file: Path) -> dict[str, Any] | None:
    """Read quota windows from either a CLIProxy codex auth file or ~/.codex/auth.json."""
    from qudits_on_qubits.evolution.codex_quota import _NoRedirect, _window, read_codex_quota

    direct = read_codex_quota(auth_file)
    if direct:
        return direct
    # Support standard Codex CLI ~/.codex/auth.json nested under {"tokens": {"access_token", "account_id"}}.
    try:
        raw = Path(auth_file).read_bytes()[:65537]
        if len(raw) > 65536:
            return None
        data = json.loads(raw)
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(tokens, dict):
            return None
        token, account = tokens.get("access_token"), tokens.get("account_id")
        if not isinstance(token, str) or not token or not isinstance(account, str) or not account:
            return None
        req = urllib.request.Request(
            "https://chatgpt.com/backend-api/wham/usage",
            headers={"Authorization": "Bearer " + token, "ChatGPT-Account-Id": account},
        )
        with urllib.request.build_opener(_NoRedirect()).open(req, timeout=5) as resp:
            if resp.status != 200:
                return None
            payload = json.loads(resp.read(65537))
        limits = payload.get("rate_limit") if isinstance(payload, dict) else None
        if not isinstance(limits, dict):
            return None
        windows = {name: _window(limits[name]) for name in ("primary_window", "secondary_window")
                   if limits.get(name) is not None}
        return windows or None
    except Exception:
        return None


def extract_codex_quota_summary(windows: dict[str, Any]) -> dict[str, Any]:
    """Identify the weekly window (>= 24h) and optional short burst window from Codex quota windows."""
    items = [(name, win) for name, win in windows.items() if isinstance(win, dict) and "remaining_percent" in win]
    if not items:
        return {}
    weekly_cands = [item for item in items if (item[1].get("limit_window_seconds") or 0) >= 86400]
    if weekly_cands:
        weekly_name, weekly = max(weekly_cands, key=lambda pair: pair[1].get("limit_window_seconds") or 0)
    elif "secondary_window" in windows:
        weekly_name, weekly = "secondary_window", windows["secondary_window"]
    else:
        weekly_name, weekly = items[0]
    short_cands = [item for item in items if item[0] != weekly_name and (item[1].get("limit_window_seconds") or 0) < 86400]
    short_win = short_cands[0][1] if short_cands else None
    return {
        "weekly_window": weekly_name,
        "weekly_used_percent": float(weekly["used_percent"]),
        "weekly_remaining_percent": float(weekly["remaining_percent"]),
        "weekly_limit_seconds": weekly.get("limit_window_seconds"),
        "weekly_reset_after_seconds": weekly.get("reset_after_seconds"),
        "short_remaining_percent": float(short_win["remaining_percent"]) if short_win else None,
        "short_reset_after_seconds": short_win.get("reset_after_seconds") if short_win else None,
    }


def read_codex_weekly_status(
    auth_files: list[Path] | None = None,
    *,
    reader: Callable[[Path], dict[str, Any] | None] | None = None,
) -> dict[str, Any] | None:
    """Return the highest-remaining weekly Codex quota summary across discovered auth files."""
    files = auth_files if auth_files is not None else discover_codex_auth_files()
    fn = reader or _read_single_codex_quota
    best: dict[str, Any] | None = None
    for path in files:
        windows = fn(path)
        if not windows:
            continue
        summary = extract_codex_quota_summary(windows)
        if not summary:
            continue
        summary["auth_file"] = path.name
        if best is None or summary["weekly_remaining_percent"] > best["weekly_remaining_percent"]:
            best = summary
    return best


class CodexQuotaGuard:
    """Stop launching new Codex worker sessions once weekly remaining quota reaches reserve floor."""

    def __init__(
        self,
        *,
        min_weekly_remaining_percent: float = 20.0,
        auth_files: list[Path] | None = None,
        wait_on_short_limit: bool = True,
        max_short_wait_seconds: float = 18_000.0,
        cache_seconds: float = 30.0,
        sleep_fn: Callable[[float], None] = sleep,
        quota_reader: Callable[[], dict[str, Any] | None] | None = None,
    ) -> None:
        self.min_weekly_remaining_percent = float(min_weekly_remaining_percent)
        self.auth_files = auth_files if auth_files is not None else discover_codex_auth_files()
        self.wait_on_short_limit = bool(wait_on_short_limit)
        self.max_short_wait_seconds = float(max_short_wait_seconds)
        self.cache_seconds = float(cache_seconds)
        self.sleep_fn = sleep_fn
        self.quota_reader = quota_reader or (lambda: read_codex_weekly_status(self.auth_files))
        self._lock = threading.Lock()
        self._last_checked = 0.0
        self._last_status: dict[str, Any] | None = None
        self.stop_triggered = False

    def current_status(self, *, force: bool = False) -> dict[str, Any] | None:
        now = monotonic()
        with self._lock:
            if not force and self._last_status is not None and (now - self._last_checked) < self.cache_seconds:
                return dict(self._last_status)
        status = self.quota_reader()
        with self._lock:
            self._last_checked = monotonic()
            if status is not None:
                self._last_status = dict(status)
            return dict(self._last_status) if self._last_status is not None else None

    def check_can_launch(self, *, force: bool = False) -> bool:
        """Return True if weekly quota stays strictly above reserve; wait if only a short window is full.

        A reserve of 0 or less skips only the weekly check.
        """
        reserve_on = self.min_weekly_remaining_percent > 0.0
        if reserve_on and self.stop_triggered:
            return False
        status = self.current_status(force=force)
        if status is None:
            return True
        weekly_rem = float(status["weekly_remaining_percent"])
        if reserve_on and weekly_rem <= self.min_weekly_remaining_percent:
            with self._lock:
                if not self.stop_triggered:
                    self.stop_triggered = True
                    print(
                        f"[quota-stop] Codex weekly remaining={weekly_rem:.1f}% <= reserve "
                        f"{self.min_weekly_remaining_percent:.1f}% ({status.get('auth_file', 'codex')}); "
                        "stopping new worker sessions cleanly. Resume later with --resume.",
                        flush=True,
                    )
            return False
        short_rem = status.get("short_remaining_percent")
        if short_rem is not None and float(short_rem) <= 1.0 and self.wait_on_short_limit:
            wait_sec = float(status.get("short_reset_after_seconds") or 300.0)
            wait_sec = max(10.0, min(wait_sec + 5.0, self.max_short_wait_seconds))
            print(
                f"[quota-wait] Codex short window exhausted (weekly remaining={weekly_rem:.1f}%); "
                f"sleeping {int(wait_sec)}s until reset.",
                flush=True,
            )
            self.sleep_fn(wait_sec)
            return self.check_can_launch(force=True)
        return True


def make_codex_quota_guard(
    worker_backend: str, min_weekly_remaining: float, auth_file: Path | None = None
) -> CodexQuotaGuard | None:
    """Return one guard for a whole command, or None for the mock backend. A reserve of 0 still waits on the short window."""
    if worker_backend == "mock":
        return None
    guard = CodexQuotaGuard(
        min_weekly_remaining_percent=min_weekly_remaining,
        auth_files=discover_codex_auth_files(auth_file),
    )
    if min_weekly_remaining > 0.0:
        info = guard.current_status(force=True)
        if info:
            print(
                f"[quota] Codex weekly remaining={info['weekly_remaining_percent']:.1f}% "
                f"(reserve={min_weekly_remaining:.1f}%, source={info.get('auth_file')})",
                flush=True,
            )
    return guard


@dataclass(frozen=True)
class OrchestratorEndpoint:
    """One orchestrator model endpoint in a ping-pong failover chain."""

    backend: str
    model: str
    effort: str = "high"

    def label(self) -> str:
        return f"{self.backend}:{self.model}:{self.effort}"


def parse_orchestrator_endpoint(spec: str, *, default_backend: str = "cliproxy", default_effort: str = "xhigh") -> OrchestratorEndpoint:
    """Parse '<backend>:<model>[:<effort>]' or '<model>[:<effort>]' into an OrchestratorEndpoint."""
    parts = [p.strip() for p in spec.split(":") if p.strip()]
    known_backends = {"cliproxy", "claude_cli", "cmd", "mock"}
    if not parts:
        raise ValueError("Empty orchestrator endpoint specification")
    if parts[0] in known_backends:
        if len(parts) < 2:
            raise ValueError(f"Missing model in orchestrator endpoint: {spec!r}")
        return OrchestratorEndpoint(parts[0], parts[1], parts[2] if len(parts) >= 3 else default_effort)
    return OrchestratorEndpoint(default_backend, parts[0], parts[1] if len(parts) >= 2 else default_effort)


class OrchestratorFailoverState:
    """Thread-safe shared ping-pong state and cooldown table across parallel orchestrator instances."""

    def __init__(self, *, active_idx: int = 0) -> None:
        self.lock = threading.Lock()
        self.active_idx = int(active_idx)
        self.cooldown_until: dict[str, float] = {}


class OrchestratorClient:
    """Orchestrator client with ping-pong failover (e.g. Neon <-> Opus 5.5 xhigh) and wait-on-limit."""

    def __init__(
        self,
        *,
        ledger: BudgetLedger,
        arm: str,
        backend: str = "cliproxy",
        model: str = DEFAULT_ORCHESTRATOR_MODEL,
        effort: str = DEFAULT_ORCHESTRATOR_EFFORT,
        proxy_base: str | None = None,
        proxy_key: str | None = None,
        cmd_template: str | None = None,
        claude_binary: str = "claude",
        fallbacks: list[OrchestratorEndpoint] | None = None,
        wait_on_limit: bool = True,
        default_cooldown_seconds: float = 300.0,
        max_wait_seconds: float = 18_000.0,
        failover_state: OrchestratorFailoverState | None = None,
        sleep_fn: Callable[[float], None] = sleep,
        mock_handler: Callable[[str, str], str] | None = None,
    ) -> None:
        self.ledger = ledger
        self.arm = arm
        self.backend = backend
        self.model = model
        self.effort = effort
        default_base, default_key = resolve_proxy_settings()
        self.proxy_base = (proxy_base or default_base).rstrip("/")
        self.proxy_key = _clean_key(proxy_key or default_key)
        self.cmd_template = cmd_template
        self.claude_binary = claude_binary
        self.endpoints: list[OrchestratorEndpoint] = [
            OrchestratorEndpoint(backend, model, effort),
            *(fallbacks or []),
        ]
        self.wait_on_limit = bool(wait_on_limit)
        self.default_cooldown_seconds = float(default_cooldown_seconds)
        self.max_wait_seconds = float(max_wait_seconds)
        self.failover_state = failover_state or OrchestratorFailoverState()
        self.sleep_fn = sleep_fn
        self.mock_handler = mock_handler
        self._trace_lock = threading.Lock()
        self.trace_path = self.ledger.path.parent / "orchestrator_calls.jsonl"

    def _log_call(
        self,
        *,
        actor: str,
        backend: str,
        model: str,
        effort: str,
        system: str,
        prompt: str,
        response: str,
        reasoning_content: str,
        wall_seconds: float,
        usage: dict[str, Any],
    ) -> None:
        entry = {
            "wall_seconds": round(monotonic() - self.ledger.started, 3),
            "call_seconds": round(float(wall_seconds), 3),
            "arm": self.arm,
            "actor": actor,
            "backend": backend,
            "model": model,
            "effort": effort,
            "system": system,
            "prompt": prompt,
            "response": response,
            "reasoning_content": reasoning_content,
            "usage": usage,
        }
        with self._trace_lock:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")

    def _invoke_endpoint(
        self,
        ep: OrchestratorEndpoint,
        system: str,
        prompt: str,
        *,
        max_tokens: int,
    ) -> tuple[str, str, int, int, int, int, dict[str, Any]]:
        """Invoke one orchestrator endpoint. Return (text, reasoning, in, cached, out, reason_tok, raw_usage)."""
        if ep.backend == "mock":
            text = self.mock_handler(system, prompt) if self.mock_handler else "Mock orchestrator reply."
            in_tok = max(1, (len(system) + len(prompt)) // 4)
            out_tok = max(1, len(text) // 4)
            return text, "", in_tok, 0, out_tok, 0, {"input_tokens": in_tok, "output_tokens": out_tok}

        if ep.backend == "cmd":
            if not self.cmd_template:
                raise ValueError("orchestrator backend 'cmd' requires --orchestrator-cmd")
            argv = shlex.split(self.cmd_template)
            combined = f"SYSTEM:\n{system}\n\nUSER:\n{prompt}\n"
            proc = subprocess.run(argv, input=combined, text=True, capture_output=True, timeout=600)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout)[:400]
                if is_quota_error(err):
                    raise _QuotaLimitError(err, retry_after=_parse_retry_after_seconds(err))
                raise RuntimeError(f"Orchestrator command failed ({proc.returncode}): {err}")
            text = proc.stdout.strip()
            in_tok = max(1, len(combined) // 4)
            out_tok = max(1, len(text) // 4)
            return text, "", in_tok, 0, out_tok, 0, {"input_tokens": in_tok, "output_tokens": out_tok}

        if ep.backend == "claude_cli":
            resolved = shutil.which(self.claude_binary)
            if not resolved:
                raise _QuotaLimitError(f"Claude CLI binary not found: {self.claude_binary}")
            argv = [
                resolved, "-p",
                "--model", ep.model,
                "--tools", "",
                "--setting-sources", "",
                "--no-session-persistence",
                "--system-prompt", system,
                "--output-format", "json",
            ]
            if ep.effort and ep.effort != "default":
                argv += ["--effort", ep.effort]
            proc = subprocess.run(argv, input=prompt, text=True, capture_output=True, timeout=900)
            raw_out = (proc.stdout or "").strip()
            raw_err = (proc.stderr or "").strip()
            data: dict[str, Any] = {}
            if raw_out.startswith("{"):
                try:
                    data = json.loads(raw_out)
                except ValueError:
                    data = {}
            api_status = data.get("api_error_status")
            is_err = bool(data.get("is_error")) or proc.returncode != 0
            if is_err:
                detail = str(data.get("result") or raw_err or raw_out)[:500]
                if is_quota_error(detail, int(api_status) if isinstance(api_status, int) else None):
                    raise _QuotaLimitError(
                        f"Claude CLI limit ({ep.model}): {detail}",
                        retry_after=_parse_retry_after_seconds(detail),
                    )
                raise RuntimeError(f"Claude CLI orchestrator failed ({proc.returncode}): {detail}")
            content = str(data.get("result") or raw_out)
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            in_tok = (
                int(usage.get("input_tokens") or 0)
                + int(usage.get("cache_creation_input_tokens") or 0)
                + int(usage.get("cache_read_input_tokens") or 0)
            )
            cached_tok = int(usage.get("cache_read_input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            out_det = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
            reason_tok = int(out_det.get("thinking_tokens") or 0)
            return content, "", in_tok, cached_tok, out_tok, reason_tok, usage

        if ep.backend != "cliproxy":
            raise ValueError(f"Unsupported orchestrator backend: {ep.backend}")
        if not self.proxy_key:
            raise RuntimeError("Missing CLIProxy key. Set QOQ_PROXY_KEY or run qoq-evolution settings.")

        body: dict[str, Any] = {
            "model": ep.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
        }
        if ep.effort and ep.effort != "default":
            body["reasoning_effort"] = ep.effort

        req = urllib.request.Request(
            f"{self.proxy_base}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.proxy_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read(1000).decode("utf-8", errors="replace")
            retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
            if is_quota_error(err_body, exc.code):
                raise _QuotaLimitError(
                    f"CLIProxy HTTP {exc.code} ({ep.model}): {err_body[:300]}",
                    retry_after=_parse_retry_after_seconds(err_body, retry_hdr),
                ) from exc
            raise RuntimeError(f"CLIProxy orchestrator HTTP {exc.code} ({ep.model}): {err_body[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            err_str = str(exc)
            if is_quota_error(err_str):
                raise _QuotaLimitError(err_str, retry_after=_parse_retry_after_seconds(err_str)) from exc
            raise RuntimeError(f"CLIProxy orchestrator call failed ({ep.model}): {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"CLIProxy returned no choices ({ep.model})")
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        reasoning_content = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        reason_tok = int(details.get("reasoning_tokens") or 0)
        p_details = usage.get("prompt_tokens_details") or {}
        cached_tok = int(p_details.get("cached_tokens") or 0)
        return content, reasoning_content, in_tok, cached_tok, out_tok, reason_tok, usage

    def _pick_ready_endpoint(self) -> tuple[int, float]:
        """Return (endpoint_idx, wait_seconds) respecting active ping-pong index and cooldowns."""
        now = monotonic()
        n = len(self.endpoints)
        with self.failover_state.lock:
            start = self.failover_state.active_idx % n
            for offset in range(n):
                idx = (start + offset) % n
                until = self.failover_state.cooldown_until.get(self.endpoints[idx].label(), 0.0)
                if now >= until:
                    self.failover_state.active_idx = idx
                    return idx, 0.0
            # All endpoints are cooling down: choose the one waking soonest.
            best_idx = min(
                range(n),
                key=lambda i: self.failover_state.cooldown_until.get(self.endpoints[i].label(), 0.0),
            )
            wait_sec = max(1.0, self.failover_state.cooldown_until.get(self.endpoints[best_idx].label(), now) - now)
            return best_idx, wait_sec

    def ask(self, system: str, prompt: str, *, actor: str = "orchestrator", max_tokens: int = 65536) -> str:
        """Send one orchestrator request with ping-pong failover and wait-on-limit."""
        n = len(self.endpoints)
        while True:
            idx, wait_sec = self._pick_ready_endpoint()
            if wait_sec > 0:
                if not self.wait_on_limit:
                    raise RuntimeError("All orchestrator endpoints are rate-limited and wait_on_limit=False")
                capped = min(wait_sec, self.max_wait_seconds)
                print(
                    f"[orch-wait] All orchestrators rate-limited; sleeping {int(capped)}s until "
                    f"{self.endpoints[idx].label()} resets.",
                    flush=True,
                )
                self.sleep_fn(capped)
                with self.failover_state.lock:
                    self.failover_state.active_idx = idx
                continue

            ep = self.endpoints[idx]
            started = monotonic()
            try:
                content, reasoning, in_tok, cached_tok, out_tok, reason_tok, usage = self._invoke_endpoint(
                    ep, system, prompt, max_tokens=max_tokens,
                )
            except _QuotaLimitError as exc:
                cooldown = exc.retry_after if (exc.retry_after and exc.retry_after > 0) else self.default_cooldown_seconds
                cooldown = max(5.0, min(cooldown, self.max_wait_seconds))
                with self.failover_state.lock:
                    self.failover_state.cooldown_until[ep.label()] = monotonic() + cooldown
                    next_idx = (idx + 1) % n
                    self.failover_state.active_idx = next_idx
                if n > 1:
                    print(
                        f"[orch-failover] {ep.label()} hit limit (cooldown {int(cooldown)}s); "
                        f"switching to {self.endpoints[next_idx].label()}.",
                        flush=True,
                    )
                elif not self.wait_on_limit:
                    raise RuntimeError(str(exc)) from exc
                continue

            elapsed = monotonic() - started
            model_tag = f"{ep.backend}:{ep.model}" if ep.backend in ("mock", "cmd") else ep.model
            self.ledger.record(
                arm=self.arm, actor=actor, role="orchestrator", model=model_tag,
                input_tokens=in_tok, cached_input_tokens=cached_tok, output_tokens=out_tok,
                reasoning_tokens=reason_tok, wall_seconds=elapsed,
            )
            self._log_call(
                actor=actor, backend=ep.backend, model=ep.model, effort=ep.effort,
                system=system, prompt=prompt, response=content, reasoning_content=reasoning,
                wall_seconds=elapsed, usage=usage,
            )
            return content


@dataclass
class WorkerResult:
    """Outcome and telemetry from one worker agent session."""

    actor: str
    exit_code: int
    timed_out: bool
    rate_limited: bool
    wall_seconds: float
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    subagent_spawns: int = 0
    subagent_threads: list[str] = field(default_factory=list)
    last_message: str = ""
    events_path: Path | None = None


def parse_codex_jsonl(path: Path) -> dict[str, Any]:
    """Extract token usage, subagent spawns, and rate limits from a Codex JSONL log."""
    in_tok = cached_tok = out_tok = reason_tok = 0
    subagent_spawns = 0
    subagent_threads: set[str] = set()
    rate_limited = False
    if not path.is_file():
        return {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                "subagent_spawns": 0, "subagent_threads": [], "rate_limited": False}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw_line = raw_line.strip()
        if not raw_line.startswith("{"):
            continue
        try:
            ev = json.loads(raw_line)
        except ValueError:
            continue
        ev_type = str(ev.get("type") or "")
        usage = ev.get("usage")
        if isinstance(usage, dict):
            in_tok += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            cached_tok += int(usage.get("cached_input_tokens") or 0)
            out_tok += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            reason_tok += int(usage.get("reasoning_tokens") or usage.get("reasoning_output_tokens") or 0)
        # Detect native multi-agent spawns across Codex CLI schema variants.
        item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
        item_type = str(item.get("type") or ev_type)
        tool_name = str(item.get("name") or ev.get("name") or "")
        if ("collab" in item_type or "subagent" in item_type or tool_name in ("spawn_agent", "agent")):
            subagent_spawns += 1
            tid = item.get("thread_id") or item.get("agent_id") or ev.get("thread_id")
            if isinstance(tid, str) and tid:
                subagent_threads.add(tid)
        err_text = json.dumps(ev.get("error") or "")
        if "rate_limit" in err_text.lower() or "usagelimitexceeded" in err_text.lower():
            rate_limited = True
        # A plain "error" event (for example "Reconnecting... 2/5") is transient, so only a failed turn counts.
        if ev_type == "turn.failed" and is_quota_error(err_text):
            rate_limited = True
    return {
        "input_tokens": in_tok,
        "cached_input_tokens": cached_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reason_tok,
        "subagent_spawns": subagent_spawns,
        "subagent_threads": sorted(subagent_threads),
        "rate_limited": rate_limited,
    }


def parse_codex_rollouts(sessions_dir: Path) -> dict[str, Any]:
    """Read cumulative token_count telemetry from persisted Codex rollout files."""
    main = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    sub = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    subagent_threads: set[str] = set()
    rate_limited = False
    rollout_files = 0
    if not sessions_dir.is_dir():
        return {"main": main, "subagent": sub, "subagent_threads": [], "rollout_files": 0, "rate_limited": False}
    try:
        paths = sorted(sessions_dir.rglob("*.jsonl"))
    except OSError:
        paths = []
    for path in paths:
        rollout_files += 1
        is_subagent = False
        session_id = ""
        last_usage: dict[str, Any] | None = None
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            raw_line = raw_line.strip()
            if not raw_line.startswith("{"):
                continue
            try:
                ev = json.loads(raw_line)
            except ValueError:
                continue
            ev_type = ev.get("type")
            payload = ev.get("payload")
            if not isinstance(payload, dict):
                continue
            if ev_type == "session_meta":
                # Keep the first session_meta id because child rollouts repeat parent session_meta later.
                if not session_id:
                    session_id = str(payload.get("id") or payload.get("session_id") or "")
                source = payload.get("source")
                if (isinstance(source, dict) and "subagent" in source) or (
                    isinstance(source, str) and "subagent" in source.lower()
                ):
                    is_subagent = True
            elif ev_type == "event_msg":
                ptype = payload.get("type")
                if ptype == "token_count":
                    info = payload.get("info")
                    if isinstance(info, dict) and isinstance(info.get("total_token_usage"), dict):
                        last_usage = info["total_token_usage"]
                elif ptype == "error":
                    err_text = json.dumps(payload).lower()
                    if "rate_limit" in err_text or "usagelimitexceeded" in err_text:
                        rate_limited = True
        if is_subagent:
            subagent_threads.add(session_id or path.stem)
        if last_usage is not None:
            bucket = sub if is_subagent else main
            bucket["input_tokens"] += int(last_usage.get("input_tokens") or 0)
            bucket["cached_input_tokens"] += int(last_usage.get("cached_input_tokens") or 0)
            bucket["output_tokens"] += int(last_usage.get("output_tokens") or 0)
            bucket["reasoning_tokens"] += int(
                last_usage.get("reasoning_output_tokens") or last_usage.get("reasoning_tokens") or 0
            )
    return {
        "main": main,
        "subagent": sub,
        "subagent_threads": sorted(subagent_threads),
        "rollout_files": rollout_files,
        "rate_limited": rate_limited,
    }


def merge_codex_telemetry(events: dict[str, Any], rollouts: dict[str, Any]) -> dict[str, Any]:
    """Merge stdout events and rollout telemetry without double-counting the main thread."""
    merged: dict[str, Any] = {}
    for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"):
        merged[key] = max(int(events.get(key, 0)), int(rollouts["main"].get(key, 0))) + int(rollouts["subagent"].get(key, 0))
    sub_threads = sorted(set(events.get("subagent_threads") or []) | set(rollouts.get("subagent_threads") or []))
    merged["subagent_threads"] = sub_threads
    merged["subagent_spawns"] = max(int(events.get("subagent_spawns", 0)), len(rollouts.get("subagent_threads") or []))
    merged["rate_limited"] = bool(events.get("rate_limited") or rollouts.get("rate_limited"))
    return merged


class CodexWorker:
    """Run Codex workers inside a clean-room bwrap mount namespace (direct or via CLIProxy)."""

    def __init__(
        self,
        *,
        ledger: BudgetLedger,
        arm: str,
        backend: str = "codex",
        model: str = DEFAULT_WORKER_MODEL,
        effort: str = DEFAULT_WORKER_EFFORT,
        allow_subagents: bool = True,
        codex_binary: str = "codex",
        proxy_base: str | None = None,
        proxy_key: str | None = None,
        proxy_wire_api: str = "responses",
        python_exe: Path | None = None,
        mock_runner: Callable[[Path, Path, str, str], WorkerResult] | None = None,
        sleep_fn: Callable[[float], None] = sleep,
    ) -> None:
        self.sleep_fn = sleep_fn
        self.ledger = ledger
        self.arm = arm
        self.backend = backend
        self.model = model
        self.effort = effort
        self.allow_subagents = allow_subagents
        self.codex_binary = codex_binary
        default_base, default_key = resolve_proxy_settings()
        self.proxy_base = (proxy_base or default_base).rstrip("/")
        self.proxy_key = _clean_key(proxy_key or default_key)
        self.proxy_wire_api = proxy_wire_api
        self.python_exe = Path(python_exe or sys.executable)
        self.mock_runner = mock_runner

    def _prepare_ephemeral_codex_home(self, directory: Path) -> Path:
        """Create an isolated CODEX_HOME with zero saved history."""
        ephemeral = directory / "codex_home"
        ephemeral.mkdir(parents=True, exist_ok=True)
        if self.backend == "codex":
            host_codex = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
            auth = host_codex / "auth.json"
            if auth.is_file():
                shutil.copy2(auth, ephemeral / "auth.json")
                os.chmod(ephemeral / "auth.json", 0o600)
        return ephemeral

    def _build_codex_command(
        self,
        *,
        guest_codex: str,
        guest_env_table: dict[str, str],
    ) -> tuple[list[str], dict[str, str]]:
        """Build Codex CLI arguments and outer process env (direct or CLIProxy)."""
        table_toml = "{" + ", ".join(f"{k} = {json.dumps(v)}" for k, v in guest_env_table.items()) + "}"
        # Omit --ephemeral so Codex persists rollout token_count events inside our isolated temp CODEX_HOME.
        codex_argv = [
            guest_codex, "exec", "--json", "--skip-git-repo-check",
            "--ignore-user-config", "--ignore-rules",
            "-C", "/work", "-s", "workspace-write",
            "-m", self.model,
            "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
            "-c", "sandbox_workspace_write.network_access=false",
            "-c", f"features.multi_agent={'true' if self.allow_subagents else 'false'}",
            "-c", f"shell_environment_policy.set={table_toml}",
        ]
        outer_env = {
            "HOME": "/tmp",
            "CODEX_HOME": "/codex_home",
            "PATH": f"/opt/codex:/opt/bench:{self.python_exe.parent}:/usr/local/bin:/usr/bin:/bin",
            **guest_env_table,
        }
        if self.backend == "codex_cliproxy":
            if not self.proxy_key:
                raise RuntimeError("Missing CLIProxy key for codex_cliproxy. Set QOQ_PROXY_KEY or save qoq-evolution settings.")
            if not self.proxy_base.startswith(("http://", "https://")):
                raise ValueError(f"Invalid CLIProxy base URL: {self.proxy_base!r}")
            # Keep QOQ_PROXY_KEY out of guest shell tool invocations while giving Codex HTTP auth to CLIProxy.
            codex_argv += [
                "-c", 'model_provider="cliproxy"',
                "-c", 'model_providers.cliproxy.name="CLIProxy"',
                "-c", f"model_providers.cliproxy.base_url={json.dumps(self.proxy_base)}",
                "-c", 'model_providers.cliproxy.env_key="QOQ_PROXY_KEY"',
                "-c", f"model_providers.cliproxy.wire_api={json.dumps(self.proxy_wire_api)}",
                "-c", 'shell_environment_policy.exclude=["QOQ_PROXY_KEY","*PROXY_KEY*"]',
            ]
            outer_env["QOQ_PROXY_KEY"] = self.proxy_key
        elif self.backend != "codex":
            raise ValueError(f"Unsupported worker backend: {self.backend}")
        codex_argv += ["-o", "/work/.last_message.txt", "-"]
        return codex_argv, outer_env

    def run_session(
        self,
        *,
        actor: str,
        prompt: str,
        work_dir: Path,
        spec_dir: Path,
        helper_dir: Path,
        log_dir: Path,
        timeout_seconds: float = 1200.0,
        extra_ro_binds: dict[Path, str] | None = None,
    ) -> WorkerResult:
        """Run one isolated worker session; run it again after an API limit stopped it."""
        work_dir = Path(work_dir).resolve()
        log_dir = Path(log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "prompt.md").write_text(prompt, encoding="utf-8")
        guard = self.ledger.quota_guard
        if guard is not None and not guard.check_can_launch():
            return WorkerResult(
                actor=actor, exit_code=0, timed_out=False, rate_limited=True, wall_seconds=0.0,
                last_message="Skipped: Codex weekly quota reserve reached.",
            )
        attempt = 0
        while True:
            res = self._run_attempt(
                actor=actor, prompt=prompt, work_dir=work_dir, spec_dir=spec_dir, helper_dir=helper_dir,
                log_dir=log_dir, timeout_seconds=timeout_seconds, extra_ro_binds=extra_ro_binds,
            )
            if not res.rate_limited or res.timed_out:
                return res
            if guard is not None and not guard.check_can_launch(force=True):
                return res
            delay = backoff_delay(attempt)
            if self.ledger.remaining_wall_seconds() < delay + RETRY_MARGIN_SECONDS:
                return res
            attempt += 1
            print(f"[rate-limit] {actor} stopped by an API limit; attempt {attempt + 1} after {delay}s.", flush=True)
            if res.events_path is not None and res.events_path.is_file():
                res.events_path.rename(res.events_path.with_name(f"events.attempt{attempt}.jsonl"))
            self.sleep_fn(delay)

    def _run_attempt(
        self,
        *,
        actor: str,
        prompt: str,
        work_dir: Path,
        spec_dir: Path,
        helper_dir: Path,
        log_dir: Path,
        timeout_seconds: float,
        extra_ro_binds: dict[Path, str] | None,
    ) -> WorkerResult:
        """Run one attempt and record it in the budget ledger."""
        spec_dir = Path(spec_dir).resolve()
        if self.backend == "mock":
            started = monotonic()
            if self.mock_runner is None:
                res = WorkerResult(actor=actor, exit_code=0, timed_out=False, rate_limited=False,
                                   wall_seconds=monotonic() - started, input_tokens=200, output_tokens=100,
                                   last_message="Mock session done.")
            else:
                res = self.mock_runner(work_dir, spec_dir, actor, prompt)
            self.ledger.record(
                arm=self.arm, actor=actor, role="worker", model=f"mock:{self.model}",
                input_tokens=res.input_tokens, cached_input_tokens=res.cached_input_tokens,
                output_tokens=res.output_tokens, reasoning_tokens=res.reasoning_tokens,
                wall_seconds=res.wall_seconds, subagent_spawns=res.subagent_spawns,
                extra={"timed_out": res.timed_out, "rate_limited": res.rate_limited, "exit_code": res.exit_code},
            )
            return res

        resolved_bin = shutil.which(self.codex_binary)
        if not resolved_bin:
            raise RuntimeError(f"Codex binary not found: {self.codex_binary}")
        real_codex = Path(resolved_bin).resolve()
        codex_bin_dir = real_codex.parent
        guest_codex = f"/opt/codex/{real_codex.name}"

        with tempfile.TemporaryDirectory(prefix="bench-codex-home-") as tmp_dir:
            ephemeral_home = self._prepare_ephemeral_codex_home(Path(tmp_dir))
            sessions_dir = ephemeral_home / "sessions"
            effective_timeout = max(5.0, min(float(timeout_seconds), self.ledger.remaining_wall_seconds()))
            deadline_epoch = int(time() + effective_timeout)
            # Remove stale output from prior sessions so a timeout never returns an old message.
            last_msg_path = work_dir / ".last_message.txt"
            last_msg_path.unlink(missing_ok=True)
            guest_env_table = {
                "HOME": "/tmp",
                "TMPDIR": "/tmp",
                "TMP": "/tmp",
                "TEMP": "/tmp",
                "BENCH_WORK": "/work",
                "BENCH_SPEC": "/spec",
                "BENCH_ACTOR": actor,
                "BENCH_SUBMIT": f"{self.python_exe} /opt/bench/submit.py",
                "BENCH_DEADLINE_EPOCH": str(deadline_epoch),
                "BENCH_TIMEOUT_SECONDS": str(int(effective_timeout)),
                "PYTHONPATH": "/opt/bench",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            codex_argv, outer_env = self._build_codex_command(
                guest_codex=guest_codex,
                guest_env_table=guest_env_table,
            )
            ro_binds = {
                codex_bin_dir: "/opt/codex",
                Path(helper_dir).resolve(): "/opt/bench",
                **(extra_ro_binds or {}),
            }
            rw_binds = {ephemeral_home: "/codex_home"}
            # Codex needs network to reach the LLM API. Its shell sandbox blocks tool network access.
            full_cmd = bwrap_command(
                codex_argv,
                work_dir=work_dir,
                spec_dir=spec_dir,
                unshare_net=False,
                extra_ro_binds=ro_binds,
                extra_rw_binds=rw_binds,
                python_exe=self.python_exe,
                chdir="/work",
                env=outer_env,
            )
            events_path = log_dir / "events.jsonl"
            stderr_path = log_dir / "stderr.txt"
            started = monotonic()
            timed_out = False
            self.ledger.register_sessions_dir(sessions_dir)
            try:
                with events_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
                    proc = subprocess.Popen(
                        full_cmd,
                        stdin=subprocess.PIPE,
                        stdout=out_f,
                        stderr=err_f,
                        start_new_session=True,
                    )
                    try:
                        proc.communicate(prompt.encode("utf-8"), timeout=effective_timeout)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            proc.wait(timeout=KILL_GRACE_SECONDS)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            proc.wait()
                wall = monotonic() - started

                rollouts = parse_codex_rollouts(sessions_dir)
                if sessions_dir.is_dir():
                    rollout_archive = log_dir / "rollouts"
                    for rpath in sorted(sessions_dir.rglob("*.jsonl")):
                        rollout_archive.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(rpath, rollout_archive / rpath.name)
                parsed = merge_codex_telemetry(parse_codex_jsonl(events_path), rollouts)
                last_msg_path = work_dir / ".last_message.txt"
                last_message = ""
                if last_msg_path.is_file():
                    last_message = last_msg_path.read_text(encoding="utf-8", errors="replace")[-16000:]
                    shutil.copy2(last_msg_path, log_dir / "last_message.txt")

                res = WorkerResult(
                    actor=actor,
                    exit_code=int(proc.returncode if proc.returncode is not None else -1),
                    timed_out=timed_out,
                    rate_limited=bool(parsed["rate_limited"]),
                    wall_seconds=wall,
                    input_tokens=int(parsed["input_tokens"]),
                    cached_input_tokens=int(parsed["cached_input_tokens"]),
                    output_tokens=int(parsed["output_tokens"]),
                    reasoning_tokens=int(parsed["reasoning_tokens"]),
                    subagent_spawns=int(parsed["subagent_spawns"]),
                    subagent_threads=list(parsed["subagent_threads"]),
                    last_message=last_message,
                    events_path=events_path,
                )
                self.ledger.record(
                    arm=self.arm, actor=actor, role="worker", model=self.model,
                    input_tokens=res.input_tokens, cached_input_tokens=res.cached_input_tokens,
                    output_tokens=res.output_tokens, reasoning_tokens=res.reasoning_tokens,
                    wall_seconds=res.wall_seconds, subagent_spawns=res.subagent_spawns,
                    extra={
                        "timed_out": res.timed_out,
                        "rate_limited": res.rate_limited,
                        "exit_code": res.exit_code,
                        "rollout_files": rollouts["rollout_files"],
                    },
                    unregister_sessions_dir=sessions_dir,
                )
                return res
            finally:
                self.ledger.unregister_sessions_dir(sessions_dir)
