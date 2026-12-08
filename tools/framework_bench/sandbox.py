"""Bubblewrap clean-room isolation and host-side external verification daemon.

Agents run inside a mount namespace where host repositories, private research files,
and saved CLI session histories do not exist. Submissions cross the boundary through
an atomic file mailbox and are checked on the host against the frozen specification.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from time import monotonic, sleep
from typing import Any, Callable
import uuid

from .fast_sim import compile_c_library
from .problems import VerificationResult, verify_artifact

SUBMIT_SCRIPT = r"""#!/usr/bin/env python3
'''Submit one artifact inside /work to the host external verifier.'''
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep
import uuid

def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: submit.py <artifact_path_in_work> [origin]", file=sys.stderr)
        return 2
    work = Path(os.environ.get("BENCH_WORK", "/work")).resolve()
    target = Path(sys.argv[1]).resolve()
    try:
        rel = target.relative_to(work)
    except ValueError:
        print(f"Artifact must reside inside {work}", file=sys.stderr)
        return 2
    if not target.is_file():
        print(f"Artifact file does not exist: {target}", file=sys.stderr)
        return 2
    ipc = work / ".bench_ipc"
    ipc.mkdir(parents=True, exist_ok=True)
    req_id = uuid.uuid4().hex
    req_path = ipc / f"req_{req_id}.json"
    res_path = ipc / f"res_{req_id}.json"
    tmp_path = ipc / f".tmp_{req_id}.json"
    payload = {
        "id": req_id,
        "artifact": rel.as_posix(),
        "actor": os.environ.get("BENCH_ACTOR", "agent"),
        "origin": sys.argv[2] if len(sys.argv) > 2 else "within-team",
    }
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, req_path)
    deadline = monotonic() + 300.0
    while monotonic() < deadline:
        if res_path.is_file():
            text = res_path.read_text(encoding="utf-8")
            res_path.unlink(missing_ok=True)
            print(text)
            data = json.loads(text)
            return 0 if data.get("status") == "accepted" else 1
        sleep(0.05)
    print(json.dumps({"status": "rejected", "reason": "Host verifier timed out"}))
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
"""


def _venv_paths(python_exe: Path | None = None) -> tuple[Path, list[Path]]:
    """Return the Python executable and read-only host paths needed inside bwrap."""
    exe = Path(python_exe or sys.executable)
    binds: list[Path] = []
    # Keep the venv root and any base Python installation (such as uv-managed CPython).
    venv_root = exe.parent.parent
    if venv_root.is_dir():
        binds.append(venv_root)
    real = exe.resolve()
    base_root = real.parent.parent
    if base_root.is_dir():
        binds.append(base_root)
    # Include the parent of a versioned uv/pyenv directory when symlinks hop through it.
    if ".local/share/uv/python" in str(real):
        uv_dir = Path(str(real).split(".local/share/uv/python")[0]) / ".local/share/uv/python"
        if uv_dir.is_dir():
            binds.append(uv_dir)
    # Deduplicate while preserving order.
    unique: list[Path] = []
    for path in binds:
        if path not in unique:
            unique.append(path)
    return exe, unique


def bwrap_command(
    command: list[str],
    *,
    work_dir: Path,
    spec_dir: Path,
    unshare_net: bool = True,
    extra_ro_binds: dict[Path, str] | None = None,
    extra_rw_binds: dict[Path, str] | None = None,
    python_exe: Path | None = None,
    chdir: str = "/work",
    env: dict[str, str] | None = None,
) -> list[str]:
    """Build a bwrap command that hides the host home directory and repository."""
    if shutil.which("bwrap") is None:
        raise RuntimeError("bwrap is required for clean-room isolation")
    _, py_binds = _venv_paths(python_exe)
    argv = [
        "bwrap",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/etc", "/etc",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--tmpfs", "/home",
    ]
    if Path("/lib64").exists():
        argv += ["--ro-bind", "/lib64", "/lib64"]
    if unshare_net:
        argv.append("--unshare-net")
    else:
        # On WSL2 and systemd-resolved hosts, /etc/resolv.conf symlinks outside /etc.
        resolv = Path("/etc/resolv.conf")
        try:
            resolv_real = resolv.resolve(strict=True)
            if not resolv_real.is_relative_to(Path("/etc")):
                argv += ["--ro-bind", str(resolv_real), str(resolv_real)]
        except OSError:
            pass
    for bind_path in py_binds:
        argv += ["--ro-bind", str(bind_path), str(bind_path)]
    argv += [
        "--ro-bind", str(Path(spec_dir).resolve()), "/spec",
        "--bind", str(Path(work_dir).resolve()), "/work",
    ]
    for host_path, guest_path in (extra_ro_binds or {}).items():
        argv += ["--ro-bind", str(Path(host_path).resolve()), guest_path]
    for host_path, guest_path in (extra_rw_binds or {}).items():
        argv += ["--bind", str(Path(host_path).resolve()), guest_path]
    argv += ["--chdir", chdir]
    base_env = {
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "TMP": "/tmp",
        "TEMP": "/tmp",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
    }
    if Path("/etc/ssl/certs/ca-certificates.crt").is_file():
        base_env["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
    base_env.update(env or {})
    for key, value in base_env.items():
        argv += ["--setenv", key, value]
    argv.append("--")
    argv.extend(command)
    return argv


RG_SHIM_SCRIPT = r"""#!/usr/bin/env python3
'''Minimal ripgrep fallback for clean-room bwrap sandboxes without host rg.'''
import fnmatch
import os
from pathlib import Path
import re
import sys


def _match_globs(rel: str, name: str, globs: list[str]) -> bool:
    includes = [g for g in globs if not g.startswith("!")]
    excludes = [g[1:] for g in globs if g.startswith("!")]
    if includes and not any(fnmatch.fnmatch(name, g) or fnmatch.fnmatch(rel, g) for g in includes):
        return False
    if any(fnmatch.fnmatch(name, g) or fnmatch.fnmatch(rel, g) for g in excludes):
        return False
    return True


def _iter_files(roots: list[str], globs: list[str]):
    for root in (roots or ["."]):
        p = Path(root)
        if p.is_file():
            yield p
            continue
        if not p.is_dir():
            continue
        for dp, dns, fns in os.walk(p):
            dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__", ".bench_ipc"))
            for fn in sorted(fns):
                fp = Path(dp) / fn
                rel = os.path.relpath(fp, p)
                if _match_globs(rel, fn, globs):
                    yield fp


def main() -> int:
    args = sys.argv[1:]
    files_only = False
    list_matches = False
    ignore_case = False
    fixed = False
    globs: list[str] = []
    pos: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            pos.extend(args[i + 1:])
            break
        if a == "--files":
            files_only = True
        elif a in ("-l", "--files-with-matches"):
            list_matches = True
        elif a in ("-i", "--ignore-case"):
            ignore_case = True
        elif a in ("-F", "--fixed-strings"):
            fixed = True
        elif a in ("-g", "--glob") and i + 1 < len(args):
            i += 1
            globs.append(args[i])
        elif a.startswith("--glob="):
            globs.append(a.split("=", 1)[1])
        elif a in ("-n", "--line-number", "-H", "--with-filename", "--no-heading", "--color=never"):
            pass
        elif a.startswith("-"):
            pass
        else:
            pos.append(a)
        i += 1

    if files_only:
        found = False
        for fp in _iter_files(pos, globs):
            print(fp)
            found = True
        return 0 if found else 1

    if not pos:
        return 2
    pat_str, roots = pos[0], pos[1:]
    flags = re.IGNORECASE if ignore_case else 0
    rx = re.compile(re.escape(pat_str) if fixed else pat_str, flags)
    matched = False
    for fp in _iter_files(roots, globs):
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                matched = True
                if list_matches:
                    print(fp)
                    break
                print(f"{fp}:{lineno}:{line}")
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


def install_submit_helper(helper_dir: Path) -> Path:
    """Write read-only guest helpers (submit.py, fast_sim.py, and rg) outside /work."""
    helper_dir.mkdir(parents=True, exist_ok=True)
    script = helper_dir / "submit.py"
    script.write_text(SUBMIT_SCRIPT, encoding="utf-8")
    os.chmod(script, 0o755)
    fast_src = Path(__file__).resolve().with_name("fast_sim.py")
    if fast_src.is_file():
        shutil.copy2(fast_src, helper_dir / "fast_sim.py")
        compile_c_library(helper_dir / "libfast_sim.so")
    rg_dest = helper_dir / "rg"
    host_rg = shutil.which("rg")
    if host_rg and Path(host_rg).is_file():
        shutil.copy2(host_rg, rg_dest)
    else:
        rg_dest.write_text(RG_SHIM_SCRIPT, encoding="utf-8")
    os.chmod(rg_dest, 0o755)
    return script


def run_isolated_script(
    script_path: Path,
    *,
    work_dir: Path,
    spec_dir: Path,
    out_artifact: Path,
    helper_dir: Path | None = None,
    extra_ro_binds: dict[Path, str] | None = None,
    timeout_seconds: float = 240.0,
    memory_mb: int = 8192,
    cpu_seconds: int = 240,
    python_exe: Path | None = None,
) -> tuple[bool, str]:
    """Execute one candidate Python generator inside an offline bwrap sandbox."""
    exe = Path(python_exe or sys.executable)
    rel_script = Path(script_path).resolve().relative_to(Path(work_dir).resolve()).as_posix()
    rel_out = Path(out_artifact).resolve().relative_to(Path(work_dir).resolve()).as_posix()
    wrapper = (
        "import resource, runpy, sys\n"
        f"mem = {int(memory_mb)} * 1024 * 1024\n"
        "resource.setrlimit(resource.RLIMIT_AS, (mem, mem))\n"
        f"resource.setrlimit(resource.RLIMIT_CPU, ({int(cpu_seconds)}, {int(cpu_seconds)}))\n"
        f"sys.argv = ['/work/{rel_script}', '/spec', '/work/{rel_out}']\n"
        f"runpy.run_path('/work/{rel_script}', run_name='__main__')\n"
    )
    extra_ro: dict[Path, str] = {}
    if helper_dir is not None:
        extra_ro[Path(helper_dir).resolve()] = "/opt/bench"
    if extra_ro_binds:
        extra_ro.update({Path(k).resolve(): v for k, v in extra_ro_binds.items()})
    env = {
        "HOME": "/tmp",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if helper_dir is not None:
        env["PYTHONPATH"] = "/opt/bench"
    cmd = bwrap_command(
        [str(exe), "-c", wrapper],
        work_dir=work_dir,
        spec_dir=spec_dir,
        unshare_net=True,
        extra_ro_binds=extra_ro or None,
        python_exe=exe,
        env=env,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        return False, f"Generator exceeded timeout of {timeout_seconds}s"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-800:]
        return False, f"Generator exited with code {proc.returncode}: {detail}"
    if not out_artifact.is_file():
        return False, f"Generator did not write expected artifact {out_artifact.name}"
    return True, proc.stdout[-400:]


class VerifierDaemon:
    """Host-side thread that watches .bench_ipc mailboxes and writes an immutable ledger."""

    def __init__(
        self,
        *,
        problem: str,
        spec_dir: Path,
        ledger_path: Path,
        work_dirs: list[Path],
        arm: str,
        token_counter: Callable[[], int],
        started_monotonic: float,
        qarena_dir: Path | None = None,
        on_accepted: Callable[[dict[str, Any], Path], None] | None = None,
    ) -> None:
        self.problem = problem
        self.spec_dir = Path(spec_dir).resolve()
        self.ledger_path = Path(ledger_path).resolve()
        self.work_dirs = [Path(d).resolve() for d in work_dirs]
        self.arm = arm
        self.token_counter = token_counter
        self.started_monotonic = started_monotonic
        self.qarena_dir = qarena_dir
        self.on_accepted = on_accepted
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.best: dict[str, Any] | None = None
        self.records: list[dict[str, Any]] = []
        self._max_wall = 0.0
        self._max_tokens = 0
        if self.ledger_path.is_file():
            for raw in self.ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except ValueError:
                    continue
                self.records.append(rec)
                self._max_wall = max(self._max_wall, float(rec.get("wall_seconds", 0.0)))
                self._max_tokens = max(self._max_tokens, int(rec.get("cumulative_tokens", 0)))
                if rec.get("status") == "accepted" and rec.get("primary_cost") is not None:
                    key = (float(rec["primary_cost"]), float(rec.get("secondary_cost") or 0.0))
                    if self.best is None or key < (
                        float(self.best["primary_cost"]), float(self.best.get("secondary_cost") or 0.0)
                    ):
                        self.best = rec

    def has_accepted(self, actor: str, artifact_sha256: str) -> bool:
        """Return True when actor already recorded an accepted submission with artifact_sha256."""
        if not artifact_sha256:
            return False
        with self._lock:
            return any(
                r.get("actor") == actor
                and r.get("status") == "accepted"
                and r.get("artifact_sha256") == artifact_sha256
                for r in self.records
            )

    def add_work_dir(self, work_dir: Path) -> None:
        resolved = Path(work_dir).resolve()
        with self._lock:
            if resolved not in self.work_dirs:
                self.work_dirs.append(resolved)

    def start(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        # Drain any request that arrived right before shutdown.
        self._poll_once()

    def verify_host_file(self, artifact_path: Path, *, actor: str, origin: str = "within-team") -> VerificationResult:
        """Verify one host-side artifact directly and record it in the ledger."""
        result = verify_artifact(self.problem, artifact_path, self.spec_dir, qarena_dir=self.qarena_dir)
        archived_path: str | None = None
        if result.status == "accepted" and result.artifact_sha256:
            archive_dir = self.ledger_path.parent / "artifacts"
            archive_dir.mkdir(parents=True, exist_ok=True)
            dest = archive_dir / f"{result.artifact_sha256}.json"
            if not dest.exists():
                tmp = archive_dir / f".{result.artifact_sha256}.{uuid.uuid4().hex[:6]}.tmp"
                shutil.copy2(artifact_path, tmp)
                os.replace(tmp, dest)
            archived_path = str(dest)
        with self._lock:
            wall_now = max(self._max_wall, round(monotonic() - self.started_monotonic, 3))
            tok_now = max(self._max_tokens, int(self.token_counter()))
            self._max_wall = wall_now
            self._max_tokens = tok_now
            record = {
                "wall_seconds": wall_now,
                "cumulative_tokens": tok_now,
                "arm": self.arm,
                "actor": actor,
                "origin": origin,
                "artifact_path": str(artifact_path),
                "archived_artifact": archived_path,
                **result.to_dict(),
            }
            self.records.append(record)
            with self.ledger_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            if result.status == "accepted" and result.primary_cost is not None:
                if self._is_better(record, self.best):
                    self.best = record
                if self.on_accepted is not None:
                    self.on_accepted(record, artifact_path)
        return result

    @staticmethod
    def _is_better(candidate: dict[str, Any], current: dict[str, Any] | None) -> bool:
        if current is None:
            return True
        c_key = (float(candidate["primary_cost"]), float(candidate.get("secondary_cost") or 0.0))
        b_key = (float(current["primary_cost"]), float(current.get("secondary_cost") or 0.0))
        return c_key < b_key

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            sleep(0.05)

    def _poll_once(self) -> None:
        with self._lock:
            dirs = list(self.work_dirs)
        for work_dir in dirs:
            ipc = work_dir / ".bench_ipc"
            if not ipc.is_dir():
                continue
            for req_file in sorted(ipc.glob("req_*.json")):
                self._handle_request(work_dir, ipc, req_file)

    def _handle_request(self, work_dir: Path, ipc: Path, req_file: Path) -> None:
        try:
            req = json.loads(req_file.read_text(encoding="utf-8"))
            req_id = str(req["id"])
            rel = str(req["artifact"])
            actor = str(req.get("actor", "agent"))
            origin = str(req.get("origin", "within-team"))
            target = (work_dir / rel).resolve()
            if not target.is_relative_to(work_dir) or not target.is_file():
                response = {"status": "rejected", "reason": "Artifact path outside workspace or missing"}
            else:
                res = self.verify_host_file(target, actor=actor, origin=origin)
                response = res.to_dict()
        except Exception as exc:
            req_id = req_file.stem.removeprefix("req_")
            response = {"status": "rejected", "reason": f"Verifier error: {exc}"}
        finally:
            req_file.unlink(missing_ok=True)
        res_file = ipc / f"res_{req_id}.json"
        tmp_file = ipc / f".res_{req_id}_{uuid.uuid4().hex[:6]}.tmp"
        tmp_file.write_text(json.dumps(response, sort_keys=True), encoding="utf-8")
        os.replace(tmp_file, res_file)


_SEED_SRC_EXTS = {".py", ".cpp", ".c", ".h", ".hpp", ".pkl", ".md"}
_SEED_MAX_FILE_BYTES = 512 * 1024


def _find_winner_workspace(trial_dir: Path, arm: str, actor: str) -> Path | None:
    if arm == "solo":
        d = trial_dir / "work"
        return d if d.is_dir() else None
    if arm == "deepmind_conf":
        parts = actor.split("_")
        if len(parts) >= 2:
            d = trial_dir / "teams" / f"{parts[0]}_{parts[1]}"
            if d.is_dir():
                return d
    if arm == "ga_map_elites" and actor.startswith("ga_"):
        d = trial_dir / "sessions" / actor[3:]
        if d.is_dir():
            return d
    if arm == "swarm" and actor.startswith("swarm_"):
        d = trial_dir / "sessions" / actor[6:]
        if d.is_dir():
            return d
    return None


def _artifact_file_for_record(trial_dir: Path, rec: dict[str, Any]) -> Path | None:
    raw_path = rec.get("archived_artifact") or rec.get("artifact_path") or ""
    if raw_path:
        p = Path(raw_path)
        if p.is_file():
            return p
    sha = str(rec.get("artifact_sha256") or "")
    if sha:
        alt = trial_dir / "ledger" / "artifacts" / f"{sha}.json"
        if alt.is_file():
            return alt
    return None


def prepare_seed_dir(
    seed_from: Path,
    *,
    problem: str,
    instance: str,
    spec_dir: Path,
    dest_dir: Path,
    qarena_dir: Path | None = None,
    source_problem: str | None = None,
    source_instance: str | None = None,
) -> dict[str, Any]:
    """Extract the best verified result into a shared read-only seed bundle."""
    dest_dir = Path(dest_dir).resolve()
    meta_file = dest_dir / "meta.json"
    if meta_file.is_file() and (dest_dir / "artifact.json").is_file() and (dest_dir / "solution.py").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    seed_from = Path(seed_from).resolve()
    if not seed_from.is_dir():
        raise FileNotFoundError(f"Seed source directory does not exist: {seed_from}")

    match_problem = source_problem or problem
    match_instance = source_instance or instance
    spec_meta_path = Path(spec_dir) / "meta.json"
    spec_meta = json.loads(spec_meta_path.read_text(encoding="utf-8")) if spec_meta_path.is_file() else {}
    target_objective = str(spec_meta.get("objective") or "cz")

    def _candidate_key(rec: dict[str, Any]) -> tuple[float, float]:
        if problem == "ame46_routed":
            metrics = rec.get("metrics") or {}
            if target_objective == "succ":
                succ = metrics.get("routed_success_estimate")
                if isinstance(succ, (int, float)):
                    cz_val = metrics.get("routed_two_qubit_count", rec["primary_cost"])
                    return max(0.0, 1.0 - float(succ)), float(cz_val)
            else:
                cz_val = metrics.get("routed_two_qubit_count")
                if isinstance(cz_val, (int, float)):
                    d2_val = metrics.get("routed_two_qubit_depth", rec.get("secondary_cost") or 0.0)
                    return float(cz_val), float(d2_val)
        return float(rec["primary_cost"]), float(rec.get("secondary_cost") or 0.0)

    cfg_paths = [seed_from / "config.json"] if (seed_from / "config.json").is_file() else sorted(seed_from.rglob("config.json"))
    best_cand: tuple[tuple[float, float], Path, dict[str, Any], dict[str, Any], Path] | None = None
    for cfg_path in cfg_paths:
        trial_dir = cfg_path.parent
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if cfg.get("problem") != match_problem or cfg.get("instance") != match_instance:
            continue
        records: list[dict[str, Any]] = []
        sum_path = trial_dir / "summary.json"
        if sum_path.is_file():
            try:
                summ = json.loads(sum_path.read_text(encoding="utf-8"))
                if isinstance(summ.get("best"), dict):
                    records.append(summ["best"])
            except ValueError:
                pass
        sub_path = trial_dir / "ledger" / "submissions.jsonl"
        if sub_path.is_file():
            for raw_line in sub_path.read_text(encoding="utf-8", errors="replace").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    row = json.loads(raw_line)
                    if isinstance(row, dict):
                        records.append(row)
                except ValueError:
                    continue
        for rec in records:
            if rec.get("status") != "accepted" or rec.get("primary_cost") is None:
                continue
            art_file = _artifact_file_for_record(trial_dir, rec)
            if art_file is None:
                continue
            key = _candidate_key(rec)
            if best_cand is None or key < best_cand[0]:
                best_cand = (key, trial_dir, cfg, rec, art_file)

    if best_cand is None:
        raise RuntimeError(f"No verified result for {match_problem}/{match_instance} found in {seed_from}")

    _, trial_dir, cfg, best, art_src = best_cand

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    src_dir = dest_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    art_dest = dest_dir / "artifact.json"
    shutil.copy2(art_src, art_dest)

    verified = verify_artifact(problem, art_dest, spec_dir, qarena_dir=qarena_dir)
    if verified.status != "accepted" or verified.primary_cost is None:
        raise RuntimeError(f"Seed artifact failed verification: {verified.reason}")

    actor = str(best.get("actor") or "")
    arm = str(cfg.get("arm") or "")
    win_ws = _find_winner_workspace(trial_dir, arm, actor)
    copied_files: list[str] = []
    if win_ws is not None:
        for item in sorted(win_ws.iterdir()):
            if (
                item.is_file()
                and not item.name.startswith(".")
                and item.suffix in _SEED_SRC_EXTS
                and item.stat().st_size <= _SEED_MAX_FILE_BYTES
            ):
                shutil.copy2(item, src_dir / item.name)
                copied_files.append(item.name)

    notes_parts: list[str] = []
    for fname in ("HANDOFF.md", "conference_brief.md", "team_notes.md"):
        p = src_dir / fname
        if p.is_file():
            notes_parts.append(f"## {fname}\n{p.read_text(encoding='utf-8', errors='replace')[:10000]}")
    if not notes_parts:
        for fname in ("discoveries.md", "dead_ends.md"):
            p = trial_dir / fname
            if p.is_file():
                notes_parts.append(f"## {fname}\n{p.read_text(encoding='utf-8', errors='replace')[-4000:]}")

    succ_line = ""
    if verified.metrics.get("objective") == "succ" and isinstance(verified.metrics.get("routed_success_estimate"), (int, float)):
        succ_line = (
            f"- Verified routed_success_estimate: **{float(verified.metrics['routed_success_estimate']):.6f}** "
            f"(CZ={verified.metrics.get('routed_two_qubit_count')}, 2q depth={verified.metrics.get('routed_two_qubit_depth')})\n"
        )
    seed_md = (
        f"# Verified Warm-Start Baseline ({problem}/{instance})\n\n"
        f"- Verified primary cost: **{verified.primary_cost}** (secondary: **{verified.secondary_cost}**)\n"
        f"{succ_line}"
        f"- Artifact SHA-256: `{verified.artifact_sha256}`\n"
        f"- Source trial: `{trial_dir.name}` (actor `{actor}`)\n"
        f"- Read-only files mounted at `/seed`:\n"
        f"  - `/seed/artifact.json`: verified baseline artifact JSON.\n"
        f"  - `/seed/solution.py`: working baseline generator script.\n"
        f"  - `/seed/src/`: {len(copied_files)} source and data files from the winning run ({', '.join(copied_files[:20])}).\n\n"
        f"Copy any needed source files from `/seed/src/` into `/work/` and strictly improve the verified primary cost below {verified.primary_cost}.\n\n"
        + "\n\n".join(notes_parts)
        + "\n"
    )
    (dest_dir / "SEED.md").write_text(seed_md, encoding="utf-8")

    # Universal baseline generator script conforming to GA's `python solution.py <spec_dir> <out_json>` contract.
    sol_code = (
        f'"""Verified warm-start baseline for {problem}/{instance} (primary={verified.primary_cost}, secondary={verified.secondary_cost}).\n\n'
        f"Read `/seed/SEED.md` and `/seed/src/` for the full winning algorithm, C++ searchers, and helper data.\n"
        f'Replace this baseline with an improved solver that strictly beats primary cost {verified.primary_cost}.\n"""\n'
        "from pathlib import Path\n"
        "import shutil\n"
        "import sys\n\n\n"
        "def main() -> None:\n"
        "    out_path = Path(sys.argv[2])\n"
        "    shutil.copy2(Path('/seed/artifact.json'), out_path)\n\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    (dest_dir / "solution.py").write_text(sol_code, encoding="utf-8")

    meta = {
        "problem": problem,
        "instance": instance,
        "seed_dir": str(dest_dir),
        "artifact_path": str(art_dest),
        "solution_py": str(dest_dir / "solution.py"),
        "seed_md": str(dest_dir / "SEED.md"),
        "primary_cost": verified.primary_cost,
        "secondary_cost": verified.secondary_cost,
        "artifact_sha256": verified.artifact_sha256,
        "source_trial": trial_dir.name,
        "source_actor": actor,
        "src_files_count": len(copied_files),
    }
    meta_file.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def prepare_ame46_baseline_seed(
    baseline_dir: Path,
    *,
    state: str,
    problem: str,
    instance: str,
    spec_dir: Path,
    dest_dir: Path,
) -> dict[str, Any]:
    """Convert a QPY + encoding.npy AME(4,6) baseline into a verified read-only seed bundle."""
    dest_dir = Path(dest_dir).resolve()
    meta_file = dest_dir / "meta.json"
    if meta_file.is_file() and (dest_dir / "artifact.json").is_file() and (dest_dir / "solution.py").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    baseline_dir = Path(baseline_dir).resolve()
    qpy_path = baseline_dir / f"{state}.qpy"
    enc_path = baseline_dir / f"{state}_encoding.npy"
    if not qpy_path.is_file() or not enc_path.is_file():
        raise FileNotFoundError(f"Missing baseline files for {state} in {baseline_dir}")

    import numpy as np
    from qiskit import qpy, transpile

    with qpy_path.open("rb") as stream:
        circuit = qpy.load(stream)[0]
    circuit = transpile(circuit, basis_gates=["u", "cz"], optimization_level=0, seed_transpiler=0)
    ops: list[list[Any]] = []
    for item in circuit.data:
        name = item.operation.name
        qargs = [circuit.find_bit(q).index for q in item.qubits]
        if name == "cz":
            ops.append(["cz", int(qargs[0]), int(qargs[1])])
        elif name in ("u", "u3"):
            params = [float(p) for p in item.operation.params]
            ops.append(["u", int(qargs[0]), params[0], params[1], params[2]])
        else:
            raise ValueError(f"Unsupported gate in baseline {qpy_path}: {name!r}")

    enc = np.asarray(np.load(enc_path, allow_pickle=False), dtype=np.complex128)
    enc_json = np.stack([enc.real, enc.imag], axis=-1).tolist()
    payload = {
        "num_qubits": int(circuit.num_qubits),
        "global_phase": float(circuit.global_phase),
        "ops": ops,
        "encodings": enc_json,
    }

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    (dest_dir / "src").mkdir(parents=True, exist_ok=True)
    art_dest = dest_dir / "artifact.json"
    art_dest.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")

    verified = verify_artifact(problem, art_dest, spec_dir)
    if verified.status != "accepted" or verified.primary_cost is None:
        raise RuntimeError(f"Baseline artifact for {state} failed verification: {verified.reason}")

    seed_md = (
        f"# Verified Imported Baseline ({problem}/{instance})\n\n"
        f"- Verified primary cost: **{verified.primary_cost}** (secondary: **{verified.secondary_cost}**)\n"
        f"- Artifact SHA-256: `{verified.artifact_sha256}`\n"
        f"- Source baseline: `{qpy_path.name}`\n"
        f"- Read-only files mounted at `/seed`: `/seed/artifact.json` and `/seed/solution.py`.\n\n"
        f"Load `/seed/artifact.json` and strictly reduce the verified primary cost below {verified.primary_cost}.\n"
    )
    (dest_dir / "SEED.md").write_text(seed_md, encoding="utf-8")
    sol_code = (
        f'"""Verified imported baseline for {problem}/{instance} (primary={verified.primary_cost})."""\n'
        "from pathlib import Path\n"
        "import shutil\n"
        "import sys\n\n\n"
        "def main() -> None:\n"
        "    shutil.copy2(Path('/seed/artifact.json'), Path(sys.argv[2]))\n\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    (dest_dir / "solution.py").write_text(sol_code, encoding="utf-8")

    meta = {
        "problem": problem,
        "instance": instance,
        "seed_dir": str(dest_dir),
        "artifact_path": str(art_dest),
        "solution_py": str(dest_dir / "solution.py"),
        "seed_md": str(dest_dir / "SEED.md"),
        "primary_cost": verified.primary_cost,
        "secondary_cost": verified.secondary_cost,
        "artifact_sha256": verified.artifact_sha256,
        "source_trial": f"baseline:{state}",
        "source_actor": "baseline",
        "src_files_count": 0,
    }
    meta_file.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta
