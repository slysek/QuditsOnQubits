"""Arm B: Agents + Genetic Algorithm + 4-Island MAP-Elites over solver programs.

Orchestrator (`gemini-4-neon`, effort `xhigh`) generates distinct algorithmic families
and synthesizes cross-island migration briefs. Worker sessions (`gpt-6.2-sol`, effort
`max`) evolve Python solver scripts (`solution.py`) that emit candidate artifacts checked
by the external host verifier in a clean-room bwrap sandbox.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import shutil
import threading
from typing import Any

from .llm import BudgetLedger, CodexWorker, OrchestratorClient
from .problems import VerificationResult, map_elites_features, score_result, verify_artifact
from .sandbox import VerifierDaemon, install_submit_helper, run_isolated_script
from .seed_pool import cz_graph_key, same_cz_graph

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
DEFAULT_ISLANDS = 4
DEFAULT_BINS = 8
# These problems are searched by CZ interaction graph: one isomorphism class is one niche.
GRAPH_PROBLEMS = frozenset({"bruzda60", "ame46_routed", "ame46_bellu"})
GRAPHS_IN_PARALLEL = 3  # number of graphs that the islands develop at the same time
REL_IMPROVEMENT = 1e-6
_UNCOUNTED_ORIGINS = frozenset({"seed", "seed_pool", "migration"})
_COPY_SKIP_NAMES = frozenset({"__pycache__", "diverse_elite.py", "known_graphs.json"})
_COPY_MAX_BYTES = 5 * 1024 * 1024


def ga_explore_prob_for_instance(instance: str, override: float | None) -> float | None:
    if override is not None:
        if not 0 <= override <= 1:
            raise ValueError("GA exploration probability must be between 0 and 1.")
        return override
    return 0.5 if instance.partition("@")[0] == "Bruzda60" else None


IDEATION_SYSTEM = (
    "Design distinct algorithmic families for a quantum optimization benchmark. "
    "Be concise. Return a JSON list only. Each item needs keys 'name' and 'strategy'."
)

ITERATION_PROMPT = """# One MAP-Elites evolutionary iteration (Island {island}: {family_name})

Evolve a Python solver script `/work/solution.py` for the benchmark in `/spec/PROBLEM.md`.

## Contract for `/work/solution.py`
- Time limit for this iteration: {seconds} seconds.
- Check remaining seconds with `echo $((BENCH_DEADLINE_EPOCH - $(date +%s)))` before you start a long command.
- Write and test a minimal working `/work/solution.py` first, then improve it.
- The host runs `python /work/solution.py /spec /work/artifact.json` inside an offline sandbox with a {eval_timeout}s timeout.
- `/work/solution.py` must read `/spec` and write a valid artifact JSON to `sys.argv[2]`.
- Test `/work/solution.py` locally and submit the artifact with:
    $BENCH_SUBMIT /work/artifact.json {origin}
- Save your best `/work/solution.py` and `/work/notes.txt` after each verified improvement.
- Stop starting new long runs when fewer than 60 seconds remain.
- Write at most 6 short lines starting with `DISCOVERY:` or `DEAD_END:` into `/work/notes.txt`.
- `/work` can already hold the tools, data and `parent_notes.txt` of the session that made the parent. Reuse them.
- Keep reusable scripts and data in `/work`, not in `/tmp`. The next session on this circuit gets `/work`.

## Family strategy
{strategy}
{island_note}
## Parent solver (score={parent_score:.6f}, primary={parent_primary}, secondary={parent_secondary})
{parent_section}

## Diverse elite for crossover ({diverse_label})
{diverse_section}

## Recent discoveries and dead ends
{notes}

## Problem specification
{problem_md}
"""


NEW_GRAPH_NOTE = """
## New graph task
- The parent is a known circuit. This session must find a different one.
- `/work/known_graphs.json` lists the known CZ interaction graphs (edges and best primary cost).
- Find a valid circuit whose CZ interaction graph is not isomorphic to any graph in that file. `rustworkx.is_isomorphic` checks it.
- The cost of this circuit can be higher than the parent cost. Later sessions improve it.
- `/work/solution.py` must write the best circuit that has a new graph.
- If you also find a cheaper circuit on a known graph, submit it too.
"""


def _format_code_section(code: str, *, disk_path: str, inline_limit: int = 8000, empty_note: str) -> str:
    """Inline short solver code or point to the full file on disk without mid-function truncation."""
    if not code:
        return empty_note
    if len(code) <= inline_limit:
        return f"Full file is at `{disk_path}` ({len(code)} bytes).\n```python\n{code}\n```"
    preview = "\n".join(code.splitlines()[:60])
    return (
        f"Full file is at `{disk_path}` ({len(code)} bytes). Read it from disk before you edit.\n"
        f"First 60 lines:\n```python\n{preview}\n```"
    )


@dataclass
class ArchiveEntry:
    """One evaluated solver program stored in the MAP-Elites archive."""

    entry_id: str
    island: int
    code_path: str
    artifact_sha256: str
    status: str
    score: float
    primary_cost: float | None
    secondary_cost: float | None
    features: dict[str, float]
    origin: str
    parent_id: str | None
    graph: tuple | None = None


class MapElitesArchive:
    """Four-island MAP-Elites archive with orthogonal bins and invalid stepping stones."""

    def __init__(
        self,
        *,
        num_islands: int = DEFAULT_ISLANDS,
        bins: int = DEFAULT_BINS,
        seed: int = 0,
        explore_prob: float | None = None,
        min_rel_gain: float = 0.0,
    ) -> None:
        self.num_islands = int(num_islands)
        self.bins = int(bins)
        if explore_prob is not None and not 0 <= explore_prob <= 1:
            raise ValueError("GA exploration probability must be between 0 and 1.")
        self.explore_prob = explore_prob
        if not 0 <= min_rel_gain < 1:
            raise ValueError("GA minimum relative gain must be in [0, 1).")
        self.min_rel_gain = float(min_rel_gain)
        self.rng = random.Random(seed)
        self._lock = threading.Lock()
        self.grids: list[dict[tuple, ArchiveEntry]] = [{} for _ in range(self.num_islands)]
        self.invalid_best: list[ArchiveEntry | None] = [None for _ in range(self.num_islands)]
        self.stagnant_rounds: list[int] = [0 for _ in range(self.num_islands)]
        self._island_best_score: list[float] = [float("-inf") for _ in range(self.num_islands)]
        self._primary_ref: list[float | None] = [None for _ in range(self.num_islands)]
        self.quarantine: list[int] = [0 for _ in range(self.num_islands)]
        self._quarantine_len: list[int] = [0 for _ in range(self.num_islands)]
        self.feature_names: list[str] = []
        self.bounds: dict[str, list[float]] = {}
        self.seen_hashes: set[str] = set()
        self.duplicate_count = 0
        self.total_inserted = 0
        self.all_entries: list[ArchiveEntry] = []
        self._graph_reps: list[tuple] = []
        self._graph_class_of: dict[tuple, int] = {}
        self._graph_best: dict[int, float] = {}
        self._graph_idle: dict[int, int] = {}
        self._batch_use: dict[int, int] = {}

    def _graph_class(self, key: tuple) -> int:
        cls = self._graph_class_of.get(key)
        if cls is None:
            cls = next((i for i, rep in enumerate(self._graph_reps) if same_cz_graph(key, rep)), None)
            if cls is None:
                cls = len(self._graph_reps)
                self._graph_reps.append(key)
            self._graph_class_of[key] = cls
        return cls

    def _cell(self, entry: ArchiveEntry) -> tuple:
        """Cell of an entry: its CZ graph class, or else its feature bins."""
        if entry.graph:
            return ("graph", self._graph_class(entry.graph))
        f0, f1 = self.feature_names[0], self.feature_names[1]
        return (self._bin_index(f0, entry.features.get(f0, 0.0)), self._bin_index(f1, entry.features.get(f1, 0.0)))

    def _track_graph(self, cls: int, entry: ArchiveEntry) -> None:
        """Count accepted entries since the last improvement of the best cost of the class."""
        cost = math.inf if entry.primary_cost is None else entry.primary_cost
        best = self._graph_best.get(cls)
        if best is None:
            self._graph_best[cls], self._graph_idle[cls] = cost, 0
        elif cost < best * (1 - REL_IMPROVEMENT):
            self._graph_best[cls], self._graph_idle[cls] = cost, 0
        elif entry.origin not in _UNCOUNTED_ORIGINS:
            self._graph_idle[cls] += 1

    def _update_bounds(self, name: str, value: float) -> bool:
        """Expand feature bounds if needed and return True when bounds changed."""
        if not math.isfinite(value):
            return False
        if name not in self.bounds:
            self.bounds[name] = [value, value]
            return False
        lo, hi = self.bounds[name]
        changed = False
        if value < lo:
            self.bounds[name][0] = value
            changed = True
        if value > hi:
            self.bounds[name][1] = value
            changed = True
        return changed

    def _bin_index(self, name: str, value: float) -> int:
        if not math.isfinite(value):
            return self.bins - 1
        lo, hi = self.bounds.setdefault(name, [value, value])
        if hi <= lo + 1e-12:
            return 0
        pos = int((value - lo) / (hi - lo) * self.bins)
        return max(0, min(self.bins - 1, pos))

    def _rebin_grids(self) -> None:
        """Rebuild all island grids after feature bounds expand."""
        if len(self.feature_names) < 2:
            return
        for idx, grid in enumerate(self.grids):
            rebuilt: dict[tuple, ArchiveEntry] = {}
            for item in grid.values():
                cell = self._cell(item)
                prev = rebuilt.get(cell)
                if prev is None or item.score > prev.score:
                    rebuilt[cell] = item
            self.grids[idx] = rebuilt

    def admit(self, entry: ArchiveEntry, feature_names: list[str]) -> tuple[bool, bool]:
        """Insert one evaluated entry. Return (improved_cell, is_duplicate)."""
        with self._lock:
            self.total_inserted += 1
            if not self.feature_names:
                self.feature_names = list(feature_names)
            is_dup = bool(entry.artifact_sha256) and entry.artifact_sha256 in self.seen_hashes
            if entry.artifact_sha256:
                self.seen_hashes.add(entry.artifact_sha256)
            if is_dup:
                self.duplicate_count += 1
            self.all_entries.append(entry)

            if entry.status != "accepted":
                cur_inv = self.invalid_best[entry.island]
                if cur_inv is None or entry.score > cur_inv.score:
                    self.invalid_best[entry.island] = entry
                    return True, is_dup
                return False, is_dup

            f0, f1 = feature_names[0], feature_names[1]
            c0 = self._update_bounds(f0, entry.features.get(f0, 0.0))
            c1 = self._update_bounds(f1, entry.features.get(f1, 0.0))
            if c0 or c1:
                self._rebin_grids()
            cell = self._cell(entry)
            if entry.graph:
                self._track_graph(cell[1], entry)
            grid = self.grids[entry.island]
            existing = grid.get(cell)
            if existing is None or entry.score > existing.score:
                grid[cell] = entry
                if entry.origin == "seed":
                    self._island_best_score[entry.island] = max(self._island_best_score[entry.island], entry.score)
                    self._primary_ref[entry.island] = entry.primary_cost
                return True, is_dup
            return False, is_dup

    def end_round(self) -> list[int]:
        """Update per-island stagnation counters at the end of a round."""
        with self._lock:
            for idx in range(self.num_islands):
                elites = list(self.grids[idx].values())
                if not elites:
                    self.quarantine[idx] = max(0, self.quarantine[idx] - 1)
                    continue
                best = max(elites, key=lambda e: e.score)
                if self.min_rel_gain > 0:
                    ref = self._primary_ref[idx]
                    if ref is None or best.primary_cost is None:
                        improved = True
                    else:
                        improved = best.primary_cost <= ref * (1 - self.min_rel_gain)
                    if improved:
                        self._primary_ref[idx] = best.primary_cost
                    self._island_best_score[idx] = max(self._island_best_score[idx], best.score)
                else:
                    improved = best.score > self._island_best_score[idx] + 1e-12
                    if improved:
                        self._island_best_score[idx] = best.score
                self.stagnant_rounds[idx] = 0 if improved else self.stagnant_rounds[idx] + 1
                # A quarantined island stays isolated while it keeps improving.
                if self.quarantine[idx] > 0:
                    self.quarantine[idx] = self._quarantine_len[idx] if improved else self.quarantine[idx] - 1
            return list(self.stagnant_rounds)

    def reseed(self, island: int, entry: ArchiveEntry, feature_names: list[str], rounds: int) -> None:
        """Replace one island with a single new seed and protect it for `rounds` rounds."""
        with self._lock:
            self.grids[island] = {}
            self.invalid_best[island] = None
            self.stagnant_rounds[island] = 0
            self._island_best_score[island] = entry.score
            self._primary_ref[island] = entry.primary_cost
            self.quarantine[island] = int(rounds)
            self._quarantine_len[island] = int(rounds)
        self.admit(entry, feature_names)

    def _explore(self, island: int) -> bool:
        if self.explore_prob is None:
            return False
        ceiling = max(0.85, self.explore_prob)
        probability = min(ceiling, self.explore_prob + 0.15 * self.stagnant_rounds[island])
        return self.rng.random() < probability

    def sample_family(self, island: int, families: list[dict[str, str]]) -> dict[str, str]:
        with self._lock:
            family = families[island]
            if self._explore(island):
                alternatives = [f for f in families if f["strategy"] != family["strategy"]]
                if alternatives:
                    return self.rng.choice(alternatives)
            return family

    def sample_parents(self, island: int) -> tuple[ArchiveEntry | None, ArchiveEntry | None]:
        """Select one primary elite and one diverse crossover elite for the given island."""
        with self._lock:
            elites = list(self.grids[island].values())
            if not elites:
                return self.invalid_best[island], None
            elites.sort(key=lambda e: e.score, reverse=True)
            primary = elites[0]
            if self.explore_prob is None:
                if self.rng.random() >= 0.7:
                    primary = self.rng.choice(elites)
            elif len(elites) > 1 and self._explore(island):
                alternatives = [e for e in elites[1:] if e.artifact_sha256 != primary.artifact_sha256]
                primary = self.rng.choice(alternatives or elites[1:])
            same_island = [e for e in elites if e.entry_id != primary.entry_id]
            if self.explore_prob is None:
                return primary, self.rng.choice(same_island) if same_island else None
            other_islands = [
                e
                for idx, grid in enumerate(self.grids)
                if idx != island
                for e in grid.values()
                if e.entry_id != primary.entry_id
                and (not primary.artifact_sha256 or e.artifact_sha256 != primary.artifact_sha256)
            ]
            if other_islands and (not same_island or self.rng.random() < 0.35):
                diverse = self.rng.choice(other_islands)
            elif same_island:
                diverse = self.rng.choice(same_island)
            else:
                diverse = None
            return primary, diverse

    def begin_batch(self) -> None:
        """Start one pass over all islands: reset the per-batch graph use counters."""
        with self._lock:
            self._batch_use = {}

    def sample_graph_parents(self, island: int) -> tuple[ArchiveEntry | None, ArchiveEntry | None, bool]:
        """Pick (parent, diverse, new_graph). Each graph class is one niche; see the batch rules below."""
        with self._lock:
            quarantined = self.quarantine[island] > 0
            best_of: dict[int, ArchiveEntry] = {}
            for idx, grid in enumerate(self.grids):
                # A quarantined island is isolated in both directions.
                if idx != island and (quarantined or self.quarantine[idx] > 0):
                    continue
                for cell, elite in grid.items():
                    if cell[0] == "graph" and (cell[1] not in best_of or elite.score > best_of[cell[1]].score):
                        best_of[cell[1]] = elite
            cands = sorted(best_of.items(), key=lambda kv: kv[1].score, reverse=True)
            if not cands:
                return self.invalid_best[island], None, False
            cap = math.ceil(self.num_islands / GRAPHS_IN_PARALLEL)
            limit = 2 * cap
            if not quarantined and self._batch_use.get(cands[0][0], 0) == 0:
                pick = cands[0]
            else:
                pick = next(
                    (c for c in cands if self._graph_idle.get(c[0], 0) < limit and self._batch_use.get(c[0], 0) < cap),
                    None,
                )
            new_graph = pick is None
            if new_graph:
                pick = self.rng.choice(cands[:3])
            else:
                self._batch_use[pick[0]] = self._batch_use.get(pick[0], 0) + 1
            others = [e for c, e in cands if c != pick[0]]
            return pick[1], (self.rng.choice(others) if others else None), new_graph

    def known_graphs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"edges": [list(e) for e in rep], "best_primary_cost": self._graph_best.get(i)}
                for i, rep in enumerate(self._graph_reps)
            ]

    def best_primary(self) -> float | None:
        with self._lock:
            costs = [e.primary_cost for g in self.grids for e in g.values() if e.primary_cost is not None]
            return min(costs) if costs else None

    def migrate_ring(self) -> list[dict[str, Any]]:
        """Migrate each island best in a ring and broadcast the global best elite."""
        migrations: list[dict[str, Any]] = []
        with self._lock:
            # Graph parents are chosen globally, so a ring copy would only duplicate the best graph.
            if len(self.feature_names) < 2 or self._graph_reps:
                return migrations
            bests: list[ArchiveEntry | None] = []
            for idx in range(self.num_islands):
                elites = list(self.grids[idx].values())
                bests.append(max(elites, key=lambda e: e.score) if elites else None)
            valid_bests = [(i, e) for i, e in enumerate(bests) if e is not None]
            if not valid_bests:
                return migrations
            global_src, global_best = max(valid_bests, key=lambda pair: pair[1].score)

            def _inject(src_idx: int, dst_idx: int, elite: ArchiveEntry, tag_suffix: str) -> None:
                if self.quarantine[dst_idx] > 0:
                    return
                copied = ArchiveEntry(
                    entry_id=f"{elite.entry_id}_{tag_suffix}_{dst_idx}",
                    island=dst_idx,
                    code_path=elite.code_path,
                    artifact_sha256=elite.artifact_sha256,
                    status=elite.status,
                    score=elite.score,
                    primary_cost=elite.primary_cost,
                    secondary_cost=elite.secondary_cost,
                    features=dict(elite.features),
                    origin="migration",
                    parent_id=elite.entry_id,
                )
                cell = self._cell(copied)
                existing = self.grids[dst_idx].get(cell)
                if existing is None or copied.score > existing.score:
                    self.grids[dst_idx][cell] = copied
                    self._island_best_score[dst_idx] = max(self._island_best_score[dst_idx], copied.score)
                    migrations.append({"from": src_idx, "to": dst_idx, "entry_id": elite.entry_id, "cost": elite.primary_cost})

            for src_idx, elite in valid_bests:
                _inject(src_idx, (src_idx + 1) % self.num_islands, elite, "mig")
            for dst_idx in range(self.num_islands):
                if dst_idx != global_src and dst_idx != (global_src + 1) % self.num_islands:
                    _inject(global_src, dst_idx, global_best, "gbest")
        return migrations

    def summary(self) -> dict[str, Any]:
        with self._lock:
            per_island = [len(g) for g in self.grids]
            max_cells = self.num_islands * self.bins * self.bins
            all_valid = [e for g in self.grids for e in g.values()]
            best = max(all_valid, key=lambda e: e.score) if all_valid else None
            return {
                "num_islands": self.num_islands,
                "bins": self.bins,
                "explore_prob": self.explore_prob,
                "stagnant_rounds": list(self.stagnant_rounds),
                "quarantine": list(self.quarantine),
                "feature_names": self.feature_names,
                "filled_cells_per_island": per_island,
                "total_filled_cells": sum(per_island),
                "coverage_ratio": round(sum(per_island) / max(1, max_cells), 6),
                "total_evaluated": self.total_inserted,
                "duplicate_count": self.duplicate_count,
                "duplicate_ratio": round(self.duplicate_count / max(1, self.total_inserted), 6),
                "best_entry": asdict(best) if best else None,
                "graphs": len(self._graph_reps),
                "graph_stats": sorted(
                    ({"best_primary_cost": c, "idle": self._graph_idle.get(i, 0)} for i, c in self._graph_best.items()),
                    key=lambda item: item["best_primary_cost"],
                ),
            }


def _parse_families(raw: str, count: int) -> list[dict[str, str]]:
    """Parse orchestrator JSON families with a clean fallback when formatting drifts."""
    strategies = [
        "Focus on exact mathematical structure, symmetries, and algebraic decompositions.",
        "Build a fast constructive compiler or heuristic algorithm with clean subroutines.",
        "Combine local search, simulated annealing, or numerical optimization over structured moves.",
        "Hybridize exact decomposition for high-impact blocks with greedy or beam repair.",
    ]
    # Cycle the strategies so that every island gets a family, also for more than 4 islands.
    fallback = [
        {"name": f"family_{i}", "strategy": strategies[i % len(strategies)]} for i in range(max(count, 1))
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


def _artifact_graph_key(path: Path) -> tuple[tuple[int, int], ...] | None:
    try:
        return cz_graph_key(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, IndexError):
        return None


def _copy_parent_workspace(src: Path, dst: Path, *, top: bool = True) -> None:
    """Copy the files of the parent session into the new one, so that its tools and data stay."""
    for item in src.iterdir():
        # A symlink is skipped: the sandboxed agent could point it at a host file.
        if item.is_symlink() or item.name.startswith(".") or item.name in _COPY_SKIP_NAMES:
            continue
        target = dst / ("parent_notes.txt" if top and item.name == "notes.txt" else item.name)
        if item.is_dir():
            target.mkdir(exist_ok=True)
            _copy_parent_workspace(item, target, top=False)
        elif item.is_file() and item.stat().st_size <= _COPY_MAX_BYTES:
            shutil.copy2(item, target)


def _island_note(pool_k: int | None) -> str:
    if pool_k is None:
        return ""
    return (
        "\n## Island constraint\n"
        f"- This island explores an alternative CZ interaction graph, seeded from `/seed/pool/{pool_k}/artifact.json`.\n"
        "- Keep a CZ interaction graph that differs from the global-best `/seed/artifact.json`.\n"
        "- The archive ignores circuits of this island that use the global-best graph.\n"
        "- Improve the parent cost. You do not need to beat the global best in this iteration.\n"
    )


def _read_tail(path: Path, limit: int = 8000) -> str:
    if not path.is_file():
        return "(none)"
    return path.read_bytes()[-limit:].decode("utf-8", errors="replace")


def run_ga_map_elites(
    *,
    problem: str,
    spec_dir: Path,
    run_dir: Path,
    ledger: BudgetLedger,
    worker: CodexWorker,
    orchestrator: OrchestratorClient,
    num_islands: int = DEFAULT_ISLANDS,
    rounds: int = 3,
    iterations_per_round: int = 2,
    session_seconds: float = 1200.0,
    eval_timeout_seconds: float = 240.0,
    seed: int = 0,
    parallel_islands: int = 4,
    explore_prob: float | None = None,
    seed_dir: Path | None = None,
    qarena_dir: Path | None = None,
    seed_pool: list[dict] | None = None,
    reseed_after: int = 0,
    min_rel_gain: float = 0.0,
    patience: int = 5,
) -> dict[str, Any]:
    """Run Arm B: orchestrator ideation followed by multi-island MAP-Elites agent evolution."""
    run_dir = Path(run_dir).resolve()
    helper_dir = run_dir / "host_helpers"
    solutions_dir = run_dir / "solutions"
    sessions_root = run_dir / "sessions"
    solutions_dir.mkdir(parents=True, exist_ok=True)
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
            "notes (`/seed/SEED.md`), and winning source code (`/seed/src/`).\n"
            "- `/seed` is also mounted during offline host evaluation of `/work/solution.py`.\n"
            "- Strictly beat the verified baseline cost.\n"
        )

    problem_md = (Path(spec_dir) / "PROBLEM.md").read_text(encoding="utf-8") + seed_note
    ideation_path = run_dir / "ideation.json"
    if ideation_path.is_file():
        saved_ideation = json.loads(ideation_path.read_text(encoding="utf-8"))
        families = saved_ideation.get("families") or _parse_families(saved_ideation.get("raw", ""), num_islands)
    else:
        ideation_prompt = f"Propose {num_islands} distinct solver families for this benchmark.\n\n{problem_md}"
        if seed_md_text:
            ideation_prompt += f"\n\n## Current verified baseline to beat\n{seed_md_text}"
        ideation_raw = orchestrator.ask(
            IDEATION_SYSTEM,
            ideation_prompt,
            actor="ga_ideation",
            max_tokens=65536,
        )
        families = _parse_families(ideation_raw, num_islands)
        ideation_path.write_text(
            json.dumps({"raw": ideation_raw, "families": families}, indent=2) + "\n", encoding="utf-8"
        )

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

    graph_mode = problem in GRAPH_PROBLEMS

    def entry_graph(res: VerificationResult, art_file: Path) -> tuple | None:
        if not graph_mode or res.status != "accepted":
            return None
        return _artifact_graph_key(art_file) or None

    archive = MapElitesArchive(num_islands=num_islands, seed=seed, explore_prob=explore_prob, min_rel_gain=min_rel_gain)
    discoveries_path = run_dir / "discoveries.md"
    dead_ends_path = run_dir / "dead_ends.md"
    daemon = VerifierDaemon(
        problem=problem,
        spec_dir=spec_dir,
        ledger_path=run_dir / "ledger" / "submissions.jsonl",
        work_dirs=[],
        arm="ga_map_elites",
        token_counter=ledger.current_tokens,
        started_monotonic=ledger.started,
        qarena_dir=qarena_dir,
    )
    pool_seeds = list(seed_pool or [])
    island_pool: list[int | None] = [None for _ in range(num_islands)]
    reseed_log: list[dict[str, Any]] = []
    if seed_dir is not None:
        seed_art = seed_dir / "artifact.json"
        if not any(r.get("actor") == "seed" for r in daemon.records):
            seed_res = daemon.verify_host_file(seed_art, actor="seed", origin="seed")
        else:
            seed_res = verify_artifact(problem, seed_art, spec_dir, qarena_dir=qarena_dir)
        dims, feats = map_elites_features(seed_res)
        for island_idx in range(num_islands):
            if island_idx > 0 and island_idx - 1 < len(pool_seeds):
                continue
            archive.admit(
                ArchiveEntry(
                    entry_id=f"seed_i{island_idx}",
                    island=island_idx,
                    code_path=str(seed_dir / "solution.py"),
                    artifact_sha256=seed_res.artifact_sha256,
                    status=seed_res.status,
                    score=score_result(seed_res),
                    primary_cost=seed_res.primary_cost,
                    secondary_cost=seed_res.secondary_cost,
                    features=feats,
                    origin="seed",
                    parent_id=None,
                    graph=entry_graph(seed_res, seed_art),
                ),
                dims,
            )
        if not discoveries_path.is_file() and seed_md_text:
            discoveries_path.write_text(f"{seed_md_text[:4000]}\n", encoding="utf-8")
    main_graph_key = _artifact_graph_key(seed_dir / "artifact.json") if seed_dir is not None else None

    def seed_island_from_pool(island_idx: int, pool_k: int) -> ArchiveEntry:
        item = pool_seeds[pool_k]
        path = Path(item["artifact_path"])
        actor = f"seed_pool{pool_k}"
        if not any(r.get("actor") == actor for r in daemon.records):
            res = daemon.verify_host_file(path, actor=actor, origin="seed")
        else:
            res = verify_artifact(problem, path, spec_dir, qarena_dir=qarena_dir)
        dims, feats = map_elites_features(res)
        entry = ArchiveEntry(
            entry_id=f"pool{pool_k}_i{island_idx}", island=island_idx, code_path=str(item["solution_py"]),
            artifact_sha256=res.artifact_sha256, status=res.status, score=score_result(res),
            primary_cost=res.primary_cost, secondary_cost=res.secondary_cost,
            features=feats, origin="seed_pool", parent_id=None, graph=entry_graph(res, path),
        )
        archive.reseed(island_idx, entry, dims, reseed_after)
        island_pool[island_idx] = pool_k
        return entry

    for island_idx in range(1, num_islands):
        if island_idx - 1 < len(pool_seeds):
            seed_island_from_pool(island_idx, island_idx - 1)
    next_pool = min(len(pool_seeds), max(0, num_islands - 1))
    daemon.start()
    migration_log: list[dict[str, Any]] = []
    notes_lock = threading.Lock()

    def locked_out(island_idx: int, res: VerificationResult, art_file: Path) -> bool:
        """True when a quarantined island produced a circuit on the main seed CZ graph."""
        if main_graph_key is None or archive.quarantine[island_idx] <= 0 or res.status != "accepted":
            return False
        key = _artifact_graph_key(art_file)
        return key is not None and same_cz_graph(key, main_graph_key)

    round_counts = {"done": 0, "limited": 0, "new_graph": 0}

    def count_session(**kinds: bool) -> None:
        with notes_lock:
            for kind, hit in kinds.items():
                round_counts[kind] += int(hit)

    def run_one_iteration(round_idx: int, island_idx: int, iter_idx: int, migration_brief: str) -> None:
        tag = f"r{round_idx}_i{island_idx}_it{iter_idx}"
        session_dir = sessions_root / tag
        saved_code = solutions_dir / f"{tag}.py"
        art_file = session_dir / "artifact.json"
        if saved_code.is_file() and f"ga_{tag}" in ledger.completed_actors:
            # Replay completed iteration into the archive without re-running Codex or duplicating ledger rows.
            if art_file.is_file():
                res = verify_artifact(problem, art_file, spec_dir, qarena_dir=qarena_dir)
            else:
                res = VerificationResult(problem, "", "rejected", None, None, {}, "Resumed without artifact.json", "")
            dims, feats = map_elites_features(res)
            if not locked_out(island_idx, res, art_file):
                archive.admit(
                    ArchiveEntry(
                        entry_id=tag, island=island_idx, code_path=str(saved_code),
                        artifact_sha256=res.artifact_sha256, status=res.status, score=score_result(res),
                        primary_cost=res.primary_cost, secondary_cost=res.secondary_cost,
                        features=feats, origin="within-team", parent_id=None,
                        graph=entry_graph(res, art_file),
                    ),
                    dims,
                )
            count_session(done=True)
            return
        if ledger.is_exhausted():
            return
        if session_dir.exists():
            shutil.rmtree(session_dir)
        family = archive.sample_family(island_idx, families)
        session_dir.mkdir(parents=True, exist_ok=True)
        daemon.add_work_dir(session_dir)

        if graph_mode:
            parent, diverse, new_graph = archive.sample_graph_parents(island_idx)
        else:
            parent, diverse = archive.sample_parents(island_idx)
            new_graph = False
        parent_code = (
            Path(parent.code_path).read_text(encoding="utf-8", errors="replace")
            if parent and Path(parent.code_path).is_file()
            else ""
        )
        diverse_code = (
            Path(diverse.code_path).read_text(encoding="utf-8", errors="replace")
            if diverse and Path(diverse.code_path).is_file()
            else ""
        )
        parent_dir = sessions_root / Path(parent.code_path).stem if parent else None
        if parent_dir is not None and parent_dir.is_dir():
            _copy_parent_workspace(parent_dir, session_dir)
        if parent_code:
            (session_dir / "solution.py").write_text(parent_code, encoding="utf-8")
        if diverse_code:
            (session_dir / "diverse_elite.py").write_text(diverse_code, encoding="utf-8")
        if new_graph:
            (session_dir / "known_graphs.json").write_text(json.dumps(archive.known_graphs(), indent=2), encoding="utf-8")
            count_session(new_graph=True)

        with notes_lock:
            notes_text = (
                "### Discoveries\n" + _read_tail(discoveries_path, 6000)
                + "\n### Dead ends\n" + _read_tail(dead_ends_path, 6000)
                + (f"\n### Cross-island migration note\n{migration_brief}\n" if migration_brief else "")
            )
        origin = "migration" if (parent and parent.origin == "migration") else "within-team"
        effective_sec = int(min(session_seconds, max(10.0, ledger.remaining_wall_seconds())))
        prompt = ITERATION_PROMPT.format(
            island=island_idx,
            family_name=family["name"],
            seconds=effective_sec,
            eval_timeout=int(eval_timeout_seconds),
            strategy=family["strategy"],
            island_note=_island_note(island_pool[island_idx] if archive.quarantine[island_idx] > 0 else None)
            + (NEW_GRAPH_NOTE if new_graph else ""),
            origin=origin,
            parent_score=parent.score if parent else 0.0,
            parent_primary=parent.primary_cost if parent else None,
            parent_secondary=parent.secondary_cost if parent else None,
            parent_section=_format_code_section(
                parent_code,
                disk_path="/work/solution.py",
                empty_note="No valid parent yet. Write `/work/solution.py` from scratch.",
            ),
            diverse_label=f"primary={diverse.primary_cost}, features={diverse.features}" if diverse else "none",
            diverse_section=_format_code_section(
                diverse_code,
                disk_path="/work/diverse_elite.py",
                empty_note="No diverse elite yet.",
            ),
            notes=notes_text,
            problem_md=problem_md,
        )
        session = worker.run_session(
            actor=f"ga_{tag}",
            prompt=prompt,
            work_dir=session_dir,
            spec_dir=spec_dir,
            helper_dir=helper_dir,
            log_dir=run_dir / "logs" / tag,
            timeout_seconds=float(effective_sec),
            extra_ro_binds=extra_ro,
        )
        if session.rate_limited:
            # A limit outage is not a try, and the unchanged parent must not enter the archive.
            count_session(limited=True)
            return
        count_session(done=True)
        with notes_lock:
            _append_notes(session_dir, discoveries_path, dead_ends_path, tag)

        sol_file = session_dir / "solution.py"
        art_file = session_dir / "artifact.json"
        if not sol_file.is_file():
            return
        saved_code = solutions_dir / f"{tag}.py"
        saved_code.write_text(sol_file.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")

        # Execute solution.py cleanly offline to check reproducibility without adding duplicate ledger rows.
        ok, err_msg = run_isolated_script(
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
        if not ok:
            res = VerificationResult(problem, "", "rejected", None, None, {}, err_msg, "")
        else:
            checked = verify_artifact(problem, art_file, spec_dir, qarena_dir=qarena_dir)
            if checked.status == "accepted" and daemon.has_accepted(f"ga_{tag}", checked.artifact_sha256):
                res = checked
            else:
                res = daemon.verify_host_file(art_file, actor=f"ga_{tag}", origin=origin)
        dims, feats = map_elites_features(res)
        entry = ArchiveEntry(
            entry_id=tag,
            island=island_idx,
            code_path=str(saved_code),
            artifact_sha256=res.artifact_sha256,
            status=res.status,
            score=score_result(res),
            primary_cost=res.primary_cost,
            secondary_cost=res.secondary_cost,
            features=feats,
            origin=origin,
            parent_id=parent.entry_id if parent else None,
            graph=entry_graph(res, art_file),
        )
        if not locked_out(island_idx, res, art_file):
            archive.admit(entry, dims)

    try:
        migration_brief = ""
        stopped_early = None
        best_so_far = archive.best_primary()
        idle_rounds = 0
        for round_idx in range(1, rounds + 1):
            if ledger.is_exhausted():
                break
            for key in round_counts:
                round_counts[key] = 0
            for iter_idx in range(1, iterations_per_round + 1):
                if ledger.is_exhausted():
                    break
                archive.begin_batch()
                workers = max(1, min(parallel_islands, num_islands))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [
                        pool.submit(run_one_iteration, round_idx, island_idx, iter_idx, migration_brief)
                        for island_idx in range(num_islands)
                    ]
                    for fut in futures:
                        fut.result()
            if round_counts["limited"] and not round_counts["done"]:
                continue  # every session was rate limited: this round says nothing about stagnation
            archive.end_round()
            if graph_mode:
                print(
                    f"[ga-graphs] r{round_idx} graphs={archive.summary()['graphs']} "
                    f"new_graph_sessions={round_counts['new_graph']}",
                    flush=True,
                )
            if reseed_after > 0:
                for island_idx in range(1, num_islands):
                    if next_pool >= len(pool_seeds):
                        break
                    if archive.stagnant_rounds[island_idx] < reseed_after or archive.quarantine[island_idx] > 0:
                        continue
                    entry = seed_island_from_pool(island_idx, next_pool)
                    reseed_log.append(
                        {"round": round_idx, "island": island_idx, "pool_k": next_pool, "primary_cost": entry.primary_cost}
                    )
                    print(
                        f"[ga-reseed] r{round_idx} island {island_idx} <- pool{next_pool} primary={entry.primary_cost}",
                        flush=True,
                    )
                    next_pool += 1
            current = archive.best_primary()
            if current is not None and (best_so_far is None or current < best_so_far * (1 - REL_IMPROVEMENT)):
                idle_rounds = 0
            else:
                idle_rounds += 1
            if current is not None and (best_so_far is None or current < best_so_far):
                best_so_far = current
            # Past runs had later records after at most 4 idle rounds, so 5 loses none of them.
            if patience > 0 and idle_rounds >= patience:
                stopped_early = round_idx
                print(f"[ga-patience] stop after r{round_idx}: no improvement in {idle_rounds} rounds", flush=True)
                break
            if round_idx < rounds and not ledger.is_exhausted():
                migs = archive.migrate_ring()
                migration_log.append({"round": round_idx, "migrations": migs})
                mig_actor = f"ga_migration_r{round_idx}"
                if mig_actor in cached_orch:
                    migration_brief = cached_orch[mig_actor]
                else:
                    summary_json = json.dumps(archive.summary(), indent=2)
                    migration_brief = orchestrator.ask(
                        "Summarize key lessons from a 4-island MAP-Elites round in at most 8 concise lines.",
                        f"Round {round_idx} archive:\n{summary_json}\n\nDiscoveries:\n{_read_tail(discoveries_path, 6000)}\n"
                        f"Dead ends:\n{_read_tail(dead_ends_path, 6000)}",
                        actor=mig_actor,
                        max_tokens=65536,
                    )
    finally:
        daemon.stop()

    archive_summary = archive.summary()
    (run_dir / "archive_summary.json").write_text(json.dumps(archive_summary, indent=2) + "\n", encoding="utf-8")
    summary = {
        "arm": "ga_map_elites",
        "problem": problem,
        "families": families,
        "migrations": migration_log,
        "reseeds": reseed_log,
        "seed_pool_size": len(pool_seeds),
        "archive": archive_summary,
        "total_tokens": ledger.current_tokens(),
        "total_subagent_spawns": ledger.subagent_spawns,
        "submissions": len(daemon.records),
        "best": daemon.best,
        "stopped_by_quota": bool(ledger.quota_guard and ledger.quota_guard.stop_triggered),
        "stopped_early": stopped_early,
        "rate_limited": bool(getattr(ledger, "rate_limited_actors", None)),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
