"""Seed pool for the GA arm: circuits with different CZ graphs, re-embedded on the target QPU."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

import rustworkx as rx

from .problems import verify_artifact
from .sandbox import _artifact_file_for_record

_POOL_SOLUTION_PY = (
    "from pathlib import Path\n"
    "import shutil\n"
    "import sys\n\n\n"
    "def main() -> None:\n"
    "    shutil.copy2(Path('/seed/pool/{k}/artifact.json'), Path(sys.argv[2]))\n\n\n"
    'if __name__ == "__main__":\n'
    "    main()\n"
)


def cz_graph_key(artifact: dict) -> tuple[tuple[int, int], ...]:
    """Return the sorted unique logical CZ pairs of an artifact (`ops`, or `u_ops` for Bell+U artifacts)."""
    ops = artifact["ops"] if "ops" in artifact else artifact.get("u_ops", [])
    pairs = {
        (min(int(op[1]), int(op[2])), max(int(op[1]), int(op[2])))
        for op in ops
        if op and op[0] == "cz"
    }
    return tuple(sorted(pairs))


def _key_graph(key: tuple[tuple[int, int], ...]) -> rx.PyGraph:
    nodes = sorted({q for edge in key for q in edge})
    index = {q: i for i, q in enumerate(nodes)}
    graph = rx.PyGraph(multigraph=False)
    graph.add_nodes_from(range(len(nodes)))
    graph.add_edges_from_no_data([(index[a], index[b]) for a, b in key])
    return graph


def same_cz_graph(a: tuple[tuple[int, int], ...], b: tuple[tuple[int, int], ...]) -> bool:
    """True when two CZ graph keys are isomorphic, so a qubit relabeling maps one onto the other."""
    if a == b:
        return True
    if len(a) != len(b):
        return False
    return rx.is_isomorphic(_key_graph(a), _key_graph(b))


def best_embedding(
    artifact: dict,
    arch: dict,
    *,
    max_mappings: int = 200_000,
    time_limit_seconds: float = 20.0,
) -> list[int] | None:
    """Return the physical_qubits list with the best estimated success, or None if no embedding exists."""
    width = int(artifact["num_qubits"])
    cz_errors: dict[str, float] = arch["cz_errors"]
    one_q: list[float] = arch["one_q_errors"]
    k = 2 if arch.get("vendor") == "ibm" else 1
    chip = rx.PyGraph(multigraph=False)
    chip.add_nodes_from(range(int(arch["num_qubits"])))
    for key, err in cz_errors.items():
        a, b = (int(x) for x in key.split("-"))
        if err < 1.0 and one_q[a] < 1.0 and one_q[b] < 1.0:
            chip.add_edge(a, b, None)
    logical = rx.PyGraph(multigraph=False)
    logical.add_nodes_from(range(width))
    ops = artifact.get("ops", [])
    cz_count: Counter[tuple[int, int]] = Counter(
        (min(int(o[1]), int(o[2])), max(int(o[1]), int(o[2]))) for o in ops if o and o[0] == "cz"
    )
    u_count: Counter[int] = Counter(int(o[1]) for o in ops if o and o[0] == "u")
    for a, b in cz_count:
        logical.add_edge(a, b, None)

    best: tuple[float, list[int]] | None = None
    deadline = time.monotonic() + time_limit_seconds
    mappings = rx.vf2_mapping(chip, logical, subgraph=True, induced=False, id_order=False)
    for seen, mapping in enumerate(mappings):
        if seen >= max_mappings or time.monotonic() > deadline:
            break
        phys_of = {lq: pq for pq, lq in mapping.items()}
        phys = [phys_of[q] for q in range(width)]
        score = 0.0
        for (a, b), mult in cz_count.items():
            pa, pb = phys[a], phys[b]
            score += mult * math.log1p(-float(cz_errors[f"{min(pa, pb)}-{max(pa, pb)}"]))
        for q, cnt in u_count.items():
            score += cnt * k * math.log1p(-float(one_q[phys[q]]))
        if best is None or score > best[0]:
            best = (score, phys)
    return None if best is None else best[1]


def _harvest(sources: list[Path], state: str, exclude: set) -> dict[tuple, tuple[dict, str, str]]:
    """Map each new CZ graph key to (artifact, source trial, actor) with the fewest CZ ops."""
    found: dict[tuple, tuple[dict, str, str]] = {}
    class_of: dict[tuple, tuple] = {}
    seen_excluded: set[tuple] = set()
    for source in sources:
        for cfg_path in sorted(Path(source).rglob("config.json")):
            trial_dir = cfg_path.parent
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            problem, instance = cfg.get("problem"), str(cfg.get("instance") or "")
            if not (
                (problem == "ame46_routed" and instance.partition("@")[0] == state)
                or (problem == "bruzda60" and instance == state)
            ):
                continue
            sub_path = trial_dir / "ledger" / "submissions.jsonl"
            if not sub_path.is_file():
                continue
            for line in sub_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or row.get("status") != "accepted":
                        continue
                    art_file = _artifact_file_for_record(trial_dir, row)
                    if art_file is None:
                        continue
                    art = json.loads(art_file.read_text(encoding="utf-8"))
                    key = cz_graph_key(art)
                except (OSError, ValueError, TypeError, KeyError, IndexError):
                    continue
                if not key or key in seen_excluded or any(same_cz_graph(key, ex) for ex in exclude):
                    seen_excluded.add(key)
                    continue
                # Relabeled copies of one graph are one basin: group keys by isomorphism class.
                rep = class_of.get(key)
                if rep is None:
                    rep = next((r for r in found if same_cz_graph(key, r)), key)
                    class_of[key] = rep
                n_cz = sum(1 for op in art["ops"] if op[0] == "cz")
                prev = found.get(rep)
                if prev is None or n_cz < sum(1 for op in prev[0]["ops"] if op[0] == "cz"):
                    found[rep] = (art, trial_dir.name, str(row.get("actor") or ""))
    return found


def build_seed_pool(
    sources: list[Path],
    *,
    state: str,
    spec_dir: Path,
    dest_root: Path,
    exclude_graphs: set,
    max_seeds: int = 16,
    max_candidates: int = 120,
) -> list[dict]:
    """Harvest, re-embed and verify circuits with distinct CZ graphs; keep the best `max_seeds`."""
    pool_dir = Path(dest_root) / "pool"
    pool_json = pool_dir / "pool.json"
    if pool_json.is_file():
        return json.loads(pool_json.read_text(encoding="utf-8"))
    arch = json.loads((Path(spec_dir) / "architecture.json").read_text(encoding="utf-8"))
    found = _harvest(list(sources), state, exclude_graphs)
    ranked = sorted(found.items(), key=lambda kv: sum(1 for op in kv[1][0]["ops"] if op[0] == "cz"))
    candidates = ranked[:max_candidates]
    resonator = bool(arch.get("requires_resonator_routing"))
    kept: list[tuple[tuple[float, float], Any, dict, tuple, str, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for idx, (key, (art, trial, actor)) in enumerate(candidates):
            routed = {k: v for k, v in art.items() if k != "physical_qubits"}
            phys = None if resonator else best_embedding(routed, arch)
            variants = [] if phys is None else [{**routed, "physical_qubits": phys}]
            # Qiskit routing compiles away pure-Z gates, so it can beat native scoring for originally routed circuits.
            if phys is None or "physical_qubits" not in art:
                variants.append(routed)
            best_variant = None
            for vidx, cand in enumerate(variants):
                path = Path(tmp) / f"cand{idx}_{vidx}.json"
                path.write_text(json.dumps(cand), encoding="utf-8")
                res = verify_artifact("ame46_routed", path, spec_dir)
                if res.status != "accepted" or res.primary_cost is None:
                    continue
                cost = (res.primary_cost, res.secondary_cost or 0.0)
                if best_variant is None or cost < best_variant[0]:
                    best_variant = (cost, res, cand)
            if best_variant is not None:
                kept.append((*best_variant, key, trial, actor))
    accepted = len(kept)
    kept.sort(key=lambda item: item[0])
    kept = kept[:max_seeds]
    pool: list[dict] = []
    for k, (_, res, cand, key, trial, actor) in enumerate(kept):
        seed_dir = pool_dir / str(k)
        seed_dir.mkdir(parents=True, exist_ok=True)
        art_path, sol_path = seed_dir / "artifact.json", seed_dir / "solution.py"
        art_path.write_text(json.dumps(cand), encoding="utf-8")
        sol_path.write_text(_POOL_SOLUTION_PY.format(k=k), encoding="utf-8")
        pool.append({
            "k": k,
            "artifact_path": str(art_path),
            "solution_py": str(sol_path),
            "primary_cost": res.primary_cost,
            "secondary_cost": res.secondary_cost,
            "artifact_sha256": res.artifact_sha256,
            "native_direct": bool(res.metrics.get("native_direct")),
            "cz_edges": [list(e) for e in key],
            "source_trial": trial,
            "source_actor": actor,
        })
    pool_dir.mkdir(parents=True, exist_ok=True)
    pool_json.write_text(json.dumps(pool, indent=2) + "\n", encoding="utf-8")
    print(
        f"[seed-pool] {state}@{arch.get('architecture')}: graphs={len(found)} "
        f"candidates={len(candidates)} accepted={accepted} kept={len(pool)}",
        flush=True,
    )
    return pool
