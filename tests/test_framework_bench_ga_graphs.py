"""GA arm: CZ graph niches, parent sampling, workspace continuation, patience and rate limits."""
from __future__ import annotations

import json
import os
from pathlib import Path

from tools.framework_bench.arm_ga import (
    GRAPH_PROBLEMS,
    ArchiveEntry,
    MapElitesArchive,
    _copy_parent_workspace,
    run_ga_map_elites,
)
from tools.framework_bench.llm import BudgetLedger, CodexWorker, OrchestratorClient, WorkerResult
from tools.framework_bench.problems import prepare_spec
from tools.framework_bench.seed_pool import cz_graph_key

DIMS = ["f0", "f1"]
PATH = ((0, 1), (1, 2), (2, 3))
PATH_RELABELED = ((0, 2), (1, 2), (1, 3))
STAR = ((0, 1), (0, 2), (0, 3))
TRIANGLE = ((0, 1), (0, 2), (1, 2))


def entry(eid, island, cost, graph, origin="within-team"):
    return ArchiveEntry(
        eid, island, f"{eid}.py", f"sha_{eid}", "accepted", 1.0 / cost, cost, 1.0,
        {"f0": 5.0, "f1": 5.0}, origin, None, graph,
    )


def seeded(num_islands=8, graphs=(PATH,), **kwargs):
    arch = MapElitesArchive(num_islands=num_islands, bins=4, seed=1, **kwargs)
    for island in range(num_islands):
        arch.admit(entry(f"seed{island}", island, 10.0, graphs[0], "seed"), DIMS)
    return arch


def one_batch(arch, islands=None):
    arch.begin_batch()
    return [arch.sample_graph_parents(i) for i in (islands if islands is not None else range(arch.num_islands))]


def test_cz_graph_key_reads_u_ops_of_bell_u_artifacts():
    art = {"bell_ops": [["cz", 0, 1]], "u_ops": [["u", 0, 0, 0, 0], ["cz", 3, 2], ["cz", 2, 3]]}
    assert cz_graph_key(art) == ((2, 3),)
    assert cz_graph_key({"ops": [["cz", 1, 0]], "u_ops": [["cz", 2, 3]]}) == ((0, 1),)


def test_isomorphic_graphs_share_a_cell_and_equal_counts_do_not():
    arch = MapElitesArchive(num_islands=1, bins=4)
    arch.admit(entry("a", 0, 10.0, PATH), DIMS)
    arch.admit(entry("b", 0, 8.0, PATH_RELABELED), DIMS)
    assert [e.entry_id for e in arch.grids[0].values()] == ["b"]
    # Same 3 edges and same features, other graph: a second niche.
    arch.admit(entry("c", 0, 12.0, STAR), DIMS)
    assert sorted(e.entry_id for e in arch.grids[0].values()) == ["b", "c"]
    # A worse circuit on a known graph does not enter its cell.
    assert arch.admit(entry("d", 0, 9.0, PATH), DIMS)[0] is False


def test_binned_entries_keep_bin_cells():
    arch = MapElitesArchive(num_islands=1, bins=4)
    for i, f in enumerate((0.0, 10.0)):
        arch.admit(ArchiveEntry(f"e{i}", 0, "x.py", f"s{i}", "accepted", 1.0 + i, 1.0, 1.0, {"f0": f, "f1": f}, "within-team", None), DIMS)
    assert all(isinstance(c[0], int) for c in arch.grids[0])
    assert len(arch.grids[0]) == 2 and arch.summary()["graphs"] == 0
    assert "qrom" not in GRAPH_PROBLEMS and "croute" not in GRAPH_PROBLEMS
    assert GRAPH_PROBLEMS == {"bruzda60", "ame46_routed", "ame46_bellu"}


def idle_of(arch):
    return [s["idle"] for s in arch.summary()["graph_stats"]]


def test_graph_counter_resets_and_is_rebuilt_by_replay():
    entries = [
        entry("s", 0, 10.0, PATH, "seed"),
        entry("a", 0, 10.0, PATH),
        entry("b", 0, 10.0, PATH),
        entry("p", 0, 10.0, PATH, "seed_pool"),
        entry("m", 0, 10.0, PATH, "migration"),
        entry("star", 0, 20.0, STAR),
    ]
    arch = MapElitesArchive(num_islands=1, bins=4)
    for item in entries:
        arch.admit(item, DIMS)
    # Path: 2 counted entries. Star: a new class starts at 0.
    assert sorted(idle_of(arch)) == [0, 2]
    arch.admit(entry("c", 0, 9.9999999, PATH), DIMS)  # below the 1e-6 threshold
    assert sorted(idle_of(arch)) == [0, 3]
    arch.admit(entry("d", 0, 9.0, PATH), DIMS)
    assert sorted(idle_of(arch)) == [0, 0]
    replay = MapElitesArchive(num_islands=1, bins=4)
    for item in entries + [entry("c", 0, 9.9999999, PATH), entry("d", 0, 9.0, PATH)]:
        replay.admit(item, DIMS)
    assert replay.summary()["graph_stats"] == arch.summary()["graph_stats"]


def test_one_batch_gives_cap_sessions_to_the_seed_graph_and_the_rest_to_new_graphs():
    arch = seeded(8)
    out = one_batch(arch)
    assert [new for _, _, new in out].count(False) == 3  # cap = ceil(8 / 3)
    assert [new for _, _, new in out].count(True) == 5
    assert all(parent.graph == PATH for parent, _, _ in out)
    # The next batch starts with fresh counters.
    assert [new for _, _, new in one_batch(arch)].count(False) == 3


def test_exhausted_best_graph_still_gets_one_session_per_batch():
    arch = seeded(8)
    for i in range(6):  # limit = 2 * cap = 6
        arch.admit(entry(f"w{i}", 0, 10.0, PATH), DIMS)
    for _ in range(2):
        out = one_batch(arch)
        assert [new for _, _, new in out].count(False) == 1
        assert [new for _, _, new in out].count(True) == 7


def test_worse_but_fresh_graph_gets_sessions():
    arch = seeded(8)
    arch.admit(entry("star", 3, 20.0, STAR), DIMS)
    for i in range(6):
        arch.admit(entry(f"w{i}", 0, 10.0, PATH), DIMS)
    out = one_batch(arch)
    graphs = [(parent.graph, new) for parent, _, new in out]
    assert graphs.count((PATH, False)) == 1
    assert graphs.count((STAR, False)) == 3
    assert sum(new for _, new in graphs) == 4
    # A new-graph session sees another graph as the diverse elite.
    parent, diverse, new = next(item for item in out if item[2])
    assert diverse is not None and diverse.graph != parent.graph


def test_quarantine_isolates_graph_parents():
    arch = seeded(4)
    arch.reseed(1, entry("pool", 1, 30.0, STAR, "seed_pool"), DIMS, rounds=3)
    for _ in range(4):
        out = one_batch(arch)
        assert out[1][0].graph == STAR  # the quarantined island sees only its own elites
        assert all(out[i][0].graph == PATH for i in (0, 2, 3))
    # The quarantined island does not get the global-best rule.
    arch.begin_batch()
    assert arch.sample_graph_parents(1)[2] is False


def test_empty_archive_returns_invalid_best_and_graph_entries_do_not_migrate():
    arch = MapElitesArchive(num_islands=2, bins=4)
    bad = ArchiveEntry("bad", 0, "bad.py", "", "rejected", 0.1, None, None, {}, "within-team", None)
    arch.admit(bad, DIMS)
    assert arch.sample_graph_parents(0) == (bad, None, False)
    seeded_arch = seeded(3)
    seeded_arch.admit(entry("better", 0, 5.0, STAR), DIMS)
    before = [dict(g) for g in seeded_arch.grids]
    assert seeded_arch.migrate_ring() == []
    assert seeded_arch.grids == before


def test_copy_parent_workspace_skips_links_hidden_and_large_files(tmp_path: Path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "tools" / "__pycache__").mkdir(parents=True)
    dst.mkdir()
    (src / "solution.py").write_text("sol")
    (src / "notes.txt").write_text("DISCOVERY: x")
    (src / "tools" / "notes.txt").write_text("inner")
    (src / "tools" / "helper.py").write_text("h")
    (src / "tools" / "__pycache__" / "h.pyc").write_text("c")
    (src / ".hidden").write_text("no")
    (src / "diverse_elite.py").write_text("no")
    (src / "known_graphs.json").write_text("no")
    (src / "big.bin").write_bytes(b"0" * (5 * 1024 * 1024 + 1))
    (tmp_path / "secret.txt").write_text("host")
    os.symlink(tmp_path / "secret.txt", src / "link.txt")
    os.symlink(tmp_path, src / "linkdir")
    _copy_parent_workspace(src, dst)
    names = sorted(str(p.relative_to(dst)) for p in dst.rglob("*"))
    assert names == ["parent_notes.txt", "solution.py", "tools", "tools/helper.py", "tools/notes.txt"]


# ---------------------------------------------------------------------------
# End-to-end runs with the mock worker
# ---------------------------------------------------------------------------

SOL_10 = "import json, sys\nopen(sys.argv[2], 'w').write(json.dumps({'placement': [0, 1, 2], 'layers': [[['G', 0], ['S', 1, 2], ['G', 1], ['G', 2]]]}))\n"
SOL_7 = "import json, sys\nopen(sys.argv[2], 'w').write(json.dumps({'placement': [0, 1, 2], 'layers': [[['G', 0], ['GS', 2], ['G', 1]]]}))\n"


def make_run(tmp_path: Path, mock, *, resume: bool = False, name: str = "run"):
    spec_dir = tmp_path / "spec"
    if not spec_dir.is_dir():
        prepare_spec("croute", spec_dir, instance="cr-path3")
    run_dir = tmp_path / name
    run_dir.mkdir(exist_ok=True)
    ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=500000, max_wall_seconds=300, resume=resume)
    orch = OrchestratorClient(ledger=ledger, arm="ga_map_elites", backend="mock")
    worker = CodexWorker(ledger=ledger, arm="ga_map_elites", backend="mock", mock_runner=mock, sleep_fn=lambda _s: None)
    return dict(
        problem="croute", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, worker=worker, orchestrator=orch,
        num_islands=2, iterations_per_round=1, parallel_islands=1,
    )


def result(actor, *, limited=False):
    return WorkerResult(actor, 0, False, limited, 0.1, input_tokens=10, output_tokens=5)


def test_child_session_gets_the_workspace_of_the_parent_session(tmp_path: Path):
    seen = {}

    def mock(work_dir, _spec, actor, prompt):
        (work_dir / "solution.py").write_text(SOL_7 if "_i0_" in actor else SOL_10)
        if actor.startswith("ga_r1_"):
            (work_dir / "tool.txt").write_text(actor)
            (work_dir / "notes.txt").write_text("DISCOVERY: found tool")
        else:
            seen[actor] = ((work_dir / "tool.txt").read_text(), (work_dir / "parent_notes.txt").is_file(), "parent_notes.txt" in prompt)
        return result(actor)

    run_ga_map_elites(rounds=2, patience=0, **make_run(tmp_path, mock))
    for tool, notes_file, notes_in_prompt in seen.values():
        assert tool.startswith("ga_r1_") and notes_file and notes_in_prompt


def test_patience_stops_the_run_and_survives_resume(tmp_path: Path):
    calls = []

    def mock(work_dir, _spec, actor, prompt):
        calls.append(actor)
        (work_dir / "solution.py").write_text(SOL_10)
        return result(actor)

    summary = run_ga_map_elites(rounds=6, patience=2, **make_run(tmp_path, mock))
    # Round 1 sets the first best, rounds 2 and 3 do not improve.
    assert summary["stopped_early"] == 3 and len(calls) == 6
    assert summary["rate_limited"] is False
    resumed = run_ga_map_elites(rounds=6, patience=2, **make_run(tmp_path, mock, resume=True))
    assert resumed["stopped_early"] == 3 and len(calls) == 6
    full = run_ga_map_elites(rounds=4, patience=0, **make_run(tmp_path, mock, name="run_full"))
    assert full["stopped_early"] is None and len(calls) == 6 + 8


def test_rate_limited_session_is_not_admitted_and_its_round_does_not_count(tmp_path: Path):
    def mock(work_dir, _spec, actor, prompt):
        (work_dir / "solution.py").write_text(SOL_10)
        if actor.startswith(("ga_r1_", "ga_r2_")) or "_i1_" in actor and actor.startswith("ga_r3_"):
            run["ledger"].rate_limited_actors.add(actor)
            return result(actor, limited=True)
        return result(actor)

    run = make_run(tmp_path, mock)
    summary = run_ga_map_elites(rounds=5, patience=1, **run)
    # Rounds 1 and 2 are fully limited (skipped). Round 3 runs one session: the first best, no idle round.
    # Round 4 does not improve, so the run stops there.
    assert summary["stopped_early"] == 4
    assert summary["archive"]["total_evaluated"] == 1 + 2
    assert summary["rate_limited"] is True
    assert not (tmp_path / "run" / "solutions" / "r1_i0_it1.py").exists()


def test_graph_problem_run_writes_known_graphs_and_prompt_note(tmp_path: Path):
    from tests.test_framework_bench import _build_two_qutrit_artifact

    spec_dir = tmp_path / "spec_g"
    prepare_spec("ame46_routed", spec_dir, instance="two_qutrit@iqm_garnet", encoding_mode="free")
    art_text = json.dumps(_build_two_qutrit_artifact(spec_dir, routing_arch="iqm_garnet"))
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "artifact.json").write_text(art_text)
    (seed_dir / "solution.py").write_text("# MAIN\n")
    solution = f"import sys\nopen(sys.argv[2], 'w').write({art_text!r})\n"
    seen = {}

    def mock(work_dir, _spec, actor, prompt):
        (work_dir / "solution.py").write_text(solution)
        kg = work_dir / "known_graphs.json"
        seen[actor] = ("New graph task" in prompt, json.loads(kg.read_text()) if kg.is_file() else None)
        return result(actor)

    run_dir = tmp_path / "run_g"
    run_dir.mkdir()
    ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=500000, max_wall_seconds=300)
    orch = OrchestratorClient(ledger=ledger, arm="ga_map_elites", backend="mock")
    worker = CodexWorker(ledger=ledger, arm="ga_map_elites", backend="mock", mock_runner=mock)
    summary = run_ga_map_elites(
        problem="ame46_routed", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, worker=worker,
        orchestrator=orch, num_islands=3, rounds=1, iterations_per_round=1, parallel_islands=1,
        seed_dir=seed_dir, patience=0,
    )
    # 3 islands: cap = 1, so one session extends the seed graph and two look for a new graph.
    assert sorted(note for note, _ in seen.values()) == [False, True, True]
    known = next(kg for note, kg in seen.values() if note)
    assert len(known) == 1 and known[0]["edges"] and known[0]["best_primary_cost"] is not None
    assert summary["archive"]["graphs"] == 1
