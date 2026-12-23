"""Tests for tools.framework_bench verifiers, bwrap isolation, all 3 arms, and reporting."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tools.framework_bench.__main__ import main as bench_main
from tools.framework_bench.ame46_pipeline import build_pipeline_report, run_ame46_pipeline
from tools.framework_bench.analysis import attribution_share, best_at_token_budget, build_report
from tools.framework_bench.arm_deepmind import SharedWiki, run_deepmind_conf
from tools.framework_bench.arm_ga import ArchiveEntry, MapElitesArchive, run_ga_map_elites
from tools.framework_bench.arm_solo import _read_handoff, run_solo
from tools.framework_bench.arm_swarm import run_swarm
from tools.framework_bench.llm import (
    BudgetLedger,
    CodexQuotaGuard,
    CodexWorker,
    OrchestratorClient,
    OrchestratorEndpoint,
    WorkerResult,
    _QuotaLimitError,
    _parse_retry_after_seconds,
    extract_codex_quota_summary,
    merge_codex_telemetry,
    parse_codex_jsonl,
    parse_codex_rollouts,
    parse_orchestrator_endpoint,
)
from tools.framework_bench.problems import (
    generate_croute_instance,
    generate_qrom_table,
    prepare_spec,
    score_result,
    spec_bucket,
    verify_artifact,
)
from tools.framework_bench.sandbox import (
    VerifierDaemon,
    bwrap_command,
    install_submit_helper,
    prepare_ame46_baseline_seed,
    prepare_seed_dir,
    run_isolated_script,
)


# ---------------------------------------------------------------------------
# 1. Normative QArena generators and verifiers
# ---------------------------------------------------------------------------


def test_qrom_generators_match_qarena_distinct_counts():
    """Verify exact distinct-word counts published on qarena.ai/b/qrom."""
    t8 = generate_qrom_table("pair08-b16-small")["data"]
    assert len(t8) == 256
    assert len(set(t8)) == 95
    # Verify symmetry under u <-> v.
    for v in range(16):
        for u in range(16):
            assert t8[u + 16 * v] == t8[v + 16 * u]

    t12 = generate_qrom_table("pair12-b32-wide")["data"]
    assert len(t12) == 4096
    assert len(set(t12)) == 1303

    t16_small = generate_qrom_table("pair16-b16-small")["data"]
    assert len(t16_small) == 65536
    assert len(set(t16_small)) == 2344

    t16_wide = generate_qrom_table("pair16-b16-wide")["data"]
    assert len(t16_wide) == 65536
    assert len(set(t16_wide)) == 25862


def test_qrom_verifier_reversible_and_mx(tmp_path: Path):
    # gray2-a1: table [0, 1, 3, 2] -> out0 = x0 ^ x1, out1 = x1
    spec_rev = tmp_path / "spec_rev"
    prepare_spec("qrom", spec_rev, instance="gray2-a1")
    art = tmp_path / "gray_ok.json"
    art.write_text(json.dumps({"ancillas": 0, "ops": [["CX", 0, 2], ["CX", 1, 2], ["CX", 1, 3]]}), encoding="utf-8")
    res = verify_artifact("qrom", art, spec_rev)
    assert res.status == "accepted"
    assert res.primary_cost == 0.0
    assert res.secondary_cost == 3.0

    # Reject duplicate JSON keys and bool-as-int.
    dup = tmp_path / "dup.json"
    dup.write_text('{"ancillas": 0, "ancillas": 0, "ops": []}', encoding="utf-8")
    assert verify_artifact("qrom", dup, spec_rev).status == "rejected"

    bad_bool = tmp_path / "bool.json"
    bad_bool.write_text('{"ancillas": true, "ops": []}', encoding="utf-8")
    assert verify_artifact("qrom", bad_bool, spec_rev).status == "rejected"

    # Test -mx temporary AND uncomputation with PZ phase fix vs missing phase fix.
    spec_mx = tmp_path / "spec_mx"
    prepare_spec("qrom", spec_mx, instance="gray2-a1-mx")
    # Load [0, 1, 3, 2] while needlessly using temporary AND on wire 4 with valid PZ fix.
    # For x=3 (x0=1, x1=1), wire 4 becomes x0*x1; measure MX 4, reset RZ 4, then apply PZ on x0*x1?
    # Better: compute out0 = x0 ^ x1, out1 = x1, plus compute+uncompute AND(x0,x1) via MX+RZ+PZ on a custom 2-bit table.
    spec_custom = tmp_path / "spec_custom_mx"
    spec_custom.mkdir()
    # Exact example from qarena.ai/b/qrom: table [0, 2, 0, 3], out0 = x0*x1, out1 = x0
    (spec_custom / "meta.json").write_text(json.dumps({"problem": "qrom", "instance": "custom-mx"}), encoding="utf-8")
    (spec_custom / "instance.json").write_text(
        json.dumps({"instance": "custom-mx", "a": 2, "b": 2, "ancillas_max": 1, "mx": True, "data": [0, 2, 0, 3]}),
        encoding="utf-8",
    )
    ok_mx = tmp_path / "ok_mx.json"
    ok_mx.write_text(
        json.dumps({"ancillas": 1, "ops": [["CCX", 0, 1, 4], ["CX", 4, 2], ["CX", 0, 3], ["MX", 4], ["RZ", 4], ["PZ", 2, [0], 1]]}),
        encoding="utf-8",
    )
    res_mx = verify_artifact("qrom", ok_mx, spec_custom)
    assert res_mx.status == "accepted"
    assert res_mx.primary_cost == 1.0

    # Missing PZ correction must be rejected for address-dependent sign.
    bad_mx = tmp_path / "bad_mx.json"
    bad_mx.write_text(
        json.dumps({"ancillas": 1, "ops": [["CCX", 0, 1, 4], ["CX", 4, 2], ["CX", 0, 3], ["MX", 4], ["RZ", 4]]}),
        encoding="utf-8",
    )
    res_bad = verify_artifact("qrom", bad_mx, spec_custom)
    assert res_bad.status == "rejected"
    assert "sign" in res_bad.reason.lower()


def test_croute_generator_and_verifier(tmp_path: Path):
    # Normative cr-path3 example scores exactly 7 CX and depth 7.
    spec_dir = tmp_path / "spec_path3"
    prepare_spec("croute", spec_dir, instance="cr-path3")
    art = tmp_path / "path3.json"
    art.write_text(json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]}), encoding="utf-8")
    res = verify_artifact("croute", art, spec_dir)
    assert res.status == "accepted"
    assert res.primary_cost == 7.0
    assert res.secondary_cost == 7.0

    # Non-coupled gate must fail.
    bad = tmp_path / "path3_bad.json"
    bad.write_text(json.dumps({"placement": [0, 1, 2], "layers": [[["G", 1], ["G", 0], ["G", 2]]]}), encoding="utf-8")
    assert verify_artifact("croute", bad, spec_dir).status == "rejected"

    # cr64-grid8 normative structure: 4 layers, 96 edges each, 3-regular graph containing full 64-ring.
    grid8 = generate_croute_instance("cr64-grid8")
    assert grid8["width"] == 8 and grid8["height"] == 8
    assert len(grid8["layers"]) == 4
    ring = {tuple(sorted((i, (i + 1) % 64))) for i in range(64)}
    for layer in grid8["layers"]:
        assert len(layer) == 96
        edges = {tuple(e) for e in layer}
        assert ring.issubset(edges)
        deg = [0] * 64
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
        assert all(d == 3 for d in deg)


def test_bruzda60_verifier_and_no_leakage_spec(tmp_path: Path):
    # Test clean spec creation for two_qutrit and exact verification of canonical state prep.
    spec_dir = tmp_path / "spec_2q"
    prepare_spec("bruzda60", spec_dir, instance="two_qutrit", encoding_mode="canonical")
    assert sorted(p.name for p in spec_dir.iterdir()) == ["PROBLEM.md", "meta.json", "tensor.npy"]

    # Build exact 4-qubit state-prep circuit using Qiskit StatePreparation transpiled to u/cz.
    from qiskit import QuantumCircuit, transpile

    tensor = np.load(spec_dir / "tensor.npy")
    logical = (tensor / np.linalg.norm(tensor)).transpose(1, 0).reshape(-1)
    enc = np.zeros((4, 3), dtype=complex)
    enc[0, 0] = enc[1, 1] = enc[2, 2] = 1.0
    ideal = np.kron(enc, enc) @ logical

    qc = QuantumCircuit(4)
    qc.initialize(ideal, [0, 1, 2, 3])
    tqc = transpile(qc.decompose(reps=8), basis_gates=["u", "cz"], optimization_level=1, seed_transpiler=0)
    ops = []
    for item in tqc.data:
        name = item.operation.name
        wires = [tqc.find_bit(q).index for q in item.qubits]
        if name == "cz":
            ops.append(["cz", wires[0], wires[1]])
        elif name == "u":
            ops.append(["u", wires[0], *[float(p) for p in item.operation.params]])
    art = tmp_path / "state_ok.json"
    art.write_text(json.dumps({"num_qubits": 4, "global_phase": float(tqc.global_phase), "ops": ops}), encoding="utf-8")
    res = verify_artifact("bruzda60", art, spec_dir)
    assert res.status == "accepted", res.reason
    assert res.metrics["error_norm"] <= 1e-10
    assert score_result(res) > 1.0

    # Perturbed state must reject with finite F in (0, 1).
    bad_art = tmp_path / "state_bad.json"
    bad_art.write_text(json.dumps({"num_qubits": 4, "ops": [["u", 0, 0.5, 0.0, 0.0]]}), encoding="utf-8")
    bad_res = verify_artifact("bruzda60", bad_art, spec_dir)
    assert bad_res.status == "rejected"
    assert 0.0 < score_result(bad_res) < 0.5

    # Free-encoding mode must reject missing or non-isometric encodings.
    spec_free = tmp_path / "spec_2q_free"
    prepare_spec("bruzda60", spec_free, instance="two_qutrit", encoding_mode="free")
    assert verify_artifact("bruzda60", art, spec_free).status == "rejected"
    enc_pair = np.stack([enc.real, enc.imag], axis=-1)
    art_free = tmp_path / "state_free_ok.json"
    art_free.write_text(
        json.dumps({"num_qubits": 4, "global_phase": float(tqc.global_phase), "ops": ops,
                    "encodings": [enc_pair.tolist(), enc_pair.tolist()]}),
        encoding="utf-8",
    )
    assert verify_artifact("bruzda60", art_free, spec_free).status == "accepted"


def test_min_fidelity_is_set_by_the_spec_for_every_arm(tmp_path: Path):
    # The fidelity threshold lives in the frozen spec, so every arm's verify_artifact call applies it.
    from qiskit import QuantumCircuit, transpile

    exact_spec = tmp_path / "exact"
    prepare_spec("bruzda60", exact_spec, instance="two_qutrit", encoding_mode="canonical")
    tensor = np.load(exact_spec / "tensor.npy")
    logical = (tensor / np.linalg.norm(tensor)).transpose(1, 0).reshape(-1)
    enc = np.eye(4, 3, dtype=complex)
    qc = QuantumCircuit(4)
    qc.initialize(np.kron(enc, enc) @ logical, [0, 1, 2, 3])
    qc.ry(0.4, 0)  # approximate preparation: F < 1
    tqc = transpile(qc.decompose(reps=8), basis_gates=["u", "cz"], optimization_level=1, seed_transpiler=0)
    ops = [["cz", *[tqc.find_bit(q).index for q in it.qubits]] if it.operation.name == "cz"
           else ["u", tqc.find_bit(it.qubits[0]).index, *[float(p) for p in it.operation.params]]
           for it in tqc.data if it.operation.name in ("u", "cz")]
    art = tmp_path / "approx.json"
    art.write_text(json.dumps({"num_qubits": 4, "global_phase": float(tqc.global_phase), "ops": ops}), encoding="utf-8")

    exact = verify_artifact("bruzda60", art, exact_spec)
    assert exact.status == "rejected"
    fid = exact.metrics["F"]
    assert 0.9 < fid < 0.99

    loose_spec = tmp_path / "loose"
    meta = prepare_spec("bruzda60", loose_spec, instance="two_qutrit", encoding_mode="canonical", min_fidelity=0.9)
    assert meta["min_fidelity"] == 0.9
    assert "F = |<ideal|psi>|^2 >= 0.9" in (loose_spec / "PROBLEM.md").read_text(encoding="utf-8")
    loose = verify_artifact("bruzda60", art, loose_spec)
    assert loose.status == "accepted", loose.reason
    assert loose.metrics["F"] == pytest.approx(fid)

    tight_spec = tmp_path / "tight"
    prepare_spec("bruzda60", tight_spec, instance="two_qutrit", encoding_mode="canonical", min_fidelity=0.995)
    assert verify_artifact("bruzda60", art, tight_spec).status == "rejected"

    for bad in (0.0, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError):
            prepare_spec("bruzda60", tmp_path / f"bad_{bad}", instance="two_qutrit", min_fidelity=bad)
    with pytest.raises(ValueError):
        prepare_spec("qrom", tmp_path / "qrom_bad", instance="gray2-a1", min_fidelity=0.9)
    assert spec_bucket("ame46_routed", "succ", 0.97) == "ame46_routed_succ_f0.97"
    assert spec_bucket("ame46_routed", "cz") == "ame46_routed"
    assert spec_bucket("bruzda60", "cz", 0.94) == "bruzda60_f0.94"


# ---------------------------------------------------------------------------
# 2. Clean-room bwrap isolation and VerifierDaemon IPC
# ---------------------------------------------------------------------------


def test_bwrap_hides_host_repo_and_blocks_network(tmp_path: Path):
    spec_dir = tmp_path / "spec"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    prepare_spec("croute", spec_dir, instance="cr-path3")

    probe = work_dir / "probe.py"
    probe.write_text(
        "import json, os, socket, sys\n"
        f"leaked = os.path.exists({str(Path(__file__).resolve().parents[1] / 'artifacts')!r})\n"
        "net_blocked = False\n"
        "try:\n"
        "    s = socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
        "    s.close()\n"
        "except OSError:\n"
        "    net_blocked = True\n"
        "open(sys.argv[2], 'w').write(json.dumps({'leaked': leaked, 'net_blocked': net_blocked}))\n",
        encoding="utf-8",
    )
    out = work_dir / "probe_out.json"
    ok, msg = run_isolated_script(probe, work_dir=work_dir, spec_dir=spec_dir, out_artifact=out, timeout_seconds=15.0)
    assert ok, msg
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["leaked"] is False
    assert result["net_blocked"] is True


def test_verifier_daemon_ipc_inside_bwrap(tmp_path: Path):
    spec_dir = tmp_path / "spec"
    work_dir = tmp_path / "work"
    helper_dir = tmp_path / "helpers"
    work_dir.mkdir()
    prepare_spec("croute", spec_dir, instance="cr-path3")
    install_submit_helper(helper_dir)

    art = work_dir / "cand.json"
    art.write_text(json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]}), encoding="utf-8")

    ledger_path = tmp_path / "ledger" / "submissions.jsonl"
    daemon = VerifierDaemon(
        problem="croute", spec_dir=spec_dir, ledger_path=ledger_path,
        work_dirs=[work_dir], arm="solo", token_counter=lambda: 1234, started_monotonic=0.0,
    )
    daemon.start()
    try:
        cmd = bwrap_command(
            [sys.executable, "/opt/bench/submit.py", "/work/cand.json", "within-team"],
            work_dir=work_dir, spec_dir=spec_dir, unshare_net=True,
            extra_ro_binds={helper_dir: "/opt/bench"},
            env={"BENCH_WORK": "/work", "BENCH_ACTOR": "tester"},
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        assert proc.returncode == 0, proc.stderr
        verdict = json.loads(proc.stdout)
        assert verdict["status"] == "accepted"
        assert verdict["primary_cost"] == 7.0
    finally:
        daemon.stop()

    rows = [json.loads(l) for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["cumulative_tokens"] == 1234
    assert rows[0]["actor"] == "tester"
    # Verify immutable archived copy survives workspace overwrite.
    archived = Path(rows[0]["archived_artifact"])
    assert archived.is_file()
    art.write_text('{"overwritten": true}', encoding="utf-8")
    assert json.loads(archived.read_text(encoding="utf-8"))["placement"] == [0, 1, 2]


def test_codex_jsonl_parser(tmp_path: Path):
    log = tmp_path / "events.jsonl"
    log.write_text(
        "\n".join([
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 250, "reasoning_output_tokens": 120}}),
            json.dumps({"type": "item.started", "item": {"type": "collab_agent_call", "name": "spawn_agent", "thread_id": "sub-1"}}),
            json.dumps({"type": "item.started", "item": {"type": "collab_agent_call", "name": "spawn_agent", "thread_id": "sub-2"}}),
        ]) + "\n",
        encoding="utf-8",
    )
    parsed = parse_codex_jsonl(log)
    assert parsed["input_tokens"] == 1000
    assert parsed["output_tokens"] == 250
    assert parsed["reasoning_tokens"] == 120
    assert parsed["subagent_spawns"] == 2
    assert parsed["subagent_threads"] == ["sub-1", "sub-2"]


def test_codex_rollout_parser_sigterm_subagents_and_live_ledger(tmp_path: Path):
    """Rollout telemetry captures tokens on SIGTERM, subagents, and live BudgetLedger reads without double counting."""
    sessions = tmp_path / "sessions" / "2026" / "11" / "26"
    sessions.mkdir(parents=True)
    main_rollout = sessions / "rollout-main.jsonl"
    main_rollout.write_text(
        "\n".join([
            json.dumps({"type": "session_meta", "payload": {"id": "main-1", "source": "exec"}}),
            json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": None}}),
            json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {
                "total_token_usage": {"input_tokens": 5000, "cached_input_tokens": 2000, "output_tokens": 300, "reasoning_output_tokens": 100},
            }}}),
            json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {
                "total_token_usage": {"input_tokens": 12000, "cached_input_tokens": 9000, "output_tokens": 800, "reasoning_output_tokens": 350},
            }}}),
            '{"truncated_json_line": ',
        ]) + "\n",
        encoding="utf-8",
    )
    sub_rollout = sessions / "rollout-sub.jsonl"
    sub_rollout.write_text(
        "\n".join([
            json.dumps({"type": "session_meta", "payload": {"id": "sub-9", "source": {"subagent": {"thread_spawn": {"parent": "main-1"}}}}}),
            json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {
                "total_token_usage": {"input_tokens": 4000, "cached_input_tokens": 1000, "output_tokens": 250, "reasoning_output_tokens": 90},
            }}}),
        ]) + "\n",
        encoding="utf-8",
    )

    rollouts = parse_codex_rollouts(tmp_path / "sessions")
    assert rollouts["rollout_files"] == 2
    assert rollouts["main"] == {"input_tokens": 12000, "cached_input_tokens": 9000, "output_tokens": 800, "reasoning_tokens": 350}
    assert rollouts["subagent"] == {"input_tokens": 4000, "cached_input_tokens": 1000, "output_tokens": 250, "reasoning_tokens": 90}
    assert rollouts["subagent_threads"] == ["sub-9"]

    # Case 1: SIGTERM killed turn before turn.completed -> events.jsonl has 0 tokens, rollouts supply exact total.
    empty_events = parse_codex_jsonl(tmp_path / "missing.jsonl")
    merged_sigterm = merge_codex_telemetry(empty_events, rollouts)
    assert merged_sigterm["input_tokens"] == 16000
    assert merged_sigterm["cached_input_tokens"] == 10000
    assert merged_sigterm["output_tokens"] == 1050
    assert merged_sigterm["reasoning_tokens"] == 440
    assert merged_sigterm["subagent_spawns"] == 1
    assert merged_sigterm["subagent_threads"] == ["sub-9"]

    # Case 2: Clean exit where events.jsonl matches main thread -> no double counting, subagent still added.
    clean_events = {
        "input_tokens": 12000, "cached_input_tokens": 9000, "output_tokens": 800, "reasoning_tokens": 350,
        "subagent_spawns": 1, "subagent_threads": ["sub-9"], "rate_limited": False,
    }
    merged_clean = merge_codex_telemetry(clean_events, rollouts)
    assert merged_clean["input_tokens"] == 16000
    assert merged_clean["output_tokens"] == 1050

    # Case 3: Live BudgetLedger tracks in-flight rollout tokens and transitions atomically on record().
    ledger = BudgetLedger(tmp_path / "usage.jsonl", max_tokens=100000, max_wall_seconds=60)
    ledger.register_sessions_dir(tmp_path / "sessions")
    assert ledger.current_tokens() == 17050
    ledger.record(
        arm="solo", actor="w1", role="worker", model="gpt-6.2-sol",
        input_tokens=16000, cached_input_tokens=10000, output_tokens=1050, reasoning_tokens=440,
        unregister_sessions_dir=tmp_path / "sessions",
    )
    assert ledger.current_tokens() == 17050


# ---------------------------------------------------------------------------
# 3. End-to-end tests of all 3 arms + SharedWiki merge gates + reporting
# ---------------------------------------------------------------------------


def test_shared_wiki_merge_gate_and_attribution(tmp_path: Path):
    wiki = SharedWiki(tmp_path / "wiki", min_rel_improvement=0.05, min_code_shrink=0.20)
    a1 = tmp_path / "a1.json"
    c1 = tmp_path / "c1.py"
    a1.write_text('{"x": 1}', encoding="utf-8")
    c1.write_text("x = 1\n" * 50, encoding="utf-8")

    # First valid solution always merges.
    assert wiki.maybe_merge({"status": "accepted", "primary_cost": 100.0, "secondary_cost": 50.0, "actor": "team_1", "origin": "within-team"}, a1, c1)

    # 2% reduction with same code size must NOT merge.
    c2 = tmp_path / "c2.py"
    c2.write_text("x = 2\n" * 50, encoding="utf-8")
    assert not wiki.maybe_merge({"status": "accepted", "primary_cost": 98.0, "secondary_cost": 50.0, "actor": "team_2", "origin": "wiki"}, a1, c2)

    # 2% reduction WITH >=20% shorter code MUST merge.
    c3 = tmp_path / "c3.py"
    c3.write_text("x = 3\n" * 10, encoding="utf-8")
    assert wiki.maybe_merge({"status": "accepted", "primary_cost": 98.0, "secondary_cost": 50.0, "actor": "team_2", "origin": "wiki"}, a1, c3)

    # >=5% reduction from conference MUST merge.
    assert wiki.maybe_merge({"status": "accepted", "primary_cost": 80.0, "secondary_cost": 40.0, "actor": "team_3", "origin": "conference"}, a1, c3)

    shares = attribution_share(wiki.lineage)
    assert set(shares) == {"wiki", "conference"}
    assert shares["conference"] > shares["wiki"]
    assert abs(sum(shares.values()) - 1.0) < 1e-3


def test_all_three_arms_end_to_end_and_report(tmp_path: Path):
    exp_root = tmp_path / "exp"
    spec_dir = tmp_path / "spec_path3"
    prepare_spec("croute", spec_dir, instance="cr-path3")

    # Helper submitting a valid cr-path3 solution (either 10 CX or optimal 7 CX).
    sol_10_code = (
        "import json, sys\n"
        "sol = {'placement': [0, 1, 2], 'layers': [[['G', 0], ['S', 1, 2], ['G', 1], ['G', 2]]]}\n"
        "open(sys.argv[2], 'w').write(json.dumps(sol))\n"
    )
    sol_7_code = (
        "import json, sys\n"
        "sol = {'placement': [0, 1, 2], 'layers': [[['G', 0], ['GS', 2], ['G', 1]]]}\n"
        "open(sys.argv[2], 'w').write(json.dumps(sol))\n"
    )
    sol_10_json = json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["S", 1, 2], ["G", 1], ["G", 2]]]})
    sol_7_json = json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]})

    def submit_via_ipc(work_dir: Path, payload_text: str, actor: str, origin: str) -> None:
        (work_dir / "cand.json").write_text(payload_text, encoding="utf-8")
        helper = work_dir.parent.parent / "host_helpers" / "submit.py"
        if not helper.is_file():
            helper = work_dir.parent / "host_helpers" / "submit.py"
        env = {**os.environ, "BENCH_WORK": str(work_dir), "BENCH_ACTOR": actor}
        proc = subprocess.run([sys.executable, str(helper), str(work_dir / "cand.json"), origin], env=env, capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, proc.stderr + proc.stdout

    # --- Arm A: solo ---
    solo_dir = exp_root / "croute_cr-path3_solo_s0"
    solo_dir.mkdir(parents=True)
    (solo_dir / "config.json").write_text(json.dumps({"problem": "croute", "instance": "cr-path3", "arm": "solo", "seed": 0, "max_tokens": 50000}))
    solo_ledger = BudgetLedger(solo_dir / "ledger" / "usage.jsonl", max_tokens=50000, max_wall_seconds=120)

    def solo_mock(work_dir: Path, _spec: Path, actor: str, _prompt: str) -> WorkerResult:
        if actor.endswith("_1"):
            submit_via_ipc(work_dir, sol_10_json, actor, "within-team")
            (work_dir / "HANDOFF.md").write_text("Reached 10 CX. Next try GS fusion.", encoding="utf-8")
            return WorkerResult(actor, 0, False, False, 0.1, input_tokens=500, output_tokens=200, subagent_spawns=3)
        submit_via_ipc(work_dir, sol_7_json, actor, "within-team")
        return WorkerResult(actor, 0, False, False, 0.1, input_tokens=500, output_tokens=200, subagent_spawns=2)

    solo_worker = CodexWorker(ledger=solo_ledger, arm="solo", backend="mock", mock_runner=solo_mock)
    solo_sum = run_solo(problem="croute", spec_dir=spec_dir, run_dir=solo_dir, ledger=solo_ledger, worker=solo_worker, max_slices=2)
    assert solo_sum["best"]["primary_cost"] == 7.0
    assert solo_sum["total_subagent_spawns"] == 5

    # --- Arm B: ga_map_elites ---
    ga_dir = exp_root / "croute_cr-path3_ga_map_elites_s0"
    ga_dir.mkdir(parents=True)
    (ga_dir / "config.json").write_text(json.dumps({"problem": "croute", "instance": "cr-path3", "arm": "ga_map_elites", "seed": 0, "max_tokens": 50000}))
    ga_ledger = BudgetLedger(ga_dir / "ledger" / "usage.jsonl", max_tokens=50000, max_wall_seconds=120)
    ga_orch = OrchestratorClient(ledger=ga_ledger, arm="ga_map_elites", backend="mock")

    def ga_mock(work_dir: Path, _spec: Path, actor: str, _prompt: str) -> WorkerResult:
        code = sol_7_code if ("r2_" in actor or "_i0_" in actor) else sol_10_code
        (work_dir / "solution.py").write_text(code, encoding="utf-8")
        (work_dir / "notes.txt").write_text("DISCOVERY: GS merges gate and swap for 3 CX.\nDEAD_END: Pure S costs 5 CX.\n", encoding="utf-8")
        return WorkerResult(actor, 0, False, False, 0.1, input_tokens=400, output_tokens=150)

    ga_worker = CodexWorker(ledger=ga_ledger, arm="ga_map_elites", backend="mock", mock_runner=ga_mock)
    ga_sum = run_ga_map_elites(
        problem="croute", spec_dir=spec_dir, run_dir=ga_dir, ledger=ga_ledger, worker=ga_worker,
        orchestrator=ga_orch, num_islands=2, rounds=2, iterations_per_round=1, parallel_islands=2,
    )
    assert ga_sum["best"]["primary_cost"] == 7.0
    assert ga_sum["archive"]["total_filled_cells"] >= 2
    assert len(ga_sum["migrations"]) == 1

    # --- Arm C: deepmind_conf ---
    dm_dir = exp_root / "croute_cr-path3_deepmind_conf_s0"
    dm_dir.mkdir(parents=True)
    (dm_dir / "config.json").write_text(json.dumps({"problem": "croute", "instance": "cr-path3", "arm": "deepmind_conf", "seed": 0, "max_tokens": 50000}))
    dm_ledger = BudgetLedger(dm_dir / "ledger" / "usage.jsonl", max_tokens=50000, max_wall_seconds=120)
    dm_orch = OrchestratorClient(
        ledger=dm_ledger, arm="deepmind_conf", backend="mock",
        mock_handler=lambda _sys_p, _u: json.dumps({"curation_notes": "Team 2 challenged Team 1's pure swaps.", "promising": ["GS fusion saves 2 CX"], "dead_ends": ["Pure S swaps"]}),
    )

    def dm_mock(work_dir: Path, _spec: Path, actor: str, _prompt: str) -> WorkerResult:
        if actor == "team_1_p1":
            (work_dir / "best_solution.py").write_text(sol_10_code, encoding="utf-8")
            submit_via_ipc(work_dir, sol_10_json, actor, "within-team")
            (work_dir / "conference_brief.md").write_text("Reached 10 CX with S+G; suspect GS saves 3 CX.", encoding="utf-8")
            mod_dir = work_dir / "reusable_modules"
            mod_dir.mkdir(exist_ok=True)
            (mod_dir / "helper.py").write_text("def score(x): return x\n", encoding="utf-8")
        elif actor.startswith("conf_1_reply_"):
            (work_dir / "conference_reply.md").write_text(
                f"Reply to @team_1 (Post #1) from {actor}: replace S+G with GS directly.", encoding="utf-8"
            )
        elif actor == "team_2_p2":
            (work_dir / "best_solution.py").write_text(sol_7_code, encoding="utf-8")
            submit_via_ipc(work_dir, sol_7_json, actor, "conference")
        return WorkerResult(actor, 0, False, False, 0.1, input_tokens=300, output_tokens=120, subagent_spawns=1)

    dm_worker = CodexWorker(ledger=dm_ledger, arm="deepmind_conf", backend="mock", mock_runner=dm_mock)
    dm_sum = run_deepmind_conf(
        problem="croute", spec_dir=spec_dir, run_dir=dm_dir, ledger=dm_ledger, worker=dm_worker,
        orchestrator=dm_orch, phases=2,
    )
    assert dm_sum["best"]["primary_cost"] == 7.0
    assert len(dm_sum["conferences"]) == 1
    conf_text = (dm_dir / "wiki" / "conferences" / "conf_001.md").read_text(encoding="utf-8")
    assert "Reply to @team_1 (Post #1) from conf_1_reply_team_2" in conf_text
    # Verify orchestrator was called strictly once as curator, not 5 times pretending to be teams.
    orch_calls = [l for l in (dm_dir / "ledger" / "orchestrator_calls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(orch_calls) == 1
    assert (dm_dir / "wiki" / "reusable_modules" / "team_1_helper.py").is_file()

    # --- Unified Report ---
    payload, md = build_report(exp_root)
    assert len(payload["summary"]) == 3
    assert "solo" in md and "ga_map_elites" in md and "deepmind_conf" in md
    dm_run = next(r for r in payload["runs"] if r["arm"] == "deepmind_conf")
    assert dm_run["attribution"].get("conference", 0.0) > 0.9


def test_cli_prepare_verify_and_mock_run(tmp_path: Path):
    specs = tmp_path / "specs"
    assert bench_main(["prepare-specs", "--specs-dir", str(specs), "--ame46-targets", str(tmp_path / "missing.npz"),
                       "--qrom-instance", "pair08-b16-small", "--croute-instance", "cr-path3"]) == 0
    assert (specs / "croute" / "cr-path3" / "PROBLEM.md").is_file()
    assert (specs / "qrom" / "pair08-b16-small" / "instance.json").is_file()

    out = tmp_path / "cli_run"
    rc = bench_main([
        "run", "--output", str(out), "--specs-dir", str(specs),
        "--problem", "croute", "--instance", "cr-path3",
        "--arm", "solo", "--arm", "ga_map_elites", "--arm", "deepmind_conf",
        "--seed", "0", "--worker-backend", "mock", "--orchestrator-backend", "mock",
        "--solo-slices", "1", "--ga-rounds", "1", "--ga-iters", "1", "--conf-phases", "2",
    ])
    assert rc == 0
    assert (out / "report.md").is_file()
    assert (out / "report.json").is_file()
    assert bench_main(["report", str(out)]) == 0
    # Verify --resume continues incomplete trials in place without re-running completed actors.
    solo_dir = out / "croute_cr-path3_solo_s0"
    (solo_dir / "summary.json").unlink()
    usage_before = len((solo_dir / "ledger" / "usage.jsonl").read_text(encoding="utf-8").splitlines())
    ga_dir = out / "croute_cr-path3_ga_map_elites_s0"
    (ga_dir / "summary.json").unlink()
    ga_usage_before = len((ga_dir / "ledger" / "usage.jsonl").read_text(encoding="utf-8").splitlines())
    rc_resume = bench_main([
        "run", "--resume", "--output", str(out), "--specs-dir", str(specs),
        "--problem", "croute", "--instance", "cr-path3",
        "--arm", "solo", "--arm", "ga_map_elites", "--arm", "deepmind_conf",
        "--seed", "0", "--worker-backend", "mock", "--orchestrator-backend", "mock",
        "--solo-slices", "2", "--ga-rounds", "2", "--ga-iters", "1", "--conf-phases", "2",
    ])
    assert rc_resume == 0
    assert (solo_dir / "summary.json").is_file()
    # Solo slice 1 was skipped; only slice 2 was appended.
    assert len((solo_dir / "ledger" / "usage.jsonl").read_text(encoding="utf-8").splitlines()) == usage_before + 1
    # GA resumed in place: ideation was reused (not repeated) and Round 2 ran on top of Round 1.
    ga_rows = [json.loads(l) for l in (ga_dir / "ledger" / "usage.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(ga_rows) > ga_usage_before
    assert sum(1 for r in ga_rows if r["actor"] == "ga_ideation") == 1

    art = tmp_path / "verify_ok.json"
    art.write_text(json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]}), encoding="utf-8")
    assert bench_main(["verify", "--problem", "croute", "--spec-dir", str(specs / "croute" / "cr-path3"), "--artifact", str(art)]) == 0


def test_orchestrator_cliproxy_and_cmd_backends(tmp_path: Path, monkeypatch):
    """Test CLIProxy HTTP JSON parsing, reasoning_effort forwarding, and cmd backend without live network."""
    ledger = BudgetLedger(tmp_path / "usage.jsonl", max_tokens=10000, max_wall_seconds=60)
    captured = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, _n=-1):
            return json.dumps({
                "choices": [{"message": {"content": "hello from neon", "reasoning_content": "step 1 analyze"}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 45,
                    "prompt_tokens_details": {"cached_tokens": 20},
                    "completion_tokens_details": {"reasoning_tokens": 30},
                },
            }).encode("utf-8")

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    orch = OrchestratorClient(
        ledger=ledger, arm="ga_map_elites", backend="cliproxy",
        model="gemini-4-neon", effort="xhigh", proxy_base="http://127.0.0.1:8317/v1", proxy_key="test-key",
    )
    reply = orch.ask("sys", "usr")
    assert reply == "hello from neon"
    assert captured["url"] == "http://127.0.0.1:8317/v1/chat/completions"
    assert captured["body"]["model"] == "gemini-4-neon"
    assert captured["body"]["reasoning_effort"] == "xhigh"
    assert ledger.current_tokens() == 165

    cmd_orch = OrchestratorClient(
        ledger=ledger, arm="deepmind_conf", backend="cmd",
        cmd_template=f"{sys.executable} -c \"import sys; sys.stdin.read(); print('cmd-ok')\"",
    )
    assert cmd_orch.ask("sys", "usr") == "cmd-ok"
    assert ledger.current_tokens() > 165

    traces = [json.loads(l) for l in (tmp_path / "orchestrator_calls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(traces) == 2
    assert traces[0]["prompt"] == "usr"
    assert traces[0]["response"] == "hello from neon"
    assert traces[0]["reasoning_content"] == "step 1 analyze"
    assert traces[1]["response"] == "cmd-ok"


def test_fast_sim_matches_qiskit_and_finite_diff_gradient():
    """Verify C and NumPy kernels match Qiskit statevector and central finite-difference gradients."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from tools.framework_bench.fast_sim import FastAnsatz, simulate_u_cz

    rng = np.random.default_rng(7)
    width = 6
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5), (3, 4), (0, 5)]
    ansatz = FastAnsatz(width, pairs)
    angles = rng.uniform(0.0, 2 * np.pi, ansatz.num_params)

    ops = []
    slot = 0
    qc = QuantumCircuit(width, global_phase=0.37)
    for m in range(ansatz.n_ops):
        if ansatz.kinds[m] == 1:
            a, b = int(ansatz.q0[m]), int(ansatz.q1[m])
            ops.append(("cz", a, b))
            qc.cz(a, b)
        else:
            q = int(ansatz.q0[m])
            th, ph, la = [float(v) for v in angles[3 * slot:3 * slot + 3]]
            slot += 1
            ops.append(("u", q, th, ph, la))
            qc.u(th, ph, la, q)

    sv_qiskit = Statevector.from_instruction(qc).data
    sv_c = simulate_u_cz(width, ops, global_phase=0.37, use_c=True)
    sv_np = simulate_u_cz(width, ops, global_phase=0.37, use_c=False)
    assert np.max(np.abs(sv_c - sv_qiskit)) < 1e-13
    assert np.max(np.abs(sv_np - sv_qiskit)) < 1e-13

    target = rng.normal(size=1 << width) + 1j * rng.normal(size=1 << width)
    target /= np.linalg.norm(target)
    loss_c, grad_c = ansatz.value_and_grad(angles, target, use_c=True)
    loss_np, grad_np = ansatz.value_and_grad(angles, target, use_c=False)
    assert abs(loss_c - loss_np) < 1e-13
    assert np.max(np.abs(grad_c - grad_np)) < 1e-12

    # Central finite-difference check on 12 random parameters.
    eps = 1e-6
    for idx in rng.choice(ansatz.num_params, size=12, replace=False):
        xp, xm = angles.copy(), angles.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp, _ = ansatz.value_and_grad(xp, target, use_c=True)
        lm, _ = ansatz.value_and_grad(xm, target, use_c=True)
        fd = (lp - lm) / (2 * eps)
        assert abs(grad_c[idx] - fd) < 1e-7


def test_subagent_multi_session_meta_and_resume_monotonicity(tmp_path: Path):
    """Child rollouts repeating parent session_meta still count distinct subagents, and resume stays monotonic."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "main.jsonl").write_text(
        json.dumps({"type": "session_meta", "payload": {"id": "main-0", "source": "exec"}}) + "\n",
        encoding="utf-8",
    )
    for idx in range(1, 4):
        (sessions / f"sub-{idx}.jsonl").write_text(
            "\n".join([
                json.dumps({"type": "session_meta", "payload": {"id": f"sub-{idx}", "source": {"subagent": {"depth": 1}}}}),
                json.dumps({"type": "session_meta", "payload": {"id": "main-0", "source": "exec"}}),
                json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {
                    "total_token_usage": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 100},
                }}}),
            ]) + "\n",
            encoding="utf-8",
        )
    ro = parse_codex_rollouts(sessions)
    assert ro["subagent_threads"] == ["sub-1", "sub-2", "sub-3"]
    merged = merge_codex_telemetry(parse_codex_jsonl(tmp_path / "missing.jsonl"), ro)
    assert merged["subagent_spawns"] == 3
    assert merged["input_tokens"] == 3000

    # Interrupted resume: submissions.jsonl has higher wall/tokens than usage.jsonl.
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    usage_path = ledger_dir / "usage.jsonl"
    subs_path = ledger_dir / "submissions.jsonl"
    usage_path.write_text(
        json.dumps({"actor": "a1", "role": "worker", "total_tokens": 4000, "wall_seconds": 300.0}) + "\n",
        encoding="utf-8",
    )
    subs_path.write_text(
        json.dumps({"actor": "a2", "status": "accepted", "primary_cost": 10.0, "secondary_cost": 10.0,
                    "wall_seconds": 500.0, "cumulative_tokens": 9999}) + "\n",
        encoding="utf-8",
    )
    ledger = BudgetLedger(usage_path, max_tokens=50000, max_wall_seconds=2000, resume=True)
    spec_dir = tmp_path / "spec"
    prepare_spec("croute", spec_dir, instance="cr-path3")
    art = tmp_path / "cand.json"
    art.write_text(json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]}), encoding="utf-8")
    daemon = VerifierDaemon(
        problem="croute", spec_dir=spec_dir, ledger_path=subs_path,
        work_dirs=[], arm="deepmind_conf", token_counter=ledger.current_tokens, started_monotonic=ledger.started,
    )
    daemon.verify_host_file(art, actor="a3", origin="within-team")
    rows = [json.loads(l) for l in subs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows[-1]["wall_seconds"] >= 500.0
    assert rows[-1]["cumulative_tokens"] >= 9999


def test_bwrap_rg_helper_and_handoff_head_tail(tmp_path: Path):
    """bwrap exposes a working rg binary and _read_handoff preserves both top summary and bottom tail."""
    spec_dir = tmp_path / "spec"
    work_dir = tmp_path / "work"
    helper_dir = tmp_path / "helpers"
    work_dir.mkdir()
    prepare_spec("croute", spec_dir, instance="cr-path3")
    install_submit_helper(helper_dir)
    (work_dir / "note.txt").write_text("alpha\nneedle_token_42\nomega\n", encoding="utf-8")

    cmd = bwrap_command(
        ["/bin/bash", "-lc", "rg --files /work && rg -n needle_token_42 /work"],
        work_dir=work_dir, spec_dir=spec_dir, unshare_net=True,
        extra_ro_binds={helper_dir: "/opt/bench"},
        env={"PATH": f"/opt/bench:{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin"},
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "note.txt" in proc.stdout and "needle_token_42" in proc.stdout

    ho = work_dir / "HANDOFF.md"
    ho.write_text("# TOP_SUMMARY_MARKER\n" + ("middle " * 1500) + "\n# BOTTOM_TAIL_MARKER\n", encoding="utf-8")
    excerpt = _read_handoff(ho, limit=2000)
    assert len(excerpt) <= 2000
    assert "TOP_SUMMARY_MARKER" in excerpt
    assert "BOTTOM_TAIL_MARKER" in excerpt


def test_ga_diverse_file_global_migration_rebin_and_dedup(tmp_path: Path):
    """GA saves diverse_elite.py to disk, re-bins on expansion, broadcasts global best, and skips host duplicate rows."""
    arch = MapElitesArchive(num_islands=4, bins=4, seed=0)
    dims = ["f0", "f1"]
    arch.admit(ArchiveEntry("e0", 0, "p0.py", "h0", "accepted", 1.1, 100.0, 10.0, {"f0": 0.0, "f1": 0.0}, "within-team", None), dims)
    arch.admit(ArchiveEntry("e1", 1, "p1.py", "h1", "accepted", 1.2, 90.0, 10.0, {"f0": 10.0, "f1": 10.0}, "within-team", None), dims)
    arch.admit(ArchiveEntry("e2", 2, "p2.py", "h2", "accepted", 1.3, 80.0, 10.0, {"f0": 50.0, "f1": 50.0}, "within-team", None), dims)
    arch.admit(ArchiveEntry("e3", 3, "p3.py", "h3", "accepted", 2.0, 50.0, 5.0, {"f0": 100.0, "f1": 100.0}, "within-team", None), dims)
    # Re-binning places e1 (10/100) into bin 0 instead of stale bin 3.
    assert (0, 0) in arch.grids[1]
    migs = arch.migrate_ring()
    # Global best e3 (cost 50) reaches island 2 in round 1 (not blocked by 3-hop ring).
    assert any(e.primary_cost == 50.0 for e in arch.grids[2].values())
    assert len(migs) >= 4

    # End-to-end GA check: no duplicate ledger row when agent already submitted identical artifact via IPC,
    # and diverse_elite.py is written to disk when two elites exist on an island.
    spec_dir = tmp_path / "spec_ga"
    prepare_spec("croute", spec_dir, instance="cr-path3")
    run_dir = tmp_path / "ga_run"
    run_dir.mkdir()
    ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=50000, max_wall_seconds=120)
    orch = OrchestratorClient(ledger=ledger, arm="ga_map_elites", backend="mock")
    sol_10 = "import json, sys\nopen(sys.argv[2], 'w').write(json.dumps({'placement': [0, 1, 2], 'layers': [[['G', 0], ['S', 1, 2], ['G', 1], ['G', 2]]]}))\n"
    sol_7 = "import json, sys\nopen(sys.argv[2], 'w').write(json.dumps({'placement': [0, 1, 2], 'layers': [[['G', 0], ['GS', 2], ['G', 1]]]}))\n"
    seen_diverse_files: list[bool] = []

    def ga_worker_mock(work_dir: Path, _spec: Path, actor: str, prompt: str) -> WorkerResult:
        if "r2_" in actor:
            seen_diverse_files.append((work_dir / "diverse_elite.py").is_file())
            assert "/work/solution.py" in prompt
        code = sol_7 if ("_i0_" in actor or "r2_" in actor) else sol_10
        (work_dir / "solution.py").write_text(code, encoding="utf-8")
        # Run solution.py locally and submit via IPC just like a live agent.
        subprocess.run([sys.executable, str(work_dir / "solution.py"), str(_spec), str(work_dir / "artifact.json")], check=True)
        env = {**os.environ, "BENCH_WORK": str(work_dir), "BENCH_ACTOR": actor}
        subprocess.run([sys.executable, str(run_dir / "host_helpers" / "submit.py"), str(work_dir / "artifact.json"), "within-team"], env=env, check=True)
        return WorkerResult(actor, 0, False, False, 0.1, input_tokens=200, output_tokens=50)

    worker = CodexWorker(ledger=ledger, arm="ga_map_elites", backend="mock", mock_runner=ga_worker_mock)
    run_ga_map_elites(
        problem="croute", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, worker=worker,
        orchestrator=orch, num_islands=2, rounds=2, iterations_per_round=1, parallel_islands=2,
    )
    subs = [json.loads(l) for l in (run_dir / "ledger" / "submissions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # 4 iterations × 1 IPC submit each = 4 ledger rows (0 host re-verify duplicates).
    assert len(subs) == 4
    assert any(seen_diverse_files)


def test_deepmind_strict_merge_verified_notes_conf_parallel_and_wave_snapshot(tmp_path: Path):
    """DeepMind merges <5% gains by default, ingests VERIFIED notes, snapshots /wiki for waves, and runs all 4 R2 replies concurrently."""
    import threading

    # 1. Default run_deepmind_conf gate (min_rel_improvement=0.0) merges a 1% gain (100 -> 99).
    wiki = SharedWiki(tmp_path / "w_strict", min_rel_improvement=0.0)
    a1 = tmp_path / "a1.json"
    a1.write_text('{"x": 1}', encoding="utf-8")
    assert wiki.maybe_merge({"status": "accepted", "primary_cost": 100.0, "secondary_cost": 10.0, "actor": "team_1", "origin": "within-team"}, a1)
    assert wiki.maybe_merge({"status": "accepted", "primary_cost": 99.0, "secondary_cost": 10.0, "actor": "team_2", "origin": "conference"}, a1)

    # 2. End-to-end with parallel_teams=2: wave 2 gets a frozen phase snapshot, VERIFIED notes reach wiki,
    #    and Round 2 conference executes all 4 teams concurrently (verified via Barrier(4)).
    spec_dir = tmp_path / "spec_dm"
    prepare_spec("croute", spec_dir, instance="cr-path3")
    run_dir = tmp_path / "dm_run"
    run_dir.mkdir()
    ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=50000, max_wall_seconds=120)
    orch = OrchestratorClient(
        ledger=ledger, arm="deepmind_conf", backend="mock",
        mock_handler=lambda _s, _u: json.dumps({"curation_notes": "ok", "promising": ["p1"], "dead_ends": []}),
    )
    r2_barrier = threading.Barrier(4)
    sol_10 = json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["S", 1, 2], ["G", 1], ["G", 2]]]})
    sol_7 = json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]})

    def dm_mock(work_dir: Path, _spec: Path, actor: str, prompt: str) -> WorkerResult:
        if actor.startswith("conf_1_reply_"):
            assert "Do NOT compile code" in prompt
            r2_barrier.wait(timeout=5.0)
            (work_dir / "conference_reply.md").write_text(f"Reply to @team_1 (Post #1) from {actor}: ok", encoding="utf-8")
        elif actor == "team_1_p1":
            (work_dir / "cand.json").write_text(sol_10, encoding="utf-8")
            env = {**os.environ, "BENCH_WORK": str(work_dir), "BENCH_ACTOR": actor}
            subprocess.run([sys.executable, str(run_dir / "host_helpers" / "submit.py"), str(work_dir / "cand.json"), "within-team"], env=env, check=True)
            (work_dir / "team_notes.md").write_text("VERIFIED: GS beats S+G by 3 CX.\n", encoding="utf-8")
            (work_dir / "conference_brief.md").write_text("Team 1 reached 10 CX.", encoding="utf-8")
        elif actor == "team_2_p2":
            (work_dir / "cand.json").write_text(sol_7, encoding="utf-8")
            env = {**os.environ, "BENCH_WORK": str(work_dir), "BENCH_ACTOR": actor}
            subprocess.run([sys.executable, str(run_dir / "host_helpers" / "submit.py"), str(work_dir / "cand.json"), "conference"], env=env, check=True)
        return WorkerResult(actor, 0, False, False, 0.05, input_tokens=100, output_tokens=40)

    worker = CodexWorker(ledger=ledger, arm="deepmind_conf", backend="mock", mock_runner=dm_mock)
    run_deepmind_conf(
        problem="croute", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, worker=worker,
        orchestrator=orch, phases=2, parallel_teams=2,
    )
    assert (run_dir / "wiki_snapshots" / "phase_01").is_dir()
    assert not (run_dir / "wiki_snapshots" / "phase_01" / "best_solution" / "metrics.json").exists()
    assert (run_dir / "wiki_snapshots" / "phase_02" / "best_solution" / "metrics.json").is_file()
    verified_md = (run_dir / "wiki" / "ideas" / "verified.md").read_text(encoding="utf-8")
    assert "VERIFIED: GS beats S+G by 3 CX." in verified_md


def test_seed_from_warm_start_all_three_arms(tmp_path: Path):
    """--seed-from extracts the best verified baseline and warm-starts Solo, GA, and DeepMind fairly."""
    specs = tmp_path / "specs"
    spec_dir = specs / "croute" / "cr-path3"
    prepare_spec("croute", spec_dir, instance="cr-path3")

    # Build a fake previous experiment with a verified 10-CX winner.
    prev_exp = tmp_path / "prev_exp"
    prev_trial = prev_exp / "croute_cr-path3_solo_s0"
    (prev_trial / "work").mkdir(parents=True)
    (prev_trial / "ledger" / "artifacts").mkdir(parents=True)
    sol_10 = json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["S", 1, 2], ["G", 1], ["G", 2]]]})
    art_file = prev_trial / "ledger" / "artifacts" / "seed10.json"
    art_file.write_text(sol_10, encoding="utf-8")
    (prev_trial / "work" / "HANDOFF.md").write_text("# Prior 10-CX route\nUse GS fusion next.\n", encoding="utf-8")
    (prev_trial / "work" / "helper_router.py").write_text("COST = 10\n", encoding="utf-8")
    (prev_trial / "config.json").write_text(json.dumps({"problem": "croute", "instance": "cr-path3", "arm": "solo", "seed": 0}), encoding="utf-8")
    (prev_trial / "summary.json").write_text(json.dumps({
        "arm": "solo",
        "best": {"status": "accepted", "primary_cost": 9.0, "secondary_cost": 9.0, "actor": "solo_slice_1", "archived_artifact": str(art_file)},
    }), encoding="utf-8")

    # Verify prepare_seed_dir extracts artifact, source files, SEED.md, and working solution.py inside bwrap.
    seed_dest = tmp_path / "seed_bundle"
    meta = prepare_seed_dir(prev_exp, problem="croute", instance="cr-path3", spec_dir=spec_dir, dest_dir=seed_dest)
    assert meta["primary_cost"] == 9.0
    assert (seed_dest / "src" / "helper_router.py").is_file()
    assert "Prior 10-CX route" in (seed_dest / "SEED.md").read_text(encoding="utf-8")

    work_check = tmp_path / "bwrap_check"
    work_check.mkdir()
    (work_check / "solution.py").write_text((seed_dest / "solution.py").read_text(encoding="utf-8"), encoding="utf-8")
    ok, msg = run_isolated_script(
        work_check / "solution.py",
        work_dir=work_check,
        spec_dir=spec_dir,
        out_artifact=work_check / "out.json",
        extra_ro_binds={seed_dest: "/seed"},
        timeout_seconds=15.0,
    )
    assert ok, msg
    assert verify_artifact("croute", work_check / "out.json", spec_dir).primary_cost == 9.0

    # End-to-end CLI run with --seed-from across all 3 arms (mock backend): every arm starts at 9.0.
    out = tmp_path / "warm_run"
    rc = bench_main([
        "run", "--output", str(out), "--specs-dir", str(specs),
        "--seed-from", str(prev_exp),
        "--problem", "croute", "--instance", "cr-path3",
        "--arm", "solo", "--arm", "ga_map_elites", "--arm", "deepmind_conf",
        "--seed", "0", "--worker-backend", "mock", "--orchestrator-backend", "mock",
        "--solo-slices", "1", "--ga-rounds", "1", "--ga-iters", "1", "--conf-phases", "1",
    ])
    assert rc == 0
    for arm in ("solo", "ga_map_elites", "deepmind_conf"):
        tdir = out / f"croute_cr-path3_{arm}_s0"
        summ = json.loads((tdir / "summary.json").read_text(encoding="utf-8"))
        assert summ["best"]["primary_cost"] == 9.0
        assert summ["best"]["actor"] == "seed"
    dm_wiki = out / "croute_cr-path3_deepmind_conf_s0" / "wiki"
    assert (dm_wiki / "best_solution" / "artifact.json").is_file()
    assert "Prior 10-CX route" in (dm_wiki / "ideas" / "verified.md").read_text(encoding="utf-8")
    ga_arch = json.loads((out / "croute_cr-path3_ga_map_elites_s0" / "archive_summary.json").read_text(encoding="utf-8"))
    assert ga_arch["best_entry"]["primary_cost"] == 9.0


# ---------------------------------------------------------------------------
# 6. CLIProxy Codex workers, AME(4,6) QPU routing verifier, Swarm & Pipeline
# ---------------------------------------------------------------------------


def _build_two_qutrit_artifact(spec_dir: Path, *, routing_arch: str | None = None) -> dict:
    """Build a valid 4-qubit u/cz JSON artifact preparing the two-qutrit state."""
    from qiskit import QuantumCircuit, transpile

    tensor = np.load(spec_dir / "tensor.npy")
    logical = (tensor / np.linalg.norm(tensor)).transpose(1, 0).reshape(-1)
    enc = np.zeros((4, 3), dtype=complex)
    enc[0, 0] = enc[1, 1] = enc[2, 2] = 1.0
    ideal = np.kron(enc, enc) @ logical

    qc = QuantumCircuit(4)
    qc.initialize(ideal, [0, 1, 2, 3])
    if routing_arch is None:
        tqc = transpile(qc.decompose(reps=8), basis_gates=["u", "cz"], optimization_level=1, seed_transpiler=0)
        phys = None
    else:
        arch = json.loads((spec_dir / "architecture.json").read_text(encoding="utf-8"))
        # Pick 4 connected physical qubits forming a 4-cycle or path on the chip.
        adj: dict[int, set[int]] = {}
        for u, v in arch["edges"]:
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
        phys = []
        cur = sorted(adj)[0]
        while len(phys) < 4:
            phys.append(cur)
            nxt = [n for n in sorted(adj[cur]) if n not in phys]
            cur = nxt[0] if nxt else next(n for n in sorted(adj) if n not in phys)
        sub_edges = [[i, j] for i in range(4) for j in range(4) if phys[j] in adj[phys[i]]]
        tqc = transpile(
            qc.decompose(reps=8),
            basis_gates=["u", "cz"],
            coupling_map=sub_edges,
            initial_layout=[0, 1, 2, 3],
            optimization_level=1,
            seed_transpiler=0,
        )
        # Relabel routed wires so logical qubit k ends on wire k while preserving coupled physical edges.
        final = tqc.layout.final_index_layout()
        wire_to_logical = {w: k for k, w in enumerate(final)}
        phys = [phys[w] for w in final]
    ops = []
    for item in tqc.data:
        name = item.operation.name
        wires = [tqc.find_bit(q).index for q in item.qubits]
        if routing_arch is not None:
            wires = [wire_to_logical[w] for w in wires]
        if name == "cz":
            ops.append(["cz", wires[0], wires[1]])
        elif name == "u":
            ops.append(["u", wires[0], *[float(p) for p in item.operation.params]])
    enc_pair = np.stack([enc.real, enc.imag], axis=-1).tolist()
    payload = {
        "num_qubits": 4,
        "global_phase": float(tqc.global_phase),
        "ops": ops,
        "encodings": [enc_pair, enc_pair],
    }
    if phys is not None:
        payload["physical_qubits"] = phys
    return payload


def test_codex_cliproxy_worker_command_and_key_isolation(tmp_path: Path):
    ledger = BudgetLedger(tmp_path / "usage.jsonl", max_tokens=100_000, max_wall_seconds=600.0)
    worker = CodexWorker(
        ledger=ledger,
        arm="swarm",
        backend="codex_cliproxy",
        model="gpt-6.2-astra",
        effort="xhigh",
        proxy_base="http://127.0.0.1:8317/v1/",
        proxy_key="secret-proxy-key",
        proxy_wire_api="responses",
    )
    argv, outer_env = worker._build_codex_command(
        guest_codex="/opt/codex/codex",
        guest_env_table={"HOME": "/tmp", "BENCH_WORK": "/work"},
    )
    joined = " ".join(argv)
    assert 'model_provider="cliproxy"' in joined
    assert 'model_providers.cliproxy.base_url="http://127.0.0.1:8317/v1"' in joined
    assert 'model_providers.cliproxy.env_key="QOQ_PROXY_KEY"' in joined
    assert 'model_providers.cliproxy.wire_api="responses"' in joined
    assert 'shell_environment_policy.exclude=["QOQ_PROXY_KEY","*PROXY_KEY*"]' in joined
    assert "-m gpt-6.2-astra" in joined
    assert 'model_reasoning_effort="xhigh"' in joined
    assert outer_env["QOQ_PROXY_KEY"] == "secret-proxy-key"
    assert "secret-proxy-key" not in joined

    # Ephemeral CODEX_HOME for codex_cliproxy does not copy host auth.json.
    ephemeral = worker._prepare_ephemeral_codex_home(tmp_path)
    assert not (ephemeral / "auth.json").exists()

    # Missing proxy key must fail fast.
    no_key = CodexWorker(
        ledger=ledger, arm="swarm", backend="codex_cliproxy",
        proxy_base="http://127.0.0.1:8317/v1", proxy_key="",
    )
    no_key.proxy_key = ""
    with pytest.raises(RuntimeError, match="CLIProxy key"):
        no_key._build_codex_command(guest_codex="/opt/codex/codex", guest_env_table={"HOME": "/tmp"})


def test_ame46_multi_state_and_routed_verifier(tmp_path: Path):
    # Verify prepare_spec handles HZ96 and Casas36 from targets.npz.
    npz = tmp_path / "targets.npz"
    rng = np.random.default_rng(7)
    t_hz = rng.standard_normal((6, 6, 6, 6)) + 0j
    t_cas = rng.standard_normal((6, 6, 6, 6)) + 1j * rng.standard_normal((6, 6, 6, 6))
    np.savez(npz, HZ96=t_hz, Casas36=t_cas)
    for st in ("HZ96", "Casas36"):
        sdir = tmp_path / f"spec_{st}"
        meta = prepare_spec("bruzda60", sdir, instance=st, ame46_targets_npz=npz)
        assert meta["instance"] == st
        assert meta["parties"] == 4 and meta["levels"] == 6

    # Verify ame46_routed on two_qutrit@iqm_garnet (native direct, uncoupled rejection, and auto Qiskit routing).
    spec_routed = tmp_path / "spec_routed"
    meta_r = prepare_spec("ame46_routed", spec_routed, instance="two_qutrit@iqm_garnet", encoding_mode="free")
    assert meta_r["architecture"] == "iqm_garnet"
    assert (spec_routed / "architecture.json").is_file()

    # 1. Native hardware-routed artifact with valid coupled physical_qubits.
    native_payload = _build_two_qutrit_artifact(spec_routed, routing_arch="iqm_garnet")
    native_art = tmp_path / "native.json"
    native_art.write_text(json.dumps(native_payload), encoding="utf-8")
    res_native = verify_artifact("ame46_routed", native_art, spec_routed)
    assert res_native.status == "accepted", res_native.reason
    assert res_native.metrics["native_direct"] is True
    assert res_native.primary_cost == float(res_native.metrics["cz_count"])
    assert 0.0 < res_native.metrics["routed_success_estimate"] <= 1.0

    # 2. Uncoupled physical_qubits must be rejected.
    bad_phys = dict(native_payload)
    bad_phys["physical_qubits"] = [0, 19, 10, 15]
    bad_art = tmp_path / "bad_phys.json"
    bad_art.write_text(json.dumps(bad_phys), encoding="utf-8")
    res_bad = verify_artifact("ame46_routed", bad_art, spec_routed)
    assert res_bad.status == "rejected"
    assert "uncoupled" in res_bad.reason

    # 3. Omitting physical_qubits triggers offline Qiskit routed_costs fallback.
    unrouted_payload = _build_two_qutrit_artifact(spec_routed, routing_arch=None)
    unrouted_art = tmp_path / "unrouted.json"
    unrouted_art.write_text(json.dumps(unrouted_payload), encoding="utf-8")
    res_auto = verify_artifact("ame46_routed", unrouted_art, spec_routed)
    assert res_auto.status == "accepted", res_auto.reason
    assert res_auto.metrics["native_direct"] is False
    assert res_auto.primary_cost >= float(res_auto.metrics["cz_count"])


def test_swarm_arm_coordination_and_resume(tmp_path: Path):
    spec_dir = tmp_path / "spec"
    prepare_spec("croute", spec_dir, instance="cr-path3")
    run_dir = tmp_path / "swarm_run"
    run_dir.mkdir()

    sol_9 = json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["S", 1, 2], ["G", 1], ["G", 2]]]})
    sol_7 = json.dumps({"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]})
    calls: list[str] = []

    def mock_worker(work_dir: Path, _spec: Path, actor: str, _prompt: str) -> WorkerResult:
        calls.append(actor)
        payload = sol_7 if "r2_w0" in actor else sol_9
        (work_dir / "artifact.json").write_text(payload, encoding="utf-8")
        (work_dir / "notes.txt").write_text(f"DISCOVERY: {actor} tested GS fusion.\n", encoding="utf-8")
        return WorkerResult(actor=actor, exit_code=0, timed_out=False, rate_limited=False, wall_seconds=0.1,
                            input_tokens=400, output_tokens=200, last_message=f"Done {actor}")

    def mock_orch(_sys: str, prompt: str) -> str:
        if "Plan round" in prompt:
            return json.dumps([
                {"name": "gs_fusion", "strategy": "Use GS fusion to drop swaps."},
                {"name": "layout_opt", "strategy": "Optimize initial qubit placement."},
            ])
        return "Round synthesis: GS fusion reduced cost."

    ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=500_000, max_wall_seconds=600.0)
    worker = CodexWorker(ledger=ledger, arm="swarm", backend="mock", mock_runner=mock_worker)
    orch = OrchestratorClient(ledger=ledger, arm="swarm", backend="mock", mock_handler=mock_orch)
    summary = run_swarm(
        problem="croute", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, worker=worker,
        orchestrator=orch, num_workers=2, rounds=2, parallel_workers=2,
    )
    assert summary["best"]["primary_cost"] == 7.0
    assert len(calls) == 4
    assert (run_dir / "best_workspace" / "best_artifact.json").is_file()
    assert "DISCOVERY:" in (run_dir / "discoveries.md").read_text(encoding="utf-8")

    # Resume on finished run must skip all completed workers without calling mock_worker again.
    calls.clear()
    ledger2 = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=500_000, max_wall_seconds=600.0, resume=True)
    worker2 = CodexWorker(ledger=ledger2, arm="swarm", backend="mock", mock_runner=mock_worker)
    orch2 = OrchestratorClient(ledger=ledger2, arm="swarm", backend="mock", mock_handler=mock_orch)
    summary2 = run_swarm(
        problem="croute", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger2, worker=worker2,
        orchestrator=orch2, num_workers=2, rounds=2, parallel_workers=2,
    )
    assert calls == []
    assert summary2["best"]["primary_cost"] == 7.0


def test_ame46_pipeline_end_to_end_ab_and_equal_token_cut(tmp_path: Path):
    specs = tmp_path / "specs"
    out = tmp_path / "pipeline_out"

    # Pre-create routed spec to build a fast valid native artifact and a heavier unrouted artifact.
    pre_spec = tmp_path / "pre_routed"
    prepare_spec("ame46_routed", pre_spec, instance="two_qutrit@iqm_garnet", encoding_mode="free")
    unrouted_art = _build_two_qutrit_artifact(pre_spec, routing_arch=None)
    native_art = _build_two_qutrit_artifact(pre_spec, routing_arch="iqm_garnet")

    def worker_factory(problem: str, _instance: str, arm: str):
        def _runner(work_dir: Path, _spec: Path, actor: str, _prompt: str) -> WorkerResult:
            if problem == "bruzda60":
                (work_dir / "artifact.json").write_text(json.dumps(unrouted_art), encoding="utf-8")
                return WorkerResult(actor=actor, exit_code=0, timed_out=False, rate_limited=False, wall_seconds=0.1,
                                    input_tokens=500, output_tokens=200, last_message="phase1 ok")
            # Phase 2: GA submits native_art with a working solution.py; Swarm keeps seed (no improvement).
            if arm == "ga_map_elites":
                (work_dir / "native_data.json").write_text(json.dumps(native_art), encoding="utf-8")
                (work_dir / "solution.py").write_text(
                    "from pathlib import Path\nimport shutil, sys\n"
                    "shutil.copy2(Path(__file__).with_name('native_data.json'), Path(sys.argv[2]))\n",
                    encoding="utf-8",
                )
                return WorkerResult(actor=actor, exit_code=0, timed_out=False, rate_limited=False, wall_seconds=0.1,
                                    input_tokens=800, output_tokens=300, last_message="ga routed")
            return WorkerResult(actor=actor, exit_code=0, timed_out=False, rate_limited=False, wall_seconds=0.1,
                                input_tokens=400, output_tokens=150, last_message="swarm routed")
        return _runner

    payload, md = run_ame46_pipeline(
        output_dir=out,
        specs_dir=specs,
        ame46_targets=None,
        states=["two_qutrit"],
        architectures=["iqm_garnet"],
        phase="both",
        blank_start=True,
        baseline_dir=None,
        worker_backend="mock",
        orchestrator_backend="mock",
        phase1_rounds=1,
        phase1_workers=1,
        phase2_rounds=1,
        phase2_ga_iters=1,
        phase2_workers=1,
        state_parallel=1,
        routing_parallel=2,
        worker_parallel=1,
        mock_worker_factory=worker_factory,
    )
    assert (out / "pipeline_report.md").is_file()
    assert (out / "pipeline_report.json").is_file()
    assert len(payload["phase1"]) == 1
    assert payload["phase1"][0]["best_primary"] is not None
    assert len(payload["phase2_ab"]) == 1
    row = payload["phase2_ab"][0]
    assert row["instance"] == "two_qutrit@iqm_garnet"
    assert row["ga_final_primary"] is not None
    assert row["swarm_final_primary"] is not None
    assert row["equal_token_cut"] is not None
    assert "GA MAP-Elites vs Agent Swarm" in md

    # Direct unit check of best_at_token_budget post-hoc cut.
    curve = [
        {"cumulative_tokens": 0, "primary_cost": 100.0, "secondary_cost": 50.0},
        {"cumulative_tokens": 1000, "primary_cost": 80.0, "secondary_cost": 40.0},
        {"cumulative_tokens": 2500, "primary_cost": 60.0, "secondary_cost": 30.0},
    ]
    assert best_at_token_budget(curve, 1500) == (80.0, 40.0)
    assert best_at_token_budget(curve, 3000) == (60.0, 30.0)


def test_prepare_ame46_baseline_seed_from_qpy(tmp_path: Path):
    from qiskit import QuantumCircuit, qpy

    spec_dir = tmp_path / "spec_2q"
    prepare_spec("bruzda60", spec_dir, instance="two_qutrit", encoding_mode="free")
    art = _build_two_qutrit_artifact(spec_dir, routing_arch=None)

    # Save as QPY + encoding.npy just like artifacts/evolution/ame46/baseline/.
    bdir = tmp_path / "baselines"
    bdir.mkdir()
    qc = QuantumCircuit(4, global_phase=art["global_phase"])
    for op in art["ops"]:
        if op[0] == "cz":
            qc.cz(op[1], op[2])
        else:
            qc.u(op[2], op[3], op[4], op[1])
    with (bdir / "two_qutrit.qpy").open("wb") as stream:
        qpy.dump(qc, stream)
    arr = np.asarray(art["encodings"], dtype=float)
    np.save(bdir / "two_qutrit_encoding.npy", arr[..., 0] + 1j * arr[..., 1], allow_pickle=False)

    seed_dir = tmp_path / "seed_out"
    meta = prepare_ame46_baseline_seed(
        bdir, state="two_qutrit", problem="bruzda60", instance="two_qutrit", spec_dir=spec_dir, dest_dir=seed_dir
    )
    assert meta["primary_cost"] is not None
    assert (seed_dir / "artifact.json").is_file()
    assert (seed_dir / "solution.py").is_file()
    assert verify_artifact("bruzda60", seed_dir / "artifact.json", spec_dir).status == "accepted"


def test_orchestrator_ping_pong_failover_and_wait(tmp_path: Path, monkeypatch):
    """Orchestrator switches Neon -> Opus on limit, sleeps when both limited, and returns to Neon."""
    assert _parse_retry_after_seconds("Individual quota reached. Resets in 2h39m50s.") == 2 * 3600 + 39 * 60 + 50
    assert _parse_retry_after_seconds("Retry after 45s") == 45.0
    assert _parse_retry_after_seconds("Try again in 15 minutes") == 900.0
    assert _parse_retry_after_seconds("", "120") == 120.0
    ep_op = parse_orchestrator_endpoint("claude_cli:claude-opus-5-5:xhigh")
    assert ep_op == OrchestratorEndpoint("claude_cli", "claude-opus-5-5", "xhigh")

    now = [1000.0]
    sleeps: list[float] = []
    monkeypatch.setattr("tools.framework_bench.llm.monotonic", lambda: now[0])

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    ledger = BudgetLedger(tmp_path / "usage.jsonl", max_tokens=500_000, max_wall_seconds=3600.0)
    orch = OrchestratorClient(
        ledger=ledger,
        arm="swarm",
        backend="cliproxy",
        model="gemini-4-neon-xhigh",
        effort="high",
        proxy_key="k",
        fallbacks=[ep_op],
        wait_on_limit=True,
        sleep_fn=fake_sleep,
    )
    calls: list[str] = []

    def fake_invoke(ep: OrchestratorEndpoint, _sys: str, _prompt: str, *, max_tokens: int):
        calls.append(ep.model)
        step = len(calls)
        if step == 1:
            raise _QuotaLimitError("Neon limit", retry_after=60.0)
        if step == 2:
            return "reply_from_opus_1", "", 100, 0, 50, 10, {}
        if step == 3:
            return "reply_from_opus_2", "", 100, 0, 50, 10, {}
        if step == 4:
            raise _QuotaLimitError("Opus limit", retry_after=120.0)
        return "reply_back_on_neon", "", 100, 0, 50, 10, {}

    monkeypatch.setattr(orch, "_invoke_endpoint", fake_invoke)

    assert orch.ask("sys", "p1", actor="a1") == "reply_from_opus_1"
    assert orch.ask("sys", "p2", actor="a2") == "reply_from_opus_2"
    assert orch.ask("sys", "p3", actor="a3") == "reply_back_on_neon"
    assert calls == [
        "gemini-4-neon-xhigh",
        "claude-opus-5-5",
        "claude-opus-5-5",
        "claude-opus-5-5",
        "gemini-4-neon-xhigh",
    ]
    assert len(sleeps) == 1 and sleeps[0] >= 60.0


def test_codex_weekly_quota_guard_stops_at_reserve_and_resumes(tmp_path: Path):
    """CodexQuotaGuard detects ProLite & dual weekly windows, stops at <=20% remaining, and skips new launches."""
    prolite = extract_codex_quota_summary({
        "primary_window": {"used_percent": 25, "remaining_percent": 75, "limit_window_seconds": 604800, "reset_after_seconds": 1000}
    })
    assert prolite["weekly_window"] == "primary_window"
    assert prolite["weekly_remaining_percent"] == 75.0
    assert prolite["short_remaining_percent"] is None

    dual = extract_codex_quota_summary({
        "primary_window": {"used_percent": 99.5, "remaining_percent": 0.5, "limit_window_seconds": 18000, "reset_after_seconds": 40},
        "secondary_window": {"used_percent": 40, "remaining_percent": 60, "limit_window_seconds": 604800, "reset_after_seconds": 500000},
    })
    assert dual["weekly_window"] == "secondary_window"
    assert dual["weekly_remaining_percent"] == 60.0
    assert dual["short_remaining_percent"] == 0.5

    # Short window full while weekly > 20% waits cleanly, then stops once weekly drops to 20%.
    readings = [
        {"weekly_remaining_percent": 50.0, "short_remaining_percent": 0.0, "short_reset_after_seconds": 12, "auth_file": "a.json"},
        {"weekly_remaining_percent": 25.0, "short_remaining_percent": 90.0, "short_reset_after_seconds": 0, "auth_file": "a.json"},
        {"weekly_remaining_percent": 20.0, "short_remaining_percent": 90.0, "short_reset_after_seconds": 0, "auth_file": "a.json"},
    ]
    slept: list[float] = []
    idx = [0]

    def reader():
        val = readings[min(idx[0], len(readings) - 1)]
        idx[0] += 1
        return val

    guard = CodexQuotaGuard(
        min_weekly_remaining_percent=20.0,
        cache_seconds=0.0,
        sleep_fn=slept.append,
        quota_reader=reader,
    )
    assert guard.check_can_launch() is True
    assert len(slept) == 1
    assert guard.check_can_launch() is False
    assert guard.stop_triggered is True

    # Ledger & CodexWorker both honor stop_triggered without launching or marking actor complete.
    ledger = BudgetLedger(tmp_path / "usage.jsonl", max_tokens=500_000, max_wall_seconds=3600.0, quota_guard=guard)
    assert ledger.is_exhausted() is True
    launched = []
    worker = CodexWorker(
        ledger=ledger, arm="swarm", backend="mock",
        mock_runner=lambda *a: (launched.append(a), WorkerResult("x", 0, False, False, 0.1))[1],
    )
    res = worker.run_session(
        actor="swarm_r1_w0", prompt="p", work_dir=tmp_path, spec_dir=tmp_path,
        helper_dir=tmp_path, log_dir=tmp_path / "logs",
    )
    assert launched == []
    assert res.rate_limited is True
    assert "swarm_r1_w0" not in ledger.completed_actors


def test_ga_archive_explore_stagnation_and_cross_island_crossover():
    """MapElitesArchive explores non-top elites, boosts on stagnation, and crosses islands."""
    dims = ["f0", "f1"]

    # 1. Explicit explore_prob=1.0 always selects a non-top elite when alternatives exist.
    arch = MapElitesArchive(num_islands=2, bins=4, seed=42, explore_prob=1.0)
    arch.admit(ArchiveEntry("top", 0, "top.py", "sha_top", "accepted", 2.0, 50.0, 10.0, {"f0": 0.0, "f1": 0.0}, "within-team", None), dims)
    arch.admit(ArchiveEntry("alt", 0, "alt.py", "sha_alt", "accepted", 1.5, 60.0, 12.0, {"f0": 100.0, "f1": 100.0}, "within-team", None), dims)
    for _ in range(10):
        primary, diverse = arch.sample_parents(0)
        assert primary is not None and primary.entry_id == "alt"
        assert diverse is not None and diverse.entry_id == "top"

    # 2. Cross-island crossover supplies diverse elite when local island has only one elite.
    arch.admit(ArchiveEntry("i1_only", 1, "i1.py", "sha_i1", "accepted", 1.8, 55.0, 11.0, {"f0": 50.0, "f1": 50.0}, "within-team", None), dims)
    p1, d1 = arch.sample_parents(1)
    assert p1 is not None and p1.entry_id == "i1_only"
    assert d1 is not None and d1.island == 0

    # 3. Stagnation after warm seed boosts exploration even when base explore_prob=0.0.
    stag = MapElitesArchive(num_islands=2, bins=4, seed=7, explore_prob=0.0)
    stag.admit(ArchiveEntry("seed0", 0, "s.py", "sha_s", "accepted", 2.0, 50.0, 10.0, {"f0": 0.0, "f1": 0.0}, "seed", None), dims)
    stag.admit(ArchiveEntry("other0", 0, "o.py", "sha_o", "accepted", 1.4, 70.0, 14.0, {"f0": 100.0, "f1": 100.0}, "within-team", None), dims)
    assert all(stag.sample_parents(0)[0].entry_id == "seed0" for _ in range(10))
    counts = stag.end_round()
    assert counts[0] == 1
    stag.end_round()
    assert stag.stagnant_rounds[0] == 2
    picked = {stag.sample_parents(0)[0].entry_id for _ in range(40)}
    assert "other0" in picked
    summary = stag.summary()
    assert summary["explore_prob"] == 0.0
    assert summary["stagnant_rounds"] == [2, 0]


def test_verify_ame46_routed_rejects_disabled_edges_and_qubits(tmp_path: Path):
    """verify_ame46_routed rejects direct physical layouts that touch disabled edges or qubits."""
    spec_dir = tmp_path / "spec_dead"
    prepare_spec("ame46_routed", spec_dir, instance="two_qutrit@iqm_garnet", encoding_mode="free")
    native_art = _build_two_qutrit_artifact(spec_dir, routing_arch="iqm_garnet")
    art_path = tmp_path / "native.json"
    art_path.write_text(json.dumps(native_art), encoding="utf-8")
    assert verify_artifact("ame46_routed", art_path, spec_dir).status == "accepted"

    arch_path = spec_dir / "architecture.json"
    orig_arch = json.loads(arch_path.read_text(encoding="utf-8"))
    phys = native_art["physical_qubits"]
    first_cz = next(op for op in native_art["ops"] if op[0] == "cz")
    pa, pb = phys[first_cz[1]], phys[first_cz[2]]
    edge_key = f"{min(pa, pb)}-{max(pa, pb)}"

    # Disabled edge (error=1.0) must be rejected.
    bad_edge_arch = json.loads(json.dumps(orig_arch))
    bad_edge_arch["cz_errors"][edge_key] = 1.0
    arch_path.write_text(json.dumps(bad_edge_arch), encoding="utf-8")
    res_edge = verify_artifact("ame46_routed", art_path, spec_dir)
    assert res_edge.status == "rejected"
    assert "disabled edge" in res_edge.reason

    # Disabled physical qubit (error=1.0) must be rejected.
    first_u = next(op for op in native_art["ops"] if op[0] == "u")
    bad_q = phys[first_u[1]]
    bad_q_arch = json.loads(json.dumps(orig_arch))
    bad_q_arch["one_q_errors"][bad_q] = 1.0
    arch_path.write_text(json.dumps(bad_q_arch), encoding="utf-8")
    res_q = verify_artifact("ame46_routed", art_path, spec_dir)
    assert res_q.status == "rejected"
    assert "disabled physical qubit" in res_q.reason









def test_pipeline_routing_defaults(tmp_path, monkeypatch):
    from tools.framework_bench import ame46_pipeline

    settings = {}

    def capture_run(**kwargs):
        worker = kwargs["worker"]
        orch = kwargs["orchestrator"]
        settings[kwargs["spec_dir"].name] = kwargs["explore_prob"]
        assert (worker.model, worker.effort) == ("gpt-6.2-sol", "max")
        assert [ep.label() for ep in orch.endpoints] == [
            "cliproxy:gemini-4-neon-xhigh:high",
        ]

    monkeypatch.setattr(ame46_pipeline, "run_ga_map_elites", capture_run)
    monkeypatch.setattr(ame46_pipeline, "prepare_spec", lambda *args, **kwargs: None)
    args = [
        "ame46-pipeline", "--phase", "phase2", "--routing-arm", "ga_map_elites",
        "--arch", "ibm_heron_r2", "--worker-backend", "mock", "--blank-start",
        "--specs-dir", str(tmp_path / "specs"),
    ]
    assert bench_main([*args, "--output", str(tmp_path / "default")]) == 0
    assert settings == {"Bruzda60@ibm_heron_r2": 0.5, "HZ96@ibm_heron_r2": None, "Casas36@ibm_heron_r2": None}
    assert bench_main([*args, "--output", str(tmp_path / "custom"), "--ga-explore-prob", "0.2"]) == 0
    assert set(settings.values()) == {0.2}


def test_ga_can_change_strategy_with_only_one_parent():
    families = [
        {"name": "a", "strategy": "Search layouts."},
        {"name": "b", "strategy": "Change the encoding."},
    ]
    archive = MapElitesArchive(explore_prob=1.0)
    assert archive.sample_family(0, families) == families[1]
    assert archive.sample_family(0, families[:1]) == families[0]
    assert MapElitesArchive().sample_family(0, families) == families[0]


def test_ame46_routed_succ_objective_verifier_score_and_features(tmp_path: Path):
    """objective='succ' scores 1 - routed_success_estimate, preserves primary dominance, and logs wiki gains."""
    from tools.framework_bench.problems import VerificationResult, map_elites_features

    spec_succ = tmp_path / "spec_succ"
    meta = prepare_spec("ame46_routed", spec_succ, instance="two_qutrit@iqm_garnet", encoding_mode="free", objective="succ")
    assert meta["objective"] == "succ"
    problem_md = (spec_succ / "PROBLEM.md").read_text(encoding="utf-8")
    assert "routed_success_estimate" in problem_md
    assert "1.0 - routed_success_estimate" in problem_md

    native_art = _build_two_qutrit_artifact(spec_succ, routing_arch="iqm_garnet")
    native_path = tmp_path / "native.json"
    native_path.write_text(json.dumps(native_art), encoding="utf-8")
    res_native = verify_artifact("ame46_routed", native_path, spec_succ)
    assert res_native.status == "accepted", res_native.reason
    assert res_native.metrics["objective"] == "succ"
    assert res_native.primary_cost == pytest.approx(1.0 - res_native.metrics["routed_success_estimate"])
    assert res_native.secondary_cost == float(res_native.metrics["routed_two_qubit_count"])
    dims_succ, feats_succ = map_elites_features(res_native)
    assert dims_succ == ["routed_two_qubit_count", "routed_two_qubit_depth"]
    assert feats_succ["routed_two_qubit_count"] == float(res_native.metrics["routed_two_qubit_count"])

    # Qiskit fallback path also respects objective='succ'.
    unrouted_art = _build_two_qutrit_artifact(spec_succ, routing_arch=None)
    unrouted_path = tmp_path / "unrouted.json"
    unrouted_path.write_text(json.dumps(unrouted_art), encoding="utf-8")
    res_auto = verify_artifact("ame46_routed", unrouted_path, spec_succ)
    assert res_auto.status == "accepted", res_auto.reason
    assert res_auto.metrics["objective"] == "succ"
    assert res_auto.primary_cost == pytest.approx(1.0 - res_auto.metrics["routed_success_estimate"])
    assert res_auto.secondary_cost == float(res_auto.metrics["routed_two_qubit_count"])

    # Slightly better succ (1e-5 smaller primary_cost) must still beat much larger CZ secondary_cost.
    r_high_succ = VerificationResult("ame46_routed", "x@y", "accepted", 0.24999, 120.0, {"objective": "succ"}, "", "a")
    r_low_succ = VerificationResult("ame46_routed", "x@y", "accepted", 0.25000, 10.0, {"objective": "succ"}, "", "b")
    r_tie_low_cz = VerificationResult("ame46_routed", "x@y", "accepted", 0.25000, 9.0, {"objective": "succ"}, "", "c")
    assert score_result(r_high_succ) > score_result(r_low_succ)
    assert score_result(r_tie_low_cz) > score_result(r_low_succ)

    # SharedWiki computes positive log_reduction for sub-1.0 failure costs (1 - succ).
    wiki = SharedWiki(tmp_path / "wiki_succ", min_rel_improvement=0.0)
    assert wiki.maybe_merge({"status": "accepted", "primary_cost": 0.4, "secondary_cost": 50.0, "actor": "team_1", "origin": "seed", "metrics": {"objective": "succ", "routed_success_estimate": 0.6}}, native_path)
    assert wiki.maybe_merge({"status": "accepted", "primary_cost": 0.3, "secondary_cost": 52.0, "actor": "team_2", "origin": "conference", "metrics": {"objective": "succ", "routed_success_estimate": 0.7}}, native_path)
    assert wiki.lineage[-1]["log_reduction"] > 0.28
    assert "routed_success_estimate=0.700000" in wiki.status_text()


def test_ame46_pipeline_succ_three_arms_parallel_and_seed_from_cz_submissions(tmp_path: Path):
    """Phase 2 --objective succ runs GA, Swarm, and DeepMind in parallel and warm-starts from highest-succ prior artifact."""
    import threading

    specs = tmp_path / "specs"
    prev_exp = tmp_path / "prev_cz_pipeline"
    prev_p2 = prev_exp / "phase2_routing"

    # Prepare reference spec to generate two valid native circuits with different success estimates.
    ref_spec = tmp_path / "ref_spec"
    prepare_spec("ame46_routed", ref_spec, instance="two_qutrit@iqm_garnet", encoding_mode="free", objective="cz")
    clean_art = _build_two_qutrit_artifact(ref_spec, routing_arch="iqm_garnet")
    # Append identity U gates to strictly degrade routed_success_estimate while preserving exact state and CZ count.
    noisy_art = json.loads(json.dumps(clean_art))
    noisy_art["ops"] = noisy_art["ops"] + [["u", 0, 0.0, 0.0, 0.0]] * 40

    clean_path = tmp_path / "clean.json"
    noisy_path = tmp_path / "noisy.json"
    clean_path.write_text(json.dumps(clean_art), encoding="utf-8")
    noisy_path.write_text(json.dumps(noisy_art), encoding="utf-8")
    res_clean = verify_artifact("ame46_routed", clean_path, ref_spec)
    res_noisy = verify_artifact("ame46_routed", noisy_path, ref_spec)
    assert res_clean.metrics["routed_success_estimate"] > res_noisy.metrics["routed_success_estimate"]

    # Trial A has summary.json with lower succ; Trial B is in-progress (submissions.jsonl only) with higher succ.
    t_a = prev_p2 / "ame46_routed_two_qutrit__iqm_garnet_ga_map_elites_s0"
    (t_a / "ledger" / "artifacts").mkdir(parents=True)
    art_a = t_a / "ledger" / "artifacts" / "noisy.json"
    art_a.write_text(json.dumps(noisy_art), encoding="utf-8")
    (t_a / "config.json").write_text(json.dumps({"problem": "ame46_routed", "instance": "two_qutrit@iqm_garnet", "arm": "ga_map_elites", "seed": 0}), encoding="utf-8")
    (t_a / "summary.json").write_text(json.dumps({
        "arm": "ga_map_elites",
        "best": {
            "status": "accepted",
            "primary_cost": float(res_noisy.metrics["routed_two_qubit_count"]),
            "secondary_cost": float(res_noisy.metrics["routed_two_qubit_depth"]),
            "actor": "ga_r1_i0_it1",
            "archived_artifact": str(art_a),
            "metrics": res_noisy.metrics,
        },
    }), encoding="utf-8")

    t_b = prev_p2 / "ame46_routed_two_qutrit__iqm_garnet_swarm_s0"
    (t_b / "ledger" / "artifacts").mkdir(parents=True)
    art_b = t_b / "ledger" / "artifacts" / "clean.json"
    art_b.write_text(json.dumps(clean_art), encoding="utf-8")
    (t_b / "config.json").write_text(json.dumps({"problem": "ame46_routed", "instance": "two_qutrit@iqm_garnet", "arm": "swarm", "seed": 0}), encoding="utf-8")
    (t_b / "ledger" / "submissions.jsonl").write_text(
        json.dumps({
            "status": "accepted",
            "primary_cost": float(res_clean.metrics["routed_two_qubit_count"]) + 2.0,
            "secondary_cost": float(res_clean.metrics["routed_two_qubit_depth"]),
            "actor": "swarm_r1_w0",
            "archived_artifact": str(art_b),
            "metrics": res_clean.metrics,
        }) + "\n",
        encoding="utf-8",
    )

    arm_barrier = threading.Barrier(3)
    out = tmp_path / "succ_out"

    def worker_factory(_problem: str, _instance: str, arm: str):
        def _runner(work_dir: Path, _spec: Path, actor: str, _prompt: str) -> WorkerResult:
            arm_barrier.wait(timeout=10.0)
            return WorkerResult(actor=actor, exit_code=0, timed_out=False, rate_limited=False, wall_seconds=0.05,
                                input_tokens=300, output_tokens=100, last_message=f"{arm} ok")
        return _runner

    payload, md = run_ame46_pipeline(
        output_dir=out,
        specs_dir=specs,
        ame46_targets=None,
        states=["two_qutrit"],
        architectures=["iqm_garnet"],
        routing_arms=["ga_map_elites", "swarm", "deepmind_conf"],
        objective="succ",
        phase="phase2",
        seed_from=prev_exp,
        baseline_dir=None,
        worker_backend="mock",
        orchestrator_backend="mock",
        phase2_rounds=1,
        phase2_ga_iters=1,
        phase2_workers=1,
        routing_parallel=3,
        worker_parallel=1,
        mock_worker_factory=worker_factory,
    )

    # Spec uses separate ame46_routed_succ bucket and seed picked clean_art from in-progress Trial B.
    assert (specs / "ame46_routed_succ" / "two_qutrit@iqm_garnet" / "meta.json").is_file()
    expected_primary = 1.0 - res_clean.metrics["routed_success_estimate"]
    row = payload["phase2_ab"][0]
    assert row["objective"] == "succ"
    assert row["ga_final_primary"] == pytest.approx(expected_primary)
    assert row["swarm_final_primary"] == pytest.approx(expected_primary)
    assert row["deepmind_final_primary"] == pytest.approx(expected_primary)
    assert "DeepMind final" in md
    assert f"succ={res_clean.metrics['routed_success_estimate']:.4f}" in md
    dm_sum = json.loads((out / "phase2_routing" / "ame46_routed_two_qutrit__iqm_garnet_deepmind_conf_s0" / "summary.json").read_text(encoding="utf-8"))
    assert dm_sum["stopped_by_quota"] is False


def _line_arch(cz_errors: dict[str, float]) -> dict:
    return {"num_qubits": 5, "vendor": "iqm", "cz_errors": cz_errors, "one_q_errors": [0.0] * 5}


def test_seed_pool_graph_key_and_best_embedding():
    from tools.framework_bench.seed_pool import best_embedding, cz_graph_key

    art = {"num_qubits": 3, "ops": [["cz", 1, 0], ["cz", 0, 1], ["u", 0, 0, 0, 0], ["cz", 2, 1]]}
    assert cz_graph_key(art) == ((0, 1), (1, 2))
    from tools.framework_bench.seed_pool import same_cz_graph

    # A relabeled path is the same graph; a star with the same edge count is not.
    assert same_cz_graph(((0, 1), (1, 2), (2, 3)), ((0, 2), (1, 3), (2, 3)))
    assert not same_cz_graph(((0, 1), (1, 2), (2, 3)), ((0, 1), (0, 2), (0, 3)))

    arch = _line_arch({"0-1": 0.5, "1-2": 0.01, "2-3": 0.001, "3-4": 0.01})
    pair = {"num_qubits": 2, "ops": [["cz", 0, 1]]}
    assert sorted(best_embedding(pair, arch)) == [2, 3]
    triangle = {"num_qubits": 3, "ops": [["cz", 0, 1], ["cz", 1, 2], ["cz", 0, 2]]}
    assert best_embedding(triangle, arch) is None
    # A disabled edge (error 1.0) is not usable.
    assert best_embedding(pair, _line_arch({"0-1": 1.0, "1-2": 1.0, "2-3": 1.0, "3-4": 1.0})) is None


def test_archive_reseed_quarantine_and_min_rel_gain():
    dims = ["f0", "f1"]

    def entry(eid: str, island: int, primary: float, origin: str = "within-team") -> ArchiveEntry:
        return ArchiveEntry(eid, island, f"{eid}.py", f"sha_{eid}", "accepted", 1.0 + 1.0 / primary, primary, 1.0, {"f0": 0.0, "f1": 0.0}, origin, None)

    arch = MapElitesArchive(num_islands=3, bins=4, seed=0)
    arch.admit(entry("a", 0, 10.0, "seed"), dims)
    arch.admit(entry("b", 1, 20.0, "seed"), dims)
    arch.admit(entry("c", 2, 30.0, "seed"), dims)
    arch.end_round()
    assert arch.stagnant_rounds == [1, 1, 1]
    arch.reseed(1, entry("pool0", 1, 25.0, "seed_pool"), dims, rounds=2)
    assert [e.entry_id for e in arch.grids[1].values()] == ["pool0"]
    assert arch.stagnant_rounds[1] == 0 and arch.quarantine == [0, 2, 0]
    arch.migrate_ring()
    assert [e.entry_id for e in arch.grids[1].values()] == ["pool0"]
    assert arch.summary()["quarantine"] == [0, 2, 0]
    arch.end_round()
    assert arch.quarantine == [0, 1, 0]
    # An improving quarantined island gets its full quarantine back.
    arch.admit(ArchiveEntry("p1", 1, "p1.py", "sha_p1", "accepted", 1.0 + 1.0 / 22.0, 22.0, 1.0, {"f0": 1.0, "f1": 1.0}, "within-team", None), dims)
    arch.end_round()
    assert arch.quarantine == [0, 2, 0] and arch.stagnant_rounds[1] == 0

    with pytest.raises(ValueError):
        MapElitesArchive(min_rel_gain=1.0)
    # Tiny gain (1%) is stagnation with min_rel_gain=0.05; the old logic counts it as improvement.
    for gain, expected in ((0.0, [0]), (0.05, [1])):
        a = MapElitesArchive(num_islands=1, bins=4, seed=0, min_rel_gain=gain)
        a.admit(entry("s", 0, 100.0, "seed"), dims)
        a.admit(ArchiveEntry("n", 0, "n.py", "sha_n", "accepted", 1.0 + 1.0 / 99.0, 99.0, 1.0, {"f0": 1.0, "f1": 1.0}, "within-team", None), dims)
        assert a.end_round() == expected
    # Large gain resets the counter and the reference.
    a = MapElitesArchive(num_islands=1, bins=4, seed=0, min_rel_gain=0.05)
    a.admit(entry("s", 0, 100.0, "seed"), dims)
    a.end_round()
    a.admit(ArchiveEntry("n", 0, "n.py", "sha_n", "accepted", 1.0 + 1.0 / 50.0, 50.0, 1.0, {"f0": 1.0, "f1": 1.0}, "within-team", None), dims)
    assert a.end_round() == [0]


def test_ga_seed_pool_reseed_and_graph_lock(tmp_path: Path):
    spec_dir = tmp_path / "spec"
    prepare_spec("ame46_routed", spec_dir, instance="two_qutrit@iqm_garnet", encoding_mode="free")
    art_text = json.dumps(_build_two_qutrit_artifact(spec_dir, routing_arch="iqm_garnet"))
    seed_dir = tmp_path / "seed"
    (seed_dir / "pool").mkdir(parents=True)
    (seed_dir / "artifact.json").write_text(art_text, encoding="utf-8")
    (seed_dir / "solution.py").write_text("# MAIN\n", encoding="utf-8")
    pool = []
    for k in range(3):
        (seed_dir / "pool" / str(k)).mkdir()
        art_path, sol_path = seed_dir / "pool" / str(k) / "artifact.json", seed_dir / "pool" / str(k) / "solution.py"
        art_path.write_text(art_text, encoding="utf-8")
        sol_path.write_text(f"# POOL{k}\n", encoding="utf-8")
        pool.append({"k": k, "artifact_path": str(art_path), "solution_py": str(sol_path)})

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=500000, max_wall_seconds=300)
    orch = OrchestratorClient(ledger=ledger, arm="ga_map_elites", backend="mock")
    seen: dict[tuple[str, str], str] = {}
    solution = f"import sys\nopen(sys.argv[2], 'w').write({art_text!r})\n"

    def mock(work_dir: Path, _spec: Path, actor: str, prompt: str) -> WorkerResult:
        start = (work_dir / "solution.py").read_text(encoding="utf-8") if (work_dir / "solution.py").is_file() else ""
        seen[(actor, "start")] = start.strip()
        seen[(actor, "note")] = "## Island constraint" in prompt and ("/seed/pool/" in prompt)
        (work_dir / "solution.py").write_text(solution, encoding="utf-8")
        return WorkerResult(actor, 0, False, False, 0.1, input_tokens=100, output_tokens=50)

    worker = CodexWorker(ledger=ledger, arm="ga_map_elites", backend="mock", mock_runner=mock)
    summary = run_ga_map_elites(
        problem="ame46_routed", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, worker=worker,
        orchestrator=orch, num_islands=3, rounds=2, iterations_per_round=1, parallel_islands=3,
        seed_dir=seed_dir, seed_pool=pool, reseed_after=1,
    )
    assert seen[("ga_r1_i1_it1", "start")] == "# POOL0" and seen[("ga_r1_i2_it1", "start")] == "# POOL1"
    assert seen[("ga_r1_i1_it1", "note")] and not seen[("ga_r1_i0_it1", "note")]
    assert [(r["round"], r["island"], r["pool_k"]) for r in summary["reseeds"]] == [(1, 1, 2)]
    assert summary["seed_pool_size"] == 3
    # Quarantined islands drop main-graph circuits: 3 seeds + island 0 (r1) + reseed + islands 0 and 2 (r2) = 7.
    assert summary["archive"]["total_evaluated"] == 7
    assert seen[("ga_r2_i1_it1", "note")] and not seen[("ga_r2_i2_it1", "note")]


# ---------------------------------------------------------------------------
# 7. Claude Code agent-team arm
# ---------------------------------------------------------------------------


def _write_transcript(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_claude_transcript_usage_parser(tmp_path: Path):
    from tools.framework_bench.arm_claude_team import parse_claude_transcripts

    def asst(mid, model, i, cc, cr, o, blocks=None):
        return {"type": "assistant", "uuid": mid + "u", "message": {
            "id": mid, "model": model, "content": blocks or [],
            "usage": {"input_tokens": i, "cache_creation_input_tokens": cc,
                      "cache_read_input_tokens": cr, "output_tokens": o}}}

    spawn = [{"type": "tool_use", "id": "t1", "name": "Agent", "input": {"name": "opt"}}]
    _write_transcript(tmp_path / "-work" / "lead.jsonl", [
        asst("m1", "opus", 10, 100, 1000, 20, spawn),
        asst("m1", "opus", 10, 100, 1000, 20),  # duplicate line of the same message
        asst("m2", "opus", 5, 0, 500, 7),
        {"type": "user", "message": {"content": "hi"}},
    ])
    _write_transcript(tmp_path / "-work" / "sub" / "mate.jsonl", [asst("m3", "sonnet", 1, 2, 3, 4)])
    res = parse_claude_transcripts(tmp_path)
    assert res["by_model"]["opus"] == {
        "input_tokens": 15, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1500, "output_tokens": 27}
    assert res["input_tokens"] == 15 + 100 + 1 + 2
    assert res["cached_input_tokens"] == 1503
    assert res["output_tokens"] == 31
    assert res["subagent_spawns"] == 1 and res["files"] == 2 and not res["rate_limited"]
    _write_transcript(tmp_path / "-work" / "err.jsonl", [{
        "type": "assistant", "isApiErrorMessage": True,
        "message": {"content": [{"type": "text", "text": "Claude usage limit reached"}]}}])
    assert parse_claude_transcripts(tmp_path)["rate_limited"] is True
    assert parse_claude_transcripts(tmp_path / "missing")["files"] == 0


def test_run_claude_team_with_fake_launcher(tmp_path: Path):
    import threading

    from tools.framework_bench.arm_claude_team import parse_claude_transcripts, run_claude_team

    spec_dir = tmp_path / "spec"
    prepare_spec("bruzda60", spec_dir, instance="two_qutrit", encoding_mode="canonical")
    artifact = _build_two_qutrit_artifact(spec_dir)
    run_dir = tmp_path / "run"
    ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=10_000_000, max_wall_seconds=120.0)
    calls: dict = {}

    def fake_launcher(*, session, lead_cmd, work_dir, helper_dir, claude_home, env, **_):
        calls.update(session=session, cmd=lead_cmd, env=env)
        assert "LEAD_PROMPT.md" in lead_cmd[-1]
        _write_transcript(claude_home / ".claude" / "projects" / "-work" / "lead.jsonl", [
            {"type": "assistant", "message": {"id": "a", "model": "claude-opus-5-5", "content": [],
                                              "usage": {"input_tokens": 50, "output_tokens": 25}}}])

        def agent() -> None:
            (work_dir / "artifact.json").write_text(json.dumps(artifact), encoding="utf-8")
            sub_env = {**os.environ, "BENCH_WORK": str(work_dir), "BENCH_ACTOR": "claude_team"}
            res = subprocess.run([sys.executable, str(helper_dir / "submit.py"), str(work_dir / "artifact.json"), "within-team"],
                                 env=sub_env, capture_output=True, text=True, timeout=120)
            calls["submit"] = json.loads(res.stdout)
            (work_dir / "DONE").write_text("done", encoding="utf-8")

        threading.Thread(target=agent, daemon=True).start()
        return 4242

    stopped = []
    summary = run_claude_team(
        problem="bruzda60", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger,
        team_size=2, poll_seconds=0.3,
        launcher=fake_launcher, usage_parser=parse_claude_transcripts,
        stopper=lambda session, pid: stopped.append((session, pid)) or [],
        prepare_home=lambda home, **kw: None,
    )
    assert calls["session"].startswith("cteam_") and stopped == [(calls["session"], 4242)]
    assert calls["env"]["CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS"] == "1"
    assert "--effort" in calls["cmd"] and "xhigh" in calls["cmd"]
    assert calls["submit"]["status"] == "accepted"
    assert summary["arm"] == "claude_team" and summary["stop_reason"] == "done"
    assert summary["team_size"] == 2 and summary["submissions"] == 1
    assert summary["best"]["status"] == "accepted" and summary["best"]["actor"] == "claude_team"
    assert summary["tokens_by_model"]["claude-opus-5-5"]["output_tokens"] == 25
    assert ledger.total_tokens == 75
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["best"] == summary["best"]
    assert (run_dir / "ledger" / "submissions.jsonl").is_file()


def test_claude_team_cli_and_pipeline_options(tmp_path, monkeypatch):
    from tools.framework_bench import __main__ as bench_cli
    from tools.framework_bench import ame46_pipeline

    seen: list[dict] = []
    monkeypatch.setattr(ame46_pipeline, "run_claude_team", lambda **kw: seen.append(kw))
    monkeypatch.setattr(bench_cli, "run_claude_team", lambda **kw: seen.append(kw))
    monkeypatch.setattr(ame46_pipeline, "prepare_spec", lambda *a, **k: None)
    monkeypatch.setattr(bench_cli, "prepare_spec", lambda *a, **k: None)
    (tmp_path / "specs" / "bruzda60" / "two_qutrit").mkdir(parents=True)
    (tmp_path / "specs" / "bruzda60" / "two_qutrit" / "meta.json").write_text("{}", encoding="utf-8")
    opts = ["--team-lead-model", "lead-x", "--team-lead-effort", "high", "--team-mate-model", "mate-x",
            "--team-mate-effort", "low", "--team-size", "2"]
    assert bench_main(["run", "--output", str(tmp_path / "o1"), "--specs-dir", str(tmp_path / "specs"),
                       "--problem", "bruzda60", "--instance", "two_qutrit", "--arm", "claude_team",
                       "--worker-backend", "mock", "--orchestrator-backend", "mock", *opts]) == 0
    assert (seen[0]["lead_model"], seen[0]["lead_effort"], seen[0]["mate_model"],
            seen[0]["mate_effort"], seen[0]["team_size"]) == ("lead-x", "high", "mate-x", "low", 2)
    cfg = json.loads(next((tmp_path / "o1").glob("*/config.json")).read_text(encoding="utf-8"))
    assert cfg["team_size"] == 2 and cfg["team_lead_model"] == "lead-x"

    assert bench_main(["ame46-pipeline", "--phase", "phase2", "--routing-arm", "claude_team",
                       "--arch", "ibm_heron_r2", "--worker-backend", "mock", "--blank-start",
                       "--specs-dir", str(tmp_path / "specs"), "--output", str(tmp_path / "o2"), *opts]) == 0
    assert seen[1]["team_size"] == 2 and seen[1]["mate_model"] == "mate-x"
    cfg2 = json.loads(next((tmp_path / "o2").rglob("config.json")).read_text(encoding="utf-8"))
    assert cfg2["arm"] == "claude_team" and cfg2["team_lead_effort"] == "high" and cfg2["phase1_arm"] == "swarm"

    seen.clear()
    assert bench_main(["ame46-pipeline", "--phase", "phase1", "--phase1-arm", "claude_team",
                       "--state", "two_qutrit", "--worker-backend", "mock", "--blank-start",
                       "--specs-dir", str(tmp_path / "specs"), "--output", str(tmp_path / "o3")]) == 0
    assert len(seen) == 1 and seen[0]["team_size"] == 4
    with pytest.raises(SystemExit):
        bench_main(["ame46-pipeline", "--phase1-arm", "bogus"])


def test_claude_team_waits_and_keeps_work(tmp_path, monkeypatch):
    from tools.framework_bench import arm_claude_team as team

    spec = tmp_path / "spec"
    spec.mkdir()
    (spec / "PROBLEM.md").write_text("Test.")
    run = tmp_path / "run"
    ledger = BudgetLedger(run / "ledger/usage.jsonl", max_tokens=100, max_wall_seconds=60)
    homes = []
    sleeps = []
    real_sleep = team.time.sleep

    def sleep(seconds):
        if seconds > 1:
            sleeps.append(seconds)
        else:
            real_sleep(seconds)

    def launch(*, claude_home, work_dir, **kwargs):
        homes.append(claude_home)
        path = claude_home / ".claude/projects/-work/lead.jsonl"
        usage = {"type": "assistant", "message": {"id": "m", "model": "opus",
                 "usage": {"input_tokens": 2, "output_tokens": 3}}}
        if len(homes) == 1:
            (work_dir / "candidate").write_text("partial")
            _write_transcript(path, [usage, {"isApiErrorMessage": True, "error": "rate_limit",
                              "message": {"content": "You've hit your 5-hour limit. Retry after 2 seconds."}}])
        else:
            assert (work_dir / "candidate").read_text() == "partial"
            _write_transcript(path, [usage])
            (work_dir / "DONE").touch()
        return 0

    monkeypatch.setattr(team.time, "sleep", sleep)
    summary = team.run_claude_team(problem="bruzda60", spec_dir=spec, run_dir=run, ledger=ledger,
                                   launcher=launch, stopper=lambda *args: [], poll_seconds=0.01,
                                   prepare_home=lambda *args, **kwargs: None)
    assert len(set(homes)) == 2 and len(sleeps) == 1
    assert 1 < sleeps[0] <= 3
    assert summary["stop_reason"] == "done" and ledger.total_tokens == 10


def test_claude_team_reads_reset_clock(monkeypatch):
    from datetime import datetime, timezone
    from tools.framework_bench import arm_claude_team as team

    now = datetime(2026, 12, 5, 23, 45, tzinfo=timezone.utc)
    monkeypatch.setattr(team.time, "time", now.timestamp)
    assert team._retry_at("You've hit your 5-hour limit · resets 12:30am (UTC)") == now.timestamp() + 2701
    assert team._retry_at("Rate limit reached") == now.timestamp() + 300


def test_parse_families_pads_fallback_to_island_count():
    from tools.framework_bench.arm_ga import _parse_families

    assert len(_parse_families("not json", 8)) == 8
    assert len(_parse_families('[{"name": "a", "strategy": "s"}]', 6)) == 6


def test_cli_ga_islands_flag_sets_island_count(tmp_path: Path):
    specs = tmp_path / "specs"
    assert bench_main(["prepare-specs", "--specs-dir", str(specs), "--ame46-targets", str(tmp_path / "missing.npz"),
                       "--croute-instance", "cr-path3"]) == 0
    out = tmp_path / "islands_run"
    rc = bench_main([
        "run", "--output", str(out), "--specs-dir", str(specs),
        "--problem", "croute", "--instance", "cr-path3", "--arm", "ga_map_elites",
        "--seed", "0", "--worker-backend", "mock", "--orchestrator-backend", "mock",
        "--ga-rounds", "1", "--ga-iters", "1", "--ga-islands", "6", "--parallel", "6",
    ])
    assert rc == 0
    logs = sorted(p.name for p in (out / "croute_cr-path3_ga_map_elites_s0" / "logs").glob("r1_i*_it1"))
    assert logs == [f"r1_i{i}_it1" for i in range(6)]
