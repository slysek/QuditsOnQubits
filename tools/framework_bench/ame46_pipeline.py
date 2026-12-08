"""Two-stage parallel AME(4,6) agent framework: Theory (Swarm) -> QPU Routing (GA vs Swarm A/B).

Stage 1 (phase1_theory):
  Each state has one coordinator and parallel Codex workers for all-to-all U+CZ synthesis.

Stage 2 (phase2_routing):
  Feeds each state's winning Stage 1 circuit into target real QPU architectures (IBM Heron /
  Nighthawk, IQM Garnet / Emerald / Sirius) and benchmarks two arms head-to-head in parallel:
  - Arm A: upgraded MAP-Elites GA + agents (`arm_ga.run_ga_map_elites`)
  - Arm B: coordinator-led Agent Swarm without GA (`arm_swarm.run_swarm`)
  No mid-wave token cutoff is applied; `build_pipeline_report` compares both final scores and
  post-hoc equal-token-budget cuts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from typing import Any, Callable

from . import DEFAULT_WORKER_EFFORT, DEFAULT_WORKER_MODEL
from .analysis import best_at_token_budget, build_report, summarize_run
from .arm_deepmind import run_deepmind_conf
from .arm_claude_team import run_claude_team
from .arm_ga import ga_explore_prob_for_instance, run_ga_map_elites
from .arm_swarm import run_swarm
from .llm import (
    BudgetLedger,
    CodexQuotaGuard,
    CodexWorker,
    OrchestratorClient,
    OrchestratorEndpoint,
    OrchestratorFailoverState,
    WorkerResult,
    discover_codex_auth_files,
    parse_orchestrator_endpoint,
)
from .problems import AME46_STATES, ROUTED_OBJECTIVES, prepare_spec, spec_bucket
from .sandbox import prepare_ame46_baseline_seed, prepare_seed_dir
from .seed_pool import build_seed_pool, cz_graph_key

DEFAULT_PIPELINE_STATES = ("Bruzda60", "HZ96", "Casas36")
DEFAULT_PIPELINE_ARCHS = ("ibm_heron_r3", "iqm_emerald")
DEFAULT_ROUTING_ARMS = ("ga_map_elites", "swarm")
SUPPORTED_ROUTING_ARMS = ("ga_map_elites", "swarm", "deepmind_conf", "claude_team")
SUPPORTED_PHASE1_ARMS = ("swarm", "ga_map_elites", "claude_team")
DEFAULT_PIPELINE_ORCH_BACKEND = "cliproxy"
DEFAULT_PIPELINE_ORCH_MODEL = "gemini-4-neon-xhigh"
DEFAULT_PIPELINE_ORCH_EFFORT = "high"
DEFAULT_PIPELINE_ORCH_FALLBACK = "none"
DEFAULT_PIPELINE_WORKER_MODEL = DEFAULT_WORKER_MODEL
DEFAULT_PIPELINE_WORKER_EFFORT = DEFAULT_WORKER_EFFORT
DEFAULT_MIN_CODEX_WEEKLY_REMAINING = 20.0
DEFAULT_BASELINE_DIR = Path("artifacts/evolution/ame46/baseline")


def _compare_arms(costs: dict[str, tuple[float | None, float | None]]) -> str:
    ranked = [
        ((float(p), float(s) if s is not None else 0.0), label)
        for label, (p, s) in costs.items()
        if p is not None
    ]
    if not ranked:
        return "none"
    best_key = min(key for key, _ in ranked)
    winners = [label for key, label in ranked if key == best_key]
    return winners[0] if len(winners) == 1 else "tie"


def _fmt_cost(primary: float | None, secondary: float | None, objective: str = "cz") -> str:
    if primary is None:
        return "—"
    if objective == "succ":
        p_str = f"succ={1.0 - float(primary):.4f}"
        if secondary is None:
            return p_str
        s_str = f"{int(secondary)}" if float(secondary).is_integer() else f"{secondary:.1f}"
        return f"{p_str} (CZ={s_str})"
    p_str = f"{int(primary)}" if float(primary).is_integer() else f"{primary:.2f}"
    if secondary is None:
        return p_str
    s_str = f"{int(secondary)}" if float(secondary).is_integer() else f"{secondary:.1f}"
    return f"{p_str} (d2={s_str})"


def build_pipeline_report(out_root: Path) -> tuple[dict[str, Any], str]:
    """Build combined Phase 1 + Phase 2 comparison report (final and equal-token cut)."""
    out_root = Path(out_root).resolve()
    p1_dir = out_root / "phase1_theory"
    p2_dir = out_root / "phase2_routing"

    p1_runs: list[dict[str, Any]] = []
    if p1_dir.is_dir():
        for cfg in sorted(p1_dir.rglob("config.json")):
            rec = summarize_run(cfg.parent)
            if rec is not None:
                p1_runs.append(rec)

    p2_by_inst: dict[str, dict[str, dict[str, Any]]] = {}
    if p2_dir.is_dir():
        for cfg in sorted(p2_dir.rglob("config.json")):
            rec = summarize_run(cfg.parent)
            if rec is not None:
                p2_by_inst.setdefault(rec["instance"], {})[rec["arm"]] = rec

    ab_rows: list[dict[str, Any]] = []
    for inst in sorted(p2_by_inst):
        arms = p2_by_inst[inst]
        ga = arms.get("ga_map_elites")
        sw = arms.get("swarm")
        dm = arms.get("deepmind_conf")
        obj = next((str(r.get("objective") or "cz") for r in (ga, sw, dm) if r), "cz")
        ga_tok = int(ga["total_tokens"]) if ga else 0
        sw_tok = int(sw["total_tokens"]) if sw else 0
        dm_tok = int(dm["total_tokens"]) if dm else 0
        active_toks = [tok for tok in (ga_tok, sw_tok, dm_tok) if tok > 0]
        cut_tok = min(active_toks) if len(active_toks) >= 2 else 0
        ga_final = (ga["best_primary"], ga["best_secondary"]) if ga else (None, None)
        sw_final = (sw["best_primary"], sw["best_secondary"]) if sw else (None, None)
        dm_final = (dm["best_primary"], dm["best_secondary"]) if dm else (None, None)
        ga_cut = best_at_token_budget(ga["curve"], cut_tok) if (ga and cut_tok > 0) else ga_final
        sw_cut = best_at_token_budget(sw["curve"], cut_tok) if (sw and cut_tok > 0) else sw_final
        dm_cut = best_at_token_budget(dm["curve"], cut_tok) if (dm and cut_tok > 0) else dm_final
        ab_rows.append({
            "instance": inst,
            "objective": obj,
            "ga_final_primary": ga_final[0],
            "ga_final_secondary": ga_final[1],
            "ga_tokens": ga_tok if ga else None,
            "swarm_final_primary": sw_final[0],
            "swarm_final_secondary": sw_final[1],
            "swarm_tokens": sw_tok if sw else None,
            "deepmind_final_primary": dm_final[0],
            "deepmind_final_secondary": dm_final[1],
            "deepmind_tokens": dm_tok if dm else None,
            "equal_token_cut": cut_tok if cut_tok > 0 else None,
            "ga_at_cut_primary": ga_cut[0],
            "ga_at_cut_secondary": ga_cut[1],
            "swarm_at_cut_primary": sw_cut[0],
            "swarm_at_cut_secondary": sw_cut[1],
            "deepmind_at_cut_primary": dm_cut[0],
            "deepmind_at_cut_secondary": dm_cut[1],
            "winner_final": _compare_arms({"ga_map_elites": ga_final, "swarm": sw_final, "deepmind_conf": dm_final}),
            "winner_equal_tokens": _compare_arms({"ga_map_elites": ga_cut, "swarm": sw_cut, "deepmind_conf": dm_cut}),
        })

    lines = ["# AME(4,6) Agent Pipeline Report\n"]
    lines.append("## Phase 1 — Theoretical Synthesis (All-to-All, Agent Swarm)\n")
    lines.append("| State | Arm | Best CZ (2q depth) | Tokens | Accept rate |")
    lines.append("| --- | --- | --- | ---: | ---: |")
    for r in p1_runs:
        lines.append(
            f"| {r['instance']} | {r['arm']} | {_fmt_cost(r['best_primary'], r['best_secondary'])} | "
            f"{r['total_tokens']} | {r['acceptance_rate']} |"
        )
    if not p1_runs:
        lines.append("| — | — | — | — | — |")

    has_dm = any(row["deepmind_tokens"] is not None or row["deepmind_final_primary"] is not None for row in ab_rows)
    if has_dm:
        lines.append("\n## Phase 2 — QPU Routing Comparison (GA MAP-Elites vs Agent Swarm vs DeepMind Conf)\n")
        lines.append(
            "| State@QPU | GA final | GA tok | Swarm final | Swarm tok | DeepMind final | DeepMind tok | "
            "Winner (final) | Cut tok | GA @cut | Swarm @cut | DeepMind @cut | Winner (@cut) |"
        )
        lines.append("| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: | --- | --- | --- | --- |")
        for row in ab_rows:
            obj = row["objective"]
            lines.append(
                f"| {row['instance']} | {_fmt_cost(row['ga_final_primary'], row['ga_final_secondary'], obj)} | "
                f"{row['ga_tokens'] if row['ga_tokens'] is not None else '—'} | "
                f"{_fmt_cost(row['swarm_final_primary'], row['swarm_final_secondary'], obj)} | "
                f"{row['swarm_tokens'] if row['swarm_tokens'] is not None else '—'} | "
                f"{_fmt_cost(row['deepmind_final_primary'], row['deepmind_final_secondary'], obj)} | "
                f"{row['deepmind_tokens'] if row['deepmind_tokens'] is not None else '—'} | {row['winner_final']} | "
                f"{row['equal_token_cut'] if row['equal_token_cut'] is not None else '—'} | "
                f"{_fmt_cost(row['ga_at_cut_primary'], row['ga_at_cut_secondary'], obj)} | "
                f"{_fmt_cost(row['swarm_at_cut_primary'], row['swarm_at_cut_secondary'], obj)} | "
                f"{_fmt_cost(row['deepmind_at_cut_primary'], row['deepmind_at_cut_secondary'], obj)} | "
                f"{row['winner_equal_tokens']} |"
            )
        if not ab_rows:
            lines.append("| — | — | — | — | — | — | — | — | — | — | — | — | — |")
    else:
        lines.append("\n## Phase 2 — QPU Routing A/B Comparison (GA MAP-Elites vs Agent Swarm)\n")
        lines.append(
            "| State@QPU | GA final | GA tok | Swarm final | Swarm tok | Winner (final) | "
            "Cut tok | GA @cut | Swarm @cut | Winner (@cut) |"
        )
        lines.append("| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | --- |")
        for row in ab_rows:
            obj = row["objective"]
            lines.append(
                f"| {row['instance']} | {_fmt_cost(row['ga_final_primary'], row['ga_final_secondary'], obj)} | "
                f"{row['ga_tokens'] if row['ga_tokens'] is not None else '—'} | "
                f"{_fmt_cost(row['swarm_final_primary'], row['swarm_final_secondary'], obj)} | "
                f"{row['swarm_tokens'] if row['swarm_tokens'] is not None else '—'} | {row['winner_final']} | "
                f"{row['equal_token_cut'] if row['equal_token_cut'] is not None else '—'} | "
                f"{_fmt_cost(row['ga_at_cut_primary'], row['ga_at_cut_secondary'], obj)} | "
                f"{_fmt_cost(row['swarm_at_cut_primary'], row['swarm_at_cut_secondary'], obj)} | "
                f"{row['winner_equal_tokens']} |"
            )
        if not ab_rows:
            lines.append("| — | — | — | — | — | — | — | — | — | — |")

    markdown = "\n".join(lines) + "\n"
    payload = {"phase1": p1_runs, "phase2_ab": ab_rows}
    (out_root / "pipeline_report.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_root / "pipeline_report.md").write_text(markdown, encoding="utf-8")
    return payload, markdown


def _resolve_phase1_seed(
    *,
    state: str,
    spec_dir: Path,
    dest_dir: Path,
    blank_start: bool,
    seed_from: Path | None,
    baseline_dir: Path | None,
) -> tuple[Path | None, dict[str, Any] | None]:
    if blank_start:
        return None, None
    if seed_from is not None and seed_from.is_dir():
        try:
            meta = prepare_seed_dir(seed_from, problem="bruzda60", instance=state, spec_dir=spec_dir, dest_dir=dest_dir)
            return dest_dir, meta
        except RuntimeError:
            pass
    if baseline_dir is not None and (baseline_dir / f"{state}.qpy").is_file() and (baseline_dir / f"{state}_encoding.npy").is_file():
        meta = prepare_ame46_baseline_seed(
            baseline_dir, state=state, problem="bruzda60", instance=state, spec_dir=spec_dir, dest_dir=dest_dir
        )
        return dest_dir, meta
    return None, None


def _resolve_phase2_seed(
    *,
    state: str,
    arch: str,
    spec_dir: Path,
    dest_dir: Path,
    blank_start: bool,
    phase1_dir: Path,
    seed_from: Path | None,
    baseline_dir: Path | None,
) -> tuple[Path | None, dict[str, Any] | None]:
    inst = f"{state}@{arch}"
    # Prefer existing verified routed circuits from --seed-from when explicitly supplied.
    if not blank_start and seed_from is not None and seed_from.is_dir():
        try:
            meta = prepare_seed_dir(
                seed_from,
                problem="ame46_routed",
                instance=inst,
                spec_dir=spec_dir,
                dest_dir=dest_dir,
                source_problem="ame46_routed",
                source_instance=inst,
            )
            return dest_dir, meta
        except RuntimeError:
            pass
    # Hand off verified Phase 1 theory circuits into Phase 2 routing when available.
    if phase1_dir.is_dir():
        try:
            meta = prepare_seed_dir(
                phase1_dir,
                problem="ame46_routed",
                instance=inst,
                spec_dir=spec_dir,
                dest_dir=dest_dir,
                source_problem="bruzda60",
                source_instance=state,
            )
            return dest_dir, meta
        except RuntimeError:
            pass
    if blank_start:
        return None, None
    if seed_from is not None and seed_from.is_dir():
        try:
            meta = prepare_seed_dir(
                seed_from,
                problem="ame46_routed",
                instance=inst,
                spec_dir=spec_dir,
                dest_dir=dest_dir,
                source_problem="bruzda60",
                source_instance=state,
            )
            return dest_dir, meta
        except RuntimeError:
            pass
    if baseline_dir is not None and (baseline_dir / f"{state}.qpy").is_file() and (baseline_dir / f"{state}_encoding.npy").is_file():
        meta = prepare_ame46_baseline_seed(
            baseline_dir, state=state, problem="ame46_routed", instance=inst, spec_dir=spec_dir, dest_dir=dest_dir
        )
        return dest_dir, meta
    return None, None


def run_ame46_pipeline(
    *,
    output_dir: Path,
    specs_dir: Path,
    ame46_targets: Path | None,
    states: list[str] | tuple[str, ...] = DEFAULT_PIPELINE_STATES,
    architectures: list[str] | tuple[str, ...] = DEFAULT_PIPELINE_ARCHS,
    routing_arms: list[str] | tuple[str, ...] = DEFAULT_ROUTING_ARMS,
    objective: str = "cz",
    min_fidelity: float | None = None,
    phase: str = "both",
    phase1_source: Path | None = None,
    encoding_mode: str = "free",
    seed: int = 0,
    blank_start: bool = False,
    seed_from: Path | None = None,
    baseline_dir: Path | None = DEFAULT_BASELINE_DIR,
    worker_backend: str = "codex_cliproxy",
    worker_model: str = DEFAULT_PIPELINE_WORKER_MODEL,
    worker_effort: str = DEFAULT_PIPELINE_WORKER_EFFORT,
    proxy_wire_api: str = "responses",
    codex_binary: str = "codex",
    orchestrator_backend: str = DEFAULT_PIPELINE_ORCH_BACKEND,
    orchestrator_model: str = DEFAULT_PIPELINE_ORCH_MODEL,
    orchestrator_effort: str = DEFAULT_PIPELINE_ORCH_EFFORT,
    orchestrator_cmd: str | None = None,
    orchestrator_fallbacks: list[str] | tuple[str, ...] | None = (DEFAULT_PIPELINE_ORCH_FALLBACK,),
    orchestrator_wait_on_limit: bool = True,
    orchestrator_cooldown_seconds: float = 300.0,
    min_codex_weekly_remaining: float = DEFAULT_MIN_CODEX_WEEKLY_REMAINING,
    codex_auth_file: Path | None = None,
    quota_guard: CodexQuotaGuard | None = None,
    phase1_max_tokens: int = 40_000_000,
    phase1_max_wall_seconds: float = 14_400.0,
    phase1_rounds: int = 3,
    phase1_workers: int = 4,
    phase2_max_tokens: int = 40_000_000,
    phase2_max_wall_seconds: float = 14_400.0,
    phase2_rounds: int = 3,
    phase2_ga_iters: int = 1,
    phase2_workers: int = 4,
    ga_explore_prob: float | None = None,
    ga_seed_pool: list[Path] | tuple[Path, ...] | None = None,
    ga_pool_size: int = 16,
    ga_reseed_after: int = 0,
    ga_min_rel_gain: float = 0.0,
    session_seconds: float = 1200.0,
    eval_timeout_seconds: float = 240.0,
    state_parallel: int = 3,
    routing_parallel: int = 2,
    worker_parallel: int = 4,
    phase1_arm: str = "swarm",
    team_lead_model: str = "claude-opus-5-5",
    team_lead_effort: str = "xhigh",
    team_mate_model: str = "claude-opus-5-5",
    team_mate_effort: str = "high",
    team_size: int = 4,
    resume: bool = False,
    mock_worker_factory: Callable[[str, str, str], Callable[[Path, Path, str, str], WorkerResult]] | None = None,
    mock_orch_handler: Callable[[str, str], str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute the two-stage parallel AME(4,6) pipeline and return (report_payload, markdown)."""
    if phase not in ("both", "phase1", "phase2"):
        raise ValueError(f"Unsupported phase: {phase!r}")
    if objective not in ROUTED_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}. Use {', '.join(ROUTED_OBJECTIVES)}.")
    if phase1_arm not in SUPPORTED_PHASE1_ARMS:
        raise ValueError(f"Unsupported phase 1 arm {phase1_arm!r}. Use {', '.join(SUPPORTED_PHASE1_ARMS)}.")
    for arm in routing_arms:
        if arm not in SUPPORTED_ROUTING_ARMS:
            raise ValueError(f"Unsupported routing arm {arm!r}. Use {', '.join(SUPPORTED_ROUTING_ARMS)}.")
    if ga_explore_prob is not None and not 0 <= ga_explore_prob <= 1:
        raise ValueError("GA exploration probability must be between 0 and 1.")
    if ga_pool_size < 1:
        raise ValueError("GA seed pool size must be at least 1.")
    if ga_reseed_after < 0:
        raise ValueError("GA reseed-after rounds must not be negative.")
    if not 0 <= ga_min_rel_gain < 1:
        raise ValueError("GA minimum relative gain must be in [0, 1).")
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    specs_root = Path(specs_dir).resolve()
    phase1_dir = Path(phase1_source).resolve() if phase1_source is not None else (out_root / "phase1_theory")
    phase2_dir = out_root / "phase2_routing"

    from qudits_on_qubits.evolution.architectures import select as select_archs

    resolved_archs = select_archs(architectures) if phase in ("both", "phase2") else ()
    for st in states:
        if st not in (*AME46_STATES, "two_qutrit"):
            raise ValueError(f"Unsupported state {st!r}; expected one of {', '.join((*AME46_STATES, 'two_qutrit'))}")

    parsed_fallbacks: list[OrchestratorEndpoint] = []
    if orchestrator_backend != "mock" and orchestrator_fallbacks:
        for spec in orchestrator_fallbacks:
            if spec and spec.strip().lower() != "none":
                parsed_fallbacks.append(parse_orchestrator_endpoint(spec))
    failover_state = OrchestratorFailoverState()

    active_guard = quota_guard
    if active_guard is None and worker_backend != "mock" and min_codex_weekly_remaining > 0.0:
        auth_files = discover_codex_auth_files(codex_auth_file)
        active_guard = CodexQuotaGuard(
            min_weekly_remaining_percent=min_codex_weekly_remaining,
            auth_files=auth_files,
        )
        st_info = active_guard.current_status(force=True)
        if st_info:
            print(
                f"[quota] Codex weekly remaining={st_info['weekly_remaining_percent']:.1f}% "
                f"(reserve={min_codex_weekly_remaining:.1f}%, source={st_info.get('auth_file')})",
                flush=True,
            )

    report_lock = threading.Lock()

    def _run_trial(
        *,
        stage_dir: Path,
        problem: str,
        instance: str,
        arm: str,
        spec_dir: Path,
        seed_dir: Path | None,
        seed_meta: dict[str, Any] | None,
        max_tokens: int,
        max_wall_seconds: float,
        rounds: int,
        workers: int,
        ga_iters: int = 1,
        seed_pool: list[dict] | None = None,
    ) -> None:
        if active_guard is not None and not active_guard.check_can_launch():
            print(f"[quota-skip] Skipping {problem}/{instance}/{arm}: weekly quota reserve reached.", flush=True)
            return
        safe_inst = instance.replace("@", "__")
        run_dir = stage_dir / f"{problem}_{safe_inst}_{arm}_s{seed}"
        if run_dir.exists():
            sum_path = run_dir / "summary.json"
            if resume and sum_path.is_file():
                try:
                    prev_sum = json.loads(sum_path.read_text(encoding="utf-8"))
                except ValueError:
                    prev_sum = {}
                if not (prev_sum.get("stopped_by_quota") or (arm == "claude_team" and prev_sum.get("rate_limited"))):
                    print(f"[resume] Skipping completed trial: {run_dir.name}", flush=True)
                    return
                print(f"[resume] Continuing quota-paused trial: {run_dir.name}", flush=True)
            elif not resume:
                raise FileExistsError(f"Output directory already exists: {run_dir}")
            else:
                print(f"[resume] Continuing incomplete trial: {run_dir.name}", flush=True)
        else:
            print(f"[run] Starting {run_dir.name}", flush=True)
            run_dir.mkdir(parents=True)

        explore_prob = ga_explore_prob_for_instance(instance, ga_explore_prob) if arm == "ga_map_elites" else None
        cfg = {
            "problem": problem,
            "instance": instance,
            "objective": objective if problem == "ame46_routed" else "cz",
            "arm": arm,
            "seed": seed,
            "worker_backend": worker_backend,
            "worker_model": worker_model,
            "worker_effort": worker_effort,
            "orchestrator_backend": orchestrator_backend,
            "orchestrator_model": orchestrator_model,
            "orchestrator_effort": orchestrator_effort,
            "orchestrator_fallbacks": [ep.label() for ep in parsed_fallbacks],
            "min_codex_weekly_remaining": min_codex_weekly_remaining,
            "ga_explore_prob": explore_prob,
            "ga_seed_pool_size": len(seed_pool or []),
            "ga_reseed_after": ga_reseed_after,
            "ga_min_rel_gain": ga_min_rel_gain,
            "phase1_arm": phase1_arm,
            "team_lead_model": team_lead_model,
            "team_lead_effort": team_lead_effort,
            "team_mate_model": team_mate_model,
            "team_mate_effort": team_mate_effort,
            "team_size": team_size,
            "max_tokens": max_tokens,
            "max_wall_seconds": max_wall_seconds,
            "seed_baseline": seed_meta["primary_cost"] if seed_meta is not None else None,
        }
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        ledger = BudgetLedger(
            run_dir / "ledger" / "usage.jsonl",
            max_tokens=max_tokens,
            max_wall_seconds=max_wall_seconds,
            resume=resume,
            quota_guard=active_guard,
        )
        mock_runner = mock_worker_factory(problem, instance, arm) if mock_worker_factory else None
        worker = CodexWorker(
            ledger=ledger,
            arm=arm,
            backend=worker_backend,
            model=worker_model,
            effort=worker_effort,
            allow_subagents=True,
            codex_binary=codex_binary,
            proxy_wire_api=proxy_wire_api,
            mock_runner=mock_runner,
        )
        orch = OrchestratorClient(
            ledger=ledger,
            arm=arm,
            backend=orchestrator_backend,
            model=orchestrator_model,
            effort=orchestrator_effort,
            cmd_template=orchestrator_cmd,
            fallbacks=parsed_fallbacks,
            wait_on_limit=orchestrator_wait_on_limit,
            default_cooldown_seconds=orchestrator_cooldown_seconds,
            failover_state=failover_state,
            mock_handler=mock_orch_handler,
        )
        if arm == "swarm":
            run_swarm(
                problem=problem,
                spec_dir=spec_dir,
                run_dir=run_dir,
                ledger=ledger,
                worker=worker,
                orchestrator=orch,
                num_workers=workers,
                rounds=rounds,
                session_seconds=session_seconds,
                eval_timeout_seconds=eval_timeout_seconds,
                parallel_workers=worker_parallel,
                seed_dir=seed_dir,
            )
        elif arm == "ga_map_elites":
            run_ga_map_elites(
                problem=problem,
                spec_dir=spec_dir,
                run_dir=run_dir,
                ledger=ledger,
                worker=worker,
                orchestrator=orch,
                num_islands=workers,
                rounds=rounds,
                iterations_per_round=ga_iters,
                session_seconds=session_seconds,
                eval_timeout_seconds=eval_timeout_seconds,
                seed=seed,
                parallel_islands=worker_parallel,
                explore_prob=explore_prob,
                seed_dir=seed_dir,
                seed_pool=seed_pool,
                reseed_after=ga_reseed_after,
                min_rel_gain=ga_min_rel_gain,
            )
        elif arm == "deepmind_conf":
            run_deepmind_conf(
                problem=problem,
                spec_dir=spec_dir,
                run_dir=run_dir,
                ledger=ledger,
                worker=worker,
                orchestrator=orch,
                phases=rounds,
                phase_seconds=session_seconds,
                num_teams=workers,
                parallel_teams=worker_parallel,
                seed_dir=seed_dir,
            )
        elif arm == "claude_team":
            run_claude_team(
                problem=problem,
                spec_dir=spec_dir,
                run_dir=run_dir,
                ledger=ledger,
                seed_dir=seed_dir,
                lead_model=team_lead_model,
                lead_effort=team_lead_effort,
                mate_model=team_mate_model,
                mate_effort=team_mate_effort,
                team_size=team_size,
            )
        else:
            raise ValueError(f"Unsupported pipeline arm: {arm!r}")

        with report_lock:
            build_report(stage_dir)
            build_pipeline_report(out_root)

    # ---------------- Phase 1: Theoretical Synthesis (parallel per state) ----------------
    if phase in ("both", "phase1"):
        phase1_dir.mkdir(parents=True, exist_ok=True)
        p1_jobs: list[tuple[str, Path, Path | None, dict[str, Any] | None]] = []
        for state in states:
            spec_dir = specs_root / spec_bucket("bruzda60", "cz", min_fidelity) / state
            if not (spec_dir / "meta.json").is_file():
                prepare_spec(
                    "bruzda60",
                    spec_dir,
                    instance=state,
                    ame46_targets_npz=ame46_targets if state in AME46_STATES else None,
                    encoding_mode=encoding_mode,
                    min_fidelity=min_fidelity,
                )
            s_dir, s_meta = _resolve_phase1_seed(
                state=state,
                spec_dir=spec_dir,
                dest_dir=phase1_dir / "_seeds" / state,
                blank_start=blank_start,
                seed_from=seed_from,
                baseline_dir=baseline_dir,
            )
            p1_jobs.append((state, spec_dir, s_dir, s_meta))

        with ThreadPoolExecutor(max_workers=max(1, min(state_parallel, len(p1_jobs)))) as pool:
            futs = [
                pool.submit(
                    _run_trial,
                    stage_dir=phase1_dir,
                    problem="bruzda60",
                    instance=state,
                    arm=phase1_arm,
                    spec_dir=spec_dir,
                    seed_dir=s_dir,
                    seed_meta=s_meta,
                    max_tokens=phase1_max_tokens,
                    max_wall_seconds=phase1_max_wall_seconds,
                    rounds=phase1_rounds,
                    workers=phase1_workers,
                )
                for state, spec_dir, s_dir, s_meta in p1_jobs
            ]
            for fut in futs:
                fut.result()

    # ---------------- Phase 2: QPU Routing A/B (GA vs Swarm in parallel) ----------------
    if phase in ("both", "phase2") and (active_guard is None or active_guard.check_can_launch()):
        phase2_dir.mkdir(parents=True, exist_ok=True)
        p2_jobs: list[tuple[str, str, Path, Path | None, dict[str, Any] | None, list[dict] | None]] = []
        # Preserve requested architecture priority order so higher-priority QPUs finish first across all states.
        bucket = spec_bucket("ame46_routed", objective, min_fidelity)
        for arch in resolved_archs:
            for state in states:
                inst = f"{state}@{arch}"
                spec_dir = specs_root / bucket / inst
                if not (spec_dir / "meta.json").is_file():
                    prepare_spec(
                        "ame46_routed",
                        spec_dir,
                        instance=inst,
                        ame46_targets_npz=ame46_targets if state in AME46_STATES else None,
                        encoding_mode=encoding_mode,
                        objective=objective,
                        min_fidelity=min_fidelity,
                    )
                s_dir, s_meta = _resolve_phase2_seed(
                    state=state,
                    arch=arch,
                    spec_dir=spec_dir,
                    dest_dir=phase2_dir / "_seeds" / f"{state}__{arch}",
                    blank_start=blank_start,
                    phase1_dir=phase1_dir,
                    seed_from=seed_from,
                    baseline_dir=baseline_dir,
                )
                job_pool: list[dict] | None = None
                if ga_seed_pool and "ga_map_elites" in routing_arms and s_dir is not None:
                    main_art = json.loads((s_dir / "artifact.json").read_text(encoding="utf-8"))
                    job_pool = build_seed_pool(
                        list(ga_seed_pool),
                        state=state,
                        spec_dir=spec_dir,
                        dest_root=s_dir,
                        exclude_graphs={cz_graph_key(main_art)},
                        max_seeds=ga_pool_size,
                    )
                for arm in routing_arms:
                    p2_jobs.append((inst, arm, spec_dir, s_dir, s_meta, job_pool if arm == "ga_map_elites" else None))

        with ThreadPoolExecutor(max_workers=max(1, min(routing_parallel, len(p2_jobs)))) as pool:
            futs = [
                pool.submit(
                    _run_trial,
                    stage_dir=phase2_dir,
                    problem="ame46_routed",
                    instance=inst,
                    arm=arm,
                    spec_dir=spec_dir,
                    seed_dir=s_dir,
                    seed_meta=s_meta,
                    max_tokens=phase2_max_tokens,
                    max_wall_seconds=phase2_max_wall_seconds,
                    rounds=phase2_rounds,
                    workers=phase2_workers,
                    ga_iters=phase2_ga_iters,
                    seed_pool=trial_pool,
                )
                for inst, arm, spec_dir, s_dir, s_meta, trial_pool in p2_jobs
            ]
            for fut in futs:
                fut.result()

    return build_pipeline_report(out_root)
