"""CLI entry point for the clean-room framework benchmark pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from . import (
    DEFAULT_ORCHESTRATOR_EFFORT,
    DEFAULT_ORCHESTRATOR_MODEL,
    DEFAULT_WORKER_EFFORT,
    DEFAULT_WORKER_MODEL,
)
from .ame46_pipeline import (
    DEFAULT_BASELINE_DIR,
    DEFAULT_MIN_CODEX_WEEKLY_REMAINING,
    DEFAULT_PIPELINE_ARCHS,
    DEFAULT_PIPELINE_ORCH_BACKEND,
    DEFAULT_PIPELINE_ORCH_EFFORT,
    DEFAULT_PIPELINE_ORCH_FALLBACK,
    DEFAULT_PIPELINE_ORCH_MODEL,
    DEFAULT_PIPELINE_STATES,
    DEFAULT_PIPELINE_WORKER_EFFORT,
    DEFAULT_PIPELINE_WORKER_MODEL,
    DEFAULT_ROUTING_ARMS,
    SUPPORTED_PHASE1_ARMS,
    SUPPORTED_ROUTING_ARMS,
    build_pipeline_report,
    run_ame46_pipeline,
)
from .analysis import build_report
from .arm_deepmind import run_deepmind_conf
from .arm_claude_team import run_claude_team
from .arm_ga import DEFAULT_ISLANDS, ga_explore_prob_for_instance, run_ga_map_elites
from .arm_solo import run_solo
from .arm_swarm import run_swarm
from .llm import (
    BudgetLedger,
    CodexWorker,
    OrchestratorClient,
    check_antigravity_proxy,
    discover_codex_auth_files,
    make_codex_quota_guard,
    read_codex_weekly_status,
)
from .problems import AME46_STATES, ROUTED_OBJECTIVES, prepare_spec, spec_bucket, verify_artifact

MIN_FIDELITY_HELP = (
    "State problems only: accept any state with F >= this value (0 < value < 1) instead of the exact 1e-10 rule. "
    "Frozen in spec/meta.json, so every arm's verifier applies it."
)
from .sandbox import prepare_seed_dir

GA_EXPLORE_HELP = (
    "Set the base probability for each choice of an alternative GA parent or strategy. "
    "By default, only Bruzda60 uses adaptive exploration. Its base probability is 0.5."
)

DEFAULT_TARGETS_NPZ = Path("artifacts/evolution/ame46/targets.npz")
DEFAULT_SPECS_ROOT = Path("artifacts/framework_bench/specs")
DEFAULT_INSTANCES = {
    "bruzda60": "Bruzda60",
    "ame46_routed": "Bruzda60@ibm_heron_r3",
    "ame46_bellu": "Casas36",
    "qrom": "pair12-b32-wide",
    "croute": "cr64-grid8",
}


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check local isolation tools, Codex/Claude CLIs, AME(4,6) tensors, quota, and CLIProxy."""
    extra = [args.worker_model] if args.worker_model else None
    proxy = check_antigravity_proxy(args.orchestrator_model, extra_models=extra)
    codex_quota = read_codex_weekly_status(discover_codex_auth_files(args.codex_auth_file))
    report = {
        "bwrap": shutil.which("bwrap") is not None,
        "codex": shutil.which(args.codex_binary) is not None,
        "claude_cli": shutil.which("claude") is not None,
        "python": sys.executable,
        "ame46_targets_present": args.ame46_targets.is_file(),
        "ame46_baselines_present": args.baseline_dir.is_dir(),
        "antigravity_cliproxy": proxy,
        "codex_weekly_quota": codex_quota,
    }
    print(json.dumps(report, indent=2))
    if not proxy["ok"]:
        print(
            "\nTo connect Antigravity / Codex models through CLIProxy:\n"
            "  1. ~/cliproxyapi/cli-proxy-api -antigravity-login\n"
            "  2. ~/cliproxyapi/start-proxy.sh\n",
            file=sys.stderr,
        )
    return 0 if (report["bwrap"] and report["codex"]) else 1


def cmd_prepare_specs(args: argparse.Namespace) -> int:
    """Materialize clean-room frozen specs with zero private circuits or baselines."""
    root = args.specs_dir.resolve()
    created = {}
    targets = [
        ("bruzda60", "two_qutrit"),
        ("qrom", "gray2-a1"),
        ("qrom", args.qrom_instance),
        ("croute", "cr-path3"),
        ("croute", args.croute_instance),
    ]
    if args.ame46_targets.is_file():
        for state in reversed(AME46_STATES):
            targets.insert(0, ("bruzda60", state))
    for problem, instance in targets:
        dest = root / problem / instance
        needs_targets = problem in ("bruzda60", "ame46_routed", "ame46_bellu") and instance.split("@", 1)[0] in AME46_STATES
        meta = prepare_spec(
            problem,
            dest,
            instance=instance,
            ame46_targets_npz=args.ame46_targets if needs_targets else None,
            encoding_mode=args.encoding_mode,
        )
        created[f"{problem}/{instance}"] = meta
    print(json.dumps(created, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    res = verify_artifact(args.problem, args.artifact, args.spec_dir, qarena_dir=args.qarena_dir)
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.status == "accepted" else 1


def cmd_run(args: argparse.Namespace) -> int:
    """Run one or more (problem, arm, seed) clean-room benchmark trials."""
    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    specs_root = args.specs_dir.resolve()
    guard = make_codex_quota_guard(args.worker_backend, args.min_codex_weekly_remaining)

    for problem in args.problem:
        instance = args.instance or DEFAULT_INSTANCES[problem]
        explore_prob = ga_explore_prob_for_instance(instance, args.ga_explore_prob)
        objective = args.objective if problem == "ame46_routed" else "cz"
        spec_dir = specs_root / spec_bucket(problem, objective, args.min_fidelity) / instance
        if not (spec_dir / "meta.json").is_file():
            needs_targets = problem in ("bruzda60", "ame46_routed", "ame46_bellu") and instance.split("@", 1)[0] in AME46_STATES
            prepare_spec(
                problem,
                spec_dir,
                instance=instance,
                ame46_targets_npz=args.ame46_targets if needs_targets else None,
                encoding_mode=args.encoding_mode,
                objective=objective,
                min_fidelity=args.min_fidelity,
            )
        seed_dir: Path | None = None
        seed_meta: dict | None = None
        if args.seed_from is not None:
            seed_dir = out_root / "_seeds" / f"{problem}_{instance.replace('@', '__')}"
            seed_meta = prepare_seed_dir(
                args.seed_from,
                problem=problem,
                instance=instance,
                spec_dir=spec_dir,
                dest_dir=seed_dir,
                qarena_dir=args.qarena_dir,
            )
            print(
                f"[seed] {problem}/{instance}: baseline primary={seed_meta['primary_cost']} "
                f"(secondary={seed_meta['secondary_cost']}) from {seed_meta['source_trial']}",
                flush=True,
            )
        for arm in args.arm:
            for seed in (args.seed or [0]):
                run_dir = out_root / f"{problem}_{instance.replace('@', '__')}_{arm}_s{seed}"
                if run_dir.exists():
                    if args.resume and (run_dir / "summary.json").is_file():
                        previous = json.loads((run_dir / "summary.json").read_text())
                        if not (previous.get("rate_limited") or previous.get("stopped_by_quota")):
                            print(f"[resume] Skipping completed trial: {run_dir.name}", flush=True)
                            continue
                    if args.resume:
                        print(f"[resume] Continuing incomplete trial in place: {run_dir.name}", flush=True)
                    else:
                        raise FileExistsError(f"Output directory already exists: {run_dir}")
                else:
                    print(f"[run] Starting {run_dir.name}", flush=True)
                    run_dir.mkdir(parents=True)
                cfg = {
                    "problem": problem,
                    "instance": instance,
                    "objective": objective,
                    "min_fidelity": args.min_fidelity,
                    "arm": arm,
                    "seed": seed,
                    "worker_model": args.worker_model,
                    "worker_effort": args.worker_effort,
                    "orchestrator_model": args.orchestrator_model,
                    "orchestrator_effort": args.orchestrator_effort,
                    "team_lead_model": args.team_lead_model,
                    "team_lead_effort": args.team_lead_effort,
                    "team_mate_model": args.team_mate_model,
                    "team_mate_effort": args.team_mate_effort,
                    "team_size": args.team_size,
                    "max_tokens": args.max_tokens,
                    "max_wall_seconds": args.max_wall_seconds,
                    "ga_patience": args.ga_patience,
                    "seed_from": str(args.seed_from.resolve()) if args.seed_from is not None else None,
                    "seed_baseline": seed_meta["primary_cost"] if seed_meta is not None else None,
                }
                (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

                ledger = BudgetLedger(
                    run_dir / "ledger" / "usage.jsonl",
                    max_tokens=args.max_tokens,
                    max_wall_seconds=args.max_wall_seconds,
                    resume=args.resume,
                    quota_guard=guard,
                )
                worker = CodexWorker(
                    ledger=ledger,
                    arm=arm,
                    backend=args.worker_backend,
                    model=args.worker_model,
                    effort=args.worker_effort,
                    allow_subagents=True,
                    codex_binary=args.codex_binary,
                    proxy_wire_api=args.proxy_wire_api,
                )
                orch = OrchestratorClient(
                    ledger=ledger,
                    arm=arm,
                    backend=args.orchestrator_backend,
                    model=args.orchestrator_model,
                    effort=args.orchestrator_effort,
                    cmd_template=args.orchestrator_cmd,
                )
                if arm == "solo":
                    run_solo(
                        problem=problem, spec_dir=spec_dir, run_dir=run_dir, ledger=ledger,
                        worker=worker, orchestrator=orch, use_orchestrator=args.solo_orchestrator,
                        slice_seconds=args.session_seconds, max_slices=args.solo_slices,
                        seed_dir=seed_dir, qarena_dir=args.qarena_dir,
                    )
                elif arm == "ga_map_elites":
                    run_ga_map_elites(
                        problem=problem, spec_dir=spec_dir, run_dir=run_dir, ledger=ledger,
                        worker=worker, orchestrator=orch, rounds=args.ga_rounds,
                        iterations_per_round=args.ga_iters, session_seconds=args.session_seconds,
                        num_islands=args.ga_islands,
                        seed=seed, parallel_islands=args.parallel, explore_prob=explore_prob,
                        seed_dir=seed_dir, qarena_dir=args.qarena_dir, patience=args.ga_patience,
                    )
                elif arm == "deepmind_conf":
                    run_deepmind_conf(
                        problem=problem, spec_dir=spec_dir, run_dir=run_dir, ledger=ledger,
                        worker=worker, orchestrator=orch, phases=args.conf_phases,
                        phase_seconds=args.session_seconds, homogeneous_teams=args.homogeneous_teams,
                        parallel_teams=args.parallel, seed_dir=seed_dir, qarena_dir=args.qarena_dir,
                    )
                elif arm == "swarm":
                    run_swarm(
                        problem=problem, spec_dir=spec_dir, run_dir=run_dir, ledger=ledger,
                        worker=worker, orchestrator=orch, num_workers=args.swarm_workers,
                        rounds=args.swarm_rounds, session_seconds=args.session_seconds,
                        parallel_workers=args.parallel, seed_dir=seed_dir, qarena_dir=args.qarena_dir,
                    )
                elif arm == "claude_team":
                    run_claude_team(
                        problem=problem, spec_dir=spec_dir, run_dir=run_dir, ledger=ledger,
                        seed_dir=seed_dir, qarena_dir=args.qarena_dir,
                        lead_model=args.team_lead_model, lead_effort=args.team_lead_effort,
                        mate_model=args.team_mate_model, mate_effort=args.team_mate_effort,
                        team_size=args.team_size,
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")
                # Refresh report.md and report.json incrementally after each finished trial.
                build_report(out_root)

    _, md = build_report(out_root)
    print(md)
    return 0


def cmd_ame46_pipeline(args: argparse.Namespace) -> int:
    """Run the two-stage parallel AME(4,6) pipeline: Phase 1 Swarm -> Phase 2 GA vs Swarm A/B."""
    _, md = run_ame46_pipeline(
        output_dir=args.output,
        specs_dir=args.specs_dir,
        ame46_targets=args.ame46_targets,
        states=args.state or list(DEFAULT_PIPELINE_STATES),
        architectures=args.arch or list(DEFAULT_PIPELINE_ARCHS),
        routing_arms=args.routing_arm or list(DEFAULT_ROUTING_ARMS),
        objective=args.objective,
        min_fidelity=args.min_fidelity,
        phase=args.phase,
        phase1_source=args.phase1_dir,
        encoding_mode=args.encoding_mode,
        seed=args.seed,
        blank_start=args.blank_start,
        seed_from=args.seed_from,
        baseline_dir=args.baseline_dir,
        worker_backend=args.worker_backend,
        worker_model=args.worker_model,
        worker_effort=args.worker_effort,
        proxy_wire_api=args.proxy_wire_api,
        codex_binary=args.codex_binary,
        orchestrator_backend=args.orchestrator_backend,
        orchestrator_model=args.orchestrator_model,
        orchestrator_effort=args.orchestrator_effort,
        orchestrator_cmd=args.orchestrator_cmd,
        orchestrator_fallbacks=args.orchestrator_fallback if args.orchestrator_fallback is not None else [DEFAULT_PIPELINE_ORCH_FALLBACK],
        orchestrator_wait_on_limit=not args.no_wait_on_limit,
        orchestrator_cooldown_seconds=args.orchestrator_cooldown_seconds,
        min_codex_weekly_remaining=args.min_codex_weekly_remaining,
        codex_auth_file=args.codex_auth_file,
        phase1_max_tokens=args.phase1_max_tokens,
        phase1_max_wall_seconds=args.phase1_max_wall_seconds,
        phase1_rounds=args.phase1_rounds,
        phase1_workers=args.phase1_workers,
        phase2_max_tokens=args.phase2_max_tokens,
        phase2_max_wall_seconds=args.phase2_max_wall_seconds,
        phase2_rounds=args.phase2_rounds,
        phase2_ga_iters=args.phase2_ga_iters,
        phase2_workers=args.phase2_workers,
        ga_explore_prob=args.ga_explore_prob,
        ga_seed_pool=args.ga_seed_pool,
        ga_pool_size=args.ga_pool_size,
        ga_reseed_after=args.ga_reseed_after,
        ga_min_rel_gain=args.ga_min_rel_gain,
        ga_patience=args.ga_patience,
        session_seconds=args.session_seconds,
        eval_timeout_seconds=args.eval_timeout_seconds,
        state_parallel=args.state_parallel,
        routing_parallel=args.routing_parallel,
        worker_parallel=args.worker_parallel,
        phase1_arm=args.phase1_arm,
        team_lead_model=args.team_lead_model,
        team_lead_effort=args.team_lead_effort,
        team_mate_model=args.team_mate_model,
        team_mate_effort=args.team_mate_effort,
        team_size=args.team_size,
        resume=args.resume,
    )
    print(md)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    exp = Path(args.experiment_dir)
    if (exp / "phase1_theory").is_dir() or (exp / "phase2_routing").is_dir():
        _, md = build_pipeline_report(exp)
        print(md)
        return 0
    _, md = build_report(exp)
    print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean-room benchmark pipeline for quantum agent frameworks.")
    sub = parser.add_subparsers(dest="command", required=True)

    doc = sub.add_parser("doctor", help="Check sandbox, Codex, targets, and CLIProxy readiness.")
    doc.add_argument("--codex-binary", default="codex")
    doc.add_argument("--orchestrator-model", default=DEFAULT_ORCHESTRATOR_MODEL)
    doc.add_argument("--worker-model", default=DEFAULT_PIPELINE_WORKER_MODEL)
    doc.add_argument("--ame46-targets", type=Path, default=DEFAULT_TARGETS_NPZ)
    doc.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    doc.add_argument("--codex-auth-file", type=Path)
    doc.set_defaults(func=cmd_doctor)

    prep = sub.add_parser("prepare-specs", help="Materialize clean-room frozen specifications.")
    prep.add_argument("--specs-dir", type=Path, default=DEFAULT_SPECS_ROOT)
    prep.add_argument("--ame46-targets", type=Path, default=DEFAULT_TARGETS_NPZ)
    prep.add_argument("--qrom-instance", default="pair12-b32-wide")
    prep.add_argument("--croute-instance", default="cr64-grid8")
    prep.add_argument("--encoding-mode", choices=("free", "canonical"), default="free")
    prep.set_defaults(func=cmd_prepare_specs)

    ver = sub.add_parser("verify", help="Verify one artifact against a frozen specification.")
    ver.add_argument("--problem", choices=("bruzda60", "ame46_routed", "ame46_bellu", "qrom", "croute"), required=True)
    ver.add_argument("--spec-dir", type=Path, required=True)
    ver.add_argument("--artifact", type=Path, required=True)
    ver.add_argument("--qarena-dir", type=Path)
    ver.set_defaults(func=cmd_verify)

    run = sub.add_parser("run", help="Run clean-room benchmark trials.")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--specs-dir", type=Path, default=DEFAULT_SPECS_ROOT)
    run.add_argument("--problem", choices=("bruzda60", "ame46_routed", "ame46_bellu", "qrom", "croute"), action="append", required=True)
    run.add_argument("--instance", help="Override default instance for the selected problem.")
    run.add_argument("--arm", choices=("solo", "ga_map_elites", "deepmind_conf", "swarm", "claude_team"), action="append", required=True)
    run.add_argument("--seed", type=int, action="append", default=None)
    run.add_argument("--ame46-targets", type=Path, default=DEFAULT_TARGETS_NPZ)
    run.add_argument("--encoding-mode", choices=("free", "canonical"), default="free")
    run.add_argument("--objective", choices=ROUTED_OBJECTIVES, default="cz", help="Set the routed objective: cz (minimize CZ count) or succ (maximize routed_success_estimate).")
    run.add_argument("--min-fidelity", type=float, default=None, help=MIN_FIDELITY_HELP)
    run.add_argument("--qarena-dir", type=Path, help="Optional QArena verifier bundle directory.")
    run.add_argument("--worker-backend", choices=("codex", "codex_cliproxy", "mock"), default="codex")
    run.add_argument("--worker-model", default=DEFAULT_WORKER_MODEL)
    run.add_argument("--worker-effort", default=DEFAULT_WORKER_EFFORT)
    run.add_argument("--proxy-wire-api", choices=("responses", "chat"), default="responses")
    run.add_argument("--codex-binary", default="codex")
    run.add_argument("--orchestrator-backend", choices=("cliproxy", "claude_cli", "cmd", "mock"), default="cliproxy")
    run.add_argument("--orchestrator-model", default=DEFAULT_ORCHESTRATOR_MODEL)
    run.add_argument("--orchestrator-effort", default=DEFAULT_ORCHESTRATOR_EFFORT)
    run.add_argument("--orchestrator-cmd", help="Command template when --orchestrator-backend cmd is used.")
    run.add_argument("--max-tokens", type=int, default=40_000_000)
    run.add_argument("--max-wall-seconds", type=float, default=14_400.0)
    run.add_argument("--session-seconds", type=float, default=1200.0)
    run.add_argument("--solo-slices", type=int, default=16)
    run.add_argument("--solo-orchestrator", action="store_true")
    run.add_argument("--ga-rounds", type=int, default=4)
    run.add_argument("--ga-iters", type=int, default=3)
    run.add_argument("--ga-islands", type=int, default=DEFAULT_ISLANDS, help="Number of GA islands (one worker session per island and iteration).")
    run.add_argument("--ga-patience", type=int, default=5, help="End a GA trial after this many rounds without a cost improvement (0 disables).")
    run.add_argument(
        "--ga-explore-prob",
        type=float,
        help=GA_EXPLORE_HELP,
    )
    run.add_argument("--conf-phases", type=int, default=4)
    run.add_argument("--swarm-rounds", type=int, default=3)
    run.add_argument("--swarm-workers", type=int, default=4)
    run.add_argument("--homogeneous-teams", action="store_true")
    run.add_argument("--parallel", type=int, default=4, help="Max concurrent worker teams, islands, or swarm sub-agents.")
    run.add_argument("--seed-from", type=Path, help="Previous experiment or trial directory providing verified warm-start baselines.")
    run.add_argument("--resume", action="store_true", help="Skip trials with summary.json and continue incomplete trials in place.")
    run.add_argument(
        "--min-codex-weekly-remaining",
        type=float,
        default=0.0,
        help="Stop launching new Codex workers once weekly remaining quota reaches this percent (default: 0 disables; the short-window wait stays on).",
    )
    run.add_argument("--team-lead-model", default="claude-opus-5-5", help="Claude team lead model (claude_team arm).")
    run.add_argument("--team-lead-effort", default="xhigh")
    run.add_argument("--team-mate-model", default="claude-opus-5-5")
    run.add_argument("--team-mate-effort", default="high")
    run.add_argument("--team-size", type=int, default=4, help="Teammates spawned by the claude_team lead.")
    run.set_defaults(func=cmd_run)

    pipe = sub.add_parser(
        "ame46-pipeline",
        help="Run parallel AME(4,6) Phase 1 (Swarm theory) -> Phase 2 (GA vs Swarm QPU routing A/B) via CLIProxy.",
    )
    pipe.add_argument("--output", type=Path, required=True)
    pipe.add_argument("--specs-dir", type=Path, default=DEFAULT_SPECS_ROOT)
    pipe.add_argument("--ame46-targets", type=Path, default=DEFAULT_TARGETS_NPZ)
    pipe.add_argument("--state", action="append", help="AME(4,6) state(s); default: Bruzda60, HZ96, Casas36.")
    pipe.add_argument("--arch", action="append", help="QPU architecture(s) or group (all, ibm, iqm); default: ibm_heron_r3, iqm_emerald.")
    pipe.add_argument("--routing-arm", choices=SUPPORTED_ROUTING_ARMS, action="append", help="Select Phase 2 routing arms (default: ga_map_elites, swarm). Supports ga_map_elites, swarm, deepmind_conf, and claude_team.")
    pipe.add_argument("--objective", choices=ROUTED_OBJECTIVES, default="cz", help="Set the Phase 2 objective: cz (minimize CZ count) or succ (maximize routed_success_estimate).")
    pipe.add_argument("--min-fidelity", type=float, default=None, help=MIN_FIDELITY_HELP)
    pipe.add_argument("--phase", choices=("both", "phase1", "phase2"), default="both")
    pipe.add_argument("--phase1-dir", type=Path, help="Existing Phase 1 output directory when running --phase phase2.")
    pipe.add_argument("--encoding-mode", choices=("free", "canonical"), default="free")
    pipe.add_argument("--seed", type=int, default=0)
    pipe.add_argument("--blank-start", action="store_true", help="Start without imported baselines or previous seeds.")
    pipe.add_argument("--seed-from", type=Path, help="Optional previous framework_bench run directory for warm-start.")
    pipe.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    pipe.add_argument("--worker-backend", choices=("codex_cliproxy", "codex", "mock"), default="codex_cliproxy")
    pipe.add_argument("--worker-model", default=DEFAULT_PIPELINE_WORKER_MODEL)
    pipe.add_argument("--worker-effort", default=DEFAULT_PIPELINE_WORKER_EFFORT)
    pipe.add_argument("--proxy-wire-api", choices=("responses", "chat"), default="responses")
    pipe.add_argument("--codex-binary", default="codex")
    pipe.add_argument("--orchestrator-backend", choices=("cliproxy", "claude_cli", "cmd", "mock"), default=DEFAULT_PIPELINE_ORCH_BACKEND)
    pipe.add_argument("--orchestrator-model", default=DEFAULT_PIPELINE_ORCH_MODEL)
    pipe.add_argument("--orchestrator-effort", default=DEFAULT_PIPELINE_ORCH_EFFORT)
    pipe.add_argument("--orchestrator-cmd")
    pipe.add_argument(
        "--orchestrator-fallback",
        action="append",
        help=(
            f"Fallback orchestrator endpoint '<backend>:<model>:<effort>' for ping-pong failover "
            f"(default: {DEFAULT_PIPELINE_ORCH_FALLBACK}; pass 'none' to disable)."
        ),
    )
    pipe.add_argument("--orchestrator-cooldown-seconds", type=float, default=300.0)
    pipe.add_argument("--no-wait-on-limit", action="store_true", help="Fail instead of sleeping when all orchestrators are rate-limited.")
    pipe.add_argument(
        "--min-codex-weekly-remaining",
        type=float,
        default=DEFAULT_MIN_CODEX_WEEKLY_REMAINING,
        help="Stop launching new Codex workers once weekly remaining quota reaches this percent (default: 20.0; 0 disables).",
    )
    pipe.add_argument("--codex-auth-file", type=Path, help="Optional explicit Codex auth JSON file for weekly quota polling.")
    pipe.add_argument("--phase1-max-tokens", type=int, default=40_000_000)
    pipe.add_argument("--phase1-max-wall-seconds", type=float, default=14_400.0)
    pipe.add_argument("--phase1-rounds", type=int, default=3)
    pipe.add_argument("--phase1-workers", type=int, default=4)
    pipe.add_argument("--phase1-arm", choices=SUPPORTED_PHASE1_ARMS, default="swarm", help="Arm used for Phase 1 (all-to-all).")
    pipe.add_argument("--team-lead-model", default="claude-opus-5-5", help="Claude team lead model (claude_team arm).")
    pipe.add_argument("--team-lead-effort", default="xhigh")
    pipe.add_argument("--team-mate-model", default="claude-opus-5-5")
    pipe.add_argument("--team-mate-effort", default="high")
    pipe.add_argument("--team-size", type=int, default=4, help="Teammates spawned by the claude_team lead.")

    pipe.add_argument("--phase2-max-tokens", type=int, default=40_000_000)
    pipe.add_argument("--phase2-max-wall-seconds", type=float, default=14_400.0)
    pipe.add_argument("--phase2-rounds", type=int, default=3)
    pipe.add_argument("--phase2-ga-iters", type=int, default=1)
    pipe.add_argument("--phase2-workers", type=int, default=4)
    pipe.add_argument(
        "--ga-explore-prob",
        type=float,
        help=GA_EXPLORE_HELP,
    )
    pipe.add_argument("--ga-seed-pool", type=Path, action="append", help="Run directory to harvest alternative-CZ-graph seeds from for GA islands (repeatable).")
    pipe.add_argument("--ga-pool-size", type=int, default=16, help="Maximum number of seed-pool circuits to keep per state and architecture.")
    pipe.add_argument("--ga-reseed-after", type=int, default=0, help="Reseed a plateaued GA island from the pool after this many stagnant rounds (0 disables).")
    pipe.add_argument("--ga-min-rel-gain", type=float, default=0.0, help="Minimum relative primary-cost gain that counts as GA island progress (0 keeps score-based logic).")
    pipe.add_argument("--ga-patience", type=int, default=5, help="End a GA trial after this many rounds without a cost improvement (0 disables).")
    pipe.add_argument("--session-seconds", type=float, default=1200.0)
    pipe.add_argument("--eval-timeout-seconds", type=float, default=240.0)
    pipe.add_argument("--state-parallel", type=int, default=3, help="Concurrent Phase 1 state coordinators.")
    pipe.add_argument("--routing-parallel", type=int, default=2, help="Concurrent Phase 2 (state@arch, arm) jobs (2 runs GA & Swarm side by side).")
    pipe.add_argument("--worker-parallel", type=int, default=2, help="Concurrent sub-agents/islands per job.")
    pipe.add_argument("--resume", action="store_true")
    pipe.set_defaults(func=cmd_ame46_pipeline)

    rep = sub.add_parser("report", help="Generate Markdown and JSON reports for an experiment directory.")
    rep.add_argument("experiment_dir", type=Path)
    rep.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
