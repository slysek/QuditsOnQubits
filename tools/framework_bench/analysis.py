"""Aggregate experiment ledgers into anytime curves, attribution breakdowns, and Markdown reports."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def anytime_curve(submissions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a monotonic best-so-far anytime curve over accepted submissions."""
    curve: list[dict[str, Any]] = []
    best_cost = math.inf
    best_sec = math.inf
    for row in submissions:
        if row.get("status") != "accepted" or row.get("primary_cost") is None:
            continue
        cost = float(row["primary_cost"])
        sec = float(row.get("secondary_cost") or 0.0)
        if (cost, sec) < (best_cost, best_sec):
            best_cost, best_sec = cost, sec
            curve.append({
                "cumulative_tokens": int(row.get("cumulative_tokens", 0)),
                "wall_seconds": float(row.get("wall_seconds", 0.0)),
                "primary_cost": cost,
                "secondary_cost": sec,
                "actor": row.get("actor", ""),
                "origin": row.get("origin", "within-team"),
            })
    return curve


def best_at_token_budget(curve: list[dict[str, Any]], token_limit: int) -> tuple[float | None, float | None]:
    """Return the best (primary_cost, secondary_cost) achieved at or below token_limit."""
    best: tuple[float, float] | None = None
    for pt in curve:
        if int(pt.get("cumulative_tokens", 0)) <= token_limit:
            best = (float(pt["primary_cost"]), float(pt.get("secondary_cost") or 0.0))
    return best if best is not None else (None, None)


def anytime_auc(curve: list[dict[str, Any]], max_tokens: int) -> float | None:
    """Compute token-weighted average best cost over [first_accept, max_tokens] (lower is better)."""
    if not curve or max_tokens <= 0:
        return None
    area = 0.0
    for idx, point in enumerate(curve):
        start_tok = min(max_tokens, point["cumulative_tokens"])
        end_tok = min(max_tokens, curve[idx + 1]["cumulative_tokens"]) if idx + 1 < len(curve) else max_tokens
        if end_tok > start_tok:
            area += point["primary_cost"] * (end_tok - start_tok)
    span = max_tokens - min(max_tokens, curve[0]["cumulative_tokens"])
    return round(area / span, 6) if span > 0 else round(curve[-1]["primary_cost"], 6)


def attribution_share(lineage: list[dict[str, Any]]) -> dict[str, float]:
    """Compute fraction of logarithmic cost reduction per origin channel (arXiv:2611.09822 Fig. 5b)."""
    totals: dict[str, float] = defaultdict(float)
    for row in lineage:
        gain = float(row.get("log_reduction") or 0.0)
        if gain > 0:
            totals[str(row.get("origin") or "within-team")] += gain
    grand = sum(totals.values())
    if grand <= 0:
        return {}
    return {k: round(v / grand, 4) for k, v in sorted(totals.items())}


def summarize_run(run_dir: Path) -> dict[str, Any] | None:
    """Summarize one completed run directory."""
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        return None
    if not (run_dir / "ledger").is_dir():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    subs = _read_jsonl(run_dir / "ledger" / "submissions.jsonl")
    usage = _read_jsonl(run_dir / "ledger" / "usage.jsonl")
    lineage = _read_jsonl(run_dir / "wiki" / "lineage.jsonl")
    archive_path = run_dir / "archive_summary.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8")) if archive_path.is_file() else None

    curve = anytime_curve(subs)
    accepted = [s for s in subs if s.get("status") == "accepted"]
    hashes = [s.get("artifact_sha256") for s in subs if s.get("artifact_sha256")]
    unique_hashes = len(set(hashes))
    worker_tokens = sum(int(u.get("total_tokens", 0)) for u in usage if u.get("role") in ("worker", "team"))
    orch_tokens = sum(int(u.get("total_tokens", 0)) for u in usage if u.get("role") == "orchestrator")
    subagent_spawns = sum(int(u.get("subagent_spawns", 0)) for u in usage)
    max_tokens = int(cfg.get("max_tokens", 1))

    best_cut_primary, best_cut_secondary = best_at_token_budget(curve, max_tokens)
    return {
        "run_dir": str(run_dir),
        "problem": cfg["problem"],
        "instance": cfg["instance"],
        "objective": cfg.get("objective", "cz"),
        "arm": cfg["arm"],
        "seed": cfg["seed"],
        "best_primary": curve[-1]["primary_cost"] if curve else None,
        "best_secondary": curve[-1]["secondary_cost"] if curve else None,
        "best_at_max_tokens": best_cut_primary,
        "best_secondary_at_max_tokens": best_cut_secondary,
        "anytime_auc": anytime_auc(curve, max_tokens),
        "tokens_to_first_valid": curve[0]["cumulative_tokens"] if curve else None,
        "total_tokens": worker_tokens + orch_tokens,
        "worker_tokens": worker_tokens,
        "orchestrator_tokens": orch_tokens,
        "subagent_spawns": subagent_spawns,
        "submissions_total": len(subs),
        "submissions_accepted": len(accepted),
        "acceptance_rate": round(len(accepted) / max(1, len(subs)), 4),
        "duplicate_ratio": round(1.0 - unique_hashes / max(1, len(hashes)), 4) if hashes else 0.0,
        "map_elites_coverage": archive.get("coverage_ratio") if archive else None,
        "attribution": attribution_share(lineage),
        "curve": curve,
    }


def build_report(experiment_root: Path) -> tuple[dict[str, Any], str]:
    """Scan experiment_root, aggregate across seeds, and render JSON plus Markdown reports."""
    experiment_root = Path(experiment_root)
    runs = []
    for cfg in sorted(experiment_root.rglob("config.json")):
        rec = summarize_run(cfg.parent)
        if rec is not None:
            runs.append(rec)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        grouped[(r["problem"], r["instance"], r["arm"])].append(r)

    summary_rows = []
    for (problem, instance, arm), items in sorted(grouped.items()):
        costs = [i["best_primary"] for i in items if i["best_primary"] is not None]
        aucs = [i["anytime_auc"] for i in items if i["anytime_auc"] is not None]
        row = {
            "problem": problem,
            "instance": instance,
            "arm": arm,
            "seeds": len(items),
            "valid_runs": len(costs),
            "best_cost": min(costs) if costs else None,
            "median_cost": round(statistics.median(costs), 6) if costs else None,
            "median_auc": round(statistics.median(aucs), 6) if aucs else None,
            "avg_tokens": round(statistics.mean(i["total_tokens"] for i in items), 1),
            "avg_subagent_spawns": round(statistics.mean(i["subagent_spawns"] for i in items), 2),
            "avg_acceptance_rate": round(statistics.mean(i["acceptance_rate"] for i in items), 4),
        }
        summary_rows.append(row)

    lines = [
        "# Framework Benchmark Report\n",
        "| Problem | Instance | Arm | Seeds (valid) | Best cost | Median cost | Median AUC | Avg tokens | Avg subagents | Accept rate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['problem']} | {r['instance']} | {r['arm']} | {r['seeds']} ({r['valid_runs']}) | "
            f"{r['best_cost']} | {r['median_cost']} | {r['median_auc']} | {r['avg_tokens']} | "
            f"{r['avg_subagent_spawns']} | {r['avg_acceptance_rate']} |"
        )
    markdown = "\n".join(lines) + "\n"
    payload = {"summary": summary_rows, "runs": runs}
    (experiment_root / "report.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (experiment_root / "report.md").write_text(markdown, encoding="utf-8")
    return payload, markdown
