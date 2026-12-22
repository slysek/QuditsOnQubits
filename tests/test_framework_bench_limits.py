"""Check how the benchmark harness handles API limits of Codex sessions. No sleep and no network."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qudits_on_qubits.evolution.codex_quota import backoff_delay, is_quota_error
from tools.framework_bench.__main__ import main as bench_main
from tools.framework_bench.arm_swarm import _parse_tasks, run_swarm
from tools.framework_bench.llm import (
    BudgetLedger,
    CodexQuotaGuard,
    CodexWorker,
    OrchestratorClient,
    WorkerResult,
    make_codex_quota_guard,
    parse_codex_jsonl,
)
from tools.framework_bench.problems import prepare_spec

TRANSIENT = {"type": "error", "message": "Reconnecting... 2/5 (exceeded retry limit, last status: 429 Too Many Requests)"}
CONCURRENT = (
    "unexpected status 503 Service Unavailable: auth_unavailable: no auth available (providers=codex): "
    '{"error":"Too many concurrent requests"}'
)


def _events(tmp_path: Path, *events: dict) -> Path:
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return path


def _failed(message: str) -> dict:
    return {"type": "turn.failed", "error": {"message": message}}


@pytest.mark.parametrize("message", [
    CONCURRENT,
    "exceeded retry limit, last status: 429 Too Many Requests",
    "Selected model is at capacity. Please try a different model.",
    "You've hit your usage limit",
])
def test_failed_turn_with_quota_text_is_rate_limited(tmp_path, message):
    path = _events(tmp_path, {"type": "error", "message": message}, _failed(message))
    assert parse_codex_jsonl(path)["rate_limited"] is True


def test_transient_error_event_alone_is_not_rate_limited(tmp_path):
    assert parse_codex_jsonl(_events(tmp_path, TRANSIENT))["rate_limited"] is False


def test_failed_turn_with_other_text_is_not_rate_limited(tmp_path):
    assert parse_codex_jsonl(_events(tmp_path, _failed("sandbox crashed")))["rate_limited"] is False


def test_matcher_and_backoff_schedule():
    assert is_quota_error("You've hit your usage limit")
    assert is_quota_error("x", 429) and not is_quota_error("syntax error", 400)
    assert [backoff_delay(i) for i in range(7)] == [60, 120, 240, 480, 600, 600, 600]


def _worker(tmp_path, outcomes, *, max_wall=3600.0, guard=None):
    """Mock worker: each call returns the next result of outcomes (True means rate limited)."""
    ledger = BudgetLedger(tmp_path / "usage.jsonl", max_tokens=10**9, max_wall_seconds=max_wall, quota_guard=guard)
    calls, sleeps = [], []

    def runner(_work, _spec, actor, _prompt):
        limited = outcomes[min(len(calls), len(outcomes) - 1)]
        calls.append(actor)
        return WorkerResult(actor, 1 if limited else 0, False, limited, 0.1, input_tokens=5, output_tokens=5)

    worker = CodexWorker(ledger=ledger, arm="solo", backend="mock", mock_runner=runner, sleep_fn=sleeps.append)
    return worker, ledger, calls, sleeps


def _session(worker, tmp_path):
    return worker.run_session(actor="a", prompt="p", work_dir=tmp_path, spec_dir=tmp_path,
                              helper_dir=tmp_path, log_dir=tmp_path / "log")


def test_rate_limited_session_runs_again_and_each_attempt_has_a_row(tmp_path):
    worker, ledger, calls, sleeps = _worker(tmp_path, [True, True, False])
    res = _session(worker, tmp_path)
    assert res.rate_limited is False and len(calls) == 3
    assert sleeps == [60, 120]
    rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]
    assert [r["rate_limited"] for r in rows] == [True, True, False]
    assert "a" in ledger.completed_actors and not ledger.rate_limited_actors


def test_retry_stops_when_the_wall_time_is_short(tmp_path):
    # 150 s left: a wait of 60 s fits (60 + 60 <= 150), a wait of 120 s does not.
    worker, _, calls, sleeps = _worker(tmp_path, [True], max_wall=150.0)
    res = _session(worker, tmp_path)
    assert res.rate_limited is True and len(calls) == 2 and sleeps == [60]


def test_retry_stops_when_the_quota_guard_refuses(tmp_path):
    readings = iter([{"weekly_remaining_percent": 90.0}, {"weekly_remaining_percent": 5.0}])
    guard = CodexQuotaGuard(min_weekly_remaining_percent=20.0, cache_seconds=0.0, sleep_fn=lambda _s: None,
                            quota_reader=lambda: next(readings))
    worker, _, calls, sleeps = _worker(tmp_path, [True], guard=guard)
    res = _session(worker, tmp_path)
    assert res.rate_limited is True and len(calls) == 1 and sleeps == []


def test_timed_out_session_is_not_retried(tmp_path):
    ledger = BudgetLedger(tmp_path / "usage.jsonl", max_tokens=10**9, max_wall_seconds=3600.0)
    sleeps = []
    worker = CodexWorker(
        ledger=ledger, arm="solo", backend="mock", sleep_fn=sleeps.append,
        mock_runner=lambda *a: WorkerResult("a", -1, True, True, 0.1),
    )
    assert _session(worker, tmp_path).timed_out and sleeps == []


def _row(actor, **extra):
    return json.dumps({"actor": actor, "role": "worker", "total_tokens": 1, "wall_seconds": 1.0, **extra})


def test_resume_repeats_a_failed_session_but_not_a_timed_out_one(tmp_path):
    path = tmp_path / "usage.jsonl"
    path.write_text("\n".join([
        _row("ok", exit_code=0, timed_out=False, rate_limited=False),
        _row("slow", exit_code=-15, timed_out=True, rate_limited=False),
        _row("failed", exit_code=1, timed_out=False, rate_limited=True),
        _row("orch"),
    ]) + "\n", encoding="utf-8")
    ledger = BudgetLedger(path, max_tokens=100, max_wall_seconds=100.0, resume=True)
    assert ledger.completed_actors == {"ok", "slow", "orch"}
    assert ledger.rate_limited_actors == {"failed"}
    ledger.record(arm="x", actor="failed", role="worker", model="m", extra={"exit_code": 0, "rate_limited": False})
    assert "failed" in ledger.completed_actors and not ledger.rate_limited_actors


def test_guard_with_reserve_zero_still_waits_for_the_short_window():
    readings = iter([
        {"weekly_remaining_percent": 3.0, "short_remaining_percent": 0.0, "short_reset_after_seconds": 12},
        {"weekly_remaining_percent": 3.0, "short_remaining_percent": 80.0},
    ])
    slept = []
    guard = CodexQuotaGuard(min_weekly_remaining_percent=0.0, cache_seconds=0.0, sleep_fn=slept.append,
                            quota_reader=lambda: next(readings))
    assert guard.check_can_launch() is True
    assert slept == [17.0] and guard.stop_triggered is False


def test_guard_with_unavailable_status_allows_the_launch():
    guard = CodexQuotaGuard(min_weekly_remaining_percent=0.0, quota_reader=lambda: None)
    assert guard.check_can_launch() is True


def test_guard_helper_skips_the_mock_backend():
    assert make_codex_quota_guard("mock", 0.0) is None
    guard = make_codex_quota_guard("codex", 0.0, auth_file=Path("/nonexistent/auth.json"))
    assert guard is not None and guard.min_weekly_remaining_percent == 0.0


@pytest.mark.parametrize("raw", ["not json", "[]", '[{"name": "a", "strategy": "b"}]'])
def test_eight_swarm_tasks_from_a_bad_or_short_reply(raw):
    tasks = _parse_tasks(raw, 8)
    assert len(tasks) == 8 and all(t["name"] and t["strategy"] for t in tasks)


def test_swarm_with_eight_workers_and_a_bad_plan_runs_and_repeats_failed_sessions(tmp_path):
    spec_dir = tmp_path / "spec"
    prepare_spec("croute", spec_dir, instance="cr-path3")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    calls: list[str] = []
    failing = {"swarm_r1_w3"}

    def runner(_work, _spec, actor, _prompt):
        calls.append(actor)
        bad = actor in failing
        return WorkerResult(actor, 1 if bad else 0, False, bad, 0.1, input_tokens=5, output_tokens=5)

    def run(resume):
        ledger = BudgetLedger(run_dir / "ledger" / "usage.jsonl", max_tokens=10**9, max_wall_seconds=600.0,
                              resume=resume)
        # With a fixed rate-limited result the retry loop would wait, so the sleep stays fake and short.
        worker = CodexWorker(ledger=ledger, arm="swarm", backend="mock", mock_runner=runner,
                             sleep_fn=lambda _s: None)
        orch = OrchestratorClient(ledger=ledger, arm="swarm", backend="mock", mock_handler=lambda *_: "no json")
        return run_swarm(problem="croute", spec_dir=spec_dir, run_dir=run_dir, ledger=ledger, worker=worker,
                         orchestrator=orch, num_workers=8, rounds=1, parallel_workers=4)

    first = run(False)
    assert len([c for c in calls if c.startswith("swarm_r1_w")]) > 8  # the failed worker was tried again
    assert first["rate_limited"] is True
    calls.clear()
    failing.clear()
    second = run(True)
    assert calls == ["swarm_r1_w3"]
    assert second["rate_limited"] is False


def test_resume_continues_a_trial_whose_summary_is_rate_limited(tmp_path, capsys):
    specs = tmp_path / "specs"
    out = tmp_path / "out"
    base = ["--output", str(out), "--specs-dir", str(specs), "--problem", "croute", "--instance", "cr-path3",
            "--arm", "solo", "--seed", "0", "--worker-backend", "mock", "--orchestrator-backend", "mock",
            "--solo-slices", "1"]
    assert bench_main(["run", *base]) == 0
    summary = out / "croute_cr-path3_solo_s0" / "summary.json"
    data = json.loads(summary.read_text())
    assert data["rate_limited"] is False

    summary.write_text(json.dumps({**data, "marker": 1}))
    assert bench_main(["run", "--resume", *base]) == 0
    assert "marker" in json.loads(summary.read_text())  # skipped

    summary.write_text(json.dumps({**data, "marker": 1, "rate_limited": True}))
    capsys.readouterr()
    assert bench_main(["run", "--resume", *base]) == 0
    assert "Continuing incomplete trial" in capsys.readouterr().out
    assert "marker" not in json.loads(summary.read_text())  # rewritten
