"""Cross-check the integer proof against the AME(4,4) circuit definitions."""

import runpy
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
bell = runpy.run_path(str(SCRIPTS / "search_ame44_bell.py"))
proof = runpy.run_path(str(SCRIPTS / "verify_ame44_thirteen.py"))


def test_exact_extrema_and_saturating_strategies() -> None:
    report = proof["verify"]()
    assert report["classical_min"] == -64
    assert report["classical_max"] == -8
    assert report["quantum_max"] == 0
    assert report["classical_min_count"] == 576
    assert report["classical_max_count"] == 486160
    triples = report["minimum_loss_triples"]
    assert sum(count for _, _, _, count in triples) == 256
    assert all(base + first + second == 8 for base, first, second, _ in triples)
    assert report["penalized_events"] == 1460
    assert report["minimum_settings_for_algebraic_violation"] == 13
    plan = bell["thirteen"]()
    assert bell["local_bound"](plan) == -8
    assert bell["local_bound"]({row: -w for row, w in plan.items()}) == 64


def test_integer_amplitudes_match_the_original_bases() -> None:
    names = (("ZZ", "ZX", "Xy"),) * 3 + (("ZZ", "ZX", "joint"),)
    plan = bell["thirteen"]()
    psi = bell["target"]().ravel()
    for setting, costs in proof["read_costs"]().items():
        row = tuple(options[int(x)] for options, x in zip(names, setting))
        np.testing.assert_array_equal(costs, -plan[row])
        amplitudes = bell["transform"](row) @ psi
        norm = 8 * 2 ** (sum(map(int, setting)) / 2)
        exact = [complex(*proof["amplitude"](setting, result)) for result in proof["WORDS"]]
        np.testing.assert_allclose(amplitudes * norm, exact, rtol=0, atol=1e-12)


def test_disjoint_failures_use_all_81_inputs() -> None:
    failures = proof["failure_sets"]()
    assert len(failures) == 13
    assert sum(map(len, failures)) == len(set().union(*failures)) == 16
    assert [row for row in failures if len(row) == 2] == [
        ["2002", "2102"],
        ["0202", "0212"],
        ["0022", "1022"],
    ]


def test_nonzero_target_event_cannot_receive_a_penalty() -> None:
    costs = proof["read_costs"]()
    bad = {**costs, "0000": (1, *costs["0000"][1:])}
    with pytest.raises(ValueError, match="nonzero"):
        proof["check_target"](bad)


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("1001", "high-bit parity"),
        ("0000", "low-bit parity"),
        ("1100", "low-bit relation"),
        ("2200", "one new sector"),
    ],
)
def test_missing_constraints_break_uniqueness_proof(setting: str, message: str) -> None:
    costs = proof["read_costs"]()
    costs[setting] = (0,) * 256
    with pytest.raises(ValueError, match=message):
        proof["check_sectors"](costs)


def test_invalid_weight_breaks_certificate(tmp_path: Path) -> None:
    table = tmp_path / "loss13.txt"
    table.write_text("-" + proof["TABLE"].read_text(encoding="ascii")[1:], encoding="ascii")
    with pytest.raises(ValueError, match="digits"):
        proof["read_costs"](table)
