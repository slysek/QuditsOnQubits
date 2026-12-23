"""Check the short Bell tests on the signed AME(4,4) state."""

import runpy
from pathlib import Path

import numpy as np
import pytest

search = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/search_ame44_bell.py"))


def test_target_matches_the_signed_tensor_and_each_balanced_cut() -> None:
    psi = search["target"]()
    assert psi.shape == (4,) * 4
    assert np.count_nonzero(psi) == 64
    for s, a, row in ((0, 1, "++--"), (1, 2, "-+--"), (2, 0, "---+"), (3, 3, "+-++")):
        for c, sign in enumerate(row):
            assert psi[a, a ^ s, c, c ^ s] == (1 if sign == "+" else -1) / 8
    for axis in (1, 2, 3):
        cut = psi.swapaxes(1, axis).reshape(16, 16)
        np.testing.assert_allclose(cut @ cut.conj().T, np.eye(16) / 16)


@pytest.mark.parametrize(
    "name, size, local, ideal, white",
    [
        ("bell5_subset", 4, 4, 17 / 4, 3),
        ("binary", 9, 0, 0.04512111072639742, -7 / 128),
    ],
)
def test_short_tests_have_exact_local_bounds_and_violate_them(
    name: str, size: int, local: int, ideal: float, white: float
) -> None:
    plan = search[name]()
    assert len(plan) == size
    report = search["evaluate"](plan)
    assert report["local_bound"] == local
    assert report["target_score"] == pytest.approx(ideal)
    assert report["white_noise"] == pytest.approx(white)
    assert report["critical_visibility"] == pytest.approx((local - white) / (ideal - white))


def test_six_circuits_select_one_state_at_the_quantum_bound() -> None:
    plan = search["six"]()
    assert len(plan) == 6
    report = search["evaluate"](plan)
    assert report["local_bound"] == 2
    assert report["target_score"] == pytest.approx(2 * np.sqrt(2))
    assert report["white_noise"] == -13 / 64
    assert report["rank_certificate"] == 63
    assert report["spectral_gap"] > 0.02


def test_thirteen_circuits_select_one_state_with_integer_losses() -> None:
    plan = search["thirteen"]()
    assert len(plan) == 13
    report = search["evaluate"](plan)
    assert report["local_bound"] == -8
    assert report["target_score"] == pytest.approx(0)
    assert report["white_noise"] == -6134 / 256
    assert report["rank_certificate"] == 255
    assert report["spectral_gap"] > 0.9


def test_symmetric_marginals_reuse_full_settings() -> None:
    plan = search["symmetric"]()
    assert len(plan) == 33
    report = search["evaluate"](plan)
    assert report["local_bound"] == 0
    assert report["white_noise"] == -11 / 64
    assert report["critical_visibility"] == pytest.approx(0.5114902730505126)


def test_conditional_chsh_without_discarded_shots() -> None:
    plan = search["chsh"]()
    assert all(set(row) == {-1, 1} for row in plan.values())
    report = search["evaluate"](plan)
    assert report["local_bound"] == 2
    assert report["critical_visibility"] == pytest.approx(1 / np.sqrt(2))
    op = search["bell_operator"](plan)
    space = search["chsh_space"]()
    np.testing.assert_allclose(op @ space, np.sqrt(8) * space, atol=1e-12)
    np.testing.assert_array_equal(space.T @ space, 2 * np.eye(64))


def test_qpy_export_and_score_bit_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from qiskit import qpy

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import ame44_circuits as circuits

    for name in search["TESTS"]:
        path = tmp_path / name
        plan = search[name]()
        report = circuits.export(name, plan, path)
        with (path / "circuits.qpy").open("rb") as stream:
            loaded = qpy.load(stream)
        data = json.loads((path / "settings.json").read_text())
        assert len(data["rows"]) == len(loaded) == len(plan)
        assert all(q.num_qubits == q.num_clbits == q.count_ops()["measure"] == 8 for q in loaded)
        assert max(report["cz"]) == 18 + {"thirteen": 1, "binary": 4, "symmetric": 4, "robust": 7}.get(
            name, 0
        )
        counts = [{"11100100": 3, "00000000": 1} for _ in plan]
        target = sum((3 * scores[27] + scores[0]) / 4 for scores in plan.values())
        assert circuits.score_counts(data["rows"], counts) == pytest.approx(target)
    with pytest.raises(ValueError):
        circuits.score_counts(data["rows"], counts[:-1])
    with pytest.raises(ValueError, match="weights"):
        circuits.score_counts([{"weights": [float("nan")] * 256}], counts[:1])
    for bad in ({"0": 1}, {"00000000": -1}, {}, {"00000000": 0}):
        with pytest.raises(ValueError):
            circuits.score_counts(data["rows"], [bad, *counts[1:]])


def test_search_selects_the_best_pair_in_the_restricted_family() -> None:
    result = search["search_checks"]()
    assert len(result) == 17
    assert set(result[0]["checks"]) == set(search["CHECKS"])
    assert result[0]["bases"] == [3, 3, 3, 2]


def test_integer_score_beats_the_original_threshold() -> None:
    from fractions import Fraction

    plan = search["robust"]()
    report = search["evaluate"](plan)
    assert len(plan) == 343
    assert report["local_bound"] == 0
    assert report["white_noise"] == -32000073 / 32
    exact = Fraction(317898837705069140625, 638341399053327194888)
    assert report["critical_visibility"] == pytest.approx(float(exact), abs=1e-14)
    assert exact < Fraction(127, 255)


def test_shot_estimate_uses_the_variance_of_the_whole_row() -> None:
    plan = search["thirteen"]()
    report = search["evaluate"](plan)
    estimate = search["shot_budget"]
    assert estimate(plan, report, 0.8) == 793
    assert estimate(plan, report, 0.6) is None
    with pytest.raises(ValueError):
        estimate(plan, report, 1.1)


def test_grouped_outcomes_must_have_equal_scores() -> None:
    plan = search["binary"]()
    row = next(iter(plan))
    plan[row][2] = 123
    with pytest.raises(ValueError, match="same group"):
        search["local_bound"](plan)
