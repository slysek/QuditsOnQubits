from itertools import product
import runpy
from pathlib import Path

import numpy as np
import pytest

search = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/search_ame46_bell.py"))


def test_cglmp_scores_all_deterministic_strategies() -> None:
    scores, _, _ = search["cglmp"]()
    values = [
        sum(scores[x, y, a[x], b[y]] for x, y in product(range(2), repeat=2))
        for a in product(range(6), repeat=2)
        for b in product(range(6), repeat=2)
    ]
    assert max(values) == pytest.approx(2)
    assert scores.mean(axis=(2, 3)) == pytest.approx(np.zeros((2, 2)))


def test_cglmp_measurements_for_a_maximally_entangled_pair() -> None:
    coefficients, bases, operator = search["cglmp"]()
    state = np.eye(6) / np.sqrt(6)
    probabilities = search["pair_probabilities"](state, bases)
    assert probabilities.sum(axis=(-1, -2)) == pytest.approx(np.ones((2, 2)))
    assert (coefficients * probabilities).sum() == pytest.approx(2.920203606379065)
    assert operator.sum() / 6 == pytest.approx(2.920203606379065)


@pytest.mark.parametrize("name", ["Casas36", "Bruzda60"])
def test_lift_uses_all_herald_outcomes(name: str) -> None:
    scores, bases, operator = search["cglmp"]()
    with np.load(search["TARGETS"], allow_pickle=False) as tensors:
        state = tensors[name] / np.linalg.norm(tensors[name])
    rng = np.random.default_rng(3)
    bras = np.linalg.qr(rng.normal(size=(2, 6, 6)) + 1j * rng.normal(size=(2, 6, 6)))[0]
    ordered = state.transpose(2, 3, 0, 1)
    _, probabilities = search["measure"](ordered, bras, bases, operator)
    assert probabilities.sum(axis=(-1, -2)) == pytest.approx(np.full((6, 6, 2, 2), 1 / 36))
    summary = search["summarize"](probabilities, scores)
    assert summary["quantum"] > 2
    assert summary["white_noise"] == pytest.approx(0)
    assert summary["visibility"] == pytest.approx(2 / summary["quantum"])


def test_unitary_refinement_improves_the_bell_score() -> None:
    scores, bases, operator = search["cglmp"]()
    with np.load(search["TARGETS"], allow_pickle=False) as tensors:
        source = tensors["Casas36"]
    state = source / np.linalg.norm(source)
    orders = search["ORDERS"]
    operators = np.array([operator[order][:, order] for order in orders])
    seed = np.array([np.eye(6), search["FOURIER"]])
    before, _ = search["objective"](state, seed, operators)
    after, bras = search["refine"](state, seed, operators)
    _, probabilities = search["measure"](state, bras, bases, operator)
    assert after > before + 0.1
    assert (probabilities * scores).sum() == pytest.approx(after)
    np.testing.assert_allclose(bras @ bras.conj().swapaxes(-1, -2),
                               np.broadcast_to(np.eye(6), bras.shape), atol=1e-12)
