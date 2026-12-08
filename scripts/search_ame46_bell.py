"""Find lifted CGLMP inequalities for the two AME(4,6) tensors."""

from argparse import ArgumentParser
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm


TARGETS = Path(__file__).resolve().parents[1] / "experiment_inputs/ame46/targets.npz"
STATES = ("Casas36", "Bruzda60")
LEVELS = 6
PAIRS = tuple(combinations(range(4), 2))
ORDERS = np.array(list(permutations(range(LEVELS))))
FOURIER = np.fft.ifft(np.eye(LEVELS), axis=0) * np.sqrt(LEVELS)


def cglmp() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the score table, measurement bases, and operator on Schmidt vectors."""
    levels = np.arange(LEVELS)
    difference = levels[:, None] - levels
    forward = 1 - 2 * (difference % LEVELS) / (LEVELS - 1)
    scores = np.array([[forward, forward.T], [-forward, forward]])
    angles = (2j * np.pi / LEVELS) * levels[None, None, :, None]
    shifts = np.array([[0, 0.5], [0.25, -0.25]])[:, :, None, None]
    bases = np.exp(angles * shifts) * np.array([FOURIER, FOURIER.conj()])[:, None]
    left, right = bases.conj()
    amplitudes = np.einsum("xia,yib->xyabi", left, right)
    operator = np.einsum("xyabi,xyab,xyabj->ij", amplitudes.conj(), scores, amplitudes).real
    return scores, bases, operator


def pair_probabilities(state: np.ndarray, bases: np.ndarray) -> np.ndarray:
    left, right = bases.conj().swapaxes(-1, -2)
    return abs(left[:, None] @ state @ right.swapaxes(-1, -2)[None, :]) ** 2


def measure(state: np.ndarray, herald_bras: np.ndarray, bases: np.ndarray,
            operator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the two test bases and joint probabilities for each herald outcome."""
    branches = np.einsum("hc,gd,cdab->hgab", *herald_bras, state)
    test_bases = np.empty((LEVELS, LEVELS, 2, 2, LEVELS, LEVELS), dtype=complex)
    probabilities = np.empty(test_bases.shape)
    for outcome in np.ndindex(LEVELS, LEVELS):
        left, singular, right = np.linalg.svd(branches[outcome])
        ordered = singular[ORDERS]
        order = ORDERS[np.einsum("ki,ij,kj->k", ordered, operator, ordered).argmax()]
        settings = np.array([
            left[:, order] @ bases[0],
            right[order].T @ bases[1],
        ])
        test_bases[outcome] = settings
        probabilities[outcome] = pair_probabilities(branches[outcome], settings)
    return test_bases, probabilities


def objective(state: np.ndarray, bras: np.ndarray, operators: np.ndarray) -> tuple[float, np.ndarray]:
    branches = np.einsum("hc,gd,cdab->hgab", *bras, state)
    left, singular, right = np.linalg.svd(branches)
    scores = np.einsum("...i,kij,...j->...k", singular, operators, singular)
    best = scores.argmax(axis=-1)
    weights = 2 * np.einsum("...ij,...j->...i", operators[best], singular)
    gradient = (left * weights[..., None, :]) @ right
    directions = []
    for axis in range(2):
        states = np.moveaxis(branches, axis, 0).reshape(LEVELS, -1)
        gradients = np.moveaxis(gradient, axis, 0).reshape(LEVELS, -1)
        direction = gradients @ states.conj().T
        directions.append((direction - direction.conj().T) / 2)
    return float(scores.max(axis=-1).sum()), np.array(directions)


def refine(state: np.ndarray, bras: np.ndarray, operators: np.ndarray) -> tuple[float, np.ndarray]:
    score, directions = objective(state, bras, operators)
    step = 3.0
    for _ in range(150):
        trial = expm(step * directions) @ bras
        trial_score, trial_directions = objective(state, trial, operators)
        if trial_score <= score + 1e-11:
            step /= 2
            if step < 1e-4:
                break
            continue
        score, directions, bras = trial_score, trial_directions, trial
        step = min(step * 1.08, 32)
    return score, bras


def search(state: np.ndarray, operator: np.ndarray,
           rng: np.random.Generator) -> tuple[tuple[int, int], np.ndarray]:
    """Find two local herald bases by unitary gradient ascent."""
    orders = np.argsort(ORDERS, axis=1)
    operators = np.array([operator[order][:, order] for order in orders])
    distinct = np.unique(operators.round(12).reshape(len(orders), -1), axis=0, return_index=True)[1]
    operators = operators[np.sort(distinct)]

    best_score = -np.inf
    for herald in PAIRS:
        parties = tuple(party for party in range(4) if party not in herald)
        ordered = state.transpose(*herald, *parties)
        random = rng.normal(size=(11, 2, LEVELS, LEVELS))
        random = random + 1j * rng.normal(size=random.shape)
        seeds = (*product((np.eye(LEVELS), FOURIER), repeat=2), *np.linalg.qr(random)[0])
        for seed in seeds:
            score, bras = refine(ordered, np.asarray(seed), operators)
            if score > best_score:
                best_score, best_herald, best_bras = score, herald, bras
    return best_herald, best_bras


def summarize(probabilities: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Calculate the Bell score and shot variance from joint probabilities."""
    local = max(
        sum(scores[x, y, a[x], b[y]] for x, y in product(range(2), repeat=2))
        for a in product(range(LEVELS), repeat=2)
        for b in product(range(LEVELS), repeat=2)
    )
    branch_scores = np.sum(probabilities * scores, axis=(-1, -2))
    white = scores.sum() / LEVELS**2
    quantum = branch_scores.sum()
    herald_probabilities = probabilities.sum(axis=(-1, -2))[..., 0, 0]
    centered = scores - local / 4
    means = np.sum(probabilities * centered, axis=(-1, -2))
    variances = np.sum(probabilities * centered**2, axis=(-1, -2)) - means**2
    event_ready_variance = 4 * np.sum(probabilities * scores**2) - quantum**2
    return {
        "local": float(local),
        "quantum": float(quantum),
        "white_noise": float(white),
        "visibility": float((local - white) / (quantum - white)),
        "balanced_static_sigma_times_sqrt_shots": float(np.sqrt(variances.size * variances.sum())),
        "event_ready_sigma_times_sqrt_shots": float(np.sqrt(event_ready_variance)),
        "min_herald_score": float((branch_scores.sum(axis=(-1, -2)) / herald_probabilities).min()),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ame46_bell_search"),
                        help="Set the output directory.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scores, bases, operator = cglmp()
    rng = np.random.default_rng(15)
    results = {}
    with np.load(TARGETS, allow_pickle=False) as tensors:
        for name in STATES:
            source = tensors[name]
            norm = np.linalg.norm(source)
            if source.shape != (LEVELS,) * 4 or not np.isfinite(norm) or norm == 0:
                raise ValueError(f"The tensor for {name} must have shape (6, 6, 6, 6) and a finite positive norm.")
            state = source / norm
            herald, bras = search(state, operator, rng)
            parties = tuple(party for party in range(4) if party not in herald)
            test_bases, probabilities = measure(state.transpose(*herald, *parties), bras, bases, operator)
            summary = summarize(probabilities, scores)
            assert np.allclose(probabilities.sum(axis=(-1, -2)), LEVELS**-2, atol=1e-12, rtol=0)
            assert abs(summary["local"] - 2) < 1e-12 and summary["quantum"] > 2
            np.savez_compressed(
                args.output / f"{name}.npz", herald_parties=herald, test_parties=parties,
                herald_bras=bras, test_bases=test_bases, scores=scores, probabilities=probabilities,
            )
            results[name] = {**summary, "herald_parties": herald, "test_parties": parties}
            print(name, json.dumps(results[name]), flush=True)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
