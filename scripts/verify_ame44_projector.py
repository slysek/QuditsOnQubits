"""Verify the AME(4,4) projector estimator for trusted Pauli measurements.

Use --assignments to print the terms and integer coefficients for each setting.
The local strategy gives a lower bound on the Bell score for this assignment.
Only the disjoint designs use the local bounds from AME44_Bell_notes.pdf, Table 2.
"""

import json
from argparse import ArgumentParser
from fractions import Fraction
from itertools import combinations, product
from math import prod
from pathlib import Path

import numpy as np

if __package__:
    from .search_ame44_bell import target
else:
    from search_ame44_bell import target


PLAN = Path(__file__).resolve().parents[1] / "experiment_inputs/ame44/projector.json"
SINGLE = (np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
PAULIS = np.array([np.kron(a, b) for a, b in product(SINGLE, repeat=2)])
BASES = [
    [u, v, w if np.array_equal(PAULIS[u] @ PAULIS[v], PAULIS[w]) else -w]
    for u, v, w in combinations(range(1, 16), 3)
    if u ^ v == w and np.array_equal(PAULIS[u] @ PAULIS[v], PAULIS[v] @ PAULIS[u])
]
LABELS = [(0, u, v, abs(w)) for u, v, w in BASES]
SPREADS = [group for group in combinations(range(15), 5) if len({x for k in group for x in LABELS[k]}) == 16]


def terms() -> dict:
    """Return four times each nonzero Pauli expectation. Omit the identity."""
    psi = target()
    tensor = 4 * np.einsum("abcd,iae,jbf,kcg,ldh,efgh->ijkl", psi.conj(), *([PAULIS] * 4), psi, optimize=True)
    if not np.array_equal(tensor, tensor.real.round()) or tensor[0, 0, 0, 0] != 4:
        raise ValueError("The target has invalid Pauli coefficients.")
    return {tuple(map(int, t)): int(tensor[t].real) for t in zip(*np.nonzero(tensor)) if any(t)}


def assign(coefficients: dict, settings: list) -> dict:
    """Assign each term to the first compatible setting in lexicographic order."""
    remaining = coefficients.copy()
    plan = {}
    for row in sorted(settings):
        if len(row) != 4 or any(type(k) is not int or not 0 <= k < 15 for k in row):
            raise ValueError("Each setting requires four basis indices from 0 to 14.")
        compatible = product(*(LABELS[k] for k in row))
        plan[tuple(row)] = {t: remaining.pop(t) for t in compatible if t in remaining}
    if remaining or len(plan) != len(settings) or not all(plan.values()):
        raise ValueError("The cover has missing terms, duplicate settings or unused settings.")
    return plan


def score(plan: dict, digits: list) -> Fraction:
    """Read one digit per party and basis in order of increasing basis index."""
    outcomes = []
    for p, values in zip(range(4), digits, strict=True):
        if not isinstance(values, str) or set(values) - set("0123"):
            raise ValueError("Each local outcome requires a digit from 0 to 3.")
        bases = sorted({row[p] for row in plan})
        outcomes.append(dict(zip(bases, map(int, values), strict=True)))
    total = 4
    for row, group in plan.items():
        signs = []
        for party, k in enumerate(row):
            u, v, w = BASES[k]
            d = outcomes[party][k]
            a, b = 1 - 2 * (d % 2), 1 - 2 * (d // 2)
            signs.append({0: 1, u: a, v: b, abs(w): a * b * (1 if w > 0 else -1)})
        for term, c in group.items():
            total += c * prod(s[x] for s, x in zip(signs, term))
    return Fraction(total, 1024)


def basis_sums(weights: dict) -> np.ndarray:
    """Sum the weights of compatible terms for all 15**4 joint settings."""
    incidence = np.array([[int(i in labels) for i in range(16)] for labels in LABELS])
    tensor = np.zeros((16,) * 4, dtype=int)
    for term, weight in weights.items():
        tensor[term] = weight
    return np.einsum("ai,bj,ck,dl,ijkl->abcd", *([incidence] * 4), tensor, optimize=True)


def lower_bound(coefficients: dict, digits: str) -> int:
    """Each setting covers at most 72 units of nonnegative weight."""
    weights = dict(zip(sorted(coefficients), (int(d, 24) for d in digits), strict=True))
    total = sum(weights.values())
    capacity = int(basis_sums(weights).max())
    if (total, capacity) != (17760, 72):
        raise ValueError("The weight certificate is invalid.")
    return (total + capacity - 1) // capacity


def disjoint(coefficients: dict) -> dict:
    """Count the necessary full settings and check coverage of all marginals."""
    full = basis_sums({t: 1 for t in coefficients if 0 not in t}) > 0
    marginals = [basis_sums({t: 1 for t in coefficients if t[p] == 0}) > 0 for p in range(4)]
    counts = {}
    for choice in product(range(len(SPREADS)), repeat=4):
        indices = np.ix_(*(SPREADS[k] for k in choice))
        # Each full term fixes one joint setting. A marginal leaves one party free.
        required = full[indices]
        for p, mask in enumerate(marginals):
            if (mask[indices] & ~required.any(axis=p, keepdims=True)).any():
                raise ValueError("The full settings do not cover all marginals.")
        counts[choice] = int(required.sum())
    return counts


def example(coefficients: dict, choice: tuple, digits: list, bound: Fraction) -> dict:
    """Check that the full settings cover the marginals and the strategy attains the Table 2 bound."""
    groups = [SPREADS[k] for k in choice]
    lookup = [{x: k for k in group for x in LABELS[k] if x} for group in groups]
    rows = {tuple(m[x] for m, x in zip(lookup, t)) for t in coefficients if 0 not in t}
    plan = assign(coefficients, list(rows))
    if score(plan, digits) != bound:
        raise ValueError("The strategy does not attain the local bound from Table 2.")
    # The ideal score for white noise of fraction 1-v is v + (1-v)/256.
    return {
        "spreads": choice,
        "settings": len(plan),
        "local_bound": str(bound),
        "critical_visibility": str((256 * bound - 1) / 255),
    }


def verify(data: dict) -> tuple[dict, dict]:
    """Check the cover, its certificate and two disjoint designs."""
    if data["state"] != "ame44_bell" or data["signed_bases"] != BASES or len(data["settings"]) != 251:
        raise ValueError("The plan must use the 15 Pauli bases and 251 settings.")
    coefficients = terms()
    plan = assign(coefficients, data["settings"])
    local = score(plan, data["digits"])
    if str(local) != data["local_score"] or local <= Fraction(1, 2):
        raise ValueError("The local strategy must give the stated score above 1/2.")
    counts = disjoint(coefficients)
    digits = data["disjoint_digits"]
    smallest = example(coefficients, (0, 0, 2, 2), digits["0022"], Fraction(33, 64))
    best = example(coefficients, (3, 1, 4, 5), digits["3145"], Fraction(1, 2))
    if smallest["settings"] != min(counts.values()):
        raise ValueError("The disjoint design does not attain the minimum.")
    report = {
        "settings": len(plan),
        "terms": len(coefficients),
        "marginals": sum(0 in t for t in coefficients),
        "constant": 4,
        "divisor": 1024,
        "lower_bound": lower_bound(coefficients, "".join(data["weights_base24"])),
        "local_score": str(local),
        "disjoint_minimum": smallest,
        "best_visibility": best,
    }
    return report, plan


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", action="store_true", help="Include each term and its coefficient.")
    args = parser.parse_args()
    report, plan = verify(json.loads(PLAN.read_text()))
    if args.assignments:
        report["assignments"] = [[row, list(group.items())] for row, group in plan.items()]
    print(json.dumps(report))
