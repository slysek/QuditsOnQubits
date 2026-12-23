"""Find short Bell tests for the signed AME(4,4) state. Use only local simulations."""

import json
from argparse import ArgumentParser
from functools import cache, reduce
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

INPUTS = Path(__file__).resolve().parents[1] / "experiment_inputs" / "ame44"
DIGITS = np.indices((4,) * 4).reshape(4, -1)
PAIRS = tuple(combinations(range(4), 2))
Z = ("ZZ",) * 4
Setting = tuple[str, ...]
Plan = dict[Setting, np.ndarray]


def target() -> np.ndarray:
    """Return Eq. (2) of AME44_Bell_notes.pdf with tensor axes A, B, C, D."""
    signs = (
        ("+--+", "++--", "-+-+", "----"),
        ("++-+", "---+", "-+--", "-+++"),
        ("---+", "+---", "-+--", "--+-"),
        ("--+-", "+++-", "+---", "+-++"),
    )
    psi = np.zeros((4,) * 4)
    for a, c, s in product(range(4), repeat=3):
        psi[a, a ^ s, c, c ^ s] = (1 if signs[s][a][c] == "+" else -1) / 8
    return psi


def rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


@cache
def basis(party: int, name: str) -> np.ndarray:
    """Return bras in outcome order. Each Pauli label lists the high bit first."""
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    if name == "split":
        # Outcomes 0 and 1 select (u + w) and (u - w). Merge outcomes 2 and 3.
        u = np.array([1, 0, np.sqrt(2), 0]) / np.sqrt(3)
        w = np.array([0, 0, 0, -1 if party == 1 else 1])
        v = np.array([np.sqrt(2), 0, -1, 0]) / np.sqrt(3)
        return np.stack(((u + w) / np.sqrt(2), (u - w) / np.sqrt(2), v, [0, 1, 0, 0]))
    if name.startswith("P"):
        # The first row is the positive outcome. One CX suffices for this Schmidt basis.
        t = float(name[1:]) * (-1 if party == 1 else 1)
        u, s, vh = np.linalg.svd([[1, 0], [np.sqrt(2), t]])
        cx = np.eye(4)[[0, 1, 3, 2]]
        return np.kron(rotation(np.arctan2(s[1], s[0])), np.eye(2)) @ cx @ np.kron(u.T, vh)
    if name == "joint":
        # The last party applies CZ before the product measurement.
        return basis(party, "Xy") @ np.diag([1, 1, 1, -1])
    axes = {
        "Z": np.eye(2),
        "X": h,
        "Y": h @ np.diag([1, -1j]),
        "y": h @ np.diag([1, 1j]),
        "+": rotation(np.pi / 8),
        "-": rotation(-np.pi / 8),
    }
    return np.kron(axes[name[0]], axes[name[1]])


def transform(row: Setting) -> np.ndarray:
    return reduce(np.kron, (basis(p, k) for p, k in enumerate(row)))


def probabilities(row: Setting) -> np.ndarray:
    bras = [basis(p, k) for p, k in enumerate(row)]
    amps = np.einsum("ia,jb,kc,ld,abcd->ijkl", *bras, target(), optimize=True)
    return np.abs(amps.ravel()) ** 2


def bell5_subset() -> Plan:
    """Use the four original bell5 rows 1111, 1113, 3111 and 3113."""
    a, b, c, d = DIGITS
    masks = np.array([[1, 1, -1, 1], [1, -1, 1, 1], [1, 1, 1, -1], [1, -1, -1, -1]])
    alice = np.array([[1, -1, 1, -1], [1, -1, -1, 1]])
    david = np.array([[1, -1, -1, -1], [1, -1, 1, 1], [1, -1, 1, -1]])
    plan = {}
    for x, y in product(range(2), repeat=2):
        row = (("YX", "XZ")[x], "XX", "ZX", ("ZX", "XZ")[y])
        sign = masks[b, 2 * x + y] * alice[x, a] * david[2 if y else c % 2, d]
        plan[row] = np.where(c == 1 - b % 2, 2 * sign, 1)
    return plan


def chsh() -> Plan:
    """Use both bits from A and B. The fixed results c and d select local sign rules."""
    a, b, c, d = DIGITS
    low = a % 2 ^ b % 2
    s = c ^ d
    u = a - a % 2
    psi = target()
    phase = 64 * psi[u, u ^ s, c, d] * psi[u + 1, (u + 1) ^ s, c, d]
    # The high-bit correction factors into separate local signs for each fixed c,d.
    correction = (c % 2) * ((a ^ b ^ s) // 2)
    return {
        (alice, bob, "ZZ", "ZZ"): (-1) ** (low + correction + x * y) * (phase if x else (-1) ** s)
        for x, alice in enumerate(("ZZ", "ZX"))
        for y, bob in enumerate(("Z+", "Z-"))
    }


CHECKS = (("XZ", "XX", "ZX", "ZZ"), ("ZX", "XX", "XX", "XX"))


def six() -> Plan:
    """Subtract one quarter of the probability of each forbidden event."""
    return chsh() | {row: -0.25 * (probabilities(row) < 1e-20) for row in CHECKS}


def loss_settings() -> list[Setting]:
    rows = [Z]
    for group in (("ZX",) * 4, ("Xy", "Xy", "Xy", "joint")):
        rows.extend(tuple(k if p in pair else "ZZ" for p, k in enumerate(group)) for pair in PAIRS)
    return rows


def thirteen() -> Plan:
    """Use integer costs for forbidden events. Each line contains 256 costs in ABCD order."""
    rows = loss_settings()
    lines = (INPUTS / "loss13.txt").read_text(encoding="ascii").splitlines()
    if any(len(s) != 256 or not s.isdigit() for s in lines):
        raise ValueError("Each row must contain 256 digits.")
    return {row: -np.array(list(s), dtype=int) for row, s in zip(rows, lines, strict=True)}


def optimize_loss() -> Plan:
    """Minimize the total cost of forbidden events with a local minimum loss of one."""
    from scipy import sparse
    from scipy.optimize import linprog

    rows = loss_settings()
    forbidden = np.concatenate([probabilities(row) < 1e-20 for row in rows])
    # Fix the four Z outputs. Each group of six pairs then has 256 independent responses.
    indices = []
    for j, pair in enumerate(PAIRS):
        changed = np.isin(np.arange(4), pair)
        outcomes = np.where(changed, DIGITS.T[None, :, :], DIGITS.T[:, None, :])
        indices.append(j * 256 + (outcomes @ [64, 16, 4, 1]).ravel())
    columns = np.concatenate(indices)
    strategies = np.tile(np.arange(256**2), len(PAIRS))
    pairs = sparse.csr_matrix((np.ones(columns.size), (strategies, columns)), shape=(256**2, 6 * 256))
    identity = sparse.eye(256)
    losses = sparse.block_diag([identity, pairs, pairs], format="csr")[:, forbidden]
    # Two auxiliary variables per Z output give lower bounds on the two group losses.
    repeated = sparse.kron(identity, np.ones((256, 1)))
    bounds = sparse.vstack([sparse.hstack([identity, identity]), sparse.block_diag([-repeated, -repeated])])
    constraints = sparse.hstack([losses, bounds])
    rhs = np.r_[np.ones(256), np.zeros(2 * 256**2)]
    objective = np.r_[np.ones(forbidden.sum()), np.zeros(512)]
    result = linprog(objective, -constraints, -rhs, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.zeros(forbidden.size)
    weights[forbidden] = result.x[:-512]
    # The reference solution has a common denominator of eight.
    integral = np.rint(8 * weights).astype(int)
    if not np.allclose(integral, 8 * weights, atol=1e-7, rtol=0):
        raise ValueError("The solver returned a solution with a different denominator.")
    return dict(zip(rows, -integral.reshape(13, 256), strict=True))


def binary(t0: float = 1.20669010, t1: float = -0.19858246) -> Plan:
    """Score one binary event in each of nine contexts. Outcome 00 gives the plus sign."""
    plus = DIGITS == 0
    plan = {(f"P{t1}",) * 4: 2 * plus.all(axis=0)}
    for i in range(4):
        for single in (True, False):
            row = tuple(f"P{t1}" if (j == i) == single else f"P{t0}" for j in range(4))
            event = plus if single else plus ^ (np.arange(4)[:, None] == i)
            plan[row] = -event.all(axis=0).astype(int)
    return plan


def orbit_plan(labels: list[tuple[str, int]], terms: dict[str, int]) -> Plan:
    """Expand distinct permutations. Use an existing full setting for each marginal."""
    words = [(w, c) for key, c in terms.items() for w in sorted(set(permutations(map(int, key))))]
    plan = {}
    for w, c in sorted(words, key=lambda item: 0 in item[0]):
        names = tuple(labels[i][0] for i in w)
        event = np.ones(256, dtype=bool)
        for digit, outputs in zip(w, DIGITS):
            if digit:
                event &= outputs == labels[digit][1]
        if 0 in w:
            names = next(row for row in plan if all(not x or x == y for x, y in zip(names, row)))
        plan[names] = plan.get(names, 0) + c * event
    return plan


def symmetric() -> Plan:
    """Combine the seven orbits of binary events into 33 settings."""
    labels = [("", 0)] + [(f"P{np.sqrt(3) * t}", 0) for t in (0.11, 0.85, -0.4)]
    terms = {"0113": -1, "1113": 1, "1122": -2, "1123": 1, "1133": 1, "2223": -1, "3333": -2}
    return orbit_plan(labels, terms)


def robust() -> Plan:
    """Use one three-outcome basis and four binary measurements per party."""
    labels = [("", 0), ("split", 0), ("split", 1)]
    labels.extend((f"P{np.sqrt(3) * t}", 0) for t in (6 / 13, -6 / 13, 1 / 7, -1 / 7))
    terms = json.loads((INPUTS / "robust.json").read_text())
    if (
        not isinstance(terms, dict)
        or len(terms) != 62
        or any(
            len(word) != 4
            or set(word) - set("0123456")
            or word.count("0") > 1
            or type(c) is not int
            or not 0 < abs(c) < 10**8
            for word, c in terms.items()
        )
    ):
        raise ValueError("The table of event weights is invalid.")
    return orbit_plan(labels, terms)


def local_bound(plan: Plan) -> float:
    """Contract the score table with every deterministic local response table."""
    slices, tables = [], []
    for p in range(4):
        labels = sorted({row[p] for row in plan})
        sizes = [2 if k.startswith("P") else 3 if k == "split" else 4 for k in labels]
        ranges = [range(n) for n in sizes]
        offsets = np.cumsum([0, *sizes[:-1]])
        # Each column selects one outcome per local setting.
        indices = np.array(list(product(*ranges))) + offsets
        tables.append(np.eye(sum(sizes), dtype=np.int64)[indices].sum(axis=1).T)
        slices.append({k: slice(start, start + n) for k, start, n in zip(labels, offsets, sizes)})
    tensor = np.zeros([len(t) for t in tables], dtype=np.result_type(*plan.values()))
    for row, scores in plan.items():
        dest = tuple(slices[p][k] for p, k in enumerate(row))
        sizes = tensor[dest].shape
        # A binary or ternary response groups all remaining raw outcomes into its last outcome.
        source = scores.reshape((4,) * 4)
        block = source[tuple(slice(n) for n in sizes)]
        indices = np.ix_(*(np.minimum(range(4), n - 1) for n in sizes))
        if not np.array_equal(source, block[indices]):
            raise ValueError("The score distinguishes outcomes in the same group.")
        tensor[dest] = block
    for table in tables:
        tensor = np.moveaxis(tensor, 0, -1) @ table
    return float(tensor.max())


def modular_rank(matrix: np.ndarray) -> int:
    """Give a lower bound on the complex rank. Map i to 256 modulo the prime 65537."""
    prime = 65537
    rounded = np.rint(matrix.real) + 1j * np.rint(matrix.imag)
    if np.max(abs(matrix - rounded)) > 1e-8:
        raise ValueError("The matrix must contain Gaussian integers.")
    rows = (rounded.real + 256 * rounded.imag).astype(np.int64) % prime
    rank = 0
    for column in rows.T:
        nonzero = np.flatnonzero(column[rank:])
        if not len(nonzero):
            continue
        i = rank + nonzero[0]
        rows[[rank, i]] = rows[[i, rank]]
        inverse = pow(int(column[rank]), -1, prime)
        factors = column[rank + 1 :, None] * inverse % prime
        rows[rank + 1 :] = (rows[rank + 1 :] - factors * rows[rank]) % prime
        rank += 1
    return rank


def chsh_space() -> np.ndarray:
    """Return the 64 signed vectors that attain the CHSH maximum for the specified bases."""
    columns = np.zeros((256, 64), dtype=int)
    psi = target()
    for j, (h, k, c, d) in enumerate(product(range(2), range(2), range(4), range(4))):
        for bit in (0, 1):
            a = 2 * h + bit
            b0 = a ^ c ^ d
            flip = (c % 2) * (k ^ (b0 // 2))
            b = 2 * k + ((b0 % 2) ^ flip)
            columns[64 * a + 16 * b + 4 * c + d, j] = 8 * psi[a, b0, c, d] * (-1) ** (bit * flip)
    return columns


def bell_operator(plan: Plan) -> np.ndarray:
    operator = np.zeros((256, 256), dtype=complex)
    for row, scores in plan.items():
        bras = transform(row)
        operator += bras.conj().T @ (scores[:, None] * bras)
    return operator


def certificate(plan: Plan) -> int:
    """Check the null vector and rank after removal of all Hadamard factors."""
    compact = CHECKS[0] in plan
    space = chsh_space() if compact else None
    tests = []
    for row in CHECKS if compact else plan:
        if np.any(plan[row] > 0):
            raise ValueError("A forbidden event cannot have a positive score.")
        # Each nonzero entry in a row has the same magnitude. The phases are Gaussian units.
        bras = transform(row)[plan[row] < 0]
        if not len(bras):
            continue
        scaled = bras / np.max(abs(bras))
        integers = np.rint(scaled.real) + 1j * np.rint(scaled.imag)
        if not np.allclose(scaled, integers, atol=1e-12, rtol=0):
            raise ValueError("The measurement rows must have Gaussian integer phases.")
        if np.any(integers @ (8 * target().ravel())):
            raise ValueError("The target has a nonzero amplitude for a forbidden event.")
        tests.append(integers @ space if compact else integers)
    return modular_rank(np.vstack(tests))


def evaluate(plan: Plan) -> dict:
    local = local_bound(plan)
    ideal = sum(float(scores @ probabilities(row)) for row, scores in plan.items())
    white = sum(float(scores.mean()) for scores in plan.values())
    if not ideal > local > white:
        raise ValueError("The target score must exceed the local bound. White noise must score below it.")
    result = {
        "settings": len(plan),
        "bases": [len({row[p] for row in plan}) for p in range(4)],
        "local_bound": local,
        "target_score": ideal,
        "white_noise": white,
        "critical_visibility": (local - white) / (ideal - white),
    }
    if set(CHECKS).issubset(plan) or plan.keys() == set(loss_settings()):
        operator = bell_operator(plan)
        ev = np.linalg.eigvalsh(operator)
        rank = certificate(plan)
        if rank != (63 if CHECKS[0] in plan else 255) or abs(ev[-1] - ideal) > 1e-10:
            raise ValueError("The rank or the maximum score is incorrect.")
        result.update(rank_certificate=rank, spectral_gap=float(ev[-1] - ev[-2]))
        if Z in plan:
            # The exact null vector makes the ideal loss zero.
            result.update(target_score=0, critical_visibility=(local - white) / -white)
    return result


def search_checks() -> list[dict]:
    """Search two extra product measurements with at most eleven local bases in total."""
    space = chsh_space()
    candidates = {}
    choices = ("ZZ", "ZX", "XZ", "XX")
    for row in product(choices, ("XX", "XZ"), choices, choices):
        bad = probabilities(row) < 1e-20
        if bad.any():
            rows = transform(row)[bad] @ space
            candidates[row] = rows.T @ rows / 2
    original = list(chsh())
    results = []
    for a, b in combinations(candidates, 2):
        bases = [len({row[p] for row in [*original, a, b]}) for p in range(4)]
        if max(bases) > 3 or sum(bases) > 11:
            continue
        gap = float(np.linalg.eigvalsh(candidates[a] + candidates[b])[1])
        if gap > 1e-8:
            results.append({"checks": (a, b), "bases": bases, "restricted_gap": gap})
    return sorted(results, key=lambda row: -row["restricted_gap"])


def shot_budget(plan: Plan, report: dict, visibility: float) -> int | None:
    """Estimate the total shots for five standard errors at equal shots per setting."""
    if not 0 <= visibility <= 1:
        raise ValueError("The visibility must be between 0 and 1.")
    if visibility <= report["critical_visibility"] + 1e-12:
        return None
    variance = 0.0
    for row, scores in plan.items():
        law = visibility * probabilities(row) + (1 - visibility) / 256
        variance += float(law @ (scores - law @ scores) ** 2)
    mean = visibility * report["target_score"] + (1 - visibility) * report["white_noise"]
    margin = mean - report["local_bound"]
    return len(plan) * max(1, int(np.ceil(25 * variance / margin**2)))


TESTS = {f.__name__: f for f in (bell5_subset, chsh, six, binary, thirteen, symmetric, robust)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true", help="Search two additional settings for CHSH.")
    parser.add_argument(
        "--visibility", type=float, default=0.8, help="Specify the target fraction for the shot estimate."
    )
    parser.add_argument(
        "--optimize-loss", action="store_true", help="Solve the 13-setting linear program again."
    )
    args = parser.parse_args()
    results = {}
    for name, build in TESTS.items():
        plan = build()
        report = evaluate(plan)
        report["shots"] = shot_budget(plan, report, args.visibility)
        results[name] = report
    if args.search:
        results["search"] = search_checks()
    if args.optimize_loss:
        candidate = optimize_loss()
        results["optimized"] = evaluate(candidate)
        results["optimized"]["loss"] = [(-scores).tolist() for scores in candidate.values()]
    print(json.dumps({"visibility": args.visibility, "results": results}, indent=2, allow_nan=False))
