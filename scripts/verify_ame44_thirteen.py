"""Verify the 13-setting AME(4,4) proof with integers and the Python standard library."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "experiment_inputs/ame44/loss13.txt"
SETTINGS = [
    "0000",
    "1100",
    "1010",
    "1001",
    "0110",
    "0101",
    "0011",
    "2200",
    "2020",
    "2002",
    "0220",
    "0202",
    "0022",
]
WORDS = tuple(map("".join, product("0123", repeat=4)))
Actions = tuple[str, str, str]
Costs = dict[str, tuple[int, ...]]

# Independent transcription of the rows of H_s in Eq. (1) of AME44_Bell_notes.pdf.
SIGNS = (
    "+--+++---+-+----",
    "++-+---+-+---+++",
    "---++----+----+-",
    "--+-+++-+---+-++",
)
STATE = {
    (a, a ^ s, c, c ^ s): 1 if SIGNS[s][4 * a + c] == "+" else -1 for a, s, c in product(range(4), repeat=3)
}

# Each column gives the four local outputs ABCD for one input, in order 0, 1, 2.
WITNESSES = (
    ("0001", "0101", "0020"),
    ("0213", "0313", "0300"),
    ("1010", "0100", "0120"),
    ("0132", "0032", "0033"),
    ("0110", "0100", "0122"),
    ("1230", "0221", "0003"),
    ("1302", "0313", "0312"),
    ("0022", "0032", "0020"),
    ("0202", "0313", "0211"),
    ("0022", "0032", "0121"),
    ("0220", "0221", "0333"),
    ("0022", "0032", "0120"),
    ("0202", "0313", "0201"),
)
# These seven events connect the eight sectors with even high-bit parity.
LINKS = (
    ("2200", "0011"),
    ("2020", "0111"),
    ("0220", "1001"),
    ("2002", "0022"),
    ("2200", "0233"),
    ("2020", "0333"),
    ("0220", "3023"),
)


def read_costs(table: Path = TABLE) -> Costs:
    lines = table.read_text(encoding="ascii").splitlines()
    if len(lines) != 13 or any(len(row) != 256 or set(row) - set("012345678") for row in lines):
        raise ValueError("The loss table must contain 13 rows of 256 digits from 0 to 8.")
    return {x: tuple(map(int, row)) for x, row in zip(SETTINGS, lines, strict=True)}


def outcome(setting: str, actions: Actions) -> str:
    return "".join(actions[int(x)][p] for p, x in enumerate(setting))


def group_losses(costs: Costs, fixed: int, group: list[str]) -> list[int]:
    """Select the active pair from a response word and both other outputs from the fixed word."""
    masks = [(costs[x], int("".join("0" if k == "0" else "3" for k in x), 4)) for x in group]
    return [sum(row[(fixed & ~mask) | (word & mask)] for row, mask in masks) for word in range(256)]


def classical(costs: Costs) -> dict:
    """The two groups share only the responses to input 0."""
    minima, maxima = Counter(), Counter()
    triples = Counter()
    for z, base in enumerate(costs["0000"]):
        u = group_losses(costs, z, SETTINGS[1:7])
        v = group_losses(costs, z, SETTINGS[7:])
        lo, hi = (min(u), min(v)), (max(u), max(v))
        triples[(base, *lo)] += 1
        minima[base + sum(lo)] += u.count(lo[0]) * v.count(lo[1])
        maxima[base + sum(hi)] += u.count(hi[0]) * v.count(hi[1])
    for actions, expected in (
        (("0000", "0023", "0100"), min(minima)),
        (("0000", "0100", "0000"), max(maxima)),
    ):
        loss = sum(row[int(outcome(x, actions), 4)] for x, row in costs.items())
        if loss != expected:
            raise ValueError("The local strategy does not attain the stated bound.")
    return {
        "classical_min": -max(maxima),
        "classical_max": -min(minima),
        "classical_min_count": maxima[max(maxima)],
        "classical_max_count": minima[min(minima)],
        "minimum_loss_triples": [(*key, count) for key, count in sorted(triples.items())],
    }


def high(word: tuple[int, ...]) -> int:
    return sum((bit >> 1) << (3 - p) for p, bit in enumerate(word))


def amplitude(setting: str, result: str, sector: int | None = None) -> tuple[int, int]:
    """Return real and imaginary parts after removal of all common normalization factors."""
    digits = tuple(map(int, result))
    sums = [0, 0, 0, 0]
    for levels, sign in STATE.items():
        if sector is not None and high(levels) != sector:
            continue
        exponent = 0
        for p, (x, a, j) in enumerate(zip(setting, digits, levels)):
            if (x == "0" and a != j) or (x == "1" and (a ^ j) & 2):
                break
            if x == "1":
                exponent += 2 * (a & j & 1)
            if x == "2":
                exponent += 2 * (a & j).bit_count() + (j & 1)
                if p == 3 and j == 3:
                    exponent += 2
        else:
            sums[exponent % 4] += sign
    return sums[0] - sums[2], sums[1] - sums[3]


def check_target(costs: Costs) -> int:
    count = 0
    for setting, row in costs.items():
        for word, penalty in zip(WORDS, row, strict=True):
            if penalty:
                if amplitude(setting, word) != (0, 0):
                    raise ValueError(f"The penalized event {word}|{setting} has a nonzero amplitude.")
                count += 1
    return count


def check_sectors(costs: Costs) -> list[tuple[str, str]]:
    """Check the parity constraints, low-bit relations and the spanning tree in the proof."""
    blocks = {x: set() for x in SETTINGS[1:4]}
    for i, word in enumerate(WORDS):
        levels = tuple(map(int, word))
        if high(levels).bit_count() % 2:
            if not costs["1001"][i]:
                raise ValueError("The first group must exclude odd high-bit parity.")
            continue
        if sum(levels) % 2 and not costs["0000"][i]:
            raise ValueError("Input 0000 must exclude odd low-bit parity in each remaining sector.")
        for x, seen in blocks.items():
            if costs[x][i]:
                seen.add(tuple(j if k == "0" else j >> 1 for k, j in zip(x, levels)))
    if any(len(seen) != 8 * 4 for seen in blocks.values()):
        raise ValueError("A low-bit relation is missing.")

    sectors = {high(levels) for levels in STATE}
    connected = {0}
    edges = []
    for x, word in LINKS:
        pair = sorted(h for h in sectors if amplitude(x, word, h) != (0, 0))
        if not costs[x][int(word, 4)] or len(pair) != 2 or len(connected.intersection(pair)) != 1:
            raise ValueError("The event must connect exactly one new sector.")
        connected.update(pair)
        edges.append(tuple(f"{h:04b}" for h in pair))
    if connected != sectors:
        raise ValueError("The relations must connect all sectors.")
    return edges


def failure_sets() -> list[list[str]]:
    """Find all zero-probability responses of each witness among the 81 joint settings."""
    settings = list(map("".join, product("012", repeat=4)))
    seen = set()
    failures = []
    for requested, actions in zip(SETTINGS, WITNESSES, strict=True):
        failed = [x for x in settings if amplitude(x, outcome(x, actions)) == (0, 0)]
        if requested not in failed or seen.intersection(failed):
            raise ValueError("Each witness must have a separate set of forbidden responses.")
        seen.update(failed)
        failures.append(failed)
    return failures


def verify() -> dict:
    costs = read_costs()
    count = check_target(costs)
    edges = check_sectors(costs)
    failures = failure_sets()
    report = classical(costs)
    if (report["classical_min"], report["classical_max"], count) != (-64, -8, 1460):
        raise ValueError("The bounds or the event count differ from the proof.")
    return {
        **report,
        "quantum_max": 0,
        "penalized_events": count,
        "sector_edges": edges,
        "failure_sets": failures,
        "minimum_settings_for_algebraic_violation": len(failures),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
