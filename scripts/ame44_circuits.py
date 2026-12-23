"""Export logical AME(4,4) Bell circuits or score one counts dictionary per circuit."""

import json
from argparse import ArgumentParser
from functools import cache
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.quantum_info import Operator, Statevector

if __package__:
    from . import search_ame44_bell as bell
else:
    import search_ame44_bell as bell


@cache
def readout(party: int, name: str) -> QuantumCircuit:
    """Compile each basis separately so that the local gate depends only on the local input."""
    matrix = bell.basis(party, name)
    change = QuantumCircuit(2)
    change.unitary(matrix, [0, 1])
    gates = transpile(change, basis_gates=["u", "cz"], optimization_level=1, seed_transpiler=0)
    if not np.allclose(np.abs(Operator(gates).data @ matrix.conj().T), np.eye(4), atol=1e-10):
        raise ValueError("The compiled circuit changes the local measurement.")
    return gates


def export(name: str, plan: bell.Plan, output: Path) -> dict:
    """Check all 256 outcome probabilities in each circuit before export."""
    with (bell.INPUTS / "canonical.qpy").open("rb") as stream:
        (prep,) = qpy.load(stream)
    if not Statevector.from_instruction(prep).equiv(bell.target().T.ravel()):
        raise ValueError("The preparation circuit does not produce the signed AME(4,4) state.")
    circuits, entries = [], []
    for i, (row, scores) in enumerate(plan.items()):
        circuit = prep.copy(name=f"{name}_{i}")
        for p, label in enumerate(row):
            circuit.compose(readout(p, label), [2 * p, 2 * p + 1], inplace=True)
        actual = Statevector.from_instruction(circuit).probabilities()
        expected = bell.probabilities(row).reshape((4,) * 4).T.ravel()
        if not np.allclose(actual, expected, atol=1e-12, rtol=0):
            raise ValueError(f"The probabilities differ for circuit {i}.")
        circuit.measure_all()
        circuits.append(circuit)
        weights = scores.reshape((4,) * 4).T.ravel()
        entries.append({"bases": row, "weights": weights.tolist()})
    report = bell.evaluate(plan)
    report["cz"] = [circuit.count_ops().get("cz", 0) for circuit in circuits]
    data = {
        "state": "ame44_bell",
        "test": name,
        "parties": "ABCD",
        "index": "a + 4*b + 16*c + 64*d",
        "report": report,
        "rows": entries,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "circuits.qpy").open("wb") as stream:
        qpy.dump(circuits, stream)
    (output / "settings.json").write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    return report


def score_counts(rows: list[dict], counts: list[dict[str, int]]) -> float:
    """Use every shot. Sum the mean scores of the individual settings."""
    if not isinstance(counts, list) or len(counts) != len(rows):
        raise ValueError("Supply one counts dictionary for each circuit in order.")
    score = 0.0
    for row, group in zip(rows, counts, strict=True):
        weights = row.get("weights") if isinstance(row, dict) else None
        if (
            not isinstance(weights, list)
            or len(weights) != 256
            or any(type(w) not in (int, float) or not np.isfinite(w) for w in weights)
        ):
            raise ValueError("Each circuit requires 256 finite weights.")
        if not isinstance(group, dict) or not group:
            raise ValueError("Each circuit must have counts.")
        weighted = shots = 0
        for key, n in group.items():
            if (
                not isinstance(key, str)
                or len(key) != 8
                or set(key) - {"0", "1"}
                or type(n) is not int
                or n < 0
            ):
                raise ValueError("Use eight binary digits and a nonnegative integer count.")
            weighted += weights[int(key, 2)] * n
            shots += n
        if not shots:
            raise ValueError("Each circuit must have at least one shot.")
        score += weighted / shots
    return score


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--counts", type=Path, help="Score the counts for a single exported test.")
    args = parser.parse_args()
    if args.counts:
        settings = json.loads((args.directory / "settings.json").read_text())
        print(score_counts(settings["rows"], json.loads(args.counts.read_text())))
    else:
        results = {name: export(name, build(), args.directory / name) for name, build in bell.TESTS.items()}
        (args.directory / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
