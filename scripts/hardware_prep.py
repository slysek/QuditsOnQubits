"""Prepare QPU runs of a saved state circuit and estimate their statistics with the fake-backend noise.

For each processor the script builds three measured circuits from the record (circuit.qpy, decoder.qpy):

- z:       preparation + decoder to the canonical encoding, then measurement (qudit levels, leakage);
- fourier: the same plus a qudit Fourier gate on each party (second basis for correlation checks);
- mirror:  preparation, barrier, inverse preparation, then measurement (survival of |0...0>);
- z_raw, x_raw: preparation only, measured in Z or (after H) in X on every qubit. No decoder, so
  the cost is the preparation alone; the ideal distribution comes from the encoded statevector;
- witness_a, witness_b (stabilizer states only): two product bases in which complementary stabilizer
  subgroups are diagonal, so the fidelity is at least P_a + P_b - 1, where P is the probability of an
  outcome that the ideal state allows. Two-colourable qutrit graph states use the qutrit Fourier gate on
  one colour class; AME(4,4) and AME(6,4) (qubit CSS states in the canonical encoding) use Z and H on all qubits.

Each circuit is routed with ROUTING_SEEDS seeds (fewest two-qubit gates, then the largest success
estimate). The noisy simulation runs on the fake backend (backend.run with its noise model). The ideal
distribution comes from the statevector. Output: <out>/<processor>/<kind>.qpy and stats.json.

    python scripts/hardware_prep.py --state ame43 --record quantum_circuits/ame43/iqm_garnet --output DIR
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from qiskit import qpy
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector, hellinger_fidelity
from qiskit.transpiler.passes import RemoveBarriers

from qudits_on_qubits.evolution.architectures import ARCHITECTURES, _costs, backend, route
from qudits_on_qubits.evolution.encodings import canonical_encoding
from qudits_on_qubits.evolution.state_workloads import AME44, AME64, GRAPH_STATES, STATES, _spec, layout

ROUTING_SEEDS = 8
SHOTS = 4000
SIM_SEED = 11


def _load(path, width):
    with path.open("rb") as stream:
        circuit, = qpy.load(stream)
    if circuit.num_qubits != width:
        raise ValueError(f"{path} has {circuit.num_qubits} qubits, expected {width}")
    return circuit


def fourier_unitary(d, q):
    """Return the q-qubit unitary that is the qudit Fourier gate on the code space and I elsewhere."""
    code = canonical_encoding(d)
    omega = np.exp(2j * np.pi / d)
    f = np.array([[omega ** (j * k) for k in range(d)] for j in range(d)]) / np.sqrt(d)
    return code @ f @ code.conj().T + np.eye(1 << q) - code @ code.conj().T


def colour_classes(state):
    """Return the two colour classes of a two-colourable qutrit graph state (party 0 in the first)."""
    edges = [(a, b) for a, b, _ in _spec(state).weighted_edges]
    colour = {0: 0}
    while len(colour) < layout(state)[0]:
        a, b = next((a, b) for a, b in edges + [(b, a) for a, b in edges] if (a in colour) != (b in colour))
        known, new = (a, b) if a in colour else (b, a)
        colour[new] = 1 - colour[known]
    if any(colour[a] == colour[b] for a, b in edges):
        raise ValueError(f"{state} is not two-colourable")
    return [sorted(k for k in colour if colour[k] == c) for c in (0, 1)]


def logical_circuits(state, prep, decoder):
    """Return the unmeasured logical circuits {kind: circuit} of the three experiments."""
    n, d, q = layout(state)
    decoded = prep.compose(decoder) if decoder is not None else prep.copy()
    fourier = decoded.copy()
    gate = UnitaryGate(fourier_unitary(d, q), label=f"F{d}")
    for party in range(n):
        fourier.append(gate, list(range(party * q, (party + 1) * q)))
    mirror = prep.copy()
    mirror.barrier()  # keeps the transpiler from cancelling the preparation against its inverse
    mirror.compose(prep.inverse(), inplace=True)
    x_raw = prep.copy()
    x_raw.h(range(n * q))
    circuits = {"z": decoded, "fourier": fourier, "mirror": mirror, "z_raw": prep, "x_raw": x_raw}
    if state in GRAPH_STATES:
        for name, parties in zip(("witness_a", "witness_b"), colour_classes(state)):
            circuits[name] = decoded.copy()
            for party in parties:
                circuits[name].append(gate, list(range(party * q, (party + 1) * q)))
    elif state in (AME44, AME64):  # uniform superpositions over binary linear codes (CSS states)
        circuits["witness_a"] = decoded
        circuits["witness_b"] = decoded.copy()
        circuits["witness_b"].h(range(n * q))
    return circuits


def leakage(counts, n, d, q):
    """Return the shot fraction with at least one party outside the code space (level >= d)."""
    bad = sum(value for key, value in counts.items()
              if any((int(key, 2) >> (party * q)) & ((1 << q) - 1) >= d for party in range(n)))
    return bad / sum(counts.values())


def _best_routing(measured, name):
    device = backend(name)
    best = None
    for seed in range(ROUTING_SEEDS):
        routed = route(measured, name, seed)
        costs = _costs(RemoveBarriers()(routed.remove_final_measurements(inplace=False)), device)
        key = (costs["routed_two_qubit_count"], -costs["routed_success_estimate"])
        if best is None or key < best[0]:
            best = (key, routed, {**costs, "routed_seed": seed})
    return best[1], best[2]


def run_processor(state, circuits, name, output, shots=SHOTS, record=None):
    """Route, simulate with noise and write the circuits and the statistics of one processor."""
    n, d, q = layout(state)
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    stats = {"processor": ARCHITECTURES[name][1], "record": None if record is None else str(record), "shots": shots,
             "experiments": {}}
    for kind, logical in circuits.items():
        measured = logical.copy()
        measured.measure_all()
        routed, costs = _best_routing(measured, name)
        with (folder / f"{kind}.qpy").open("wb") as stream:
            qpy.dump(routed, stream)
        ideal = Statevector(logical).probabilities_dict()
        raw = backend(name).run(routed, shots=shots, seed_simulator=SIM_SEED).result().get_counts()
        counts = {key.replace(" ", ""): value for key, value in raw.items()}
        keys = set(ideal) | set(counts)
        entry = {**costs, "hellinger_fidelity": hellinger_fidelity(ideal, counts),
                 "tvd": 0.5 * sum(abs(ideal.get(k, 0.0) - counts.get(k, 0) / shots) for k in keys)}
        # The probability of an outcome that the ideal state allows (the stabilizer test of a witness setting).
        entry["pass_probability"] = sum(counts.get(k, 0) for k, v in ideal.items() if v > 1e-9) / shots
        if kind == "mirror":
            entry["survival"] = counts.get("0" * logical.num_qubits, 0) / shots
        elif not kind.endswith("_raw"):
            entry["leakage"] = leakage(counts, n, d, q)
        stats["experiments"][kind] = entry
    experiments = stats["experiments"]
    if "witness_a" in experiments and "witness_b" in experiments:
        stats["fidelity_lower_bound"] = (experiments["witness_a"]["pass_probability"]
                                         + experiments["witness_b"]["pass_probability"] - 1)
        # A biseparable state has at most 1/d overlap with an AME state (every party is maximally mixed).
        stats["genuine_multipartite_entanglement"] = stats["fidelity_lower_bound"] > 1 / d
    (folder / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build measured QPU circuits and simulate them with noise.")
    parser.add_argument("--state", choices=STATES, required=True)
    parser.add_argument("--record", type=Path, required=True, help="Folder with circuit.qpy and decoder.qpy.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processor", action="append", choices=tuple(ARCHITECTURES))
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--kind", action="append", help="Run only these experiments (default: all).")
    args = parser.parse_args(argv)
    n, _, q = layout(args.state)
    prep = _load(args.record / "circuit.qpy", n * q)
    decoder = _load(args.record / "decoder.qpy", n * q) if (args.record / "decoder.qpy").is_file() else None
    circuits = logical_circuits(args.state, prep, decoder)
    if args.kind:
        unknown = set(args.kind) - set(circuits)
        if unknown:
            parser.error(f"Unknown experiments {sorted(unknown)}; use {sorted(circuits)}")
        circuits = {kind: circuits[kind] for kind in args.kind}
    keep = ("routed_two_qubit_count", "routed_success_estimate", "hellinger_fidelity", "leakage", "survival")
    for name in args.processor or ARCHITECTURES:
        try:
            stats = run_processor(args.state, circuits, name, args.output, args.shots, args.record)
        except Exception as exc:  # one processor can fail (for example a too small device) without the others
            print(f"{name}: FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            continue
        print(name, "F >=", round(stats.get("fidelity_lower_bound", float("nan")), 4), json.dumps({kind: {m: round(v, 4) for m, v in entry.items() if m in keep}
                                for kind, entry in stats["experiments"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
