"""Build the circuits of a full qutrit Bell experiment from saved state records and estimate the Bell values.

One circuit per measurement setting of the audited Bell functional (reference_experiments): two_qutrit 9,
ghz3 12, ame43 13 settings. Each circuit is the state preparation of a record (circuit.qpy and the per-party
encoding in results.json) followed by ONE local two-qubit gate per party and the measurement:

- measured party: the gate maps the eigenvector of outcome j of the local observable (in the encoding of the
  record) to the basis state j and the leakage vector to 3. The decoder of the free encoding and the trailing
  single-party gates of the preparation are merged into this gate. A computational-basis measurement ignores
  a final diagonal gate, so the gate is synthesized up to a diagonal: at most 2 CX (exact synthesis if cheaper).
- spectator party (no observable in the setting): the gate only maps the leakage vector to 3 (at most 1 CX),
  so the postselection on valid codewords is the same as in the September 2026 campaign.

Outcomes use the convention of evaluate_reference_bell_values_from_counts: party k is measured into the
classical bits 2k and 2k+1, outcome = bit(2k) + 2 * bit(2k+1), and 3 is leakage.

For each processor the script routes every setting (hardware_prep.ROUTING_SEEDS seeds; fewest two-qubit gates,
then the largest success estimate), checks the ideal Bell value with the statevector, adds two readout
calibration circuits (|0...0> and |1...1> on all measured physical qubits), simulates everything with the noise
model of the fake backend and writes <output>/<processor>/{settings.qpy, settings_logical.qpy, bell.json,
sim_counts.json}. With several --record folders, each processor uses the record with the largest mean success
estimate of the routed settings; bell.json lists all candidates. The estimators are those of the September
campaign: raw conditional / unconditional and the same with the tensor-product readout correction.

    python scripts/bell_prep.py --state ghz3 --record quantum_circuits/ghz3/logical --output DIR
    python scripts/bell_prep.py analyze --bell DIR/ibm_heron_r2/bell.json --counts counts.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, qpy, transpile
from qiskit._accelerate.two_qubit_decompose import two_qubit_decompose_up_to_diagonal  # no public API in 2.1
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator, Statevector
from qiskit.synthesis import TwoQubitBasisDecomposer

from hardware_prep import _best_routing, _load
from qudits_on_qubits.bell_measurements import complete_isometry_to_unitary, ordered_qutrit_eigenbasis
from qudits_on_qubits.bell_measurements.postprocessing import compute_bell_value_from_counts
from qudits_on_qubits.evolution.architectures import ARCHITECTURES, backend
from qudits_on_qubits.evolution.state_workloads import GRAPH_STATES, layout
from qudits_on_qubits.reference_experiments import get_reference_experiment

SHOTS = 20000
SIM_SEED = 11
_EXACT = TwoQubitBasisDecomposer(CXGate())


def read_record(folder, state):
    """Return the preparation circuit and the (n, 4, 3) encodings of a record folder."""
    n, _, q = layout(state)
    prep = _load(Path(folder) / "circuit.qpy", n * q)
    encoding = json.loads((Path(folder) / "results.json").read_text())["encoding"]
    encodings = np.asarray(encoding["real"]) + 1j * np.asarray(encoding["imag"])
    if encodings.shape != (n, 1 << q, 3):
        raise ValueError(f"{folder}: encoding shape {encodings.shape}, expected {(n, 1 << q, 3)}")
    return prep, encodings


def split_suffix(prep, n, q):
    """Split the preparation into a body and, per party, the unitary of its trailing single-party gates."""
    blocked, body, suffix = set(), [], {k: [] for k in range(n)}
    for item in reversed(prep.data):
        qubits = [prep.find_bit(bit).index for bit in item.qubits]
        parties = {index // q for index in qubits}
        if len(parties) == 1 and not blocked & set(qubits) and item.operation.name != "barrier":
            suffix[parties.pop()].append(item)
        else:
            blocked |= set(qubits)
            body.append(item)
    trunk = prep.copy_empty_like()
    for item in reversed(body):
        trunk.append(item)
    unitaries = []
    for k in range(n):
        local = QuantumCircuit(q)
        for item in reversed(suffix[k]):
            local.append(item.operation, [prep.find_bit(bit).index - k * q for bit in item.qubits])
        unitaries.append(Operator(local).data)
    return trunk, unitaries


def measurement_unitary(encoding, observable, suffix):
    """Return M with M S^dag E v_j = |j> and M S^dag leak = |3> (S = suffix, v_j = eigenvector of outcome j).

    The trunk stops before the suffix, so it gives S^dag times the state of the record."""
    basis, _ = ordered_qutrit_eigenbasis(np.asarray(observable, dtype=complex))
    leak = complete_isometry_to_unitary(encoding)[:, 3]
    return np.column_stack([encoding @ basis, leak]).conj().T @ suffix


def synthesize_measurement(unitary):
    """Return a 2-qubit circuit C with |<x|C|psi>| = |<x|U|psi>| for all x: exact or up to a final diagonal."""
    _, data = two_qubit_decompose_up_to_diagonal(unitary)
    up_to_diagonal = QuantumCircuit._from_circuit_data(data)
    exact = _EXACT(unitary)
    return exact if exact.count_ops().get("cx", 0) <= up_to_diagonal.count_ops().get("cx", 0) else up_to_diagonal


def leakage_detector(vector):
    """Return a 2-qubit circuit (at most 1 CX) that maps the state vector (Qiskit order) to |11>, up to phase."""
    # psi[i1, i0] with i0 = qubit 0; the SVD gives the Schmidt form sum_s sigma_s |a_s>_1 |b_s>_0.
    a, sigma, bh = np.linalg.svd(np.asarray(vector, dtype=complex).reshape(2, 2))
    circuit = QuantumCircuit(2)
    circuit.unitary(bh.conj(), [0])  # |b_s> -> |s> on qubit 0
    circuit.unitary(a.conj().T, [1])  # |a_s> -> |s> on qubit 1
    if sigma[1] > 1e-12:
        circuit.cx(0, 1)  # sigma_0 |00> + sigma_1 |11> -> (sigma_0 |0> + sigma_1 |1>)_0 |0>_1
        circuit.ry(np.pi - 2 * np.arctan2(sigma[1], sigma[0]), 0)  # -> |1>_0 |0>_1
    else:
        circuit.x(0)
    circuit.x(1)
    return circuit


def bell_data(state):
    """Return the ordered settings, the observables {label: 3x3}, the ideal value and the classical bound."""
    spec = get_reference_experiment(state)
    observables = {item.label: item.as_array() for item in spec.observables}
    return (list(spec.measurement_settings()), observables, spec.expected.ideal_bell_value,
            spec.bell_functional.classical_bound)


def setting_circuits(state, prep, encodings):
    """Return {setting: logical circuit with measurement} and {setting: CX count of each local gate}."""
    n, _, q = layout(state)
    settings, observables, _, _ = bell_data(state)
    trunk, suffixes = split_suffix(prep, n, q)
    circuits, local_cx = {}, {}
    for setting in settings:
        circuit = trunk.copy()
        cost = []
        for k, label in enumerate(setting):
            if label is None:
                leak = complete_isometry_to_unitary(encodings[k])[:, 3]
                local = leakage_detector(suffixes[k].conj().T @ leak)
            else:
                local = synthesize_measurement(measurement_unitary(encodings[k], observables[label], suffixes[k]))
            cost.append(local.count_ops().get("cx", 0))
            circuit.compose(local, qubits=[k * q, k * q + 1], inplace=True)
        circuit.add_register(ClassicalRegister(n * q, "qutrit_meas"))
        circuit.measure(range(n * q), range(n * q))
        circuits[setting], local_cx[setting] = circuit, cost
    return circuits, local_cx


def bit_indices(state):
    return [(2 * k, 2 * k + 1) for k in range(layout(state)[0])]


def bell_values(state, weights_by_setting):
    """Return the September estimators from counts or quasi-probabilities (float weights per bitstring):
    conditional (postselected on valid codewords), unconditional (leakage scores 0) and the leakage rate."""
    spec = get_reference_experiment(state)
    terms = [{"coeff": term.sampling_coefficient(), "settings": spec.setting_for_term(term),
              "powers": spec.powers_for_term(term)} for term in spec.bell_functional.terms]
    options = {"d": 3, "outcome_map": dict(spec.outcome_convention.measurement_basis_index_map)}
    indices = {setting: bit_indices(state) for setting in weights_by_setting}
    conditional = compute_bell_value_from_counts(weights_by_setting, terms, indices, **options)
    unconditional = compute_bell_value_from_counts(weights_by_setting, terms, indices, discard_leakage=False,
                                                   renormalize_after_discard=False, **options)
    total = sum(sum(weights.values()) for weights in weights_by_setting.values())
    leaked = sum(w for weights in weights_by_setting.values() for key, w in weights.items()
                 if any(int(key[-1 - a]) and int(key[-1 - b]) for a, b in bit_indices(state)))
    return {"conditional": float(np.real(conditional)), "unconditional": float(np.real(unconditional)),
            "leakage_rate": float(leaked / total)}


def ideal_bell(state, circuits):
    """Return the Bell values of the noiseless circuits (statevector probabilities as weights)."""
    weights = {setting: Statevector(circuit.remove_final_measurements(inplace=False)).probabilities_dict()
               for setting, circuit in circuits.items()}
    return bell_values(state, weights)


def calibration_circuits(name, routed):
    """Return the measured physical qubits and the readout calibration circuits |0...0> and |1...1> on them."""
    width = next(iter(routed.values())).num_qubits
    qubits = sorted({q for circuit in routed.values() for q in _physical(circuit)})
    circuits = []
    for flip in (0, 1):
        circuit = QuantumCircuit(width, len(qubits), name=f"readout_cal{flip}")
        if flip:
            circuit.x(qubits)
        circuit.measure(qubits, range(len(qubits)))
        circuits.append(transpile(circuit, target=backend(name).target, initial_layout=list(range(width)),
                                  optimization_level=0))
    return qubits, circuits


def readout_inverses(qubits, cal0, cal1):
    """Return {physical qubit: inverse 2x2 confusion matrix} from the counts of the two calibration circuits."""
    def ones(counts, j):
        return sum(v for k, v in counts.items() if k[-1 - j] == "1") / sum(counts.values())
    inverses = {}
    for j, qubit in enumerate(qubits):
        p10, p11 = ones(cal0, j), ones(cal1, j)
        matrix = np.array([[1 - p10, 1 - p11], [p10, p11]])  # [observed, prepared]
        if abs(np.linalg.det(matrix)) < 0.2:
            raise ValueError(f"readout of qubit {qubit} is too ill-conditioned for the correction")
        inverses[qubit] = np.linalg.inv(matrix)
    return inverses


def mitigate(counts, physical, inverses):
    """Return quasi-probability weights: the tensor-product inverse readout channel applied to the counts."""
    width = len(physical)
    vector = np.zeros(1 << width)
    for key, value in counts.items():
        vector[int(key, 2)] += value
    tensor = vector.reshape([2] * width)
    for bit, qubit in enumerate(physical):  # classical bit `bit` is axis width-1-bit of the tensor
        axis = width - 1 - bit
        tensor = np.moveaxis(np.tensordot(inverses[qubit], tensor, axes=([1], [axis])), 0, axis)
    return {format(i, f"0{width}b"): float(w) for i, w in enumerate(tensor.reshape(-1)) if abs(w) > 1e-12}


def _run(device, circuit, shots):
    raw = device.run(circuit, shots=shots, seed_simulator=SIM_SEED).result().get_counts()
    return {key.replace(" ", ""): value for key, value in raw.items()}


def simulate(state, routed, name, shots=SHOTS):
    """Run the settings and the readout calibration on the noisy fake backend; return the Bell values and counts."""
    device = backend(name)
    counts = {setting: _run(device, circuit, shots) for setting, circuit in routed.items()}
    qubits, calibration = calibration_circuits(name, routed)
    cal_counts = [_run(device, circuit, shots) for circuit in calibration]
    values = bell_values(state, counts)
    inverses = readout_inverses(qubits, *cal_counts)
    corrected = bell_values(state, {s: mitigate(c, _physical(routed[s]), inverses) for s, c in counts.items()})
    values.update({f"readout_{k}": v for k, v in corrected.items() if k != "leakage_rate"})
    return values, counts, (qubits, calibration, cal_counts)


def _summary(costs, local_cx):
    def mean(key):
        return float(np.mean([c[key] for c in costs.values()]))
    return {"mean_routed_two_qubit_count": mean("routed_two_qubit_count"),
            "max_routed_two_qubit_count": int(max(c["routed_two_qubit_count"] for c in costs.values())),
            "mean_routed_two_qubit_depth": mean("routed_two_qubit_depth"),
            "mean_success_estimate": mean("routed_success_estimate"),
            "mean_local_cx": float(np.mean([sum(v) for v in local_cx.values()]))}


def candidate(state, folder, name):
    """Build, check and route the settings of one record on one processor."""
    _, _, ideal_value, _ = bell_data(state)
    prep, encodings = read_record(folder, state)
    circuits, local_cx = setting_circuits(state, prep, encodings)
    ideal = ideal_bell(state, circuits)
    if abs(ideal["conditional"] - ideal_value) > 1e-6 or ideal["leakage_rate"] > 1e-6:
        raise ValueError(f"{folder}: ideal Bell value {ideal}, expected {ideal_value}")
    routed, costs = {}, {}
    for setting, circuit in circuits.items():
        routed[setting], costs[setting] = _best_routing(circuit, name)
    summary = {"record": str(folder), "prep_cz": prep.count_ops().get("cz", 0), **_summary(costs, local_cx)}
    return summary, (circuits, routed, costs, local_cx)


def run_processor(state, records, name, output, shots=SHOTS):
    """Choose the record, simulate and write the Bell circuits of one processor."""
    settings, _, ideal_value, classical = bell_data(state)
    built = [candidate(state, folder, name) for folder in records]
    best, (circuits, routed, costs, local_cx) = max(
        built, key=lambda item: (item[0]["mean_success_estimate"], -item[0]["mean_routed_two_qubit_count"]))
    simulated, counts, (cal_qubits, calibration, cal_counts) = simulate(state, routed, name, shots)
    folder = Path(output) / name
    folder.mkdir(parents=True, exist_ok=True)
    # analyze --counts input: settings in order, then the two calibration circuits
    (folder / "sim_counts.json").write_text(json.dumps([counts[s] for s in settings] + cal_counts))
    with (folder / "settings.qpy").open("wb") as stream:
        qpy.dump([routed[s] for s in settings] + calibration, stream)
    with (folder / "settings_logical.qpy").open("wb") as stream:
        qpy.dump([circuits[s] for s in settings], stream)
    report = {
        "state": state, "processor": name, "description": ARCHITECTURES[name][1],
        "ideal_bell_value": ideal_value, "classical_bound": classical, "shots_per_setting_simulated": shots,
        "simulated": simulated, **best,
        "settings": [{"labels": list(s), "qutrit_clbits": bit_indices(state), "local_cx": local_cx[s],
                      **costs[s], "physical_qubits": _physical(routed[s])} for s in settings],
        "calibration": {"physical_qubits": cal_qubits, "clbit_j_measures": "physical_qubits[j]",
                        "circuits": ["readout_cal0 (all |0>)", "readout_cal1 (all |1>)"]},
        "candidates": [summary for summary, _ in built],
        "outcome_convention": "party k -> clbits (2k, 2k+1); outcome = bit(2k) + 2*bit(2k+1); 3 = leakage",
        "files": {"settings.qpy": "routed native circuits with measurement, one per setting in the order of"
                                  " 'settings', then readout_cal0 and readout_cal1",
                  "settings_logical.qpy": "the setting circuits before routing (cx/cz + 1q gates)",
                  "sim_counts.json": "noisy fake-backend counts in the order of settings.qpy"},
    }
    (folder / "bell.json").write_text(json.dumps(report, indent=1))
    return report


def _physical(circuit):
    layout_ = circuit.layout
    return None if layout_ is None else [int(q) for q in layout_.final_index_layout(filter_ancillas=True)]


def analyze(bell_json, counts_json):
    """Return the Bell values of QPU counts: a list of count dicts in the order of settings.qpy.

    With the two calibration count sets at the end, the readout-corrected values are added as well.
    """
    report = json.loads(Path(bell_json).read_text())
    counts = [{k.replace(" ", ""): int(v) for k, v in c.items()} for c in json.loads(Path(counts_json).read_text())]
    size = len(report["settings"])
    if len(counts) not in (size, size + 2):
        raise ValueError(f"{len(counts)} count sets for {size} settings (+2 calibration sets)")
    by_setting = {tuple(item["labels"]): c for item, c in zip(report["settings"], counts)}
    values = bell_values(report["state"], by_setting)
    if len(counts) == size + 2:
        inverses = readout_inverses(report["calibration"]["physical_qubits"], counts[size], counts[size + 1])
        corrected = bell_values(report["state"], {
            tuple(item["labels"]): mitigate(c, item["physical_qubits"], inverses)
            for item, c in zip(report["settings"], counts)})
        values.update({f"readout_{k}": v for k, v in corrected.items() if k != "leakage_rate"})
    return values


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "analyze":
        parser = argparse.ArgumentParser(description="Bell values from QPU counts.")
        parser.add_argument("--bell", type=Path, required=True)
        parser.add_argument("--counts", type=Path, required=True)
        args = parser.parse_args(argv[1:])
        print(json.dumps(analyze(args.bell, args.counts), indent=1))
        return 0
    parser = argparse.ArgumentParser(description="Build and simulate the circuits of a full Bell experiment.")
    parser.add_argument("--state", choices=GRAPH_STATES, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True,
                        help="Record folder with circuit.qpy and results.json; repeat to compare records.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processor", action="append", choices=tuple(ARCHITECTURES))
    parser.add_argument("--shots", type=int, default=SHOTS)
    args = parser.parse_args(argv)
    for name in args.processor or ARCHITECTURES:
        report = run_processor(args.state, args.record, name, args.output, args.shots)
        print(name, report["record"], json.dumps({k: report[k] for k in (
            "prep_cz", "mean_routed_two_qubit_count", "mean_success_estimate", "simulated")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
