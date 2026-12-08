from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, random_statevector, random_unitary

SCRIPTS = Path(__file__).parents[1] / "scripts"


def _bell_prep():
    sys.path.insert(0, str(SCRIPTS))  # bell_prep imports hardware_prep from the same folder
    spec = spec_from_file_location("bell_prep", SCRIPTS / "bell_prep.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measurement_synthesis_matches_up_to_a_final_diagonal():
    bell_prep = _bell_prep()
    for seed in range(5):
        unitary = random_unitary(4, seed=seed).data
        circuit = bell_prep.synthesize_measurement(unitary)
        assert circuit.count_ops().get("cx", 0) <= 2
        product = Operator(circuit).data @ unitary.conj().T
        assert np.allclose(np.abs(product), np.eye(4), atol=1e-8)  # diagonal of phases only


def test_leakage_detector_maps_the_vector_to_11_with_at_most_one_cx():
    bell_prep = _bell_prep()
    for vector in [random_statevector(4, seed=1).data, np.kron([0.6, 0.8], [1, 0]).astype(complex)]:
        circuit = bell_prep.leakage_detector(vector)
        assert circuit.count_ops().get("cx", 0) <= 1
        assert abs(abs(Statevector(vector).evolve(circuit).data[3]) - 1) < 1e-9


def test_split_suffix_keeps_the_circuit_unitary():
    bell_prep = _bell_prep()
    prep = QuantumCircuit(4)
    prep.h(0)
    prep.cz(0, 2)  # crosses parties: blocks qubits 0 and 2
    prep.cz(0, 1)  # party 0 only, after the last crossing gate: suffix of party 0
    prep.rx(0.3, 3)  # party 1 only: suffix of party 1
    trunk, suffixes = bell_prep.split_suffix(prep, 2, 2)
    assert [item.operation.name for item in trunk.data] == ["h", "cz"]
    rebuilt = trunk.copy()
    rebuilt.unitary(suffixes[0], [0, 1])
    rebuilt.unitary(suffixes[1], [2, 3])
    assert Operator(rebuilt).equiv(Operator(prep))


def test_two_qutrit_record_reaches_the_ideal_bell_value():
    bell_prep = _bell_prep()
    record = Path(__file__).parents[1] / "quantum_circuits" / "two_qutrit" / "logical"
    prep, encodings = bell_prep.read_record(record, "two_qutrit")
    circuits, local_cx = bell_prep.setting_circuits("two_qutrit", prep, encodings)
    ideal = bell_prep.ideal_bell("two_qutrit", circuits)
    assert len(circuits) == 9
    assert abs(ideal["conditional"] - 6) < 1e-6 and ideal["leakage_rate"] < 1e-12
    assert all(sum(cost) <= 4 for cost in local_cx.values())


def test_a_trailing_local_gate_keeps_the_ideal_bell_value():
    # ame43 has spectator parties, so this also checks the leakage detector after the suffix.
    bell_prep = _bell_prep()
    for state, ideal_value in (("two_qutrit", 6), ("ame43", 8)):
        record = Path(__file__).parents[1] / "quantum_circuits" / state / "logical"
        prep, encodings = bell_prep.read_record(record, state)
        n, _, q = bell_prep.layout(state)
        shifted, shifted_encodings = prep.copy(), []
        for k in range(n):
            gate = random_unitary(4, seed=10 + k).data
            shifted.unitary(gate, [k * q, k * q + 1])
            shifted_encodings.append(gate @ encodings[k])
        circuits, _ = bell_prep.setting_circuits(state, shifted, shifted_encodings)
        ideal = bell_prep.ideal_bell(state, circuits)
        assert abs(ideal["conditional"] - ideal_value) < 1e-6 and ideal["leakage_rate"] < 1e-12


def test_bell_values_match_the_reference_evaluation():
    from qudits_on_qubits.bell_measurements.postprocessing import evaluate_reference_bell_values_from_counts

    bell_prep = _bell_prep()
    rng = np.random.default_rng(3)
    settings = bell_prep.bell_data("two_qutrit")[0]
    counts = {s: {format(i, "04b"): int(rng.integers(1, 50)) for i in range(16)} for s in settings}
    reference = evaluate_reference_bell_values_from_counts(
        "two_qutrit", counts, {s: bell_prep.bit_indices("two_qutrit") for s in settings})
    values = bell_prep.bell_values("two_qutrit", counts)
    assert abs(values["conditional"] - reference.conditional.real) < 1e-12
    assert abs(values["unconditional"] - reference.unconditional.real) < 1e-12
    assert abs(values["leakage_rate"] - reference.leakage_rate) < 1e-12


def test_readout_correction_inverts_a_known_bit_flip_channel():
    bell_prep = _bell_prep()
    flip0, flip1 = 0.1, 0.2  # P(read 1 | 0), P(read 0 | 1) on both qubits
    cal0 = {"00": 81, "01": 9, "10": 9, "11": 1}
    cal1 = {"11": 64, "10": 16, "01": 16, "00": 4}
    inverses = bell_prep.readout_inverses([5, 7], cal0, cal1)
    assert np.allclose(inverses[5], np.linalg.inv([[1 - flip0, flip1], [flip0, 1 - flip1]]))
    # true state |01> (clbit 0 = 1): observed distribution of the channel, corrected back to a point mass
    observed = {"01": 0.9 * 0.8 * 100, "00": 0.9 * 0.2 * 100, "11": 0.1 * 0.8 * 100, "10": 0.1 * 0.2 * 100}
    corrected = bell_prep.mitigate(observed, [5, 7], inverses)
    assert abs(corrected["01"] - 100) < 1e-9 and sum(abs(v) for k, v in corrected.items() if k != "01") < 1e-9


def test_analyze_rejects_a_wrong_number_of_count_sets(tmp_path):
    bell_prep = _bell_prep()
    (tmp_path / "bell.json").write_text('{"state": "two_qutrit", "settings": [{"labels": ["A0", "B0"]}]}')
    (tmp_path / "counts.json").write_text("[]")
    try:
        bell_prep.analyze(tmp_path / "bell.json", tmp_path / "counts.json")
    except ValueError as error:
        assert "0 count sets" in str(error)
    else:
        raise AssertionError("analyze accepted a wrong number of count sets")
