"""Check the AME(4,4) state for the projector Bell inequality."""

from itertools import combinations
import json

import numpy as np
import pytest

from qudits_on_qubits.evolution import harness, oe_run, state_workloads
from qudits_on_qubits.evolution.skeleton_fit import cut_violations, fit_skeleton, known_angles
from qudits_on_qubits.evolution.state_readout import compile_readout


STATE = "ame44_bell"


def test_bell_state_uses_the_party_order_and_signs_from_the_notes():
    assert state_workloads.layout(STATE) == (4, 4, 2)
    vector = state_workloads.logical_state(STATE)
    assert not vector.flags.writeable
    assert np.count_nonzero(vector) == 64
    assert set(vector) == {0, 1 / 8, -1 / 8}
    assert np.vdot(vector, state_workloads.logical_state("ame44")) == 0
    # Each row of H_s uses the index c. The lowest two bits specify party A.
    for s, a, row in ((0, 1, "++--"), (1, 2, "-+--"), (2, 0, "---+"), (3, 3, "+-++")):
        for c, sign in enumerate(row):
            index = a + 4 * (a ^ s) + 16 * c + 64 * (c ^ s)
            assert vector[index] == (1 if sign == "+" else -1) / 8
    for other in (1, 2, 3):
        matrix = vector.reshape((4,) * 4).swapaxes(1, other).reshape(16, 16)
        np.testing.assert_allclose(matrix @ matrix.conj().T, np.eye(16) / 16, atol=1e-14)


def test_bell_state_and_ame43_can_share_a_batch(monkeypatch, tmp_path):
    monkeypatch.delenv("QOQ_VECTOR_ONLY", raising=False)
    args = harness._parser().parse_args(["run", "--state", STATE, "--state", "ame43", "--output", str(tmp_path)])
    assert args.state == [STATE, "ame43"]
    assert args.baseline_ame44_bell == harness.BASELINES[STATE] != harness.BASELINES["ame44"]
    assert STATE in dict(harness.STATE_CHOICES)
    for mode in ("fixed", "free"):
        prompt = oe_run._skeleton_template(STATE, mode)
        assert "AME(4,4)" in prompt and "8 qubits" in prompt
        assert "H_3" in prompt and "GF(4)" not in prompt


@pytest.mark.parametrize("mode", ["fixed", "free"])
def test_bell_reference_passes_the_fit_and_decoder_checks(tmp_path, mode):
    method = oe_run.method_for(STATE, "estar_direct")
    assert method == "canonical_direct"
    baseline = tmp_path / STATE
    circuit, encoding, _, metrics = oe_run._source(baseline, STATE, method)
    assert metrics["strict_valid"] and metrics["cz_count"] <= 18
    assert metrics["two_qubit_depth"] <= 7
    assert set(circuit.count_ops()) == {"u", "cz"}
    np.testing.assert_array_equal(encoding, np.eye(4))
    manifest = json.loads((baseline / "manifest.json").read_text())
    assert manifest["configuration"]["reference"] == "ame44_bell"
    free = mode == "free"
    pairs, angles = known_angles(circuit, np.stack([encoding] * 4) if free else None)
    assert not cut_violations(STATE, pairs)
    fit = fit_skeleton(STATE, pairs, None if free else encoding, x0=angles, restarts=1, max_nfev=1)
    assert fit.metrics["strict_valid"]
    if not free:
        result = compile_readout(STATE, circuit, encoding, combinations(range(8), 2))
        assert result["metadata"]["decoded_metrics"]["strict_valid"]
        assert result["circuits"]["routed_with_measurement"].count_ops()["measure"] == 8
