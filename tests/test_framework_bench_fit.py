"""Tests for fit_circuit, the ready LM fit tool of the benchmark sandbox."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from tools.framework_bench import fast_sim
from tools.framework_bench.fast_sim import fit_circuit, simulate_u_cz
from tools.framework_bench.problems import prepare_spec, verify_artifact


def _exact_circuit(tensor):
    """Return u/cz ops that prepare the canonical encoding of the two-qutrit tensor."""
    from qiskit import QuantumCircuit, transpile

    logical = (tensor / np.linalg.norm(tensor)).transpose(1, 0).reshape(-1)
    enc = np.eye(4, 3, dtype=complex)
    qc = QuantumCircuit(4)
    qc.initialize(np.kron(enc, enc) @ logical, [0, 1, 2, 3])
    tqc = transpile(qc.decompose(reps=8), basis_gates=["u", "cz"], optimization_level=1, seed_transpiler=0)
    ops = [["cz", *[tqc.find_bit(q).index for q in it.qubits]] if it.operation.name == "cz"
           else ["u", tqc.find_bit(it.qubits[0]).index, *[float(p) for p in it.operation.params]]
           for it in tqc.data if it.operation.name in ("u", "cz")]
    return ops


def _perturbed(ops, amplitude, seed):
    rng = np.random.default_rng(seed)
    return [op if op[0] == "cz" else [*op[:2], *(np.array(op[2:]) + rng.normal(0, amplitude, 3)).tolist()] for op in ops]


def _write_artifact(path, result):
    payload = {"num_qubits": 4, "global_phase": result["global_phase"], "ops": result["ops"],
               "encodings": result["encodings"]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def two_qutrit(tmp_path_factory):
    root = tmp_path_factory.mktemp("fit")
    specs = {}
    for mode in ("canonical", "free"):
        specs[mode] = root / mode
        prepare_spec("bruzda60", specs[mode], instance="two_qutrit", encoding_mode=mode)
    tensor = np.load(specs["free"] / "tensor.npy")
    return root, specs, tensor, _exact_circuit(tensor)


def test_fixed_encodings_recover_the_circuit_and_pass_the_verifier(two_qutrit):
    root, specs, tensor, ops = two_qutrit
    result = fit_circuit(_perturbed(ops, 0.05, 1), tensor, free_encodings=False)
    assert result["error_norm"] <= 1e-10
    assert [op[:2] for op in result["ops"]] == [op[:2] for op in ops]
    assert {"ops", "encodings", "global_phase", "error_norm", "iterations", "seconds"} <= set(result)
    verdict = verify_artifact("bruzda60", _write_artifact(root / "fixed.json", result), specs["canonical"])
    assert verdict.status == "accepted", verdict.reason
    assert abs(verdict.metrics["error_norm"] - result["error_norm"]) < 1e-12


def test_free_encodings_recover_and_stay_isometries(two_qutrit):
    root, specs, tensor, ops = two_qutrit
    rng = np.random.default_rng(2)
    noisy = np.eye(4, 3, dtype=complex) + 0.05 * (rng.normal(size=(2, 4, 3)) + 1j * rng.normal(size=(2, 4, 3)))
    start = np.stack([np.linalg.svd(m, full_matrices=False)[0] @ np.linalg.svd(m, full_matrices=False)[2] for m in noisy])
    result = fit_circuit(_perturbed(ops, 0.05, 3), tensor, encodings=start)
    assert result["error_norm"] <= 1e-10
    enc = np.asarray(result["encodings"])
    assert enc.shape == (2, 4, 3, 2)
    for matrix in enc[..., 0] + 1j * enc[..., 1]:
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(3), atol=1e-12)
    verdict = verify_artifact("bruzda60", _write_artifact(root / "free.json", result), specs["free"])
    assert verdict.status == "accepted", verdict.reason


def test_artifact_form_encodings_and_u3_gates_are_accepted(two_qutrit):
    _, _, tensor, ops = two_qutrit
    pair = np.stack((np.eye(4, 3), np.zeros((4, 3))), axis=-1)
    result = fit_circuit([["u3", *op[1:]] if op[0] == "u" else op for op in ops], tensor,
                         encodings=[pair, pair], free_encodings=False, max_iterations=1)
    assert result["error_norm"] <= 1e-10  # the exact circuit is already a solution
    assert all(op[0] in ("u", "cz") for op in result["ops"])


def _random_ops(width, n_cz, seed):
    rng = np.random.default_rng(seed)
    ops = [["u", q, *rng.uniform(0, 6.28, 3)] for q in range(width)]
    for _ in range(n_cz):
        a, b = (int(v) for v in rng.choice(width, 2, replace=False))
        ops += [["cz", a, b], ["u", a, *rng.uniform(0, 6.28, 3)], ["u", b, *rng.uniform(0, 6.28, 3)]]
    return ops


def test_c_and_numpy_columns_agree_and_match_finite_differences():
    width = 5
    kinds, q0, q1, flat = fast_sim._pack_ops(_random_ops(width, 6, 4))
    angles = flat.reshape(-1, 3)
    psi_np, cols_np = fast_sim._state_and_columns(width, kinds, q0, q1, angles, use_c=False)
    psi_c, cols_c = fast_sim._state_and_columns(width, kinds, q0, q1, angles, use_c=True)
    np.testing.assert_allclose(psi_c, psi_np, atol=1e-13)
    np.testing.assert_allclose(cols_c, cols_np, atol=1e-13)
    for column in (0, 3, cols_c.shape[0] - 1):
        step = np.zeros(angles.size)
        step[3 * (column // 2) + column % 2] = 1e-6
        plus, minus = (fast_sim._state_and_columns(width, kinds, q0, q1, angles + sign * step.reshape(-1, 3))[0]
                       for sign in (1, -1))
        np.testing.assert_allclose(cols_c[column], (plus - minus) / 2e-6, atol=1e-8)


def test_push_lam_keeps_the_state_up_to_a_phase_and_zeroes_lam():
    width = 4
    kinds, q0, q1, flat = fast_sim._pack_ops(_random_ops(width, 8, 5))
    pushed = fast_sim._push_lam(kinds, q0, flat)
    assert not pushed[:, 2].any()
    a = simulate_u_cz(width, fast_sim._ops_list(kinds, q0, q1, flat.reshape(-1, 3)))
    b = simulate_u_cz(width, fast_sim._ops_list(kinds, q0, q1, pushed))
    assert abs(abs(np.vdot(a, b)) - 1) < 1e-12


def test_fit_works_without_the_c_library(two_qutrit, monkeypatch):
    _, _, tensor, ops = two_qutrit
    monkeypatch.setattr(fast_sim, "_load_c_lib", lambda: None)
    assert fit_circuit(_perturbed(ops, 0.05, 6), tensor, free_encodings=False)["error_norm"] <= 1e-10


def test_seconds_limit_is_respected():
    # A random tensor is not reachable by a 10-CZ circuit, so the fit would run until max_iterations.
    rng = np.random.default_rng(7)
    tensor = rng.normal(size=(4,) * 4) + 1j * rng.normal(size=(4,) * 4)
    started = time.perf_counter()
    result = fit_circuit(_random_ops(8, 10, 8), tensor, seconds=0.3, max_iterations=10_000)
    assert time.perf_counter() - started < 3.0
    assert result["error_norm"] > 1e-3 and result["seconds"] < 3.0


@pytest.mark.parametrize("kwargs, ops_edit", [
    ({"tensor": np.ones((3, 4))}, None),
    ({"tensor": np.zeros((3, 3))}, None),
    ({"tensor": np.array([[np.nan, 1], [1, 1]])}, None),
    ({"seconds": 0}, None),
    ({"seconds": float("inf")}, None),
    ({"max_iterations": 0}, None),
    ({"encodings": np.ones((2, 4, 3))}, None),
    ({"encodings": np.zeros((2, 4, 2))}, None),
    ({}, [["u", 4, 0.1, 0.2, 0.3]]),
    ({}, [["u", 0, 0.1, 0.2]]),
    ({}, [["u", 0, 0.1, 0.2, float("nan")]]),
    ({}, [["cz", 1, 1]]),
    ({}, [["cz", 0, 9]]),
    ({}, [["h", 0]]),
    ({}, [["u", True, 0.1, 0.2, 0.3]]),
    ({}, "not a list"),
])
def test_bad_input_raises_value_error(kwargs, ops_edit):
    tensor = kwargs.pop("tensor", np.full((3, 3), 1 / 3))
    ops = [["u", 0, 0.1, 0.2, 0.3], ["cz", 0, 1]] if ops_edit is None else ops_edit
    with pytest.raises(ValueError):
        fit_circuit(ops, tensor, **kwargs)
