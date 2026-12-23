"""Tests for the ame46_bellu problem: tied-encoding Bell pairs plus a two-qudit gate."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.framework_bench import problems
from tools.framework_bench.__main__ import main as bench_main
from tools.framework_bench.problems import (
    _bellu_unitary,
    canonical_encoding,
    map_elites_features,
    prepare_spec,
    score_result,
    verify_artifact,
)


def _ry(q: int, angle: float) -> list:
    return ["u", q, angle, 0.0, 0.0]


def _cx(c: int, t: int) -> list:
    return [["u", t, math.pi / 2, 0.0, math.pi], ["cz", c, t], ["u", t, math.pi / 2, 0.0, math.pi]]


def _bell_pair(a0: int, c0: int) -> list:
    """Uniform state over levels 0..5 on qubits a0..a0+2, copied to c0..c0+2 (level = q0 + 2 q1 + 4 q2)."""
    ops = [
        _ry(a0, math.pi / 2),
        _ry(a0 + 1, 2 * math.asin(1 / math.sqrt(3))),
        _ry(a0 + 2, 3 * math.pi / 4),
        *_cx(a0 + 1, a0 + 2),
        _ry(a0 + 2, -math.pi / 4),
    ]
    for i in range(3):
        ops += _cx(a0 + i, c0 + i)
    return ops


BELL_OPS = _bell_pair(0, 6) + _bell_pair(3, 9)
# Diagonal gates, X on qubit 0 and CZ keep the binary code {0..5} of each qudit invariant.
U_OPS = [
    ["u", 0, math.pi, 0.0, math.pi],
    ["u", 1, 0.0, 0.0, 0.7],
    ["cz", 0, 3],
    ["cz", 2, 4],
    ["u", 5, 0.0, 0.0, 1.1],
]


def _fake_arch(name: str) -> dict:
    vendor = "ibm" if name.startswith("ibm") else "iqm"
    return {"vendor": vendor, "cz_errors": {"0-1": 0.01, "1-2": 0.03, "2-3": 1.0}, "one_q_errors": [0.001, 0.003]}


@pytest.fixture(autouse=True)
def fake_arch(monkeypatch):
    monkeypatch.setattr(problems, "_export_architecture_spec", _fake_arch)


def _random_unitary(rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    return np.linalg.qr(z)[0]


def _make_case(tmp_path: Path, mode: str, seed: int = 1):
    """Return (spec_dir, encodings) for a synthetic target built from a code-preserving gate."""
    rng = np.random.default_rng(seed)
    if mode == "free":
        w = [_random_unitary(rng), _random_unitary(rng)]
        enc = [np.vstack([m, np.zeros((2, 6))]) for m in w]
    else:
        enc = [canonical_encoding(6, 3)] * 2
    g = problems._numpy_u_cz_unitary([tuple(op) for op in U_OPS], 6)
    j = np.kron(enc[1], enc[0])
    u = j.conj().T @ g @ j
    assert np.allclose(u.conj().T @ u, np.eye(36), atol=1e-12)  # G keeps the code space
    tensor = (u / 6.0).reshape(6, 6, 6, 6).transpose(1, 0, 3, 2)  # T[a,b,c,d] = U[a+6b, c+6d] / 6
    targets = tmp_path / "targets.npz"
    np.savez(targets, Casas36=tensor)
    spec = tmp_path / "spec"
    meta = prepare_spec("ame46_bellu", spec, instance="Casas36", ame46_targets_npz=targets, encoding_mode=mode)
    assert np.allclose(np.load(spec / "U.npy"), u, atol=1e-12)
    assert meta["u_sha256"] and meta["bell_pairs"] == [[0, 2], [1, 3]]
    return spec, enc


def _artifact(enc, mode: str = "free") -> dict:
    art = {"num_qubits": 12, "bell_ops": copy.deepcopy(BELL_OPS), "u_ops": copy.deepcopy(U_OPS)}
    if mode == "free":
        art["encodings"] = [np.stack([e.real, e.imag], axis=-1).tolist() for e in enc]
    return art


def _verify(tmp_path: Path, spec: Path, art):
    path = tmp_path / "artifact.json"
    path.write_text(art if isinstance(art, str) else json.dumps(art), encoding="utf-8")
    return verify_artifact("ame46_bellu", path, spec)


@pytest.mark.parametrize("mode", ["canonical", "free"])
def test_accepts_valid_artifact(tmp_path, mode):
    spec, enc = _make_case(tmp_path, mode)
    res = _verify(tmp_path, spec, _artifact(enc, mode))
    assert res.status == "accepted", res.reason
    m = res.metrics
    assert m["cz_bell"] == 8 and m["cz_u"] == 2 and m["cz_count"] == 10
    assert res.primary_cost == 10 and res.secondary_cost == 2
    assert m["F"] > 1 - 1e-12
    assert m["cz_u_ratio"] == pytest.approx(2 / 10, abs=1e-6)
    assert m["F_est_ibm_heron_r2"] == pytest.approx(
        (1 - 0.02) ** 10 * (1 - 0.002) ** (2 * m["one_qubit_gate_count"])
    )
    assert m["F_est_iqm_garnet"] == pytest.approx((1 - 0.02) ** 10 * (1 - 0.002) ** m["one_qubit_gate_count"])
    assert map_elites_features(res)[0] == ["two_qubit_depth", "cz_u_ratio"]
    assert score_result(res) > 1.0


def test_unitary_convention():
    t = np.random.default_rng(0).normal(size=(6, 6, 6, 6))
    u = _bellu_unitary(t)
    assert u[2 + 6 * 3, 1 + 6 * 4] == pytest.approx(6 * t[2, 3, 1, 4] / np.linalg.norm(t))


def test_missing_error_model_skips_f_est(tmp_path):
    spec, enc = _make_case(tmp_path, "canonical")
    (spec / "error_model.json").unlink()
    res = _verify(tmp_path, spec, _artifact(enc, "canonical"))
    assert res.status == "accepted"
    assert not any(k.startswith("F_est_") for k in res.metrics)


def _rejects(tmp_path, mode, mutate, fragment):
    spec, enc = _make_case(tmp_path, mode)
    art = _artifact(enc, mode)
    mutate(art)
    res = _verify(tmp_path, spec, art)
    assert res.status == "rejected"
    assert fragment in res.reason
    return res


def test_rejects_cross_block_cz(tmp_path):
    _rejects(tmp_path, "canonical", lambda a: a["bell_ops"].append(["cz", 0, 3]), "crosses Bell blocks")


def test_rejects_u_ops_wire_outside_ab(tmp_path):
    _rejects(tmp_path, "canonical", lambda a: a["u_ops"].append(["cz", 0, 6]), "invalid CZ qubits")


def test_rejects_non_isometric_encoding(tmp_path):
    def mutate(a):
        a["encodings"][0][0][0][0] *= 1.001
    _rejects(tmp_path, "free", mutate, "not an isometry")


def test_rejects_perturbed_u_angle(tmp_path):
    def mutate(a):
        a["u_ops"][1][4] += 1e-6
    res = _rejects(tmp_path, "free", mutate, "Check failed")
    assert res.metrics["gate_error_norm"] > 1e-10


def test_rejects_swapped_encodings(tmp_path):
    def mutate(a):
        a["encodings"] = a["encodings"][::-1]
    res = _rejects(tmp_path, "free", mutate, "Check failed")
    assert res.metrics["gate_error_norm"] > 1e-10


def test_rejects_conjugated_encodings(tmp_path):
    def mutate(a):
        a["encodings"] = [[[[re, -im] for re, im in row] for row in e] for e in a["encodings"]]
    res = _rejects(tmp_path, "free", mutate, "Check failed")
    assert res.metrics["gate_error_norm"] > 1e-10


def test_rejects_duplicate_json_key(tmp_path):
    spec, enc = _make_case(tmp_path, "canonical")
    raw = json.dumps(_artifact(enc, "canonical")).replace('"num_qubits": 12', '"num_qubits": 12, "num_qubits": 12')
    res = _verify(tmp_path, spec, raw)
    assert res.status == "rejected" and "Duplicate JSON key" in res.reason


def test_rejects_wrong_num_qubits(tmp_path):
    _rejects(tmp_path, "canonical", lambda a: a.update(num_qubits=6), "num_qubits")


def test_rejects_missing_encodings_in_free_mode(tmp_path):
    _rejects(tmp_path, "free", lambda a: a.pop("encodings"), "requires 'encodings'")


def test_cli_verify(tmp_path):
    spec, enc = _make_case(tmp_path, "free")
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(_artifact(enc, "free")), encoding="utf-8")
    code = bench_main(["verify", "--problem", "ame46_bellu", "--spec-dir", str(spec), "--artifact", str(path)])
    assert code == 0
