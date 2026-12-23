"""Check the AME(4,4) projector and the limits of its use as a Bell score."""

import json
import subprocess
import sys
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def projector(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import verify_ame44_projector

    return verify_ame44_projector


def test_assignment_recovers_the_projector_once(projector: ModuleType) -> None:
    data = json.loads(projector.PLAN.read_text())
    terms = projector.terms()
    report, plan = projector.verify(data)
    assert len(plan) == 251
    assert all(plan.values())
    assert sum(map(len, plan.values())) == len(terms) == 3363
    assert {t: c for group in plan.values() for t, c in group.items()} == terms
    assert sum(0 in t for t in terms) == 816
    coefficients = np.zeros((16,) * 4)
    coefficients[0, 0, 0, 0] = report["constant"]
    for group in plan.values():
        for term, c in group.items():
            coefficients[term] = c
    matrix = np.einsum(
        "ijkl,iae,jbf,kcg,ldh->abcdefgh", coefficients, *([projector.PAULIS] * 4), optimize=True
    ).reshape(256, 256)
    psi = projector.target().ravel()
    np.testing.assert_array_equal(matrix / report["divisor"], np.outer(psi, psi.conj()))
    assert projector.score(plan, data["digits"]) == Fraction(311, 512) > Fraction(1, 2)


def test_target_is_not_an_eight_qubit_stabilizer_state(projector: ModuleType) -> None:
    # The table omits the identity and scales each Pauli expectation by four.
    terms = projector.terms()
    assert {term: c for term, c in terms.items() if abs(c) == 4} == {
        (3, 3, 3, 3): 4,
        (12, 12, 12, 12): 4,
        (15, 15, 15, 15): 4,
    }


def test_missing_setting_and_invalid_dual_fail(projector: ModuleType) -> None:
    data = json.loads(projector.PLAN.read_text())
    terms = projector.terms()
    with pytest.raises(ValueError, match="cover"):
        projector.assign(terms, data["settings"][1:])
    weights = "".join(data["weights_base24"])
    assert projector.lower_bound(terms, weights) == 247
    with pytest.raises(ValueError, match="certificate"):
        projector.lower_bound(terms, weights[::-1])


def test_invalid_strategy_fails(projector: ModuleType) -> None:
    data = json.loads(projector.PLAN.read_text())
    data["digits"][0] = "4" * 15
    with pytest.raises(ValueError, match="digit"):
        projector.verify(data)


def test_disjoint_minima_and_table_2(projector: ModuleType) -> None:
    rows = projector.disjoint(projector.terms())
    assert len(rows) == 1296
    assert min(rows.values()) == 545
    assert {k for k, size in rows.items() if size == 545} == set(permutations((0, 0, 2, 2)))
    assert {rows[k] for k in permutations((1, 3, 4, 5))} == {581}


def test_direct_execution(tmp_path: Path, projector: ModuleType) -> None:
    output = subprocess.check_output(
        [sys.executable, projector.__file__, "--assignments"], cwd=tmp_path, text=True
    )
    report = json.loads(output)
    assert report["local_score"] == "311/512"
    assert len(report["assignments"]) == 251
    assert report["assignments"][0][0] == [0, 0, 0, 0]
    assert report["disjoint_minimum"]["critical_visibility"] == "131/255"
    assert report["best_visibility"]["critical_visibility"] == "127/255"
