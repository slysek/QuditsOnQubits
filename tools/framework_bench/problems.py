"""Frozen problem specifications and external verifiers for framework benchmarks.

Supports four benchmark families (plus ame46_bellu: Bell pairs + two-qudit gate for AME(4,6)) plus small debug instances:
- bruzda60 (and debug two_qutrit): exact qubit state preparation for encoded qudits.
- qrom: coherent table lookup (QArena qrom specification).
- croute: nearest-neighbor grid routing (QArena croute specification).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

import numpy as np

from .fast_sim import simulate_u_cz

QROM_MAX_BYTES = 20 * 1024 * 1024
QROM_MAX_OPS = 1_000_000
QROM_MAX_MX = 65_536
QROM_MAX_RECORD_REFS = 1_048_576

CROUTE_LIMITS = {
    "cr-path3": {"width": 3, "height": 1, "ops_max": 65_536, "bytes_max": 8_388_608, "seeds": None},
    "cr64-grid8": {"width": 8, "height": 8, "ops_max": 65_536, "bytes_max": 8_388_608, "seeds": [6201, 6202, 6203, 6204]},
    "cr144-grid12": {"width": 12, "height": 12, "ops_max": 65_536, "bytes_max": 8_388_608, "seeds": [6201, 6202, 6203, 6204]},
    "cr256-grid16": {"width": 16, "height": 16, "ops_max": 65_536, "bytes_max": 8_388_608, "seeds": [6201, 6202, 6203, 6204]},
}

QROM_INSTANCES = {
    "gray2-a1": {"a": 2, "b": 2, "ancillas_max": 1, "kind": "debug", "mx": False},
    "gray2-a1-mx": {"a": 2, "b": 2, "ancillas_max": 1, "kind": "debug", "mx": True},
    "pair08-b16-small": {"a": 8, "b": 16, "ancillas_max": 7, "kind": "pair", "mx": False},
    "pair08-b16-wide": {"a": 8, "b": 16, "ancillas_max": 71, "kind": "pair", "mx": False},
    "pair12-b32-small": {"a": 12, "b": 32, "ancillas_max": 11, "kind": "pair", "mx": False},
    "pair12-b32-wide": {"a": 12, "b": 32, "ancillas_max": 139, "kind": "pair", "mx": False},
    "pair12-b32-wide-mx": {"a": 12, "b": 32, "ancillas_max": 139, "kind": "pair", "mx": True},
    "pair16-b16-small": {"a": 16, "b": 16, "ancillas_max": 15, "kind": "pair", "mx": False},
    "pair16-b16-wide": {"a": 16, "b": 16, "ancillas_max": 79, "kind": "hashpair", "mx": False},
    "pair16-b16-wide-mx": {"a": 16, "b": 16, "ancillas_max": 79, "kind": "hashpair", "mx": True},
}

STATE_TOLERANCE = 1e-10
STATE_MAX_BYTES = 16 * 1024 * 1024
STATE_MAX_OPS = 50_000
AME46_STATES = ("Bruzda60", "Pandya60prime", "HZ96", "Casas36")
ROUTED_OBJECTIVES = ("cz", "succ")
STATE_PROBLEMS = ("bruzda60", "ame46_routed")
BELLU_ARCHITECTURES = ("ibm_heron_r2", "iqm_garnet")


def spec_bucket(problem: str, objective: str = "cz", min_fidelity: float | None = None) -> str:
    """Return the specs subdirectory name. Each objective and fidelity threshold gets its own frozen spec."""
    bucket = f"{problem}_{objective}" if problem == "ame46_routed" and objective != "cz" else problem
    return bucket if min_fidelity is None else f"{bucket}_f{min_fidelity:g}"


def _accuracy_rule(min_fidelity: float | None) -> str:
    if min_fidelity is None:
        return "- Correctness threshold: `error_norm <= 1e-10` and `leakage_norm <= 1e-10`.\n"
    return (
        f"- Correctness threshold: fidelity `F = |<ideal|psi>|^2 >= {min_fidelity:g}` "
        "(approximate preparation is allowed; leakage out of the encoding lowers F).\n"
    )
# Qiskit FakeBackendV2 targets are cached singletons backed by Rust PyO3 objects that panic on concurrent borrow.
_QISKIT_ROUTE_LOCK = threading.Lock()


@dataclass(frozen=True)
class VerificationResult:
    """Result of one independent external verification."""

    problem: str
    instance: str
    status: str  # "accepted" or "rejected"
    primary_cost: float | None
    secondary_cost: float | None
    metrics: dict[str, Any]
    reason: str
    artifact_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_json_loads(raw: bytes) -> Any:
    """Parse JSON strictly. Reject duplicate keys, NaN, and Infinity."""

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: dict[str, Any] = {}
        for key, value in pairs:
            if key in seen:
                raise ValueError(f"Duplicate JSON key: {key}")
            seen[key] = value
        return seen

    def reject_constant(token: str) -> Any:
        raise ValueError(f"Invalid JSON numeric constant: {token}")

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=no_duplicates,
        parse_constant=reject_constant,
    )


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# Problem generators (normative QArena specs + clean Bruzda60 tensor export)
# ---------------------------------------------------------------------------


def generate_qrom_table(instance: str) -> dict[str, Any]:
    """Generate the normative QArena QROM table for one instance."""
    if instance not in QROM_INSTANCES:
        raise ValueError(f"Unsupported QROM instance: {instance}")
    spec = QROM_INSTANCES[instance]
    a, b = spec["a"], spec["b"]
    if spec["kind"] == "debug":
        data = [0, 1, 3, 2]
    elif spec["kind"] == "pair":
        side = 1 << (a // 4)
        sites = side * side
        state = 0x51415245 ^ a ^ (b << 8)
        charge: list[int] = []
        for _ in range(sites):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            charge.append(1 + state % 31)
        scale = (1 << b) - 1
        data = [
            scale * charge[u] * charge[v]
            // (961 * (1 + (u % side - v % side) ** 2 + (u // side - v // side) ** 2))
            for v in range(sites)
            for u in range(sites)
        ]
    elif spec["kind"] == "hashpair":
        sites = 1 << (a // 2)
        seed = 0x51415245 ^ a ^ (b << 8)
        data = [0] * (sites * sites)
        for v in range(sites):
            for u in range(v + 1):
                digest = hashlib.sha256(b"qrom %d %d %d" % (seed, u, v)).digest()
                word = int.from_bytes(digest[:2], "little")
                data[u + sites * v] = word
                data[v + sites * u] = word
    else:
        raise ValueError(f"Unknown QROM table kind: {spec['kind']}")
    return {
        "instance": instance,
        "a": a,
        "b": b,
        "ancillas_max": spec["ancillas_max"],
        "mx": spec["mx"],
        "data": data,
    }


def cycle_matching_v1(n: int, seed: int) -> list[list[int]]:
    """Generate one croute layer using the normative SplitMix64 ring-plus-matching recipe."""
    if n < 4 or n % 2 != 0:
        raise ValueError("Grid qubit count must be even and at least 4")
    mask = (1 << 64) - 1
    state = seed

    def rnd() -> int:
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    ring = {tuple(sorted((i, (i + 1) % n))) for i in range(n)}
    for _ in range(10_000):
        perm = list(range(n))
        for j in range(n - 1, 0, -1):
            k = rnd() % (j + 1)
            perm[j], perm[k] = perm[k], perm[j]
        matching = {tuple(sorted((perm[j], perm[j + 1]))) for j in range(0, n, 2)}
        if not ring.intersection(matching):
            return [list(edge) for edge in sorted(ring | matching)]
    raise RuntimeError("Failed to generate a ring-disjoint perfect matching")


def generate_croute_instance(instance: str) -> dict[str, Any]:
    """Generate the normative QArena croute instance definition."""
    if instance not in CROUTE_LIMITS:
        raise ValueError(f"Unsupported croute instance: {instance}")
    spec = CROUTE_LIMITS[instance]
    width, height = spec["width"], spec["height"]
    if instance == "cr-path3":
        layers = [[[0, 1], [0, 2], [1, 2]]]
    else:
        n = width * height
        layers = [cycle_matching_v1(n, seed) for seed in spec["seeds"]]
    return {
        "instance": instance,
        "width": width,
        "height": height,
        "ops_max": spec["ops_max"],
        "bytes_max": spec["bytes_max"],
        "layers": layers,
    }


def _two_qutrit_tensor() -> np.ndarray:
    """Return the 3 x 3 normalized two-qutrit graph state tensor for fast debug runs."""
    indices = np.arange(9)
    d0 = indices % 3
    d1 = (indices // 3) % 3
    vec = np.exp(2j * np.pi * (d0 * d1) / 3) / 3.0
    # Store axes in (party A, party B) order so transpose(1, 0) matches party 0 lowest digit.
    return vec.reshape(3, 3).transpose(1, 0)


def canonical_encoding(d: int, q: int) -> np.ndarray:
    """Return the canonical 2^q x d binary encoding matrix."""
    matrix = np.zeros((1 << q, d), dtype=complex)
    for level in range(d):
        matrix[level, level] = 1.0
    return matrix


def parse_routed_instance(instance: str) -> tuple[str, str]:
    """Split an ame46_routed instance '<state>@<arch>' into (state, architecture)."""
    state, sep, arch = instance.partition("@")
    if sep != "@" or not state or not arch:
        raise ValueError(f"ame46_routed instance must be '<state>@<arch>', got {instance!r}")
    return state, arch


def _load_state_tensor(state_name: str, ame46_targets_npz: Path | None) -> tuple[np.ndarray, int, int, int]:
    """Load target tensor and return (tensor, parties, levels, qubits_per_party)."""
    if state_name == "two_qutrit":
        return _two_qutrit_tensor(), 2, 3, 2
    if state_name in AME46_STATES:
        if ame46_targets_npz is None or not Path(ame46_targets_npz).is_file():
            raise FileNotFoundError(f"Provide --ame46-targets pointing to targets.npz with {state_name}")
        with np.load(ame46_targets_npz, allow_pickle=False) as archive:
            if state_name not in archive:
                raise ValueError(f"The targets file does not contain {state_name}")
            tensor = np.asarray(archive[state_name], dtype=np.complex128)
        if tensor.shape != (6, 6, 6, 6) or not np.isfinite(tensor).all():
            raise ValueError(f"{state_name} tensor must be a finite 6 x 6 x 6 x 6 complex array")
        return tensor, 4, 6, 3
    raise ValueError(f"Unsupported state instance: {state_name}")


def _export_architecture_spec(arch_name: str) -> dict[str, Any]:
    """Export one offline QPU coupling map and calibration profile as plain JSON data."""
    from qudits_on_qubits.evolution.architectures import ARCHITECTURES, _gate_error, backend

    if arch_name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {arch_name!r}. Use {', '.join(ARCHITECTURES)}")
    vendor, description = ARCHITECTURES[arch_name]
    with _QISKIT_ROUTE_LOCK:
        device = backend(arch_name)
        num_qubits = int(device.num_qubits)
        edges = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in device.coupling_map.get_edges() if a != b})
        one_q_gate = "sx" if vendor == "ibm" else "r"
        one_q_errors = [float(_gate_error(device, one_q_gate, (q,))) for q in range(num_qubits)]
        requires_resonator = arch_name == "iqm_sirius"
        cz_errors: dict[str, float] = {}
        if not requires_resonator:
            for u, v in edges:
                try:
                    err = float(_gate_error(device, "cz", (u, v)))
                except ValueError:
                    err = float(_gate_error(device, "cz", (v, u)))
                cz_errors[f"{u}-{v}"] = err
    return {
        "architecture": arch_name,
        "vendor": vendor,
        "description": description,
        "num_qubits": num_qubits,
        "edges": [[u, v] for u, v in edges],
        "cz_errors": cz_errors,
        "one_q_errors": one_q_errors,
        "requires_resonator_routing": requires_resonator,
    }


def _problem_markdown(
    problem: str,
    instance: str,
    encoding_mode: str = "free",
    objective: str = "cz",
    min_fidelity: float | None = None,
) -> str:
    """Write a concise, leakage-free problem statement for all agent frameworks."""
    if problem == "bruzda60":
        is_ame46 = instance in AME46_STATES
        state_desc = (
            f"Prepare the AME(4,6) state {instance} (4 parties, 6 levels per party, 12 qubits) "
            "from physical |0...0>."
            if is_ame46
            else "Prepare the two-qutrit graph state (2 parties, 3 levels per party, 4 qubits) from physical |0...0>."
        )
        n_parties, levels, q_per = (4, 6, 3) if is_ame46 else (2, 3, 2)
        width = n_parties * q_per
        enc_rule = (
            f"Each party may use any {1 << q_per} x {levels} isometric encoding E_p "
            f"(E_p^dagger E_p = I_{levels}). Supply `encodings` in the JSON artifact as shape "
            f"[{n_parties}, {1 << q_per}, {levels}, 2] (last axis [real, imag])."
            if encoding_mode == "free"
            else f"Each party must use the fixed canonical binary encoding (level j -> |j> on {q_per} qubits)."
        )
        return (
            f"# Benchmark: Quantum State Preparation ({instance})\n\n"
            f"{state_desc}\n"
            f"Target tensor file: `/spec/tensor.npy` (axes are parties 0..{n_parties - 1}, "
            f"party k occupies qubits {q_per}*k to {q_per}*k+{q_per - 1}, qubit 0 is the lowest bit).\n\n"
            "## Rules\n"
            f"- Circuit width: {width} qubits, zero ancillas, zero classical bits.\n"
            "- Allowed gates: `[\"u\", q, theta, phi, lam]` and `[\"cz\", a, b]`.\n"
            f"- Encoding mode: `{encoding_mode}`. {enc_rule}\n"
            f"{_accuracy_rule(min_fidelity)}"
            "- Primary cost: minimize `cz_count`. Tie-breaker: minimize `two_qubit_depth`, then `depth`, then `one_qubit_gate_count`.\n\n"
            "## Artifact JSON format\n"
            "```json\n"
            f'{{"num_qubits": {width}, "global_phase": 0.0, "ops": [["u", 0, 1.57, 0.0, 3.14], ["cz", 0, 1]], "encodings": [...]}}\n'
            "```\n"
            "A fast C-backed statevector helper is mounted at `/opt/bench/fast_sim.py` (`simulate_u_cz`, `FastAnsatz`, `fit_circuit`).\n"
            "`fit_circuit` is a ready Levenberg-Marquardt fit of all U angles (and the encodings) to the target, to about 1e-12: "
            "`r = fit_circuit(ops, np.load(\"/spec/tensor.npy\"))`, then write `r[\"ops\"]`, `r[\"encodings\"]` and `r[\"global_phase\"]` into the artifact "
            "(options: `encodings=`, `seconds=`, `max_iterations=`; pass `free_encodings=False` in canonical mode).\n"
            "Submit artifacts for official verification with the host submit tool.\n"
        )
    if problem == "ame46_routed":
        state_name, arch_name = parse_routed_instance(instance)
        is_ame46 = state_name in AME46_STATES
        n_parties, levels, q_per = (4, 6, 3) if is_ame46 else (2, 3, 2)
        width = n_parties * q_per
        enc_rule = (
            f"Each party may use any {1 << q_per} x {levels} isometric encoding E_p "
            f"(E_p^dagger E_p = I_{levels}). Supply `encodings` as shape [{n_parties}, {1 << q_per}, {levels}, 2]."
            if encoding_mode == "free"
            else f"Each party must use the fixed canonical binary encoding (level j -> |j> on {q_per} qubits)."
        )
        if objective == "succ":
            cost_rule = (
                "- Objective: maximize `routed_success_estimate` "
                "(product of `1 - cz_errors[edge]` over all CZ gates and `(1 - one_q_errors[q]) ** u_factor` "
                "over all U gates, where `u_factor` is 2 on IBM and 1 on IQM).\n"
                "- Primary cost: minimize `1.0 - routed_success_estimate` (lower is better). "
                "Tie-breaker: minimize `routed_two_qubit_count`.\n\n"
            )
        else:
            cost_rule = "- Primary cost: minimize `routed_two_qubit_count`. Tie-breaker: minimize `routed_two_qubit_depth`.\n\n"
        return (
            f"# Benchmark: Hardware-Routed State Preparation ({state_name} on {arch_name})\n\n"
            f"Prepare state `{state_name}` ({n_parties} parties, {levels} levels, {width} qubits) "
            f"mapped and routed onto QPU architecture `{arch_name}`.\n"
            "- Target tensor: `/spec/tensor.npy`.\n"
            "- QPU topology and calibration errors: `/spec/architecture.json` (`edges`, `cz_errors`, `one_q_errors`).\n\n"
            "## Rules\n"
            f"- Circuit width: {width} logical qubits, allowed gates `[\"u\", q, theta, phi, lam]` and `[\"cz\", a, b]`.\n"
            f"- Encoding mode: `{encoding_mode}`. {enc_rule}\n"
            f"{_accuracy_rule(min_fidelity)}"
            "- Direct hardware-native submission (recommended for non-resonator chips): include `\"physical_qubits\": [p0, ..., p"
            f"{width - 1}]` (distinct physical qubit IDs from `/spec/architecture.json`) such that every `[\"cz\", a, b]` "
            "lies on a coupled edge `(p_a, p_b)` in `edges`. Every used edge and physical qubit must have calibration error below `1.0`. "
            "The verifier scores it with zero extra SWAPs and exact calibration errors.\n"
            "- If `physical_qubits` is omitted (or on `iqm_sirius`), the host verifier routes the circuit via Qiskit.\n"
            f"{cost_rule}"
            "## Artifact JSON format\n"
            "```json\n"
            f'{{"num_qubits": {width}, "global_phase": 0.0, "physical_qubits": [0, 1, ...], '
            '"ops": [["u", 0, 1.57, 0.0, 3.14], ["cz", 0, 1]], "encodings": [...]}\n'
            "```\n"
            "A fast C-backed statevector helper is mounted at `/opt/bench/fast_sim.py` (`simulate_u_cz`, `FastAnsatz`, `fit_circuit`).\n"
            "`fit_circuit` is a ready Levenberg-Marquardt fit of all U angles (and the encodings) to the target, to about 1e-12: "
            "`r = fit_circuit(ops, np.load(\"/spec/tensor.npy\"))`, then write `r[\"ops\"]`, `r[\"encodings\"]` and `r[\"global_phase\"]` into the artifact "
            "(options: `encodings=`, `seconds=`, `max_iterations=`; pass `free_encodings=False` in canonical mode).\n"
            "Submit artifacts for official verification with the host submit tool.\n"
        )
    if problem == "ame46_bellu":
        enc_rule = (
            "Supply `encodings` with shape [2, 8, 6, 2] (last axis [real, imag]). "
            "Each matrix is an 8 x 6 isometry (E^dagger E = I_6) within 1e-10."
            if encoding_mode == "free"
            else "Both encodings are the fixed canonical binary encoding (level j -> |j> on 3 qubits). Do not supply `encodings`."
        )
        return (
            f"# Benchmark: AME(4,6) Bell-pair plus Gate Decomposition ({instance})\n\n"
            f"Target: the AME(4,6) state {instance} (parties A,B,C,D = 0,1,2,3, 6 levels each, 12 qubits). "
            "Write it as two Bell pairs (A,C) and (B,D) followed by a two-qudit gate U on (A,B):\n"
            "`|T> = (U_AB x I_CD) |Phi>_AC |Phi>_BD`, with `U[a + 6*b, c + 6*d] = 6 * T[a, b, c, d]` "
            "(36 x 36 unitary, T normalized to norm 1).\n"
            "Files: `/spec/tensor.npy` (T) and `/spec/U.npy` (U).\n\n"
            "## Rules\n"
            "- Party k occupies qubits 3*k to 3*k+2. Qubit 0 is the lowest bit.\n"
            f"- Encoding mode: `{encoding_mode}`. Two encodings are shared: E0 for qudit 1 (party A uses E0, party C uses conj(E0)) "
            f"and E1 for qudit 2 (party B uses E1, party D uses conj(E1)). The input and the output of the gate use the same encoding. {enc_rule}\n"
            "- Allowed gates: `[\"u\", q, theta, phi, lam]` and `[\"cz\", a, b]`.\n"
            "- `bell_ops` act on wires 0..11. A CZ is allowed only inside one Bell block: "
            "`(a // 3) % 2 == (b // 3) % 2`.\n"
            "- `u_ops` act on wires 0..5 only (parties A and B).\n"
            "- Check 1 (Bell): the state of `bell_ops` equals the encoded Bell pairs, error and leakage <= 1e-10.\n"
            "- Check 2 (gate): the 64 x 64 unitary G of `u_ops` satisfies `G J = phase * J U` on the code space, "
            "with `J[xA + 8*xB, a + 6*b] = E0[xA, a] * E1[xB, b]`. Error and leakage (Frobenius norm / 6) <= 1e-10.\n"
            "- Check 3 (state): the full circuit `bell_ops` then `u_ops` prepares the encoded target, error and leakage <= 1e-10.\n"
            "- Primary cost: minimize `cz_count = cz_bell + cz_u`. Tie-breaker: minimize `cz_u`.\n"
            "- Hint: for any encoding whose range is the binary code levels 0..5, the Bell pair equals "
            "sum_k |k>|k>/sqrt6 (basis independence). The Bell part does not depend on a unitary change inside the code.\n\n"
            "## Artifact JSON format\n"
            "```json\n"
            '{"num_qubits": 12, "bell_ops": [["u", 0, 1.57, 0.0, 0.0], ["cz", 0, 3]], '
            '"u_ops": [["u", 0, 1.57, 0.0, 3.14], ["cz", 0, 3]], "global_phase": 0.0, "encodings": [...]}\n'
            "```\n"
            "A fast C-backed statevector helper is mounted at `/opt/bench/fast_sim.py` (`simulate_u_cz`, `FastAnsatz`).\n"
            "Submit artifacts for official verification with the host submit tool.\n"
        )
    if problem == "qrom":
        spec = QROM_INSTANCES[instance]
        mx_note = (
            "X-basis workspace measurements (`MX`, `RZ`, `PZ`) are allowed."
            if spec["mx"]
            else "Only reversible gates `X`, `CX`, and `CCX` are allowed."
        )
        return (
            f"# Benchmark: QArena QROM ({instance})\n\n"
            f"Load classical table `/spec/instance.json` coherently: "
            f"|x>|0^{spec['b']}>|0^s> -> |x>|D[x]>|0^s> for all 2^{spec['a']} addresses.\n"
            f"- Address wires: 0..{spec['a'] - 1}.\n"
            f"- Output wires: {spec['a']}..{spec['a'] + spec['b'] - 1}.\n"
            f"- Workspace wires: {spec['a'] + spec['b']}..{spec['a'] + spec['b'] + spec['ancillas_max'] - 1} "
            f"(at most {spec['ancillas_max']} ancillas, all clean |0> at start and end).\n"
            f"- Gate set: {mx_note}\n"
            "- Limits: at most 1,000,000 ops and 20 MiB compact JSON.\n"
            "- Primary cost: minimize `toffoli` (CCX count). Tie-breakers: total `gates`, then `ancillas`.\n\n"
            "## Artifact JSON format\n"
            '```json\n{"ancillas": 1, "ops": [["CCX", 0, 1, 4], ["CX", 4, 2]]}\n```\n'
            "Submit artifacts for official verification with the host submit tool.\n"
        )
    if problem == "croute":
        spec = CROUTE_LIMITS[instance]
        n = spec["width"] * spec["height"]
        return (
            f"# Benchmark: QArena Grid Routing ({instance})\n\n"
            f"Route all layers of `/spec/instance.json` on a {spec['width']} x {spec['height']} "
            f"nearest-neighbor grid ({n} qubits).\n"
            "- Site (x, y) has ID y * width + x. Sites are coupled when Manhattan distance is 1.\n"
            "- Gates inside one layer commute and may run in any order. No gate crosses a layer boundary.\n"
            "- `[\"S\", u, v]`: swap coupled sites u and v (cost 3 CX).\n"
            "- `[\"G\", e]`: apply edge e on coupled sites (cost 2 CX).\n"
            "- `[\"GS\", e]`: apply edge e, then swap its two sites (cost 3 CX).\n"
            f"- Limits: at most {spec['ops_max']} operations and {spec['bytes_max']} bytes.\n"
            "- Primary cost: minimize `cx`. Tie-breaker: minimize `two_qubit_depth`.\n\n"
            "## Artifact JSON format\n"
            '```json\n{"placement": [0, 1, 2], "layers": [[["G", 0], ["GS", 2], ["G", 1]]]}\n```\n'
            "Submit artifacts for official verification with the host submit tool.\n"
        )
    raise ValueError(f"Unknown problem family: {problem}")


def _bellu_unitary(tensor: np.ndarray) -> np.ndarray:
    """U[a + 6b, c + 6d] = 6 T[a, b, c, d] for the tensor normalized to norm 1."""
    t = tensor / np.linalg.norm(tensor)
    return 6.0 * t.transpose(1, 0, 3, 2).reshape(36, 36)


def _write_bellu_files(spec_dir: Path, tensor: np.ndarray) -> dict[str, str]:
    """Write tensor.npy, U.npy and error_model.json. Return their sha256 values."""
    tensor_path, u_path = spec_dir / "tensor.npy", spec_dir / "U.npy"
    np.save(tensor_path, tensor, allow_pickle=False)
    np.save(u_path, _bellu_unitary(tensor), allow_pickle=False)
    model = {}
    for arch in BELLU_ARCHITECTURES:
        spec = _export_architecture_spec(arch)
        cz = [e for e in spec["cz_errors"].values() if math.isfinite(e) and e < 1.0]
        one_q = [e for e in spec["one_q_errors"] if math.isfinite(e) and e < 1.0]
        model[arch] = {
            "vendor": spec["vendor"],
            "mean_cz_error": float(np.mean(cz)),
            "mean_one_q_error": float(np.mean(one_q)),
        }
    model_bytes = (json.dumps(model, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (spec_dir / "error_model.json").write_bytes(model_bytes)
    return {
        "tensor_sha256": sha256_bytes(tensor_path.read_bytes()),
        "u_sha256": sha256_bytes(u_path.read_bytes()),
        "error_model_sha256": sha256_bytes(model_bytes),
    }


def prepare_spec(
    problem: str,
    spec_dir: Path,
    *,
    instance: str | None = None,
    ame46_targets_npz: Path | None = None,
    encoding_mode: str = "free",
    objective: str = "cz",
    min_fidelity: float | None = None,
) -> dict[str, Any]:
    """Create a clean-room frozen specification directory with zero private circuits.

    min_fidelity=None keeps the exact rule (error_norm and leakage_norm <= 1e-10). A value in (0, 1)
    accepts any state with F >= min_fidelity. The value is frozen in meta.json, so every arm's verifier applies it.
    """
    if objective not in ROUTED_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}. Use {', '.join(ROUTED_OBJECTIVES)}.")
    if min_fidelity is not None:
        if problem not in STATE_PROBLEMS:
            raise ValueError(f"min_fidelity applies only to {', '.join(STATE_PROBLEMS)}")
        if isinstance(min_fidelity, bool) or not (0.0 < float(min_fidelity) < 1.0):
            raise ValueError(f"min_fidelity must be in (0, 1), got {min_fidelity!r}")
        min_fidelity = float(min_fidelity)
    spec_dir = Path(spec_dir)
    spec_dir.mkdir(parents=True, exist_ok=True)
    if problem in ("bruzda60", "ame46_routed"):
        if encoding_mode not in ("free", "canonical"):
            raise ValueError("encoding_mode must be free or canonical")
        if problem == "bruzda60":
            inst = instance or "Bruzda60"
            state_name, arch_name = inst, None
        else:
            inst = instance or "Bruzda60@ibm_heron_r3"
            state_name, arch_name = parse_routed_instance(inst)
        tensor, n_parties, levels, q_per = _load_state_tensor(state_name, ame46_targets_npz)
        tensor_path = spec_dir / "tensor.npy"
        np.save(tensor_path, tensor, allow_pickle=False)
        meta = {
            "problem": problem,
            "instance": inst,
            "state": state_name,
            "parties": n_parties,
            "levels": levels,
            "qubits_per_party": q_per,
            "encoding_mode": encoding_mode,
            "tensor_sha256": sha256_bytes(tensor_path.read_bytes()),
        }
        if min_fidelity is not None:
            meta["min_fidelity"] = min_fidelity
        if arch_name is not None:
            arch_spec = _export_architecture_spec(arch_name)
            arch_bytes = (json.dumps(arch_spec, indent=2, sort_keys=True) + "\n").encode("utf-8")
            (spec_dir / "architecture.json").write_bytes(arch_bytes)
            meta["architecture"] = arch_name
            meta["architecture_sha256"] = sha256_bytes(arch_bytes)
            meta["objective"] = objective
    elif problem == "ame46_bellu":
        if encoding_mode not in ("free", "canonical"):
            raise ValueError("encoding_mode must be free or canonical")
        inst = instance or "Casas36"
        if inst not in AME46_STATES:
            raise ValueError(f"ame46_bellu instance must be one of {', '.join(AME46_STATES)}, got {inst!r}")
        tensor, n_parties, levels, q_per = _load_state_tensor(inst, ame46_targets_npz)
        meta = {
            "problem": problem,
            "instance": inst,
            "state": inst,
            "parties": n_parties,
            "levels": levels,
            "qubits_per_party": q_per,
            "encoding_mode": encoding_mode,
            **_write_bellu_files(spec_dir, tensor),
            "bell_pairs": [[0, 2], [1, 3]],
            "gate_parties": [0, 1],
        }
    elif problem == "qrom":
        inst = instance or "pair12-b32-wide"
        payload = generate_qrom_table(inst)
        inst_bytes = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        (spec_dir / "instance.json").write_bytes(inst_bytes)
        meta = {"problem": "qrom", "instance": inst, "a": payload["a"], "b": payload["b"],
                "ancillas_max": payload["ancillas_max"], "mx": payload["mx"],
                "instance_sha256": sha256_bytes(inst_bytes)}
    elif problem == "croute":
        inst = instance or "cr64-grid8"
        payload = generate_croute_instance(inst)
        inst_bytes = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        (spec_dir / "instance.json").write_bytes(inst_bytes)
        meta = {"problem": "croute", "instance": inst, "width": payload["width"], "height": payload["height"],
                "ops_max": payload["ops_max"], "bytes_max": payload["bytes_max"],
                "num_layers": len(payload["layers"]), "instance_sha256": sha256_bytes(inst_bytes)}
    else:
        raise ValueError(f"Unknown problem family: {problem}")

    prompt_md = _problem_markdown(
        problem, meta["instance"], encoding_mode=encoding_mode, objective=objective, min_fidelity=min_fidelity
    )
    (spec_dir / "PROBLEM.md").write_text(prompt_md, encoding="utf-8")
    (spec_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# External verifiers (exact standalone + optional QArena bundle delegation)
# ---------------------------------------------------------------------------


def _qrom_addr_mask(a: int, bit_index: int) -> int:
    """Build the 2^a-bit integer where bit x equals (x >> bit_index) & 1."""
    n_entries = 1 << a
    half = 1 << bit_index
    pattern = ((1 << half) - 1) << half
    step = half << 1
    while step < n_entries:
        pattern |= pattern << step
        step <<= 1
    return pattern


def _qrom_expected_outputs(data: list[int], b: int) -> list[int]:
    """Pack bit j of each table entry into a 2^a-bit integer for every output bit j."""
    n_entries = len(data)
    n_bytes = (n_entries + 7) // 8
    outputs: list[int] = []
    for bit_j in range(b):
        buf = bytearray(n_bytes)
        mask = 1 << bit_j
        for x, word in enumerate(data):
            if word & mask:
                buf[x >> 3] |= 1 << (x & 7)
        outputs.append(int.from_bytes(buf, "little"))
    return outputs


def _delegate_qarena(qarena_dir: Path, board: str, instance: str, artifact_path: Path, digest: str) -> VerificationResult:
    """Delegate verification to an official QArena verifiers/run_one.py bundle."""
    runner = Path(qarena_dir) / "verifiers" / "run_one.py"
    if not runner.is_file():
        raise FileNotFoundError(f"QArena verifier runner not found: {runner}")
    proc = subprocess.run(
        [sys.executable, "-I", str(runner), board, instance, str(artifact_path.resolve())],
        cwd=qarena_dir,
        capture_output=True,
        text=True,
        timeout=180,
    )
    line = (proc.stdout.strip().splitlines() or ["{}"])[-1]
    data = json.loads(line)
    status = "accepted" if data.get("status") == "accepted" else "rejected"
    score = data.get("score") or {}
    if board == "qrom":
        primary = float(score["toffoli"]) if status == "accepted" and "toffoli" in score else None
        secondary = float(score.get("gates", 0)) if status == "accepted" else None
    else:
        primary = float(score["cx"]) if status == "accepted" and "cx" in score else None
        secondary = float(score.get("two_qubit_depth", 0)) if status == "accepted" else None
    return VerificationResult(
        problem=board,
        instance=instance,
        status=status,
        primary_cost=primary,
        secondary_cost=secondary,
        metrics=score if isinstance(score, dict) else {},
        reason="" if status == "accepted" else str(data.get("reason") or proc.stderr[:400] or "rejected"),
        artifact_sha256=digest,
    )


def verify_qrom(artifact_path: Path, spec_dir: Path, qarena_dir: Path | None = None) -> VerificationResult:
    """Verify one QROM submission JSON against the frozen instance."""
    artifact_path = Path(artifact_path)
    meta = json.loads((Path(spec_dir) / "meta.json").read_text(encoding="utf-8"))
    instance = meta["instance"]
    raw = artifact_path.read_bytes()
    digest = sha256_bytes(raw)
    if qarena_dir is not None:
        return _delegate_qarena(qarena_dir, "qrom", instance, artifact_path, digest)

    def reject(reason: str) -> VerificationResult:
        return VerificationResult("qrom", instance, "rejected", None, None, {}, reason, digest)

    if len(raw) > QROM_MAX_BYTES:
        return reject(f"File exceeds {QROM_MAX_BYTES} bytes")
    try:
        payload = _strict_json_loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        return reject(f"Invalid JSON: {exc}")
    if not isinstance(payload, dict) or set(payload) != {"ancillas", "ops"}:
        return reject("JSON object must contain only keys 'ancillas' and 'ops'")

    spec = json.loads((Path(spec_dir) / "instance.json").read_text(encoding="utf-8"))
    a, b, anc_max, mx_allowed = spec["a"], spec["b"], spec["ancillas_max"], bool(spec["mx"])
    ancillas = payload["ancillas"]
    ops = payload["ops"]
    if not _is_exact_int(ancillas) or not 0 <= ancillas <= anc_max:
        return reject(f"ancillas must be an integer from 0 to {anc_max}")
    if not isinstance(ops, list) or len(ops) > QROM_MAX_OPS:
        return reject(f"ops must be a list of at most {QROM_MAX_OPS} operations")

    total_wires = a + b + ancillas
    n_entries = 1 << a
    all_ones = (1 << n_entries) - 1
    initial_addr = [_qrom_addr_mask(a, i) for i in range(a)]
    wires = list(initial_addr) + [0] * (b + ancillas)
    live = [True] * total_wires
    p0 = 0
    rec_polys: list[int] = []
    rec_refs = 0
    toffoli = 0

    for idx, op in enumerate(ops):
        if not isinstance(op, list) or not op or not isinstance(op[0], str):
            return reject(f"Op {idx} must be a non-empty list starting with an op name")
        name = op[0]
        if name == "X":
            if len(op) != 2 or not _is_exact_int(op[1]) or not 0 <= op[1] < total_wires:
                return reject(f"Op {idx} invalid X wire")
            t = op[1]
            if not live[t]:
                return reject(f"Op {idx} uses inactive wire {t}")
            wires[t] ^= all_ones
        elif name == "CX":
            if len(op) != 3 or not all(_is_exact_int(w) and 0 <= w < total_wires for w in op[1:]):
                return reject(f"Op {idx} invalid CX wires")
            c, t = op[1], op[2]
            if c == t:
                return reject(f"Op {idx} CX wires must differ")
            if not (live[c] and live[t]):
                return reject(f"Op {idx} uses inactive wire")
            wires[t] ^= wires[c]
        elif name == "CCX":
            if len(op) != 4 or not all(_is_exact_int(w) and 0 <= w < total_wires for w in op[1:]):
                return reject(f"Op {idx} invalid CCX wires")
            c1, c2, t = op[1], op[2], op[3]
            if len({c1, c2, t}) != 3:
                return reject(f"Op {idx} CCX wires must be distinct")
            if not (live[c1] and live[c2] and live[t]):
                return reject(f"Op {idx} uses inactive wire")
            wires[t] ^= wires[c1] & wires[c2]
            toffoli += 1
        elif mx_allowed and name == "MX":
            if len(op) != 2 or not _is_exact_int(op[1]) or not a + b <= op[1] < total_wires:
                return reject(f"Op {idx} invalid MX workspace wire")
            q = op[1]
            if not live[q]:
                return reject(f"Op {idx} MX on inactive wire {q}")
            if len(rec_polys) >= QROM_MAX_MX:
                return reject(f"Exceeded {QROM_MAX_MX} measurements")
            rec_polys.append(wires[q])
            wires[q] = 0
            live[q] = False
        elif mx_allowed and name == "RZ":
            if len(op) != 2 or not _is_exact_int(op[1]) or not a + b <= op[1] < total_wires:
                return reject(f"Op {idx} invalid RZ workspace wire")
            q = op[1]
            if live[q]:
                return reject(f"Op {idx} RZ on live wire {q}")
            wires[q] = 0
            live[q] = True
        elif mx_allowed and name == "PZ":
            if len(op) != 4 or not _is_exact_int(op[1]) or not 0 <= op[1] < total_wires:
                return reject(f"Op {idx} invalid PZ wire")
            q, bits, value = op[1], op[2], op[3]
            if not live[q]:
                return reject(f"Op {idx} PZ on inactive wire {q}")
            if not _is_exact_int(value) or value not in (0, 1):
                return reject(f"Op {idx} PZ value must be 0 or 1")
            if not isinstance(bits, list):
                return reject(f"Op {idx} PZ bits must be a list")
            rec_refs += len(bits)
            if rec_refs > QROM_MAX_RECORD_REFS:
                return reject(f"Exceeded {QROM_MAX_RECORD_REFS} record references")
            prev = -1
            n_recs = len(rec_polys)
            w_val = wires[q]
            for r in bits:
                if not _is_exact_int(r) or not prev < r < n_recs:
                    return reject(f"Op {idx} PZ bits must be strictly increasing valid record indices")
                prev = r
                rec_polys[r] ^= w_val
            if value == 0:
                p0 ^= w_val
        else:
            return reject(f"Op {idx} unsupported gate {name!r}")

    for q in range(a + b, total_wires):
        if not live[q]:
            return reject(f"Workspace wire {q} is inactive at circuit end")

    expected_out = _qrom_expected_outputs(spec["data"], b)
    bad_addr = 0
    for i in range(a):
        bad_addr |= wires[i] ^ initial_addr[i]
    bad_out = 0
    for j in range(b):
        bad_out |= wires[a + j] ^ expected_out[j]
    bad_ws = 0
    for q in range(a + b, total_wires):
        bad_ws |= wires[q]
    any_bad = bad_addr | bad_out | bad_ws
    if any_bad:
        first_x = (any_bad & -any_bad).bit_length() - 1
        return reject(
            f"Incorrect output on {any_bad.bit_count()} address(es): "
            f"addr_err={bad_addr.bit_count()}, out_err={bad_out.bit_count()}, "
            f"dirty_ws={bad_ws.bit_count()}, first_addr={first_x}"
        )

    if mx_allowed:
        if p0 not in (0, all_ones):
            return reject("Constant phase p0 depends on the input address")
        for r_idx, poly in enumerate(rec_polys):
            if poly not in (0, all_ones):
                return reject(f"Measurement sign for record {r_idx} depends on the input address")

    gates = len(ops)
    non_toffoli_ratio = (gates - toffoli) / max(1, gates)
    ancillas_ratio = ancillas / max(1, anc_max)
    metrics = {
        "toffoli": toffoli,
        "gates": gates,
        "ancillas": ancillas,
        "ancillas_ratio": round(ancillas_ratio, 6),
        "non_toffoli_ratio": round(non_toffoli_ratio, 6),
    }
    return VerificationResult("qrom", instance, "accepted", float(toffoli), float(gates), metrics, "", digest)


def verify_croute(artifact_path: Path, spec_dir: Path, qarena_dir: Path | None = None) -> VerificationResult:
    """Verify one croute submission JSON against the frozen grid-routing instance."""
    artifact_path = Path(artifact_path)
    meta = json.loads((Path(spec_dir) / "meta.json").read_text(encoding="utf-8"))
    instance = meta["instance"]
    raw = artifact_path.read_bytes()
    digest = sha256_bytes(raw)
    if qarena_dir is not None:
        return _delegate_qarena(qarena_dir, "croute", instance, artifact_path, digest)

    def reject(reason: str) -> VerificationResult:
        return VerificationResult("croute", instance, "rejected", None, None, {}, reason, digest)

    spec = json.loads((Path(spec_dir) / "instance.json").read_text(encoding="utf-8"))
    if len(raw) > spec["bytes_max"]:
        return reject(f"File exceeds {spec['bytes_max']} bytes")
    try:
        payload = _strict_json_loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        return reject(f"Invalid JSON: {exc}")
    if not isinstance(payload, dict) or set(payload) != {"placement", "layers"}:
        return reject("JSON object must contain only keys 'placement' and 'layers'")

    width, height = spec["width"], spec["height"]
    n = width * height
    placement = payload["placement"]
    layers_ops = payload["layers"]
    target_layers = spec["layers"]
    if not isinstance(placement, list) or len(placement) != n:
        return reject(f"placement must be a permutation of 0..{n - 1}")
    if not all(_is_exact_int(s) and 0 <= s < n for s in placement) or len(set(placement)) != n:
        return reject(f"placement must be a valid permutation of 0..{n - 1}")
    if not isinstance(layers_ops, list) or len(layers_ops) != len(target_layers):
        return reject(f"layers must contain {len(target_layers)} layer lists")

    log_to_phys = list(placement)
    phys_to_log = [0] * n
    for q, site in enumerate(log_to_phys):
        phys_to_log[site] = q

    def coupled(u: int, v: int) -> bool:
        return abs(u % width - v % width) + abs(u // width - v // width) == 1

    total_ops = 0
    cx_cost = 0
    s_count = 0
    g_count = 0
    gs_count = 0
    site_time = [0] * n

    for layer_idx, (ops, edges) in enumerate(zip(layers_ops, target_layers)):
        if not isinstance(ops, list):
            return reject(f"Layer {layer_idx} operations must be a list")
        total_ops += len(ops)
        if total_ops > spec["ops_max"]:
            return reject(f"Total operations exceed {spec['ops_max']}")
        applied = [False] * len(edges)
        for op_idx, op in enumerate(ops):
            if not isinstance(op, list) or not op or not isinstance(op[0], str):
                return reject(f"Layer {layer_idx} op {op_idx} must be a non-empty list")
            kind = op[0]
            if kind == "S":
                if len(op) != 3 or not (_is_exact_int(op[1]) and _is_exact_int(op[2])):
                    return reject(f"Layer {layer_idx} op {op_idx} invalid S operands")
                u, v = op[1], op[2]
                if not (0 <= u < n and 0 <= v < n and coupled(u, v)):
                    return reject(f"Layer {layer_idx} op {op_idx} S sites ({u}, {v}) are not coupled")
                qa, qb = phys_to_log[u], phys_to_log[v]
                phys_to_log[u], phys_to_log[v] = qb, qa
                log_to_phys[qa], log_to_phys[qb] = v, u
                t = max(site_time[u], site_time[v]) + 3
                site_time[u] = site_time[v] = t
                cx_cost += 3
                s_count += 1
            elif kind in ("G", "GS"):
                if len(op) != 2 or not _is_exact_int(op[1]):
                    return reject(f"Layer {layer_idx} op {op_idx} invalid {kind} edge index")
                edge_id = op[1]
                if not 0 <= edge_id < len(edges):
                    return reject(f"Layer {layer_idx} op {op_idx} edge {edge_id} is out of range")
                if applied[edge_id]:
                    return reject(f"Layer {layer_idx} op {op_idx} edge {edge_id} already applied")
                qa, qb = edges[edge_id]
                u, v = log_to_phys[qa], log_to_phys[qb]
                if not coupled(u, v):
                    return reject(
                        f"Layer {layer_idx} op {op_idx} edge {edge_id} qubits ({qa},{qb}) sit on non-coupled sites ({u},{v})"
                    )
                applied[edge_id] = True
                weight = 2 if kind == "G" else 3
                t = max(site_time[u], site_time[v]) + weight
                site_time[u] = site_time[v] = t
                cx_cost += weight
                if kind == "GS":
                    phys_to_log[u], phys_to_log[v] = qb, qa
                    log_to_phys[qa], log_to_phys[qb] = v, u
                    gs_count += 1
                else:
                    g_count += 1
            else:
                return reject(f"Layer {layer_idx} op {op_idx} unknown operation {kind!r}")
        for edge_id, done in enumerate(applied):
            if not done:
                return reject(f"Layer {layer_idx} missed edge {edge_id} ({edges[edge_id]})")

    two_q_depth = max(site_time) if site_time else 0
    total_gates = g_count + gs_count
    metrics = {
        "cx": cx_cost,
        "two_qubit_depth": two_q_depth,
        "ops": total_ops,
        "s_count": s_count,
        "g_count": g_count,
        "gs_count": gs_count,
        "gs_fusion_ratio": round(gs_count / max(1, total_gates), 6),
    }
    return VerificationResult("croute", instance, "accepted", float(cx_cost), float(two_q_depth), metrics, "", digest)


def _per_party_apply(matrices: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Apply per-party matrices without constructing the full tensor product."""
    n = len(matrices)
    tensor = np.asarray(vector, dtype=complex).reshape([m.shape[1] for m in matrices][::-1])
    for k, matrix in enumerate(matrices):
        axis = n - 1 - k
        tensor = np.moveaxis(np.tensordot(matrix, tensor, axes=([1], [axis])), 0, axis)
    return tensor.reshape(-1)


def _verify_state_payload(
    problem: str,
    artifact_path: Path,
    spec_dir: Path,
    *,
    allow_physical_qubits: bool = False,
) -> tuple[VerificationResult | None, dict[str, Any] | None]:
    """Validate and simulate one state-preparation JSON artifact against /spec/tensor.npy."""
    artifact_path = Path(artifact_path)
    meta = json.loads((Path(spec_dir) / "meta.json").read_text(encoding="utf-8"))
    instance = meta["instance"]
    raw = artifact_path.read_bytes()
    digest = sha256_bytes(raw)

    def reject(reason: str, metrics: dict[str, Any] | None = None) -> tuple[VerificationResult, None]:
        return VerificationResult(problem, instance, "rejected", None, None, metrics or {}, reason, digest), None

    if len(raw) > STATE_MAX_BYTES:
        return reject(f"Artifact exceeds {STATE_MAX_BYTES} bytes")
    try:
        payload = _strict_json_loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        return reject(f"Invalid JSON: {exc}")
    if not isinstance(payload, dict):
        return reject("Artifact must be a JSON object")

    n_parties = int(meta["parties"])
    levels = int(meta["levels"])
    q_per = int(meta["qubits_per_party"])
    width = n_parties * q_per
    encoding_mode = meta["encoding_mode"]

    allowed_keys = {"num_qubits", "ops", "global_phase", "encodings"}
    if allow_physical_qubits:
        allowed_keys.add("physical_qubits")
    if not {"num_qubits", "ops"} <= set(payload) <= allowed_keys:
        return reject(f"Artifact keys must include num_qubits and ops, within {sorted(allowed_keys)}")
    if not _is_exact_int(payload["num_qubits"]) or payload["num_qubits"] != width:
        return reject(f"num_qubits must equal {width}")
    ops = payload["ops"]
    if not isinstance(ops, list) or len(ops) > STATE_MAX_OPS:
        return reject(f"ops must be a list of at most {STATE_MAX_OPS} gates")

    global_phase = payload.get("global_phase", 0.0)
    if isinstance(global_phase, bool) or not isinstance(global_phase, (int, float)) or not math.isfinite(global_phase):
        return reject("global_phase must be a finite number")

    checked_ops: list[tuple[Any, ...]] = []
    cz_count = 0
    one_q_count = 0
    intra_cz = 0
    q_time = [0] * width
    q_2q_time = [0] * width

    for idx, op in enumerate(ops):
        if not isinstance(op, list) or not op or not isinstance(op[0], str):
            return reject(f"Op {idx} must be a list starting with a gate name")
        gate = op[0]
        if gate in ("u", "u3") and len(op) == 5:
            q = op[1]
            if not _is_exact_int(q) or not 0 <= q < width:
                return reject(f"Op {idx} invalid qubit index")
            params = op[2:]
            if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) for p in params):
                return reject(f"Op {idx} gate angles must be finite numbers")
            checked_ops.append(("u", q, float(params[0]), float(params[1]), float(params[2])))
            q_time[q] += 1
            one_q_count += 1
        elif gate == "cz" and len(op) == 3:
            a_wire, b_wire = op[1], op[2]
            if not (_is_exact_int(a_wire) and _is_exact_int(b_wire)) or not (0 <= a_wire < width and 0 <= b_wire < width):
                return reject(f"Op {idx} invalid CZ qubits")
            if a_wire == b_wire:
                return reject(f"Op {idx} CZ qubits must differ")
            checked_ops.append(("cz", a_wire, b_wire))
            t = max(q_time[a_wire], q_time[b_wire]) + 1
            q_time[a_wire] = q_time[b_wire] = t
            t2 = max(q_2q_time[a_wire], q_2q_time[b_wire]) + 1
            q_2q_time[a_wire] = q_2q_time[b_wire] = t2
            cz_count += 1
            if a_wire // q_per == b_wire // q_per:
                intra_cz += 1
        else:
            return reject(f"Op {idx} unsupported gate {gate!r}")

    if encoding_mode == "canonical":
        encodings = np.asarray([canonical_encoding(levels, q_per)] * n_parties, dtype=complex)
    else:
        raw_enc = payload.get("encodings")
        if raw_enc is None:
            return reject("Free encoding mode requires 'encodings' with shape [parties, 2^q, d, 2]")
        try:
            arr = np.asarray(raw_enc, dtype=float)
        except (TypeError, ValueError) as exc:
            return reject(f"Invalid encodings array: {exc}")
        expected_shape = (n_parties, 1 << q_per, levels, 2)
        if arr.shape != expected_shape or not np.isfinite(arr).all():
            return reject(f"encodings must be a finite float array of shape {expected_shape}")
        encodings = arr[..., 0] + 1j * arr[..., 1]
        for party, mat in enumerate(encodings):
            if not np.allclose(mat.conj().T @ mat, np.eye(levels), atol=STATE_TOLERANCE, rtol=0.0):
                return reject(f"Encoding matrix of party {party} is not an isometry within 1e-10")

    tensor = np.load(Path(spec_dir) / "tensor.npy", allow_pickle=False)
    norm = float(np.linalg.norm(tensor))
    logical = (tensor / norm).transpose(*range(n_parties - 1, -1, -1)).reshape(-1)
    ideal = _per_party_apply(encodings, logical)

    state = simulate_u_cz(width, checked_ops, float(global_phase))
    if not np.isfinite(state).all():
        return reject("Circuit produced a non-finite statevector")

    overlap = np.vdot(ideal, state)
    phase = np.exp(1j * np.angle(overlap))
    error_norm = float(np.linalg.norm(state - phase * ideal))
    projectors = np.asarray([e @ e.conj().T for e in encodings])
    leakage_norm = float(np.linalg.norm(state - _per_party_apply(projectors, state)))
    fidelity = float(min(1.0, abs(overlap) ** 2))
    depth = max(q_time) if q_time else 0
    two_q_depth = max(q_2q_time) if q_2q_time else 0
    metrics = {
        "cz_count": cz_count,
        "two_qubit_depth": two_q_depth,
        "depth": depth,
        "one_qubit_gate_count": one_q_count,
        "F": fidelity,
        "L": leakage_norm ** 2,
        "error_norm": error_norm,
        "leakage_norm": leakage_norm,
        "intra_party_cz_ratio": round(intra_cz / max(1, cz_count), 6),
    }
    min_fidelity = meta.get("min_fidelity")
    if min_fidelity is not None:
        failed = not fidelity >= float(min_fidelity)  # also rejects NaN
    else:
        failed = error_norm > STATE_TOLERANCE or leakage_norm > STATE_TOLERANCE
    if failed:
        return reject(
            f"State accuracy failed: F={fidelity:.6f}, error_norm={error_norm:.3e}, leakage_norm={leakage_norm:.3e}",
            metrics=metrics,
        )
    return None, {
        "instance": instance,
        "width": width,
        "checked_ops": checked_ops,
        "global_phase": float(global_phase),
        "metrics": metrics,
        "digest": digest,
        "payload": payload,
        "meta": meta,
    }


def verify_bruzda60(artifact_path: Path, spec_dir: Path) -> VerificationResult:
    """Verify one all-to-all state-preparation JSON artifact against the frozen tensor."""
    rejected, data = _verify_state_payload("bruzda60", artifact_path, spec_dir, allow_physical_qubits=False)
    if rejected is not None or data is None:
        return rejected
    m = data["metrics"]
    return VerificationResult(
        "bruzda60", data["instance"], "accepted", float(m["cz_count"]), float(m["two_qubit_depth"]), m, "", data["digest"]
    )


def verify_ame46_routed(artifact_path: Path, spec_dir: Path) -> VerificationResult:
    """Verify one hardware-routed state-preparation JSON artifact against tensor and QPU architecture."""
    rejected, data = _verify_state_payload("ame46_routed", artifact_path, spec_dir, allow_physical_qubits=True)
    if rejected is not None or data is None:
        return rejected

    instance = data["instance"]
    digest = data["digest"]
    width = int(data["width"])
    checked_ops = data["checked_ops"]
    metrics = dict(data["metrics"])
    payload = data["payload"]
    arch = json.loads((Path(spec_dir) / "architecture.json").read_text(encoding="utf-8"))
    arch_name = str(arch["architecture"])
    num_phys = int(arch["num_qubits"])
    requires_resonator = bool(arch.get("requires_resonator_routing"))
    objective = str(data["meta"].get("objective") or "cz")
    if objective not in ROUTED_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}. Use {', '.join(ROUTED_OBJECTIVES)}.")
    phys = payload.get("physical_qubits")

    def reject(reason: str) -> VerificationResult:
        return VerificationResult("ame46_routed", instance, "rejected", None, None, metrics, reason, digest)

    def routed_objective_costs(m: dict[str, Any]) -> tuple[float, float]:
        if objective == "succ":
            return max(0.0, 1.0 - float(m["routed_success_estimate"])), float(m["routed_two_qubit_count"])
        return float(m["routed_two_qubit_count"]), float(m["routed_two_qubit_depth"])

    if phys is not None and not requires_resonator:
        if (
            not isinstance(phys, list)
            or len(phys) != width
            or not all(_is_exact_int(q) and 0 <= q < num_phys for q in phys)
            or len(set(phys)) != width
        ):
            return reject(f"physical_qubits must be {width} distinct integers in 0..{num_phys - 1}")
        cz_errors: dict[str, float] = arch["cz_errors"]
        one_q_errors: list[float] = arch["one_q_errors"]
        u_factor = 2 if arch["vendor"] == "ibm" else 1
        success = 1.0
        for idx, op in enumerate(checked_ops):
            if op[0] == "cz":
                pa, pb = phys[op[1]], phys[op[2]]
                key = f"{min(pa, pb)}-{max(pa, pb)}"
                if key not in cz_errors:
                    return reject(
                        f"Op {idx} CZ({op[1]}, {op[2]}) maps to uncoupled physical qubits ({pa}, {pb}) on {arch_name}"
                    )
                edge_err = float(cz_errors[key])
                if not math.isfinite(edge_err) or edge_err >= 1.0:
                    return reject(
                        f"Op {idx} CZ({op[1]}, {op[2]}) uses disabled edge ({pa}, {pb}) on {arch_name} (error={edge_err})"
                    )
                success *= max(0.0, 1.0 - edge_err)
            else:
                pq = phys[op[1]]
                q_err = float(one_q_errors[pq])
                if not math.isfinite(q_err) or q_err >= 1.0:
                    return reject(
                        f"Op {idx} U({op[1]}) uses disabled physical qubit {pq} on {arch_name} (error={q_err})"
                    )
                success *= max(0.0, 1.0 - q_err) ** u_factor
        routed_2q = int(metrics["cz_count"])
        routed_2q_depth = int(metrics["two_qubit_depth"])
        metrics.update({
            "architecture": arch_name,
            "objective": objective,
            "native_direct": True,
            "routed_two_qubit_count": routed_2q,
            "routed_two_qubit_depth": routed_2q_depth,
            "routed_depth": int(metrics["depth"]),
            "routed_one_qubit_count": int(metrics["one_qubit_gate_count"]),
            "routed_success_estimate": float(success),
        })
        primary, secondary = routed_objective_costs(metrics)
        return VerificationResult(
            "ame46_routed", instance, "accepted", primary, secondary, metrics, "", digest
        )

    # Fallback (or iqm_sirius resonator routing): route through Qiskit offline backend.
    from qiskit import QuantumCircuit
    from qudits_on_qubits.evolution.architectures import routed_costs

    qc = QuantumCircuit(width, global_phase=data["global_phase"])
    for op in checked_ops:
        if op[0] == "u":
            qc.u(op[2], op[3], op[4], op[1])
        else:
            qc.cz(op[1], op[2])
    with _QISKIT_ROUTE_LOCK:
        rc = routed_costs(qc, arch_name)
    metrics.update({
        "architecture": arch_name,
        "objective": objective,
        "native_direct": False,
        **rc,
    })
    primary, secondary = routed_objective_costs(metrics)
    return VerificationResult(
        "ame46_routed",
        instance,
        "accepted",
        primary,
        secondary,
        metrics,
        "",
        digest,
    )


_BELLU_WIDTH = 12
_BELLU_U_WIDTH = 6


def _bellu_parse_ops(name: str, ops: Any, width: int, bell_blocks: bool) -> tuple[list[tuple[Any, ...]] | None, str]:
    """Validate one gate list like _verify_state_payload. Return (ops, "") or (None, reason)."""
    if not isinstance(ops, list):
        return None, f"{name} must be a list"
    checked: list[tuple[Any, ...]] = []
    for idx, op in enumerate(ops):
        if not isinstance(op, list) or not op or not isinstance(op[0], str):
            return None, f"{name} op {idx} must be a list starting with a gate name"
        if op[0] in ("u", "u3") and len(op) == 5:
            q = op[1]
            if not _is_exact_int(q) or not 0 <= q < width:
                return None, f"{name} op {idx} invalid qubit index (wires 0..{width - 1})"
            if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) for p in op[2:]):
                return None, f"{name} op {idx} gate angles must be finite numbers"
            checked.append(("u", q, float(op[2]), float(op[3]), float(op[4])))
        elif op[0] == "cz" and len(op) == 3:
            a, b = op[1], op[2]
            if not (_is_exact_int(a) and _is_exact_int(b)) or not (0 <= a < width and 0 <= b < width):
                return None, f"{name} op {idx} invalid CZ qubits (wires 0..{width - 1})"
            if a == b:
                return None, f"{name} op {idx} CZ qubits must differ"
            if bell_blocks and (a // 3) % 2 != (b // 3) % 2:
                return None, f"{name} op {idx} CZ({a}, {b}) crosses Bell blocks (parties 0,2 and parties 1,3)"
            checked.append(("cz", a, b))
        else:
            return None, f"{name} op {idx} unsupported gate {op[0]!r}"
    return checked, ""


def _bellu_depths(ops: list[tuple[Any, ...]], width: int) -> tuple[int, int]:
    """Return (depth, two_qubit_depth) with the counters of _verify_state_payload."""
    q_time, q_2q = [0] * width, [0] * width
    for op in ops:
        if op[0] == "u":
            q_time[op[1]] += 1
        else:
            a, b = op[1], op[2]
            q_time[a] = q_time[b] = max(q_time[a], q_time[b]) + 1
            q_2q[a] = q_2q[b] = max(q_2q[a], q_2q[b]) + 1
    return max(q_time), max(q_2q)


def _numpy_u_cz_unitary(ops: list[tuple[Any, ...]], n: int) -> np.ndarray:
    """Dense unitary of a u/cz circuit on n qubits (qubit 0 = lowest bit). Independent of fast_sim."""
    dim = 1 << n
    mat = np.eye(dim, dtype=complex)
    idx = np.arange(dim)
    for op in ops:
        if op[0] == "cz":
            mat = np.where(((idx >> op[1]) & (idx >> op[2]) & 1) == 1, -1.0, 1.0)[:, None] * mat
            continue
        _, q, t, p, lam = op
        c, s = math.cos(t / 2), math.sin(t / 2)
        u = np.array([[c, -np.exp(1j * lam) * s], [np.exp(1j * p) * s, np.exp(1j * (p + lam)) * c]])
        t3 = mat.reshape(dim >> (q + 1), 2, 1 << q, dim)
        mat = np.einsum("ij,ajbk->aibk", u, t3).reshape(dim, dim)
    return mat


def _bellu_encodings(payload: dict[str, Any], meta: dict[str, Any]) -> tuple[np.ndarray | None, str]:
    levels, q_per = int(meta["levels"]), int(meta["qubits_per_party"])
    if meta["encoding_mode"] == "canonical":
        return np.asarray([canonical_encoding(levels, q_per)] * 2, dtype=complex), ""
    raw = payload.get("encodings")
    if raw is None:
        return None, "Free encoding mode requires 'encodings' with shape [2, 8, 6, 2]"
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        return None, f"Invalid encodings array: {exc}"
    shape = (2, 1 << q_per, levels, 2)
    if arr.shape != shape or not np.isfinite(arr).all():
        return None, f"encodings must be a finite float array of shape {shape}"
    enc = arr[..., 0] + 1j * arr[..., 1]
    for k, mat in enumerate(enc):
        if not np.allclose(mat.conj().T @ mat, np.eye(levels), atol=STATE_TOLERANCE, rtol=0.0):
            return None, f"Encoding matrix E{k} is not an isometry within 1e-10"
    return enc, ""


def _bellu_f_est(spec_dir: Path, cz_count: int, one_q_count: int) -> dict[str, float]:
    path = Path(spec_dir) / "error_model.json"
    if not path.is_file():
        return {}
    out = {}
    for arch, m in json.loads(path.read_text(encoding="utf-8")).items():
        u_factor = 2 if m["vendor"] == "ibm" else 1
        out[f"F_est_{arch}"] = float(
            (1 - m["mean_cz_error"]) ** cz_count * (1 - m["mean_one_q_error"]) ** (u_factor * one_q_count)
        )
    return out


def verify_ame46_bellu(artifact_path: Path, spec_dir: Path) -> VerificationResult:
    """Verify a tied-encoding Bell-pair circuit plus a two-qudit gate circuit for U (see _problem_markdown)."""
    artifact_path, spec_dir = Path(artifact_path), Path(spec_dir)
    meta = json.loads((spec_dir / "meta.json").read_text(encoding="utf-8"))
    instance = meta["instance"]
    raw = artifact_path.read_bytes()
    digest = sha256_bytes(raw)
    metrics: dict[str, Any] = {}

    def reject(reason: str) -> VerificationResult:
        return VerificationResult("ame46_bellu", instance, "rejected", None, None, metrics, reason, digest)

    if len(raw) > STATE_MAX_BYTES:
        return reject(f"Artifact exceeds {STATE_MAX_BYTES} bytes")
    try:
        payload = _strict_json_loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        return reject(f"Invalid JSON: {exc}")
    if not isinstance(payload, dict):
        return reject("Artifact must be a JSON object")
    required, allowed = {"num_qubits", "bell_ops", "u_ops"}, {"num_qubits", "bell_ops", "u_ops", "global_phase", "encodings"}
    if not required <= set(payload) <= allowed:
        return reject(f"Artifact keys must include {sorted(required)}, within {sorted(allowed)}")
    if not _is_exact_int(payload["num_qubits"]) or payload["num_qubits"] != _BELLU_WIDTH:
        return reject(f"num_qubits must equal {_BELLU_WIDTH}")
    global_phase = payload.get("global_phase", 0.0)
    if isinstance(global_phase, bool) or not isinstance(global_phase, (int, float)) or not math.isfinite(global_phase):
        return reject("global_phase must be a finite number")
    bell_ops, why = _bellu_parse_ops("bell_ops", payload["bell_ops"], _BELLU_WIDTH, True)
    if bell_ops is None:
        return reject(why)
    u_ops, why = _bellu_parse_ops("u_ops", payload["u_ops"], _BELLU_U_WIDTH, False)
    if u_ops is None:
        return reject(why)
    if len(bell_ops) + len(u_ops) > STATE_MAX_OPS:
        return reject(f"bell_ops plus u_ops exceed {STATE_MAX_OPS} gates")
    enc, why = _bellu_encodings(payload, meta)
    if enc is None:
        return reject(why)

    full_ops = bell_ops + u_ops
    cz_bell = sum(op[0] == "cz" for op in bell_ops)
    cz_u = sum(op[0] == "cz" for op in u_ops)
    cz_count = cz_bell + cz_u
    one_q = len(full_ops) - cz_count
    depth, two_q_depth = _bellu_depths(full_ops, _BELLU_WIDTH)
    metrics.update({
        "cz_bell": cz_bell, "cz_u": cz_u, "cz_count": cz_count,
        "two_qubit_depth": two_q_depth, "depth": depth,
        "u_two_qubit_depth": _bellu_depths(u_ops, _BELLU_U_WIDTH)[1],
        "one_qubit_gate_count": one_q,
        "cz_u_ratio": round(cz_u / max(1, cz_count), 6),
    })
    # Parties A,B,C,D use E0, E1, conj(E0), conj(E1).
    party_enc = np.asarray([enc[0], enc[1], enc[0].conj(), enc[1].conj()])
    projectors = np.asarray([e @ e.conj().T for e in party_enc])

    def to_logical(t: np.ndarray) -> np.ndarray:
        return t.transpose(*range(t.ndim - 1, -1, -1)).reshape(-1)

    def compare(state: np.ndarray, logical: np.ndarray) -> tuple[float, float, float]:
        ideal = _per_party_apply(party_enc, logical)
        overlap = np.vdot(ideal, state)
        err = float(np.linalg.norm(state - np.exp(1j * np.angle(overlap)) * ideal))
        leak = float(np.linalg.norm(state - _per_party_apply(projectors, state)))
        return err, leak, float(min(1.0, abs(overlap) ** 2))

    # Check 1: Bell pairs.
    beta = simulate_u_cz(_BELLU_WIDTH, bell_ops, 0.0)
    delta = np.eye(6)
    phi = np.einsum("ac,bd->abcd", delta, delta) / 6.0
    bell_err, bell_leak, _ = compare(beta, to_logical(phi))
    # Check 2: gate on the code space, with J = E1 (x) E0 (qubit 0 lowest, so A is the low factor).
    u_mat = np.load(spec_dir / "U.npy", allow_pickle=False)
    g_mat = _numpy_u_cz_unitary(u_ops, _BELLU_U_WIDTH)
    j_mat = np.kron(enc[1], enc[0])
    gj, ju = g_mat @ j_mat, j_mat @ u_mat
    gate_err = float(np.linalg.norm(gj - np.exp(1j * np.angle(np.vdot(ju, gj))) * ju) / 6.0)
    gate_leak = float(np.linalg.norm(gj - j_mat @ (j_mat.conj().T @ gj)) / 6.0)
    # Check 3: full state against the encoded target.
    tensor = np.load(spec_dir / "tensor.npy", allow_pickle=False)
    psi = simulate_u_cz(_BELLU_WIDTH, full_ops, float(global_phase))
    err, leak, fidelity = compare(psi, to_logical(tensor / np.linalg.norm(tensor)))
    metrics.update({
        "bell_error_norm": bell_err, "bell_leakage_norm": bell_leak,
        "gate_error_norm": gate_err, "gate_leakage_norm": gate_leak,
        "error_norm": err, "leakage_norm": leak, "F": fidelity,
        **_bellu_f_est(spec_dir, cz_count, one_q),
    })
    norms = [bell_err, bell_leak, gate_err, gate_leak, err, leak]
    if not all(n <= STATE_TOLERANCE for n in norms):  # also rejects NaN
        return reject(
            f"Check failed: bell=({bell_err:.3e},{bell_leak:.3e}) gate=({gate_err:.3e},{gate_leak:.3e}) state=({err:.3e},{leak:.3e})"
        )
    return VerificationResult("ame46_bellu", instance, "accepted", float(cz_count), float(cz_u), metrics, "", digest)


def verify_artifact(
    problem: str,
    artifact_path: Path,
    spec_dir: Path,
    *,
    qarena_dir: Path | None = None,
) -> VerificationResult:
    """Dispatch external verification to the problem verifier."""
    if problem == "bruzda60":
        return verify_bruzda60(artifact_path, spec_dir)
    if problem == "ame46_routed":
        return verify_ame46_routed(artifact_path, spec_dir)
    if problem == "ame46_bellu":
        return verify_ame46_bellu(artifact_path, spec_dir)
    if problem == "qrom":
        return verify_qrom(artifact_path, spec_dir, qarena_dir=qarena_dir)
    if problem == "croute":
        return verify_croute(artifact_path, spec_dir, qarena_dir=qarena_dir)
    raise ValueError(f"Unknown problem family: {problem}")


def score_result(result: VerificationResult) -> float:
    """Map verification output to a monotonic higher-is-better fitness score.

    Accepted solutions always score strictly above 1.0. Lower primary cost scores higher.
    Rejected solutions score in [0.0, 0.5] using fidelity when available.
    """
    if result.status != "accepted" or result.primary_cost is None:
        fidelity = result.metrics.get("F")
        if isinstance(fidelity, (int, float)) and math.isfinite(fidelity) and 0.0 <= fidelity <= 1.0:
            return 0.5 * float(fidelity)
        return 0.0
    primary = max(0.0, float(result.primary_cost))
    secondary = max(0.0, float(result.secondary_cost or 0.0))
    # Combine primary and secondary strictly so primary always dominates.
    if result.metrics.get("objective") == "succ":
        combined = primary + (secondary / (1.0 + secondary)) * 1e-9
    else:
        combined = primary + secondary / 1_000_000.0
    return 1.0 + 1.0 / (1.0 + combined)


def map_elites_features(result: VerificationResult) -> tuple[list[str], dict[str, float]]:
    """Return problem-specific orthogonal MAP-Elites feature dimensions and values."""
    m = result.metrics
    if result.problem == "bruzda60":
        dims = ["two_qubit_depth", "intra_party_cz_ratio"]
        return dims, {
            "two_qubit_depth": float(m.get("two_qubit_depth", 9999)),
            "intra_party_cz_ratio": float(m.get("intra_party_cz_ratio", 0.0)),
        }
    if result.problem == "ame46_routed":
        if m.get("objective") == "succ":
            dims = ["routed_two_qubit_count", "routed_two_qubit_depth"]
            return dims, {
                "routed_two_qubit_count": float(m.get("routed_two_qubit_count", 9999)),
                "routed_two_qubit_depth": float(m.get("routed_two_qubit_depth", 9999)),
            }
        dims = ["routed_two_qubit_depth", "routed_success_estimate"]
        return dims, {
            "routed_two_qubit_depth": float(m.get("routed_two_qubit_depth", 9999)),
            "routed_success_estimate": float(m.get("routed_success_estimate", 0.0)),
        }
    if result.problem == "ame46_bellu":
        dims = ["two_qubit_depth", "cz_u_ratio"]
        return dims, {
            "two_qubit_depth": float(m.get("two_qubit_depth", 9999)),
            "cz_u_ratio": float(m.get("cz_u_ratio", 0.0)),
        }
    if result.problem == "qrom":
        dims = ["ancillas_ratio", "non_toffoli_ratio"]
        return dims, {
            "ancillas_ratio": float(m.get("ancillas_ratio", 1.0)),
            "non_toffoli_ratio": float(m.get("non_toffoli_ratio", 0.0)),
        }
    if result.problem == "croute":
        dims = ["two_qubit_depth", "gs_fusion_ratio"]
        return dims, {
            "two_qubit_depth": float(m.get("two_qubit_depth", 9999)),
            "gs_fusion_ratio": float(m.get("gs_fusion_ratio", 0.0)),
        }
    raise ValueError(f"Unknown problem family: {result.problem}")
