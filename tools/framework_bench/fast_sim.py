"""Fast pure-C and NumPy statevector simulator for U + CZ circuits.

Compiles a tiny C shared library with gcc on first load when available, and falls back
transparently to vectorized NumPy otherwise. Computes exact statevectors and exact
reverse-mode (adjoint) infidelity gradients without Qiskit overhead.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Sequence

import numpy as np

_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>

static inline void apply_u_impl(double *re, double *im, int width, int q,
                                double th, double ph, double la, int adjoint) {
    const int64_t dim = (int64_t)1 << width;
    const int64_t step = (int64_t)1 << q;
    const int64_t period = step << 1;

    const double c = cos(0.5 * th);
    const double s = sin(0.5 * th);
    const double cp = cos(ph), sp = sin(ph);
    const double cl = cos(la), sl = sin(la);
    const double cpl = cos(ph + la), spl = sin(ph + la);

    double a_re = c,        a_im = 0.0;
    double b_re = -cl * s,  b_im = -sl * s;
    double c_re = cp * s,   c_im = sp * s;
    double d_re = cpl * c,  d_im = spl * c;

    if (adjoint) {
        double tb_re = c_re, tb_im = -c_im;
        double tc_re = b_re, tc_im = -b_im;
        b_re = tb_re; b_im = tb_im;
        c_re = tc_re; c_im = tc_im;
        d_im = -d_im;
    }

    for (int64_t base = 0; base < dim; base += period) {
        for (int64_t j = 0; j < step; ++j) {
            const int64_t i0 = base + j;
            const int64_t i1 = i0 + step;
            const double z_re = re[i0], z_im = im[i0];
            const double o_re = re[i1], o_im = im[i1];
            re[i0] = (a_re * z_re - a_im * z_im) + (b_re * o_re - b_im * o_im);
            im[i0] = (a_re * z_im + a_im * z_re) + (b_re * o_im + b_im * o_re);
            re[i1] = (c_re * z_re - c_im * z_im) + (d_re * o_re - d_im * o_im);
            im[i1] = (c_re * z_im + c_im * z_re) + (d_re * o_im + d_im * o_re);
        }
    }
}

static inline void apply_cz_impl(double *re, double *im, int width, int a, int b) {
    const int hi = a > b ? a : b;
    const int lo = a > b ? b : a;
    const int64_t dim = (int64_t)1 << width;
    const int64_t step_hi = (int64_t)1 << hi;
    const int64_t per_hi = step_hi << 1;
    const int64_t step_lo = (int64_t)1 << lo;
    const int64_t per_lo = step_lo << 1;

    for (int64_t bh = step_hi; bh < dim; bh += per_hi) {
        for (int64_t bl = bh + step_lo; bl < bh + step_hi; bl += per_lo) {
            for (int64_t j = 0; j < step_lo; ++j) {
                const int64_t idx = bl + j;
                re[idx] = -re[idx];
                im[idx] = -im[idx];
            }
        }
    }
}

void simulate_u_cz_c(int width, int n_ops, const int32_t *op_kind,
                     const int32_t *op_q0, const int32_t *op_q1,
                     const double *angles, double global_phase,
                     double *re, double *im) {
    const int64_t dim = (int64_t)1 << width;
    for (int64_t i = 0; i < dim; ++i) {
        re[i] = 0.0;
        im[i] = 0.0;
    }
    re[0] = cos(global_phase);
    im[0] = sin(global_phase);

    int slot = 0;
    for (int m = 0; m < n_ops; ++m) {
        if (op_kind[m] == 1) {
            apply_cz_impl(re, im, width, op_q0[m], op_q1[m]);
        } else {
            const double th = angles[3 * slot];
            const double ph = angles[3 * slot + 1];
            const double la = angles[3 * slot + 2];
            apply_u_impl(re, im, width, op_q0[m], th, ph, la, 0);
            slot += 1;
        }
    }
}

double adjoint_infidelity_grad_c(int width, int n_ops, const int32_t *op_kind,
                                 const int32_t *op_q0, const int32_t *op_q1,
                                 const double *angles,
                                 const double *tgt_re, const double *tgt_im,
                                 double *psi_re, double *psi_im,
                                 double *chi_re, double *chi_im,
                                 double *grad_out) {
    const int64_t dim = (int64_t)1 << width;
    for (int64_t i = 0; i < dim; ++i) {
        psi_re[i] = 0.0;
        psi_im[i] = 0.0;
    }
    psi_re[0] = 1.0;

    int n_u = 0;
    for (int m = 0; m < n_ops; ++m) {
        if (op_kind[m] == 1) {
            apply_cz_impl(psi_re, psi_im, width, op_q0[m], op_q1[m]);
        } else {
            apply_u_impl(psi_re, psi_im, width, op_q0[m],
                         angles[3 * n_u], angles[3 * n_u + 1], angles[3 * n_u + 2], 0);
            n_u += 1;
        }
    }

    // Overlap z = <target | psi>.
    double z_re = 0.0, z_im = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        z_re += tgt_re[i] * psi_re[i] + tgt_im[i] * psi_im[i];
        z_im += tgt_re[i] * psi_im[i] - tgt_im[i] * psi_re[i];
    }
    const double fid = z_re * z_re + z_im * z_im;
    const double loss = 1.0 - fid;

    // chi = z * target.
    for (int64_t i = 0; i < dim; ++i) {
        chi_re[i] = z_re * tgt_re[i] - z_im * tgt_im[i];
        chi_im[i] = z_re * tgt_im[i] + z_im * tgt_re[i];
    }

    int slot = n_u;
    for (int m = n_ops - 1; m >= 0; --m) {
        if (op_kind[m] == 1) {
            apply_cz_impl(psi_re, psi_im, width, op_q0[m], op_q1[m]);
            apply_cz_impl(chi_re, chi_im, width, op_q0[m], op_q1[m]);
            continue;
        }
        slot -= 1;
        const int q = op_q0[m];
        const double th = angles[3 * slot];
        const double ph = angles[3 * slot + 1];
        const double la = angles[3 * slot + 2];

        const double c = cos(0.5 * th), s = sin(0.5 * th);
        const double cp = cos(ph), sp = sin(ph);
        const double cl = cos(la), sl = sin(la);
        const double cpl = cos(ph + la), spl = sin(ph + la);

        const double u00_re = c,        u00_im = 0.0;
        const double u01_re = -cl * s,  u01_im = -sl * s;
        const double u10_re = cp * s,   u10_im = sp * s;
        const double u11_re = cpl * c,  u11_im = spl * c;

        // Adjoint U^dagger entries.
        const double ad00_re = u00_re,  ad00_im = -u00_im;
        const double ad01_re = u10_re,  ad01_im = -u10_im;
        const double ad10_re = u01_re,  ad10_im = -u01_im;
        const double ad11_re = u11_re,  ad11_im = -u11_im;

        double s00_re = 0.0, s00_im = 0.0;
        double s01_re = 0.0, s01_im = 0.0;
        double s10_re = 0.0, s10_im = 0.0;
        double s11_re = 0.0, s11_im = 0.0;

        const int64_t step = (int64_t)1 << q;
        const int64_t period = step << 1;

        for (int64_t base = 0; base < dim; base += period) {
            for (int64_t j = 0; j < step; ++j) {
                const int64_t i0 = base + j;
                const int64_t i1 = i0 + step;
                // Uncompute psi_before = U^dagger * psi_after.
                const double p0a_re = psi_re[i0], p0a_im = psi_im[i0];
                const double p1a_re = psi_re[i1], p1a_im = psi_im[i1];
                const double p0_re = (ad00_re * p0a_re - ad00_im * p0a_im) + (ad01_re * p1a_re - ad01_im * p1a_im);
                const double p0_im = (ad00_re * p0a_im + ad00_im * p0a_re) + (ad01_re * p1a_im + ad01_im * p1a_re);
                const double p1_re = (ad10_re * p0a_re - ad10_im * p0a_im) + (ad11_re * p1a_re - ad11_im * p1a_im);
                const double p1_im = (ad10_re * p0a_im + ad10_im * p0a_re) + (ad11_re * p1a_im + ad11_im * p1a_re);
                psi_re[i0] = p0_re; psi_im[i0] = p0_im;
                psi_re[i1] = p1_re; psi_im[i1] = p1_im;

                // Accumulate S_ab = sum conj(chi_a) * psi_before_b.
                const double x0_re = chi_re[i0], x0_im = chi_im[i0];
                const double x1_re = chi_re[i1], x1_im = chi_im[i1];
                s00_re += x0_re * p0_re + x0_im * p0_im;
                s00_im += x0_re * p0_im - x0_im * p0_re;
                s01_re += x0_re * p1_re + x0_im * p1_im;
                s01_im += x0_re * p1_im - x0_im * p1_re;
                s10_re += x1_re * p0_re + x1_im * p0_im;
                s10_im += x1_re * p0_im - x1_im * p0_re;
                s11_re += x1_re * p1_re + x1_im * p1_im;
                s11_im += x1_re * p1_im - x1_im * p1_re;

                // Propagate chi_before = U^dagger * chi_after.
                chi_re[i0] = (ad00_re * x0_re - ad00_im * x0_im) + (ad01_re * x1_re - ad01_im * x1_im);
                chi_im[i0] = (ad00_re * x0_im + ad00_im * x0_re) + (ad01_re * x1_im + ad01_im * x1_re);
                chi_re[i1] = (ad10_re * x0_re - ad10_im * x0_im) + (ad11_re * x1_re - ad11_im * x1_im);
                chi_im[i1] = (ad10_re * x0_im + ad10_im * x0_re) + (ad11_re * x1_im + ad11_im * x1_re);
            }
        }

        // dU/dtheta entries.
        const double d00_re = -0.5 * s,      d00_im = 0.0;
        const double d01_re = -0.5 * cl * c, d01_im = -0.5 * sl * c;
        const double d10_re =  0.5 * cp * c, d10_im =  0.5 * sp * c;
        const double d11_re = -0.5 * cpl * s, d11_im = -0.5 * spl * s;

        const double g_th_re = (d00_re * s00_re - d00_im * s00_im)
                             + (d01_re * s01_re - d01_im * s01_im)
                             + (d10_re * s10_re - d10_im * s10_im)
                             + (d11_re * s11_re - d11_im * s11_im);
        // i * (a + ib) = -b + ia -> Re(i * u * s) = -Im(u * s) = -(u_re * s_im + u_im * s_re).
        const double g_ph_re = -(u10_re * s10_im + u10_im * s10_re)
                             - (u11_re * s11_im + u11_im * s11_re);
        const double g_la_re = -(u01_re * s01_im + u01_im * s01_re)
                             - (u11_re * s11_im + u11_im * s11_re);

        grad_out[3 * slot]     = -2.0 * g_th_re;
        grad_out[3 * slot + 1] = -2.0 * g_ph_re;
        grad_out[3 * slot + 2] = -2.0 * g_la_re;
    }
    return loss;
}
"""

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED = False


def compile_c_library(dest_so: Path | None = None) -> Path | None:
    """Compile the C kernel to a shared library and return its path, or None if gcc is absent."""
    gcc = shutil.which("gcc")
    if gcc is None:
        return None
    digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    target = Path(dest_so) if dest_so is not None else Path(tempfile.gettempdir()) / f"qoq_fast_sim_{digest}.so"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qoq-fast-sim-") as tmp:
        src = Path(tmp) / "fast_sim.c"
        out = Path(tmp) / "fast_sim.so"
        src.write_text(_C_SOURCE, encoding="utf-8")
        proc = subprocess.run(
            [gcc, "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(out), "-lm"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not out.is_file():
            return None
        tmp_dst = target.with_suffix(f".{os.getpid()}.tmp.so")
        shutil.copy2(out, tmp_dst)
        os.replace(tmp_dst, target)
    return target


def _load_c_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB_CACHE
    _LIB_TRIED = True
    # Check for a precompiled library next to this module first (read-only sandbox path).
    sibling = Path(__file__).resolve().with_name("libfast_sim.so")
    so_path = sibling if sibling.is_file() else compile_c_library()
    if so_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        dbl_p = ctypes.POINTER(ctypes.c_double)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        lib.simulate_u_cz_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i32_p, i32_p, i32_p, dbl_p, ctypes.c_double, dbl_p, dbl_p,
        ]
        lib.simulate_u_cz_c.restype = None
        lib.adjoint_infidelity_grad_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i32_p, i32_p, i32_p, dbl_p,
            dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        ]
        lib.adjoint_infidelity_grad_c.restype = ctypes.c_double
        _LIB_CACHE = lib
    except OSError:
        _LIB_CACHE = None
    return _LIB_CACHE


def _pack_ops(ops: Sequence[Sequence[object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_ops = len(ops)
    kinds = np.empty(n_ops, dtype=np.int32)
    q0 = np.empty(n_ops, dtype=np.int32)
    q1 = np.zeros(n_ops, dtype=np.int32)
    angles_list: list[float] = []
    for idx, op in enumerate(ops):
        name = op[0]
        if name == "cz":
            kinds[idx] = 1
            q0[idx] = int(op[1])
            q1[idx] = int(op[2])
        elif name in ("u", "u3"):
            kinds[idx] = 0
            q0[idx] = int(op[1])
            angles_list.extend((float(op[2]), float(op[3]), float(op[4])))
        else:
            raise ValueError(f"Unsupported gate in fast_sim: {name!r}")
    return kinds, q0, q1, np.asarray(angles_list, dtype=np.float64)


def _simulate_numpy(width: int, ops: Sequence[Sequence[object]], global_phase: float = 0.0) -> np.ndarray:
    state = np.zeros(1 << width, dtype=np.complex128)
    state[0] = np.exp(1j * float(global_phase))
    for op in ops:
        if op[0] == "cz":
            a, b = int(op[1]), int(op[2])
            hi, lo = (a, b) if a > b else (b, a)
            view = state.reshape(1 << (width - 1 - hi), 2, 1 << (hi - lo - 1), 2, 1 << lo)
            view[:, 1, :, 1, :] *= -1.0
        else:
            q = int(op[1])
            th, ph, la = float(op[2]), float(op[3]), float(op[4])
            c, s = math.cos(0.5 * th), math.sin(0.5 * th)
            ep, el = complex(math.cos(ph), math.sin(ph)), complex(math.cos(la), math.sin(la))
            u00, u01, u10, u11 = c, -el * s, ep * s, ep * el * c
            view = state.reshape(1 << (width - 1 - q), 2, 1 << q)
            zero = view[:, 0, :].copy()
            one = view[:, 1, :]
            view[:, 0, :] = u00 * zero + u01 * one
            view[:, 1, :] = u10 * zero + u11 * one
    return state


def simulate_u_cz(
    width: int,
    ops: Sequence[Sequence[object]],
    global_phase: float = 0.0,
    *,
    use_c: bool = True,
) -> np.ndarray:
    """Return the exact complex128 statevector for a U/U3/CZ circuit on `width` qubits."""
    lib = _load_c_lib() if use_c else None
    if lib is None:
        return _simulate_numpy(width, ops, global_phase)
    kinds, q0, q1, angles = _pack_ops(ops)
    dim = 1 << width
    re = np.empty(dim, dtype=np.float64)
    im = np.empty(dim, dtype=np.float64)
    ang_buf = angles if angles.size else np.zeros(1, dtype=np.float64)
    k_buf = kinds if kinds.size else np.zeros(1, dtype=np.int32)
    q0_buf = q0 if q0.size else np.zeros(1, dtype=np.int32)
    q1_buf = q1 if q1.size else np.zeros(1, dtype=np.int32)
    lib.simulate_u_cz_c(
        int(width),
        len(ops),
        k_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        q0_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        q1_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ang_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(global_phase),
        re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return re + 1j * im


class FastAnsatz:
    """Reusable compiled U + CZ circuit template for fast infidelity and adjoint gradients."""

    def __init__(self, width: int, cz_pairs: Sequence[tuple[int, int]]) -> None:
        self.width = int(width)
        self.dim = 1 << self.width
        kinds: list[int] = []
        q0: list[int] = []
        q1: list[int] = []
        for q in range(self.width):
            kinds.append(0)
            q0.append(q)
            q1.append(0)
        for a, b in cz_pairs:
            kinds.extend((1, 0, 0))
            q0.extend((int(a), int(a), int(b)))
            q1.extend((int(b), 0, 0))
        self.kinds = np.asarray(kinds, dtype=np.int32)
        self.q0 = np.asarray(q0, dtype=np.int32)
        self.q1 = np.asarray(q1, dtype=np.int32)
        self.n_ops = len(kinds)
        self.num_u = int(np.sum(self.kinds == 0))
        self.num_params = 3 * self.num_u
        self._psi_re = np.empty(self.dim, dtype=np.float64)
        self._psi_im = np.empty(self.dim, dtype=np.float64)
        self._chi_re = np.empty(self.dim, dtype=np.float64)
        self._chi_im = np.empty(self.dim, dtype=np.float64)

    def value_and_grad(
        self,
        angles: np.ndarray,
        target: np.ndarray,
        *,
        use_c: bool = True,
    ) -> tuple[float, np.ndarray]:
        """Return (1 - |<target|psi>|^2, exact gradient wrt angles)."""
        x = np.ascontiguousarray(angles, dtype=np.float64)
        if x.shape != (self.num_params,):
            raise ValueError(f"Expected {self.num_params} angles, got {x.shape}")
        tgt = np.asarray(target, dtype=np.complex128)
        if tgt.shape != (self.dim,):
            raise ValueError(f"Expected target vector of length {self.dim}")
        lib = _load_c_lib() if use_c else None
        if lib is not None:
            tgt_re = np.ascontiguousarray(tgt.real, dtype=np.float64)
            tgt_im = np.ascontiguousarray(tgt.imag, dtype=np.float64)
            grad = np.empty(self.num_params, dtype=np.float64)
            loss = lib.adjoint_infidelity_grad_c(
                self.width,
                self.n_ops,
                self.kinds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.q0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.q1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tgt_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tgt_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._psi_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._psi_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._chi_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._chi_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            return float(loss), grad
        return self._value_and_grad_numpy(x, tgt)

    def _value_and_grad_numpy(self, x: np.ndarray, tgt: np.ndarray) -> tuple[float, np.ndarray]:
        psi = np.zeros(self.dim, dtype=np.complex128)
        psi[0] = 1.0
        slot = 0
        for m in range(self.n_ops):
            if self.kinds[m] == 1:
                a, b = int(self.q0[m]), int(self.q1[m])
                hi, lo = (a, b) if a > b else (b, a)
                view = psi.reshape(1 << (self.width - 1 - hi), 2, 1 << (hi - lo - 1), 2, 1 << lo)
                view[:, 1, :, 1, :] *= -1.0
            else:
                q = int(self.q0[m])
                th, ph, la = float(x[3 * slot]), float(x[3 * slot + 1]), float(x[3 * slot + 2])
                slot += 1
                c, s = math.cos(0.5 * th), math.sin(0.5 * th)
                ep, el = complex(math.cos(ph), math.sin(ph)), complex(math.cos(la), math.sin(la))
                view = psi.reshape(1 << (self.width - 1 - q), 2, 1 << q)
                z = view[:, 0, :].copy()
                o = view[:, 1, :]
                view[:, 0, :] = c * z - el * s * o
                view[:, 1, :] = ep * s * z + ep * el * c * o

        overlap = np.vdot(tgt, psi)
        loss = float(1.0 - abs(overlap) ** 2)
        chi = overlap * tgt
        grad = np.empty(self.num_params, dtype=np.float64)

        for m in range(self.n_ops - 1, -1, -1):
            if self.kinds[m] == 1:
                a, b = int(self.q0[m]), int(self.q1[m])
                hi, lo = (a, b) if a > b else (b, a)
                for arr in (psi, chi):
                    v = arr.reshape(1 << (self.width - 1 - hi), 2, 1 << (hi - lo - 1), 2, 1 << lo)
                    v[:, 1, :, 1, :] *= -1.0
                continue
            slot -= 1
            q = int(self.q0[m])
            th, ph, la = float(x[3 * slot]), float(x[3 * slot + 1]), float(x[3 * slot + 2])
            c, s = math.cos(0.5 * th), math.sin(0.5 * th)
            ep, el = complex(math.cos(ph), math.sin(ph)), complex(math.cos(la), math.sin(la))
            u00, u01, u10, u11 = c, -el * s, ep * s, ep * el * c

            vp = psi.reshape(1 << (self.width - 1 - q), 2, 1 << q)
            p0a, p1a = vp[:, 0, :].copy(), vp[:, 1, :].copy()
            p0 = u00.conjugate() * p0a + u10.conjugate() * p1a
            p1 = u01.conjugate() * p0a + u11.conjugate() * p1a
            vp[:, 0, :], vp[:, 1, :] = p0, p1

            vx = chi.reshape(1 << (self.width - 1 - q), 2, 1 << q)
            x0, x1 = vx[:, 0, :].copy(), vx[:, 1, :].copy()
            s00 = complex(np.vdot(x0, p0))
            s01 = complex(np.vdot(x0, p1))
            s10 = complex(np.vdot(x1, p0))
            s11 = complex(np.vdot(x1, p1))
            vx[:, 0, :] = u00.conjugate() * x0 + u10.conjugate() * x1
            vx[:, 1, :] = u01.conjugate() * x0 + u11.conjugate() * x1

            d00, d01, d10, d11 = -0.5 * s, -0.5 * el * c, 0.5 * ep * c, -0.5 * ep * el * s
            grad[3 * slot] = -2.0 * (d00 * s00 + d01 * s01 + d10 * s10 + d11 * s11).real
            grad[3 * slot + 1] = -2.0 * (1j * (u10 * s10 + u11 * s11)).real
            grad[3 * slot + 2] = -2.0 * (1j * (u01 * s01 + u11 * s11)).real
        return loss, grad
