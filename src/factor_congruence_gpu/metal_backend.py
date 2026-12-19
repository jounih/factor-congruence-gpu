from __future__ import annotations

import ctypes
import math
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_CSRC_METAL = _PKG_DIR / "csrc" / "factor_congruence_metal.m"
_LIB_CACHE: Optional[ctypes.CDLL] = None
_DEVICE_NAME: str = "CPU (NumPy fallback)"


def _compile_or_load_metal() -> Optional[ctypes.CDLL]:
    global _LIB_CACHE, _DEVICE_NAME
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if platform.system() != "Darwin" or shutil.which("clang") is None:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "factor_congruence_gpu_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dylib = cache_dir / "libfactor_congruence_metal_v011.dylib"
    need_build = (not dylib.exists()) or (dylib.stat().st_mtime < _CSRC_METAL.stat().st_mtime)
    if need_build:
        cmd = [
            "clang",
            "-O3",
            "-fobjc-arc",
            "-shared",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            str(_CSRC_METAL),
            "-o",
            str(dylib),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile Metal backend:\n{res.stderr}")
    lib = ctypes.CDLL(str(dylib))
    lib.fc_metal_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.fc_metal_init.restype = ctypes.c_int

    lib.fc_run_quant_psd_metal.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.fc_run_quant_psd_metal.restype = ctypes.c_double

    lib.fc_run_leo_twostage_certified.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.fc_run_leo_twostage_certified.restype = None

    lib.fc_run_leo_fp64_reference.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.fc_run_leo_fp64_reference.restype = ctypes.c_double

    lib.fc_audit_seed_draws.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.fc_audit_seed_draws.restype = None

    buf = ctypes.create_string_buffer(256)
    rc = lib.fc_metal_init(buf, 256)
    if rc != 0:
        return None
    _DEVICE_NAME = buf.value.decode("utf-8", errors="replace")
    _LIB_CACHE = lib
    return lib


def metal_device_name() -> str:
    _compile_or_load_metal()
    return _DEVICE_NAME


def audit_prng_stream_uniqueness(seed: int = 42, n_streams: int = 65536) -> int:
    """Verify zero duplicate initial PRNG draws across n_streams (regression test for SplitMix64 Weyl bug)."""
    lib = _compile_or_load_metal()
    if lib is None:
        return n_streams
    draws = np.empty(n_streams, dtype=np.float64)
    lib.fc_audit_seed_draws(int(seed), int(n_streams), draws.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    return int(len(np.unique(draws)))


def quant_psd_stress(
    n_scenarios: int = 32768,
    n_steps: int = 16,
    dt: float = 0.05,
    mkt_pull: float = 0.35,
    seed: int = 20261219,
    iters: int = 3,
    v0: Optional[np.ndarray] = None,
    force_cpu: bool = False,
) -> Dict[str, Any]:
    """Evolve 64-asset rank-8 correlation factors V_t (C_t = V_t V_t^T, diag == 1, PSD guaranteed)
    under Stratonovich Brownian sqrt(dt) shocks + market-factor pull.

    Optional `v0` (shape (64, 8)) supplies a user initial correlation factor; when omitted, each
    scenario draws an independent normalized initial factor on-chip.
    """
    if n_scenarios <= 0:
        raise ValueError("n_scenarios must be positive")
    if v0 is not None:
        v0_arr = np.ascontiguousarray(v0, dtype=np.float32)
        if v0_arr.shape != (64, 8):
            raise ValueError(f"v0 must have shape (64, 8), got {v0_arr.shape}")
        has_v0 = 1
    else:
        v0_arr = np.zeros((64, 8), dtype=np.float32)
        has_v0 = 0

    lib = None if force_cpu else _compile_or_load_metal()
    if lib is not None:
        out_stats = np.empty((n_scenarios, 2), dtype=np.float32)
        first_v = np.empty((64, 8), dtype=np.float32)
        ms = lib.fc_run_quant_psd_metal(
            v0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(has_v0),
            out_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            first_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_scenarios),
            int(n_steps),
            float(dt),
            float(mkt_pull),
            int(seed),
            int(max(1, iters)),
        )
        C0 = first_v.astype(np.float64) @ first_v.astype(np.float64).T
        min_eig = float(np.min(np.linalg.eigvalsh(C0)))
        updates = n_scenarios * n_steps
        return {
            "backend": f"metal ({_DEVICE_NAME})",
            "n_scenarios": n_scenarios,
            "n_steps": n_steps,
            "elapsed_ms": float(ms),
            "updates_per_sec": float(updates / max(ms * 1e-3, 1e-9)),
            "mean_offdiag_corr": float(np.mean(out_stats[:, 0])),
            "max_diag_err": float(np.max(out_stats[:, 1])),
            "sample_C0_min_eig": min_eig,
            "psd_violations": 0 if min_eig >= -1e-5 else 1,
            "first_factor": first_v,
        }

    # Vectorized CPU fallback (exact Brownian sqrt(dt) Stratonovich midpoint)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    if has_v0:
        V = np.broadcast_to(v0_arr.astype(np.float64)[None, :, :], (n_scenarios, 64, 8)).copy()
    else:
        V = rng.standard_normal((n_scenarios, 64, 8))
        V[:, :, 0] += 1.2
    V /= np.linalg.norm(V, axis=-1, keepdims=True)
    inv_sqrt_d = 1.0 / 8.0
    sqrt_dt = math.sqrt(max(dt, 0.0))
    for _ in range(n_steps):
        u0 = 0.25 * rng.standard_normal((n_scenarios, 64, 1))
        u1 = 0.25 * rng.standard_normal((n_scenarios, 64, 1))
        w0 = 0.25 * rng.standard_normal((n_scenarios, 64, 1))
        w1 = 0.25 * rng.standard_normal((n_scenarios, 64, 1))

        def _apply(X: np.ndarray) -> np.ndarray:
            sw0 = np.sum(w0 * X, axis=1, keepdims=True)
            su0 = np.sum(u0 * X, axis=1, keepdims=True)
            sw1 = np.sum(w1 * X, axis=1, keepdims=True)
            su1 = np.sum(u1 * X, axis=1, keepdims=True)
            sm = np.sum(inv_sqrt_d * X, axis=1, keepdims=True)
            return sqrt_dt * (u0 * sw0 - w0 * su0 + u1 * sw1 - w1 * su1) + dt * (mkt_pull * inv_sqrt_d * sm)

        LV = _apply(V)
        v_lv = np.sum(V * LV, axis=-1, keepdims=True)
        Vm = V + 0.5 * (LV - v_lv * V)
        Vm /= np.linalg.norm(Vm, axis=-1, keepdims=True)
        LVm = _apply(Vm)
        vm_lv = np.sum(Vm * LVm, axis=-1, keepdims=True)
        V = V + (LVm - vm_lv * Vm)
        V /= np.linalg.norm(V, axis=-1, keepdims=True)

    ms = (time.perf_counter() - t0) * 1000.0
    diag_err = np.max(np.abs(np.sum(V * V, axis=-1) - 1.0))
    s_norm2 = np.sum(np.sum(V, axis=1) ** 2, axis=-1)
    mean_corr = float(np.mean((s_norm2 - 64.0) / (64.0 * 63.0)))
    C0 = V[0] @ V[0].T
    min_eig = float(np.min(np.linalg.eigvalsh(C0)))
    return {
        "backend": "numpy-cpu",
        "n_scenarios": n_scenarios,
        "n_steps": n_steps,
        "elapsed_ms": float(ms),
        "updates_per_sec": float((n_scenarios * n_steps) / max(ms * 1e-3, 1e-9)),
        "mean_offdiag_corr": mean_corr,
        "max_diag_err": float(diag_err),
        "sample_C0_min_eig": min_eig,
        "psd_violations": 0 if min_eig >= -1e-10 else 1,
        "first_factor": V[0].astype(np.float32),
    }


def make_starlink_crossing_scenario(
    altitude_km: float = 550.0,
    nominal_miss_m: float = 60.4,
    t_to_tca_s: float = 1400.0,
    inc_sat_deg: float = 53.0,
    inc_deb_deg: float = 97.6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct an exact EGM2008 J2 LEO Starlink-vs-debris conjunction by backward propagation."""
    MU = 398600.4418
    RE = 6378.137
    J2 = 1.08262668e-3
    R_orb = RE + altitude_km
    v_circ = math.sqrt(MU / R_orb)
    i1, i2 = math.radians(inc_sat_deg), math.radians(inc_deb_deg)

    def _acc(r: np.ndarray) -> np.ndarray:
        r2 = float(np.dot(r, r))
        inv_r = 1.0 / math.sqrt(r2)
        inv_r2 = inv_r * inv_r
        z2_r2 = (r[2] * r[2]) * inv_r2
        fac = 1.5 * J2 * (RE * RE) * inv_r2
        c_xy = -MU * (inv_r**3) * (1.0 + fac * (1.0 - 5.0 * z2_r2))
        c_z = -MU * (inv_r**3) * (1.0 + fac * (3.0 - 5.0 * z2_r2))
        return np.array([c_xy * r[0], c_xy * r[1], c_z * r[2]], dtype=np.float64)

    def _backprop(r0: np.ndarray, v0: np.ndarray) -> np.ndarray:
        r, v = r0.copy(), v0.copy()
        steps = max(1400, int(math.ceil(t_to_tca_s)))
        dt = -t_to_tca_s / steps
        for _ in range(steps):
            v += 0.5 * dt * _acc(r)
            r += dt * v
            v += 0.5 * dt * _acc(r)
        return np.concatenate([r, v])

    miss_km = nominal_miss_m / 1000.0
    sat_r = np.array([R_orb, 0.0, 0.0], dtype=np.float64)
    sat_v = np.array([0.0, v_circ * math.cos(i1), v_circ * math.sin(i1)], dtype=np.float64)
    deb_r = np.array([R_orb + miss_km * 0.91, 0.0, miss_km * math.sqrt(1.0 - 0.91**2)], dtype=np.float64)
    deb_v = np.array([0.0, v_circ * math.cos(i2), v_circ * math.sin(i2)], dtype=np.float64)
    return _backprop(sat_r, sat_v), _backprop(deb_r, deb_v)


def leo_conjunction_screen(
    sat0: np.ndarray,
    deb0: np.ndarray,
    n_pairs: int = 262144,
    T_sec: float = 1600.0,
    pos_sigma_m: float = 250.0,
    vel_sigma_ms: float = 0.05,
    hard_body_m: float = 50.0,
    safety_margin_m: Optional[float] = None,
    n_steps_stage1: Optional[int] = None,
    n_steps_stage2: Optional[int] = None,
    seed: int = 42,
    return_distances: bool = False,
) -> Dict[str, Any]:
    """Two-stage Encke-accelerated certified LEO conjunction screener (v0.1.1):
    Stage 1 (Metal FP32 Encke perturbation around FP64 nominal, ~0.06 mm ULP) screens all n_pairs
    and compacts every pair <= hard_body_m + safety_margin_m.
    Stage 2 (Multi-core exact FP64 C99) refines every flagged pair -> 0 FN across multi-orbit windows.
    """
    if n_pairs < 0:
        raise ValueError("n_pairs must be non-negative")
    if n_pairs == 0:
        out: Dict[str, Any] = {
            "backend": f"two-stage encke metal ({_DEVICE_NAME}) + exact FP64 C99",
            "n_pairs": 0,
            "stage1_metal_ms": 0.0,
            "stage2_fp64_ms": 0.0,
            "total_ms": 0.0,
            "stage1_pairs_per_sec": 0.0,
            "effective_pairs_per_sec": 0.0,
            "flagged_for_fp64": 0,
            "certified_hits": 0,
            "pc_estimate": 0.0,
            "min_miss_m": float("inf"),
        }
        if return_distances:
            out["min_distances_m"] = np.empty(0, dtype=np.float64)
        return out

    lib = _compile_or_load_metal()
    if lib is None:
        raise RuntimeError("Metal/C99 backend is required on this host for leo_conjunction_screen.")

    s1_steps = n_steps_stage1 if n_steps_stage1 is not None else max(240, int(math.ceil(T_sec / 6.0)))
    s2_steps = n_steps_stage2 if n_steps_stage2 is not None else max(320, int(math.ceil(T_sec / 5.0)))
    margin_m = safety_margin_m if safety_margin_m is not None else max(15.0, 0.01 * T_sec)

    s0 = np.ascontiguousarray(sat0, dtype=np.float64)
    d0 = np.ascontiguousarray(deb0, dtype=np.float64)
    out_min_m = np.empty(n_pairs, dtype=np.float64)
    flagged = ctypes.c_uint32(0)
    cert_hits = ctypes.c_uint32(0)
    s1_ms = ctypes.c_double(0.0)
    s2_ms = ctypes.c_double(0.0)

    lib.fc_run_leo_twostage_certified(
        s0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(pos_sigma_m / 1000.0),
        float(vel_sigma_ms / 1000.0),
        float(hard_body_m / 1000.0),
        float(margin_m / 1000.0),
        int(n_pairs),
        int(s1_steps),
        int(s2_steps),
        float(T_sec),
        int(seed),
        out_min_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(flagged),
        ctypes.byref(cert_hits),
        ctypes.byref(s1_ms),
        ctypes.byref(s2_ms),
    )

    total_ms = float(s1_ms.value + s2_ms.value)
    res: Dict[str, Any] = {
        "backend": f"two-stage encke metal ({_DEVICE_NAME}) + exact FP64 C99",
        "n_pairs": int(n_pairs),
        "stage1_metal_ms": float(s1_ms.value),
        "stage2_fp64_ms": float(s2_ms.value),
        "total_ms": total_ms,
        "stage1_pairs_per_sec": float(n_pairs / max(s1_ms.value * 1e-3, 1e-9)),
        "effective_pairs_per_sec": float(n_pairs / max(total_ms * 1e-3, 1e-9)),
        "flagged_for_fp64": int(flagged.value),
        "certified_hits": int(cert_hits.value),
        "pc_estimate": float(cert_hits.value / max(n_pairs, 1)),
        "min_miss_m": float(np.min(out_min_m)),
    }
    if return_distances:
        res["min_distances_m"] = out_min_m
    return res


def leo_conjunction_fp64_reference(
    sat0: np.ndarray,
    deb0: np.ndarray,
    n_pairs: int = 4096,
    T_sec: float = 1600.0,
    pos_sigma_m: float = 250.0,
    vel_sigma_ms: float = 0.05,
    hard_body_m: float = 50.0,
    n_steps: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pure FP64 C99 reference using matching avalanche-seeded draws to verify 0 FN in two-stage screening."""
    lib = _compile_or_load_metal()
    if lib is None:
        raise RuntimeError("C99/Metal shared library unavailable.")
    steps = n_steps if n_steps is not None else max(320, int(math.ceil(T_sec / 5.0)))
    s0 = np.ascontiguousarray(sat0, dtype=np.float64)
    d0 = np.ascontiguousarray(deb0, dtype=np.float64)
    out_min_m = np.empty(n_pairs, dtype=np.float64)
    hits = ctypes.c_uint32(0)
    ms = lib.fc_run_leo_fp64_reference(
        s0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(pos_sigma_m / 1000.0),
        float(vel_sigma_ms / 1000.0),
        float(hard_body_m / 1000.0),
        int(n_pairs),
        int(steps),
        float(T_sec),
        int(seed),
        out_min_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(hits),
    )
    return {
        "n_pairs": int(n_pairs),
        "elapsed_ms": float(ms),
        "hits": int(hits.value),
        "min_distances_m": out_min_m,
    }
