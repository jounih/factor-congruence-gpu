from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
BLACKWELL_CUDA_SOURCE_PATH = _PKG_DIR / "csrc" / "factor_congruence_blackwell.cu"


def get_blackwell_cuda_source() -> str:
    """Return the packaged CUDA + inline PTX `lop3.b32` kernel source."""
    return BLACKWELL_CUDA_SOURCE_PATH.read_text(encoding="utf-8")


def factor_congruence_step(
    E: np.ndarray,
    W: np.ndarray,
    s: np.ndarray,
    g: np.ndarray,
    mu: np.ndarray,
    dK: float = 0.25,
    LU: Optional[np.ndarray] = None,
    eps_gr: float = 0.0,
    eps_j2: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Matrix-Free Rank-3 Factor-Congruence midpoint step (NumPy reference, v0.1.1).

    Evolves bounded 3-body unit-ball shape factors (E, W, s, g, LU) via the shifted generator
    L_tilde = L + beta * I (where scalar e^{-beta dK} cancels identically under positive
    diagonal normalization), guaranteeing ||e_p|| == 1, sum(s) == 1, and Q = V V^T >= 0.

    Note on physical non-Newtonian perturbations (v0.1.1 dimensional fix):
      Because s_p = (1/r_p) / U is scale-invariant, physical 1/r^3 (GR) and 1/r^4 (J2) radial
      perturbations multiply by physical inverse length scale U = exp(LU) and U^2 = exp(2*LU):
        1 + eps_gr * (U * s_p) + eps_j2 * (U * s_p)^2.
      When eps_gr == eps_j2 == 0 (pure Newtonian), dynamics are strictly scale-invariant in [-1, 1]^22.

    Returns:
      (E_out, W_out, s_out, g_out, LU_out)
    """
    B = E.shape[0]
    lu_cur = np.zeros(B, dtype=np.float64) if LU is None else np.asarray(LU, dtype=np.float64)
    m1, m2, m3 = mu[:, 0], mu[:, 1], mu[:, 2]
    DC = np.zeros((B, 3, 3), dtype=np.float64)
    DC[:, 0, 0] = -(m1 + m2)
    DC[:, 0, 1] = -m3
    DC[:, 0, 2] = +m3
    DC[:, 1, 0] = -m2
    DC[:, 1, 1] = -(m1 + m3)
    DC[:, 1, 2] = -m2
    DC[:, 2, 0] = +m1
    DC[:, 2, 1] = -m1
    DC[:, 2, 2] = -(m2 + m3)

    def _substep(
        E_in: np.ndarray,
        W_in: np.ndarray,
        s_in: np.ndarray,
        g_in: np.ndarray,
        lu_in: np.ndarray,
        E_base: np.ndarray,
        W_base: np.ndarray,
        s_base: np.ndarray,
        g_base: np.ndarray,
        lu_base: np.ndarray,
        dt: float,
        order: int,
        clamp_lim: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ew = np.sum(E_in * W_in, axis=-1)  # (B, 3)
        h = -s_in * ew
        alpha = np.sum(s_in * h, axis=-1)  # (B,)
        if eps_gr != 0.0 or eps_j2 != 0.0:
            U = np.exp(np.clip(lu_in, -30.0, 30.0))[:, None]
            inv_r = U * s_in
            pert = 1.0 + inv_r * (eps_gr + eps_j2 * inv_r)
        else:
            pert = 1.0
        r_fac = g_in[:, None] * (s_in**2) * pert
        F = DC * r_fac[:, None, :]  # (B, 3, 3)
        A = np.einsum("bij,bjk->bik", F, E_in)
        beta = 0.5 * g_in * alpha + np.sum(W_in * A, axis=(1, 2))

        ns = s_base * np.exp(np.clip(dt * (h - alpha[:, None]), -clamp_lim, clamp_lim))
        s_out = ns / np.sum(ns, axis=-1, keepdims=True)
        g_out = np.clip(g_base * np.exp(np.clip(dt * (alpha - 2.0 * beta), -clamp_lim, clamp_lim)), 1e-7, 1.0 - 1e-7)
        lu_out = lu_base + dt * alpha

        d = h + beta[:, None]
        accE = E_base.copy()
        accW = W_base.copy()
        uE = dt * (d[:, :, None] * E_base + s_in[:, :, None] * W_base)
        uW = dt * (A if order == 3 else np.einsum("bij,bjk->bik", F, E_base))
        accE += uE
        accW += uW
        for k in range(2, order + 1):
            c = dt / float(k)
            vE = c * (d[:, :, None] * uE + s_in[:, :, None] * uW)
            vW = c * np.einsum("bij,bjk->bik", F, uE)
            accE += vE
            accW += vW
            uE, uW = vE, vW

        E_out = accE / np.maximum(np.linalg.norm(accE, axis=-1, keepdims=True), 1e-12)
        w_n2 = np.sum(accW * accW, axis=(1, 2), keepdims=True)
        sc_w = np.sqrt(np.maximum(1.0 - g_out[:, None, None], 1e-7) / np.maximum(w_n2, 1e-12))
        W_out = accW * sc_w
        return E_out, W_out, s_out, g_out, lu_out

    Em, Wm, sm, gm, lum = _substep(E, W, s, g, lu_cur, E, W, s, g, lu_cur, 0.5 * dK, order=3, clamp_lim=2.0)
    return _substep(Em, Wm, sm, gm, lum, E, W, s, g, lu_cur, dK, order=4, clamp_lim=4.0)
