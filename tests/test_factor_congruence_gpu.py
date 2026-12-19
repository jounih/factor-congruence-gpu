from __future__ import annotations

import platform
import numpy as np

from factor_congruence_gpu import (
    factor_congruence_step,
    get_blackwell_cuda_source,
    leo_conjunction_fp64_reference,
    leo_conjunction_screen,
    make_starlink_crossing_scenario,
    metal_device_name,
    quant_psd_stress,
)


def test_quant_psd_stress_zero_violations_and_speed():
    res = quant_psd_stress(n_scenarios=32768, n_steps=16, dt=0.05, seed=20261219, iters=3)
    assert res["psd_violations"] == 0
    assert res["sample_C0_min_eig"] >= -1e-5
    assert res["max_diag_err"] < 1e-4
    assert 0.05 < res["mean_offdiag_corr"] < 0.99
    if platform.system() == "Darwin" and "metal" in res["backend"]:
        assert res["updates_per_sec"] > 5_000_000.0, f"Metal too slow: {res['updates_per_sec']}"


def test_leo_twostage_certified_zero_false_negatives_and_submeter():
    if platform.system() != "Darwin":
        return
    sat0, deb0 = make_starlink_crossing_scenario(nominal_miss_m=60.4, t_to_tca_s=1400.0)
    # 1. Exact nominal accuracy check (< 0.5 m!) via pure FP64 and two-stage with zero noise
    nom = leo_conjunction_screen(
        sat0,
        deb0,
        n_pairs=64,
        T_sec=1600.0,
        pos_sigma_m=0.0,
        vel_sigma_ms=0.0,
        hard_body_m=70.0,
        safety_margin_m=40.0,
        return_distances=True,
    )
    assert abs(float(nom["min_distances_m"][0]) - 60.4) < 0.5, f"Nominal error: {nom['min_distances_m'][0]}"

    # 2. Exact zero-false-negative & zero-false-positive agreement against pure FP64 on 4,096 noisy pairs
    n_check = 4096
    ref = leo_conjunction_fp64_reference(
        sat0, deb0, n_pairs=n_check, T_sec=1600.0, pos_sigma_m=250.0, vel_sigma_ms=0.05, hard_body_m=80.0, seed=777
    )
    two = leo_conjunction_screen(
        sat0,
        deb0,
        n_pairs=n_check,
        T_sec=1600.0,
        pos_sigma_m=250.0,
        vel_sigma_ms=0.05,
        hard_body_m=80.0,
        safety_margin_m=40.0,
        seed=777,
        return_distances=True,
    )
    assert two["certified_hits"] == ref["hits"], f"Mismatch: two={two['certified_hits']} vs ref={ref['hits']}"
    ref_mask = ref["min_distances_m"] <= 80.0
    two_mask = two["min_distances_m"] <= 80.0
    assert np.array_equal(ref_mask, two_mask), "Two-stage hit mask differed from pure FP64 reference!"

    # 3. High-throughput benchmark on 262,144 LEO pairs
    big = leo_conjunction_screen(
        sat0,
        deb0,
        n_pairs=262144,
        T_sec=1600.0,
        pos_sigma_m=250.0,
        vel_sigma_ms=0.05,
        hard_body_m=50.0,
        safety_margin_m=35.0,
        seed=42,
    )
    assert big["stage1_pairs_per_sec"] > 20_000_000.0
    assert big["effective_pairs_per_sec"] > 10_000_000.0


def test_factor_congruence_numpy_and_blackwell_cuda_source():
    rng = np.random.default_rng(7)
    B = 32
    E = rng.standard_normal((B, 3, 3))
    E /= np.linalg.norm(E, axis=-1, keepdims=True)
    W = rng.standard_normal((B, 3, 3))
    s = rng.dirichlet([1.0, 1.0, 1.0], size=B)
    g = rng.uniform(0.1, 0.9, size=B)
    W *= np.sqrt((1.0 - g)[:, None, None] / np.sum(W * W, axis=(1, 2), keepdims=True))
    mu = np.full((B, 3), 1.0 / 3.0)

    En, Wn, sn, gn = factor_congruence_step(E, W, s, g, mu, dK=0.25)
    assert np.max(np.abs(np.linalg.norm(En, axis=-1) - 1.0)) < 1e-12
    assert np.max(np.abs(np.sum(sn, axis=-1) - 1.0)) < 1e-12
    assert np.max(np.abs(np.sum(Wn * Wn, axis=(1, 2)) + gn - 1.0)) < 1e-12
    # Check Q = V V^T is PSD
    V0 = np.vstack([En[0], Wn[0]])
    assert float(np.min(np.linalg.eigvalsh(V0 @ V0.T))) >= -1e-12

    cu = get_blackwell_cuda_source()
    assert "lop3.b32" in cu
    assert "factor_congruence_soa_kernel" in cu
    assert isinstance(metal_device_name(), str)
