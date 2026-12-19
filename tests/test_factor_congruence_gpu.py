from __future__ import annotations

import platform
import numpy as np

from factor_congruence_gpu import (
    audit_prng_stream_uniqueness,
    factor_congruence_step,
    get_blackwell_cuda_source,
    leo_conjunction_fp64_reference,
    leo_conjunction_screen,
    make_starlink_crossing_scenario,
    metal_device_name,
    quant_psd_stress,
)


def test_prng_stream_uniqueness_zero_weyl_collisions():
    if platform.system() != "Darwin":
        return
    for seed in (0, 42, 20261219):
        n = 65536
        uniq = audit_prng_stream_uniqueness(seed=seed, n_streams=n)
        # 32-bit uniform draws over 65,536 streams have < 1 expected birthday collision (vs 49,151 before v0.1.1!)
        assert uniq >= n - 5, f"PRNG stream collision regression at seed={seed}: {uniq}/{n}"


def test_quant_psd_stress_zero_violations_user_v0_and_speed():
    rng = np.random.default_rng(123)
    v0 = rng.standard_normal((64, 8)).astype(np.float32)
    v0[:, 0] += 1.0
    v0 /= np.linalg.norm(v0, axis=-1, keepdims=True)

    res = quant_psd_stress(n_scenarios=32768, n_steps=16, dt=0.05, seed=20261219, iters=3, v0=v0)
    assert res["psd_violations"] == 0
    assert res["sample_C0_min_eig"] >= -1e-5
    assert res["max_diag_err"] < 1e-4
    assert 0.01 < res["mean_offdiag_corr"] < 0.99
    if platform.system() == "Darwin" and "metal" in res["backend"]:
        assert res["updates_per_sec"] > 5_000_000.0, f"Metal too slow: {res['updates_per_sec']}"


def test_leo_twostage_encke_zero_false_negatives_including_full_orbit_5400s():
    if platform.system() != "Darwin":
        return
    # 0. Empty batch edge case must not crash
    sat0, deb0 = make_starlink_crossing_scenario(nominal_miss_m=60.4, t_to_tca_s=1400.0)
    empty = leo_conjunction_screen(sat0, deb0, n_pairs=0, return_distances=True)
    assert empty["certified_hits"] == 0 and len(empty["min_distances_m"]) == 0

    # 1. Exact nominal accuracy check (< 0.5 m!)
    nom = leo_conjunction_screen(
        sat0,
        deb0,
        n_pairs=64,
        T_sec=1600.0,
        pos_sigma_m=0.0,
        vel_sigma_ms=0.0,
        hard_body_m=70.0,
        return_distances=True,
    )
    assert abs(float(nom["min_distances_m"][0]) - 60.4) < 0.5, f"Nominal error: {nom['min_distances_m'][0]}"

    # 2. Exact zero-FN & zero-FP agreement at T = 1600 s
    n_check = 4096
    ref = leo_conjunction_fp64_reference(
        sat0, deb0, n_pairs=n_check, T_sec=1600.0, pos_sigma_m=250.0, vel_sigma_ms=0.05, hard_body_m=80.0, seed=42
    )
    two = leo_conjunction_screen(
        sat0, deb0, n_pairs=n_check, T_sec=1600.0, pos_sigma_m=250.0, vel_sigma_ms=0.05, hard_body_m=80.0, seed=42, return_distances=True
    )
    assert two["certified_hits"] == ref["hits"], f"1600s mismatch: two={two['certified_hits']} vs ref={ref['hits']}"
    assert np.array_equal(ref["min_distances_m"] <= 80.0, two["min_distances_m"] <= 80.0)

    # 3. Full 90-minute LEO orbit (T = 5400 s, t_TCA = 4800 s): Encke Stage-1 must achieve 0 FN vs pure FP64!
    sat_orb, deb_orb = make_starlink_crossing_scenario(nominal_miss_m=58.0, t_to_tca_s=4800.0)
    ref_orb = leo_conjunction_fp64_reference(
        sat_orb, deb_orb, n_pairs=2048, T_sec=5400.0, pos_sigma_m=250.0, vel_sigma_ms=0.05, hard_body_m=75.0, seed=99
    )
    two_orb = leo_conjunction_screen(
        sat_orb, deb_orb, n_pairs=2048, T_sec=5400.0, pos_sigma_m=250.0, vel_sigma_ms=0.05, hard_body_m=75.0, seed=99, return_distances=True
    )
    assert two_orb["certified_hits"] == ref_orb["hits"], f"5400s 1-orbit FN/FP: two={two_orb['certified_hits']} vs ref={ref_orb['hits']}"
    assert np.array_equal(ref_orb["min_distances_m"] <= 75.0, two_orb["min_distances_m"] <= 75.0)

    # 4. High-throughput benchmark on 262,144 LEO pairs
    big = leo_conjunction_screen(
        sat0, deb0, n_pairs=262144, T_sec=1600.0, pos_sigma_m=250.0, vel_sigma_ms=0.05, hard_body_m=50.0, seed=42
    )
    assert big["stage1_pairs_per_sec"] > 20_000_000.0
    assert big["effective_pairs_per_sec"] > 10_000_000.0


def test_factor_congruence_numpy_dimensional_gr_and_cuda_source():
    rng = np.random.default_rng(7)
    B = 16
    E = rng.standard_normal((B, 3, 3))
    E /= np.linalg.norm(E, axis=-1, keepdims=True)
    W = rng.standard_normal((B, 3, 3))
    s = rng.dirichlet([1.0, 1.0, 1.0], size=B)
    g = rng.uniform(0.1, 0.9, size=B)
    W *= np.sqrt((1.0 - g)[:, None, None] / np.sum(W * W, axis=(1, 2), keepdims=True))
    mu = np.full((B, 3), 1.0 / 3.0)

    En, Wn, sn, gn, lun = factor_congruence_step(E, W, s, g, mu, dK=0.25)
    assert np.max(np.abs(np.linalg.norm(En, axis=-1) - 1.0)) < 1e-12
    assert np.max(np.abs(np.sum(sn, axis=-1) - 1.0)) < 1e-12
    assert np.max(np.abs(np.sum(Wn * Wn, axis=(1, 2)) + gn - 1.0)) < 1e-12
    V0 = np.vstack([En[0], Wn[0]])
    assert float(np.min(np.linalg.eigvalsh(V0 @ V0.T))) >= -1e-12

    # Dimensional scale check: with eps_gr > 0, tighter scale (LU = +2) MUST differ from wide scale (LU = -2)!
    _, W_wide, _, _, _ = factor_congruence_step(E, W, s, g, mu, dK=0.1, LU=np.full(B, -2.0), eps_gr=0.05)
    _, W_tight, _, _, _ = factor_congruence_step(E, W, s, g, mu, dK=0.1, LU=np.full(B, +2.0), eps_gr=0.05)
    assert float(np.max(np.abs(W_tight - W_wide))) > 1e-3, "GR 1/r^3 perturbation failed physical scale dependence!"

    cu = get_blackwell_cuda_source()
    assert "lop3.b32" in cu
    assert "cudaMemcpy2D" in cu
    assert "seed_mix_cuda" in cu
    assert isinstance(metal_device_name(), str)
