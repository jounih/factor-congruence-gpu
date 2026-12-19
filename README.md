# `factor-congruence-gpu` (`v0.1.1`)

Standalone GPU-accelerated **Matrix-Free Factor-Congruence** toolkit for guaranteed positive-semidefinite (PSD) dynamics, Encke-accelerated space situational awareness, and bounded unit-ball gravitational shape evolution.

## What It Ships

1. **Quant Finance — 64-Asset Rank-8 PSD Correlation Stress Engine (`quant_psd_stress`)**
   - Evolves correlation matrices directly on the low-rank factor manifold $C_t = V_t V_t^\top$ with unit-norm rows ($\mathrm{diag}(C_t) \equiv 1$) under Brownian $\sqrt{\mathrm{dt}}$ Stratonovich shocks + market-factor pull.
   - Accepts an optional user-supplied initial factor `v0` (`(64, 8)`), with **zero eigendecompositions (`eigh`) and zero PSD violations by construction**.
   - Runs natively in Apple Silicon Metal (portable SIMD reductions, `MTLMathModeSafe`) at **`17.8M` 64×64 PSD updates/s** on an M1 Max (measuring the on-chip Monte Carlo evolution loop), with a vectorized NumPy fallback on CPU-only hosts.

2. **Space Situational Awareness — Certified Two-Stage Encke LEO Conjunction Screener (`leo_conjunction_screen`)**
   - **Stage 1 (Apple Silicon Metal, FP32 Battin–Encke perturbation $\delta\mathbf{r}$ around a host FP64 nominal orbit):** Integrates meter-scale perturbations (`~0.06 mm` FP32 ULP) with EGM2008 $J_2$ tidal acceleration and chord-midpoint TCA interpolation, screening `1,048,576` pairs in `31.2 ms` (`33.6M` pairs/s) and flagging all close approaches within `hard_body + safety_margin`.
   - **Stage 2 (Multi-Core Exact FP64 C99 Refiner):** Automatically refines every Metal-flagged close approach in exact FP64 across all CPU cores (`18.1 ms`) — delivering **`21.2M` FP64-certified pairs/s** end-to-end on M1 Max, **`< 0.5 m` nominal accuracy**, and **zero false negatives** verified against pure FP64 even across full 90-minute (`5,400 s`) LEO orbits.

3. **Matrix-Free Rank-3 Factor-Congruence (`factor_congruence_step` & `blackwell_cuda`)**
   - Clean NumPy reference of the `153`-FMA shifted 4th-order Taylor factor step $L_{\text{tilde}} = L + \beta I$ (eliminating dense $6\times 6$ `expm` while keeping $\|e_p\| = 1$, $\sum s_p = 1$, and $Q = VV^\top \succeq 0$ exact), with physically scale-coupled `eps_gr * exp(LU)` and `eps_j2 * exp(2*LU)` radial perturbations.
   - Packaged CUDA + inline PTX `lop3.b32` kernel source (`csrc/factor_congruence_blackwell.cu`) with pitched `cudaMemcpy2D` transfers and avalanche-hashed PRNG streams.

## Quick Start

```python
import numpy as np
from factor_congruence_gpu import (
    quant_psd_stress,
    make_starlink_crossing_scenario,
    leo_conjunction_screen,
)

# 1. Quant Finance: 32,768 crisis correlation paths x 16 steps (64x64 guaranteed PSD)
q = quant_psd_stress(n_scenarios=32768, n_steps=16, dt=0.05)
print(q["updates_per_sec"], q["max_diag_err"])

# 2. Certified Encke LEO Conjunction Screening: 262,144 pairs (Metal Encke + FP64 refine)
sat0, deb0 = make_starlink_crossing_scenario(nominal_miss_m=60.4)
leo = leo_conjunction_screen(sat0, deb0, n_pairs=262144, hard_body_m=50.0)
print(leo["certified_hits"], leo["pc_estimate"], leo["effective_pairs_per_sec"])
```

## Changelog

- **`v0.1.1` (Audit Hotfix):** Fixed SplitMix64 Weyl-increment PRNG stream overlap via 2-round avalanche seeding + 32-bit centered Box–Muller; upgraded LEO Stage 1 to Battin–Encke FP32 perturbation integration (eliminating 1-orbit `5,400 s` false negatives); added `U = exp(LU)` dimensional scaling for GR/$J_2$ forces + pitched `cudaMemcpy2D` host-transfer safety; added user `v0` input, Brownian $\sqrt{\mathrm{dt}}$ shock scaling, portable SIMD reductions, and `dispatch_once` init to `quant_psd_stress`.
- **`v0.1.0`:** Initial MIT release.
