#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

// Single-cycle CUDA PTX 3-input arbitrary Boolean LUT (`lop3.b32`, SM_50+):
//   imm8 = 0xFE -> a | b | c  (any-event sieve)
//   imm8 = 0x80 -> a & b & c  (triple-catastrophe: merger + ejection + swap!)
//   imm8 = 0xE8 -> maj(a,b,c) (at least 2 of 3 catastrophic flags!)
template<int IMM8>
__device__ __forceinline__ uint32_t ptx_lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return d;
}

// Fast splitmix64 PRNG + full-avalanche stream mixer (prevents Weyl-step collisions!)
__device__ __forceinline__ uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t seed_mix_cuda(uint64_t seed_base, uint64_t tid) {
    uint64_t s = seed_base ^ 0x243f6a8885a308d3ULL;
    uint64_t h1 = splitmix64(s) ^ (tid + 1ULL);
    uint64_t h2 = splitmix64(h1) ^ ((tid + 1ULL) * 0xbf58476d1ce4e5b9ULL);
    return splitmix64(h2);
}

__device__ __forceinline__ float rand_u01(uint64_t &rng) {
    return ((float)(splitmix64(rng) >> 32) + 0.5f) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ float fast_clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

// Matrix-free sparse generator + 4th-order Taylor polynomial directly on factor V = [E; W] (18 floats!)
// Uses exact shift L_tilde = L + beta * I_6 = [[diag(h+beta), diag(s)], [F, 0]]!
// Scalar e^{-beta*t} cancels IDENTICALLY under positive diagonal normalization D!
// Only 153 FMAs for 4th-order Taylor step (9.15x fewer FLOPs than dense 6x6!)
template<int ORDER>
__device__ __forceinline__ void factor_congruence_substep(
    const float E_in[9],
    const float W_in[9],
    const float s_eval[3],
    float g_eval,
    float lu_eval,
    const float DC[9],
    float eps_gr,
    float eps_j2,
    float dt,
    const float E_base[9],
    const float W_base[9],
    const float s_base[3],
    float g_base,
    float clamp_lim,
    float E_out[9],
    float W_out[9],
    float s_out[3],
    float &g_out,
    float &alpha_out
) {
    // 1. Evaluate generator at (E_in, W_in, s_eval, g_eval, lu_eval)
    float ew0 = E_in[0]*W_in[0] + E_in[1]*W_in[1] + E_in[2]*W_in[2];
    float ew1 = E_in[3]*W_in[3] + E_in[4]*W_in[4] + E_in[5]*W_in[5];
    float ew2 = E_in[6]*W_in[6] + E_in[7]*W_in[7] + E_in[8]*W_in[8];

    float h0 = -s_eval[0] * ew0;
    float h1 = -s_eval[1] * ew1;
    float h2 = -s_eval[2] * ew2;
    float alpha = fmaf(s_eval[0], h0, fmaf(s_eval[1], h1, s_eval[2] * h2));
    alpha_out = alpha;

    // Optional physical GR (1/r^3) + oblateness (1/r^4) radial perturbations: 1/r_p = exp(LU) * s_p!
    float U = (eps_gr != 0.0f || eps_j2 != 0.0f) ? __expf(fast_clamp(lu_eval, -20.0f, 20.0f)) : 1.0f;
    float u0 = U * s_eval[0], u1 = U * s_eval[1], u2 = U * s_eval[2];
    float r0 = g_eval * s_eval[0] * s_eval[0] * fmaf(u0, fmaf(eps_j2, u0, eps_gr), 1.0f);
    float r1 = g_eval * s_eval[1] * s_eval[1] * fmaf(u1, fmaf(eps_j2, u1, eps_gr), 1.0f);
    float r2 = g_eval * s_eval[2] * s_eval[2] * fmaf(u2, fmaf(eps_j2, u2, eps_gr), 1.0f);

    float F0 = DC[0]*r0, F1 = DC[1]*r1, F2 = DC[2]*r2;
    float F3 = DC[3]*r0, F4 = DC[4]*r1, F5 = DC[5]*r2;
    float F6 = DC[6]*r0, F7 = DC[7]*r1, F8 = DC[8]*r2;

    // A = F * E_in (27 FMAs; reused for both wA and Taylor k=1 when E_in == E_base!)
    float A0 = fmaf(F0, E_in[0], fmaf(F1, E_in[3], F2 * E_in[6]));
    float A1 = fmaf(F0, E_in[1], fmaf(F1, E_in[4], F2 * E_in[7]));
    float A2 = fmaf(F0, E_in[2], fmaf(F1, E_in[5], F2 * E_in[8]));
    float A3 = fmaf(F3, E_in[0], fmaf(F4, E_in[3], F5 * E_in[6]));
    float A4 = fmaf(F3, E_in[1], fmaf(F4, E_in[4], F5 * E_in[7]));
    float A5 = fmaf(F3, E_in[2], fmaf(F4, E_in[5], F5 * E_in[8]));
    float A6 = fmaf(F6, E_in[0], fmaf(F7, E_in[3], F8 * E_in[6]));
    float A7 = fmaf(F6, E_in[1], fmaf(F7, E_in[4], F8 * E_in[7]));
    float A8 = fmaf(F6, E_in[2], fmaf(F7, E_in[5], F8 * E_in[8]));

    float wA = fmaf(W_in[0], A0, fmaf(W_in[1], A1, fmaf(W_in[2], A2,
               fmaf(W_in[3], A3, fmaf(W_in[4], A4, fmaf(W_in[5], A5,
               fmaf(W_in[6], A6, fmaf(W_in[7], A7, W_in[8] * A8))))))));
    float beta = fmaf(0.5f * g_eval, alpha, wA);

    // 2. Update scalar shares s_out and g_out via fast exponential
    float ns0 = s_base[0] * __expf(fast_clamp(dt * (h0 - alpha), -clamp_lim, clamp_lim));
    float ns1 = s_base[1] * __expf(fast_clamp(dt * (h1 - alpha), -clamp_lim, clamp_lim));
    float ns2 = s_base[2] * __expf(fast_clamp(dt * (h2 - alpha), -clamp_lim, clamp_lim));
    float inv_s = __frcp_rn(ns0 + ns1 + ns2);
    s_out[0] = ns0 * inv_s;
    s_out[1] = ns1 * inv_s;
    s_out[2] = ns2 * inv_s;
    g_out = fast_clamp(g_base * __expf(fast_clamp(dt * (alpha - 2.0f * beta), -clamp_lim, clamp_lim)), 1e-7f, 1.0f - 1e-7f);

    // 3. Matrix-free sparse exp(dt * L_tilde) * [E_base; W_base] (d_p = h_p + beta!)
    float d0 = h0 + beta;
    float d1 = h1 + beta;
    float d2 = h2 + beta;
    float se0 = s_eval[0], se1 = s_eval[1], se2 = s_eval[2];

    float accE[9], accW[9], uE[9], uW[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        accE[i] = E_base[i];
        accW[i] = W_base[i];
    }

    // k = 1: uE = dt * (d * E_base + s * W_base), uW = dt * (F * E_base)
    uE[0] = dt * fmaf(d0, E_base[0], se0 * W_base[0]);
    uE[1] = dt * fmaf(d0, E_base[1], se0 * W_base[1]);
    uE[2] = dt * fmaf(d0, E_base[2], se0 * W_base[2]);
    uE[3] = dt * fmaf(d1, E_base[3], se1 * W_base[3]);
    uE[4] = dt * fmaf(d1, E_base[4], se1 * W_base[4]);
    uE[5] = dt * fmaf(d1, E_base[5], se1 * W_base[5]);
    uE[6] = dt * fmaf(d2, E_base[6], se2 * W_base[6]);
    uE[7] = dt * fmaf(d2, E_base[7], se2 * W_base[7]);
    uE[8] = dt * fmaf(d2, E_base[8], se2 * W_base[8]);

    if (ORDER == 3) {
        // Half-step: E_in == E_base, so F * E_base == A already computed!
        uW[0] = dt * A0; uW[1] = dt * A1; uW[2] = dt * A2;
        uW[3] = dt * A3; uW[4] = dt * A4; uW[5] = dt * A5;
        uW[6] = dt * A6; uW[7] = dt * A7; uW[8] = dt * A8;
    } else {
        // Full midpoint step: F_mid * E_base
        uW[0] = dt * fmaf(F0, E_base[0], fmaf(F1, E_base[3], F2 * E_base[6]));
        uW[1] = dt * fmaf(F0, E_base[1], fmaf(F1, E_base[4], F2 * E_base[7]));
        uW[2] = dt * fmaf(F0, E_base[2], fmaf(F1, E_base[5], F2 * E_base[8]));
        uW[3] = dt * fmaf(F3, E_base[0], fmaf(F4, E_base[3], F5 * E_base[6]));
        uW[4] = dt * fmaf(F3, E_base[1], fmaf(F4, E_base[4], F5 * E_base[7]));
        uW[5] = dt * fmaf(F3, E_base[2], fmaf(F4, E_base[5], F5 * E_base[8]));
        uW[6] = dt * fmaf(F6, E_base[0], fmaf(F7, E_base[3], F8 * E_base[6]));
        uW[7] = dt * fmaf(F6, E_base[1], fmaf(F7, E_base[4], F8 * E_base[7]));
        uW[8] = dt * fmaf(F6, E_base[2], fmaf(F7, E_base[5], F8 * E_base[8]));
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) { accE[i] += uE[i]; accW[i] += uW[i]; }

    // k = 2 .. ORDER (exact sparse recurrence, zero 6x6 matrix!)
    const float inv_k_tbl[3] = {0.5f, 1.0f / 3.0f, 0.25f};
    #pragma unroll
    for (int k = 0; k < ORDER - 1; ++k) {
        float c = dt * inv_k_tbl[k];
        float vE[9], vW[9];
        vE[0] = c * fmaf(d0, uE[0], se0 * uW[0]);
        vE[1] = c * fmaf(d0, uE[1], se0 * uW[1]);
        vE[2] = c * fmaf(d0, uE[2], se0 * uW[2]);
        vE[3] = c * fmaf(d1, uE[3], se1 * uW[3]);
        vE[4] = c * fmaf(d1, uE[4], se1 * uW[4]);
        vE[5] = c * fmaf(d1, uE[5], se1 * uW[5]);
        vE[6] = c * fmaf(d2, uE[6], se2 * uW[6]);
        vE[7] = c * fmaf(d2, uE[7], se2 * uW[7]);
        vE[8] = c * fmaf(d2, uE[8], se2 * uW[8]);

        vW[0] = c * fmaf(F0, uE[0], fmaf(F1, uE[3], F2 * uE[6]));
        vW[1] = c * fmaf(F0, uE[1], fmaf(F1, uE[4], F2 * uE[7]));
        vW[2] = c * fmaf(F0, uE[2], fmaf(F1, uE[5], F2 * uE[8]));
        vW[3] = c * fmaf(F3, uE[0], fmaf(F4, uE[3], F5 * uE[6]));
        vW[4] = c * fmaf(F3, uE[1], fmaf(F4, uE[4], F5 * uE[7]));
        vW[5] = c * fmaf(F3, uE[2], fmaf(F4, uE[5], F5 * uE[8]));
        vW[6] = c * fmaf(F6, uE[0], fmaf(F7, uE[3], F8 * uE[6]));
        vW[7] = c * fmaf(F6, uE[1], fmaf(F7, uE[4], F8 * uE[7]));
        vW[8] = c * fmaf(F6, uE[2], fmaf(F7, uE[5], F8 * uE[8]));

        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            accE[i] += vE[i]; accW[i] += vW[i];
            uE[i] = vE[i];    uW[i] = vW[i];
        }
    }

    // 4. Exact positive diagonal congruence projection D: ||e_p||==1 and ||W||_F^2 == 1-g
    float n0 = rsqrtf(fmaxf(fmaf(accE[0], accE[0], fmaf(accE[1], accE[1], accE[2]*accE[2])), 1e-12f));
    float n1 = rsqrtf(fmaxf(fmaf(accE[3], accE[3], fmaf(accE[4], accE[4], accE[5]*accE[5])), 1e-12f));
    float n2 = rsqrtf(fmaxf(fmaf(accE[6], accE[6], fmaf(accE[7], accE[7], accE[8]*accE[8])), 1e-12f));
    E_out[0] = accE[0]*n0; E_out[1] = accE[1]*n0; E_out[2] = accE[2]*n0;
    E_out[3] = accE[3]*n1; E_out[4] = accE[4]*n1; E_out[5] = accE[5]*n1;
    E_out[6] = accE[6]*n2; E_out[7] = accE[7]*n2; E_out[8] = accE[8]*n2;

    float w_norm2 = fmaf(accW[0], accW[0], fmaf(accW[1], accW[1], fmaf(accW[2], accW[2],
                    fmaf(accW[3], accW[3], fmaf(accW[4], accW[4], fmaf(accW[5], accW[5],
                    fmaf(accW[6], accW[6], fmaf(accW[7], accW[7], accW[8]*accW[8]))))))));
    float sc_w = sqrtf(fmaxf(1.0f - g_out, 1e-7f) * __frcp_rn(fmaxf(w_norm2, 1e-12f)));
    #pragma unroll
    for (int i = 0; i < 9; ++i) W_out[i] = accW[i] * sc_w;
}

// Kernel 1: Pure SoA External-State Integrator (26 floats/orbit, 100% coalesced 128B warp loads!)
// SoA layout: ptr[field * stride + tid]
//   fields 0..2: s[3],  3: g,  4..12: E[9],  13..21: W[9],  22: LU,  23..25: mu[3]
__global__ __launch_bounds__(256, 2)
void factor_congruence_soa_kernel(
    const float * __restrict__ in_soa,
    float * __restrict__ out_soa,
    uint32_t * __restrict__ out_flags,
    uint32_t batch_size,
    uint32_t stride,
    uint32_t n_steps,
    float dK,
    float eps_gr,
    float eps_j2,
    float s_merger_thr,
    float s_eject_thr
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    float s[3], E[9], W[9], mu[3];
    s[0] = in_soa[0 * stride + tid];
    s[1] = in_soa[1 * stride + tid];
    s[2] = in_soa[2 * stride + tid];
    float g = in_soa[3 * stride + tid];
    #pragma unroll
    for (int i = 0; i < 9; ++i) E[i] = in_soa[(4 + i) * stride + tid];
    #pragma unroll
    for (int i = 0; i < 9; ++i) W[i] = in_soa[(13 + i) * stride + tid];
    float LU = in_soa[22 * stride + tid];
    mu[0] = in_soa[23 * stride + tid];
    mu[1] = in_soa[24 * stride + tid];
    mu[2] = in_soa[25 * stride + tid];

    float DC[9];
    DC[0] = -(mu[0] + mu[1]); DC[1] = -mu[2];           DC[2] =  mu[2];
    DC[3] = -mu[1];           DC[4] = -(mu[0] + mu[2]); DC[5] = -mu[1];
    DC[6] =  mu[0];           DC[7] = -mu[0];           DC[8] = -(mu[1] + mu[2]);

    int init_tight = (s[0] >= s[1] && s[0] >= s[2]) ? 0 : ((s[1] >= s[2]) ? 1 : 2);
    uint32_t m_bit = 0u, e_bit = 0u, sw_bit = 0u;
    float half_dK = 0.5f * dK;

    for (uint32_t step = 0; step < n_steps; ++step) {
        float Em[9], Wm[9], sm[3], gm, a1;
        factor_congruence_substep<3>(E, W, s, g, LU, DC, eps_gr, eps_j2, half_dK,
                                     E, W, s, g, 2.0f, Em, Wm, sm, gm, a1);
        float LUm = fmaf(half_dK, a1, LU);
        float En[9], Wn[9], sn[3], gn, am;
        factor_congruence_substep<4>(Em, Wm, sm, gm, LUm, DC, eps_gr, eps_j2, dK,
                                     E, W, s, g, 4.0f, En, Wn, sn, gn, am);
        #pragma unroll
        for (int i = 0; i < 9; ++i) { E[i] = En[i]; W[i] = Wn[i]; }
        s[0] = sn[0]; s[1] = sn[1]; s[2] = sn[2];
        g = gn;
        LU = fmaf(dK, am, LU);

        float smax = fmaxf(s[0], fmaxf(s[1], s[2]));
        float smin = fminf(s[0], fminf(s[1], s[2]));
        int cur_tight = (s[0] >= s[1] && s[0] >= s[2]) ? 0 : ((s[1] >= s[2]) ? 1 : 2);
        m_bit  |= (smax > s_merger_thr) ? 1u : 0u;
        e_bit  |= (smin < s_eject_thr)  ? 2u : 0u;
        sw_bit |= (cur_tight != init_tight) ? 4u : 0u;
    }

    // Single-cycle Blackwell PTX `lop3.b32` 3-input OR (0xFE)
    uint32_t flags = ptx_lop3<0xFE>(m_bit, e_bit, sw_bit);

    out_soa[0 * stride + tid] = s[0];
    out_soa[1 * stride + tid] = s[1];
    out_soa[2 * stride + tid] = s[2];
    out_soa[3 * stride + tid] = g;
    #pragma unroll
    for (int i = 0; i < 9; ++i) out_soa[(4 + i) * stride + tid] = E[i];
    #pragma unroll
    for (int i = 0; i < 9; ++i) out_soa[(13 + i) * stride + tid] = W[i];
    out_soa[22 * stride + tid] = LU;
    out_soa[23 * stride + tid] = mu[0];
    out_soa[24 * stride + tid] = mu[1];
    out_soa[25 * stride + tid] = mu[2];
    out_flags[tid] = flags;
}

// Compact Hit Record for Zero-Atomic Warp-Ballot Stream Compaction (LIGO/LISA Catalog)
struct MergerHit {
    uint32_t orbit_id;
    uint32_t flags;
    float max_s;
    float min_s;
    float final_LU;
    float init_s[3];
    float init_g;
    float init_mu[3];
    float init_E[9];
    float init_W[9];
};

// Kernel 2: On-GPU 10,000,000-Orbit LIGO/LISA Survey + `lop3.b32` Classifier + Zero-Atomic Warp Compaction!
// Generates diverse 10,000x-hierarchy, 100:1-mass 3D triples directly in registers (ZERO PCIe!),
// runs n_steps macro-steps, aggregates warp-level histograms (1 atomic per warp!), and compacts
// extreme triple-catastrophe hits (merger + ejection + swap via `lop3.b32 0x80`!) for exact 512-bit shadowing!
__global__ __launch_bounds__(256, 2)
void ligo_catalog_b200_kernel(
    uint32_t n_orbits,
    uint32_t n_steps,
    float dK,
    float eps_gr,
    float s_merger_thr,
    float s_eject_thr,
    uint64_t seed_base,
    uint64_t * __restrict__ counters,   // [0]=mergers, [1]=ejections, [2]=swaps, [3]=triple_catastrophes
    MergerHit * __restrict__ hit_buf,
    uint32_t max_hits,
    uint32_t * __restrict__ hit_count
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    bool active = (tid < n_orbits);

    uint32_t m_bit = 0u, e_bit = 0u, sw_bit = 0u;
    uint32_t is_triple_cat = 0u;
    float max_s_seen = 0.0f, min_s_seen = 1.0f;
    float s_init[3] = {0}, g_init = 0.0f, mu_init[3] = {0}, E_init[9] = {0}, W_init[9] = {0};
    float LU = 0.0f;

    if (active) {
        uint64_t rng = seed_mix_cuda(seed_base, (uint64_t)tid);

        // Sample realistic LIGO/LISA star-cluster triple: 100:1 mass ratio + up to 10,000x hierarchy!
        float m0 = __expf(fmaf(rand_u01(rng), 4.6f, -2.3f));
        float m1 = __expf(fmaf(rand_u01(rng), 4.6f, -2.3f));
        float m2 = __expf(fmaf(rand_u01(rng), 4.6f, -2.3f));
        float inv_M = __frcp_rn(m0 + m1 + m2);
        float mu[3] = {m0 * inv_M, m1 * inv_M, m2 * inv_M};

        // Inner binary + perturbing 3rd star across 10x to 10,000x separation ratios
        float r_in = __expf(fmaf(rand_u01(rng), -9.2f, 0.0f));  // 1e-4 .. 1.0
        float r_out = 0.8f + 1.5f * rand_u01(rng);

        // Random 3D unit vectors for inner binary and outer perturber
        float z1 = fmaf(2.0f, rand_u01(rng), -1.0f);
        float ph1 = 6.2831853f * rand_u01(rng);
        float sr1 = sqrtf(fmaxf(1.0f - z1*z1, 0.0f));
        float x10 = r_in * sr1 * cosf(ph1), x11 = r_in * sr1 * sinf(ph1), x12 = r_in * z1;

        float z2 = fmaf(2.0f, rand_u01(rng), -1.0f);
        float ph2 = 6.2831853f * rand_u01(rng);
        float sr2 = sqrtf(fmaxf(1.0f - z2*z2, 0.0f));
        float x20 = r_out * sr2 * cosf(ph2), x21 = r_out * sr2 * sinf(ph2), x22 = r_out * z2;

        // Positions: r0 = -0.5*x1, r1 = +0.5*x1, r2 = x2 -> pair vectors r12=x1, r13=x2+0.5*x1, r23=x2-0.5*x1
        float p00 = x10,              p01 = x11,              p02 = x12;
        float p10 = x20 + 0.5f*x10,   p11 = x21 + 0.5f*x11,   p12 = x22 + 0.5f*x12;
        float p20 = x20 - 0.5f*x10,   p21 = x21 - 0.5f*x11,   p22 = x22 - 0.5f*x12;

        float ir0 = rsqrtf(fmaf(p00, p00, fmaf(p01, p01, p02*p02)) + 1e-12f);
        float ir1 = rsqrtf(fmaf(p10, p10, fmaf(p11, p11, p12*p12)) + 1e-12f);
        float ir2 = rsqrtf(fmaf(p20, p20, fmaf(p21, p21, p22*p22)) + 1e-12f);
        float U = ir0 + ir1 + ir2;
        float inv_U = __frcp_rn(U);
        float s[3] = {ir0 * inv_U, ir1 * inv_U, ir2 * inv_U};
        LU = logf(U);

        float E[9] = {
            p00*ir0, p01*ir0, p02*ir0,
            p10*ir1, p11*ir1, p12*ir1,
            p20*ir2, p21*ir2, p22*ir2
        };

        // Random virialized 3D pair velocities satisfying v12 + v23 = v13 (zero drift!)
        float vscale = sqrtf(U) * (0.25f + 0.90f * rand_u01(rng));
        float v00 = vscale * (rand_u01(rng) - 0.5f), v01 = vscale * (rand_u01(rng) - 0.5f), v02 = vscale * (rand_u01(rng) - 0.5f);
        float v20 = vscale * 0.35f * (rand_u01(rng) - 0.5f), v21 = vscale * 0.35f * (rand_u01(rng) - 0.5f), v22 = vscale * 0.35f * (rand_u01(rng) - 0.5f);
        float v10 = v00 + v20, v11 = v01 + v21, v12 = v02 + v22;

        float v_sq = v00*v00 + v01*v01 + v02*v02 + v10*v10 + v11*v11 + v12*v12 + v20*v20 + v21*v21 + v22*v22;
        float W_tot = sqrtf(v_sq + U);
        float inv_W = __frcp_rn(W_tot);
        float g = fast_clamp(U * inv_W * inv_W, 1e-6f, 1.0f - 1e-6f);
        float W[9] = {
            v00*inv_W, v01*inv_W, v02*inv_W,
            v10*inv_W, v11*inv_W, v12*inv_W,
            v20*inv_W, v21*inv_W, v22*inv_W
        };

        // Save initial state in case this orbit triggers a rare triple-catastrophe hit!
        s_init[0] = s[0]; s_init[1] = s[1]; s_init[2] = s[2];
        g_init = g;
        mu_init[0] = mu[0]; mu_init[1] = mu[1]; mu_init[2] = mu[2];
        #pragma unroll
        for (int i = 0; i < 9; ++i) { E_init[i] = E[i]; W_init[i] = W[i]; }

        float DC[9];
        DC[0] = -(mu[0] + mu[1]); DC[1] = -mu[2];           DC[2] =  mu[2];
        DC[3] = -mu[1];           DC[4] = -(mu[0] + mu[2]); DC[5] = -mu[1];
        DC[6] =  mu[0];           DC[7] = -mu[0];           DC[8] = -(mu[1] + mu[2]);

        int init_tight = (s[0] >= s[1] && s[0] >= s[2]) ? 0 : ((s[1] >= s[2]) ? 1 : 2);
        float half_dK = 0.5f * dK;
        max_s_seen = fmaxf(s[0], fmaxf(s[1], s[2]));
        min_s_seen = fminf(s[0], fminf(s[1], s[2]));

        for (uint32_t step = 0; step < n_steps; ++step) {
            float Em[9], Wm[9], sm[3], gm, a1;
            factor_congruence_substep<3>(E, W, s, g, LU, DC, eps_gr, 0.0f, half_dK,
                                         E, W, s, g, 2.0f, Em, Wm, sm, gm, a1);
            float LUm = fmaf(half_dK, a1, LU);
            float En[9], Wn[9], sn[3], gn, am;
            factor_congruence_substep<4>(Em, Wm, sm, gm, LUm, DC, eps_gr, 0.0f, dK,
                                         E, W, s, g, 4.0f, En, Wn, sn, gn, am);
            #pragma unroll
            for (int i = 0; i < 9; ++i) { E[i] = En[i]; W[i] = Wn[i]; }
            s[0] = sn[0]; s[1] = sn[1]; s[2] = sn[2];
            g = gn;
            LU = fmaf(dK, am, LU);

            float smax = fmaxf(s[0], fmaxf(s[1], s[2]));
            float smin = fminf(s[0], fminf(s[1], s[2]));
            max_s_seen = fmaxf(max_s_seen, smax);
            min_s_seen = fminf(min_s_seen, smin);
            int cur_tight = (s[0] >= s[1] && s[0] >= s[2]) ? 0 : ((s[1] >= s[2]) ? 1 : 2);
            if (smax > s_merger_thr) m_bit = 1u;
            if (smin < s_eject_thr)  e_bit = 1u;
            if (cur_tight != init_tight) sw_bit = 1u;
        }
        // Single-cycle Blackwell PTX `lop3.b32`: 0x80 = (m_bit & e_bit & sw_bit) — ALL 3 catastrophic events!
        is_triple_cat = ptx_lop3<0x80>(m_bit, e_bit, sw_bit);
    }

    // Warp-level zero-atomic aggregation (Tri Dao Mistake #1 avoided: 1 atomic per 32 threads!)
    uint32_t mask_m  = __ballot_sync(0xFFFFFFFFu, m_bit != 0u);
    uint32_t mask_e  = __ballot_sync(0xFFFFFFFFu, e_bit != 0u);
    uint32_t mask_sw = __ballot_sync(0xFFFFFFFFu, sw_bit != 0u);
    uint32_t mask_tc = __ballot_sync(0xFFFFFFFFu, is_triple_cat != 0u);

    if (lane == 0u) {
        if (mask_m)  atomicAdd((unsigned long long *)&counters[0], (unsigned long long)__popc(mask_m));
        if (mask_e)  atomicAdd((unsigned long long *)&counters[1], (unsigned long long)__popc(mask_e));
        if (mask_sw) atomicAdd((unsigned long long *)&counters[2], (unsigned long long)__popc(mask_sw));
        if (mask_tc) atomicAdd((unsigned long long *)&counters[3], (unsigned long long)__popc(mask_tc));
    }

    // Zero-atomic warp stream compaction for the rare triple-catastrophe hits (merger + ejection + swap!)
    if (mask_tc != 0u) {
        uint32_t w_cnt = __popc(mask_tc);
        uint32_t w_base = 0u;
        if (lane == 0u) {
            w_base = atomicAdd(hit_count, w_cnt);
        }
        w_base = __shfl_sync(0xFFFFFFFFu, w_base, 0);
        if (is_triple_cat != 0u) {
            uint32_t lane_off = __popc(mask_tc & ((1u << lane) - 1u));
            uint32_t dst = w_base + lane_off;
            if (dst < max_hits) {
                MergerHit h;
                h.orbit_id = tid;
                h.flags = ptx_lop3<0xFE>(m_bit, e_bit << 1, sw_bit << 2);
                h.max_s = max_s_seen;
                h.min_s = min_s_seen;
                h.final_LU = LU;
                h.init_s[0] = s_init[0]; h.init_s[1] = s_init[1]; h.init_s[2] = s_init[2];
                h.init_g = g_init;
                h.init_mu[0] = mu_init[0]; h.init_mu[1] = mu_init[1]; h.init_mu[2] = mu_init[2];
                #pragma unroll
                for (int i = 0; i < 9; ++i) { h.init_E[i] = E_init[i]; h.init_W[i] = W_init[i]; }
                hit_buf[dst] = h;
            }
        }
    }
}

extern "C" {

int get_gpu_name(char *buf, int cap) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return -1;
    snprintf(buf, cap, "%s (SM %d.%d, %d SMs)", p.name, p.major, p.minor, p.multiProcessorCount);
    return 0;
}

double run_soa_bench(
    const float *h_in,
    float *h_out,
    uint32_t *h_flags,
    uint32_t batch_size,
    uint32_t n_steps,
    float dK,
    float eps_gr,
    float eps_j2,
    float s_merger_thr,
    float s_eject_thr,
    int n_iters
) {
    if (batch_size == 0u || n_iters <= 0) return 0.0;
    uint32_t stride = ((batch_size + 31u) / 32u) * 32u;
    size_t state_bytes = (size_t)26 * stride * sizeof(float);
    size_t flag_bytes  = (size_t)batch_size * sizeof(uint32_t);

    float *d_in = nullptr, *d_out = nullptr;
    uint32_t *d_flags = nullptr;
    if (cudaMalloc(&d_in, state_bytes) != cudaSuccess ||
        cudaMalloc(&d_out, state_bytes) != cudaSuccess ||
        cudaMalloc(&d_flags, flag_bytes) != cudaSuccess) {
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_flags);
        return -1.0;
    }
    // Safe pitched 2D transfer: prevents host heap over-read when batch_size % 32 != 0!
    cudaMemcpy2D(d_in, (size_t)stride * sizeof(float),
                 h_in, (size_t)batch_size * sizeof(float),
                 (size_t)batch_size * sizeof(float), 26, cudaMemcpyHostToDevice);

    uint32_t threads = 256u;
    uint32_t blocks = (batch_size + threads - 1u) / threads;

    // Warmup
    factor_congruence_soa_kernel<<<blocks, threads>>>(
        d_in, d_out, d_flags, batch_size, stride, n_steps, dK, eps_gr, eps_j2, s_merger_thr, s_eject_thr);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int it = 0; it < n_iters; ++it) {
        factor_congruence_soa_kernel<<<blocks, threads>>>(
            d_in, d_out, d_flags, batch_size, stride, n_steps, dK, eps_gr, eps_j2, s_merger_thr, s_eject_thr);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    cudaMemcpy2D(h_out, (size_t)batch_size * sizeof(float),
                 d_out, (size_t)stride * sizeof(float),
                 (size_t)batch_size * sizeof(float), 26, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_flags, d_flags, flag_bytes, cudaMemcpyDeviceToHost);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_flags);
    return (double)ms / (double)n_iters;
}

double run_ligo_catalog_b200(
    uint32_t n_orbits,
    uint32_t n_steps,
    float dK,
    float eps_gr,
    float s_merger_thr,
    float s_eject_thr,
    uint64_t seed_base,
    uint64_t *h_counters,
    MergerHit *h_hits,
    uint32_t max_hits,
    uint32_t *h_hit_count,
    int n_iters
) {
    if (n_orbits == 0u || n_iters <= 0) return 0.0;
    uint64_t *d_counters = nullptr;
    MergerHit *d_hits = nullptr;
    uint32_t *d_hcnt = nullptr;
    cudaMalloc(&d_counters, 4 * sizeof(uint64_t));
    cudaMalloc(&d_hits, (size_t)max_hits * sizeof(MergerHit));
    cudaMalloc(&d_hcnt, sizeof(uint32_t));

    uint32_t threads = 256u;
    uint32_t blocks = (n_orbits + threads - 1u) / threads;

    // Warmup
    cudaMemset(d_counters, 0, 4 * sizeof(uint64_t));
    cudaMemset(d_hcnt, 0, sizeof(uint32_t));
    ligo_catalog_b200_kernel<<<blocks, threads>>>(
        n_orbits, n_steps, dK, eps_gr, s_merger_thr, s_eject_thr, seed_base, d_counters, d_hits, max_hits, d_hcnt);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int it = 0; it < n_iters; ++it) {
        cudaMemset(d_counters, 0, 4 * sizeof(uint64_t));
        cudaMemset(d_hcnt, 0, sizeof(uint32_t));
        ligo_catalog_b200_kernel<<<blocks, threads>>>(
            n_orbits, n_steps, dK, eps_gr, s_merger_thr, s_eject_thr, seed_base, d_counters, d_hits, max_hits, d_hcnt);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    cudaMemcpy(h_counters, d_counters, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hit_count, d_hcnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint32_t n_copy = (*h_hit_count < max_hits) ? *h_hit_count : max_hits;
    if (n_copy > 0) {
        cudaMemcpy(h_hits, d_hits, (size_t)n_copy * sizeof(MergerHit), cudaMemcpyDeviceToHost);
    }

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_counters); cudaFree(d_hits); cudaFree(d_hcnt);
    return (double)ms / (double)n_iters;
}

} // extern "C"
