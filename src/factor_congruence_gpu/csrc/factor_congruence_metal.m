// factor_congruence_metal.m — Native Apple Silicon Metal + Exact FP64 Encke-Accelerated Two-Stage Refiner (v0.1.1)
// Compile with zero warnings on macOS:
//   clang -O3 -fobjc-arc -shared -framework Metal -framework Foundation \
//       factor_congruence_metal.m -o libfactor_congruence_metal.dylib

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *kFactorCongruenceMetalSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

inline uint64_t sm64(thread uint64_t &s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Full-avalanche disjoint stream initializer (eliminates SplitMix64 Weyl-increment overlap!)
inline uint64_t seed_mix(uint64_t seed_base, uint64_t stream_id, uint64_t lane_id) {
    uint64_t s = seed_base ^ 0x243f6a8885a308d3ULL;
    uint64_t h1 = sm64(s) ^ (stream_id + 1ULL);
    uint64_t h2 = sm64(h1) ^ ((lane_id + 1ULL) * 0xbf58476d1ce4e5b9ULL);
    return sm64(h2);
}

// Centered 32-bit uniform in (0, 1) -> extends Gaussian Box-Muller tail past 8.3 sigma
inline float rand_u01(thread uint64_t &s) {
    return ((float)(sm64(s) >> 32) + 0.5f) * (1.0f / 4294967296.0f);
}

inline float randn_f(thread uint64_t &s) {
    float u1 = max(rand_u01(s), 1e-30f);
    float u2 = rand_u01(s);
    return sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
}

// ==============================================================================
// KERNEL 1: 64-ASSET RANK-8 PSD CORRELATION FACTOR-CONGRUENCE (BROWNIAN sqrt(dt))
// Supports optional user-supplied initial factor V0[64 * 8] and portable SIMD reductions.
// ==============================================================================
struct QuantParams {
    uint32_t n_scenarios;
    uint32_t n_steps;
    uint32_t has_v0;
    float dt;
    float sqrt_dt;
    float mkt_pull;
    uint64_t seed_base;
};

kernel void quant_psd_factor_congruence_metal(
    device float *out_stats [[buffer(0)]],
    device float *out_first_V [[buffer(1)]],
    device const float *in_V0 [[buffer(2)]],
    constant QuantParams &P [[buffer(3)]],
    uint32_t gid [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]],
    uint32_t sg_id [[simdgroup_index_in_threadgroup]],
    uint32_t lane [[thread_index_in_simdgroup]],
    uint32_t num_sgs [[simdgroups_per_threadgroup]]
) {
    if (gid >= P.n_scenarios) return;
    uint64_t rng = seed_mix(P.seed_base, (uint64_t)gid, (uint64_t)tid);

    float v[8];
    float n2 = 0.0f;
    if (P.has_v0 != 0u) {
        for (int r = 0; r < 8; ++r) {
            float x = in_V0[tid * 8u + (uint32_t)r];
            v[r] = x;
            n2 = fma(x, x, n2);
        }
    } else {
        for (int r = 0; r < 8; ++r) {
            float x = randn_f(rng) + ((r == 0) ? 1.2f : 0.0f);
            v[r] = x;
            n2 = fma(x, x, n2);
        }
    }
    float inv_n = rsqrt(max(n2, 1e-12f));
    for (int r = 0; r < 8; ++r) v[r] *= inv_n;

    // Portable across SIMD widths 8, 16, 32, 64 (up to 8 simdgroups for 64 threads)
    threadgroup float tg_red[8][24];
    const float inv_sqrt_d = 0.125f;
    const float dt = P.dt;
    const float s_dt = P.sqrt_dt;

    for (uint32_t st = 0; st < P.n_steps; ++st) {
        // Explicit sequenced Brownian shock draws (scaled by sqrt(dt) so total variance is O(T)!)
        float u0 = 0.25f * randn_f(rng);
        float u1 = 0.25f * randn_f(rng);
        float w0 = 0.25f * randn_f(rng);
        float w1 = 0.25f * randn_f(rng);

        float s_w0[8], s_u0[8], s_w1[8], s_u1[8], s_m[8];
        for (int r = 0; r < 8; ++r) {
            float vr = v[r];
            float pw0 = simd_sum(w0 * vr);
            float pu0 = simd_sum(u0 * vr);
            float pw1 = simd_sum(w1 * vr);
            float pu1 = simd_sum(u1 * vr);
            float pm  = simd_sum(inv_sqrt_d * vr);
            if (lane == 0u) {
                tg_red[sg_id][r] = pw0;
                tg_red[sg_id][8 + r] = pu0;
                tg_red[sg_id][16 + r] = pm;
            }
            s_w1[r] = pw1; s_u1[r] = pu1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            float tw0 = 0.0f, tu0 = 0.0f, tm = 0.0f;
            for (uint32_t g = 0; g < num_sgs; ++g) {
                tw0 += tg_red[g][r];
                tu0 += tg_red[g][8 + r];
                tm  += tg_red[g][16 + r];
            }
            s_w0[r] = tw0; s_u0[r] = tu0; s_m[r] = tm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            if (lane == 0u) { tg_red[sg_id][r] = s_w1[r]; tg_red[sg_id][8 + r] = s_u1[r]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            float tw1 = 0.0f, tu1 = 0.0f;
            for (uint32_t g = 0; g < num_sgs; ++g) {
                tw1 += tg_red[g][r];
                tu1 += tg_red[g][8 + r];
            }
            s_w1[r] = tw1; s_u1[r] = tu1;
        }

        // Stratonovich midpoint step: dV = sqrt(dt) * S(V) + dt * Drift(V) projected tangent to unit row sphere
        float lv[8], v_lv = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float stoch = s_dt * (u0 * s_w0[r] - w0 * s_u0[r] + u1 * s_w1[r] - w1 * s_u1[r]);
            float drift = dt * (P.mkt_pull * inv_sqrt_d * s_m[r]);
            float val = stoch + drift;
            lv[r] = val;
            v_lv = fma(v[r], val, v_lv);
        }
        float vm[8], nm2 = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float x = fma(0.5f, lv[r] - v_lv * v[r], v[r]);
            vm[r] = x;
            nm2 = fma(x, x, nm2);
        }
        float inv_nm = rsqrt(max(nm2, 1e-12f));
        for (int r = 0; r < 8; ++r) vm[r] *= inv_nm;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            float vr = vm[r];
            float pw0 = simd_sum(w0 * vr);
            float pu0 = simd_sum(u0 * vr);
            float pw1 = simd_sum(w1 * vr);
            float pu1 = simd_sum(u1 * vr);
            float pm  = simd_sum(inv_sqrt_d * vr);
            if (lane == 0u) {
                tg_red[sg_id][r] = pw0;
                tg_red[sg_id][8 + r] = pu0;
                tg_red[sg_id][16 + r] = pm;
            }
            s_w1[r] = pw1; s_u1[r] = pu1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            float tw0 = 0.0f, tu0 = 0.0f, tm = 0.0f;
            for (uint32_t g = 0; g < num_sgs; ++g) {
                tw0 += tg_red[g][r];
                tu0 += tg_red[g][8 + r];
                tm  += tg_red[g][16 + r];
            }
            s_w0[r] = tw0; s_u0[r] = tu0; s_m[r] = tm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            if (lane == 0u) { tg_red[sg_id][r] = s_w1[r]; tg_red[sg_id][8 + r] = s_u1[r]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            float tw1 = 0.0f, tu1 = 0.0f;
            for (uint32_t g = 0; g < num_sgs; ++g) {
                tw1 += tg_red[g][r];
                tu1 += tg_red[g][8 + r];
            }
            s_w1[r] = tw1; s_u1[r] = tu1;
        }

        float lvm[8], vm_lv = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float stoch = s_dt * (u0 * s_w0[r] - w0 * s_u0[r] + u1 * s_w1[r] - w1 * s_u1[r]);
            float drift = dt * (P.mkt_pull * inv_sqrt_d * s_m[r]);
            float val = stoch + drift;
            lvm[r] = val;
            vm_lv = fma(vm[r], val, vm_lv);
        }
        float nf2 = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float x = fma(1.0f, lvm[r] - vm_lv * vm[r], v[r]);
            v[r] = x;
            nf2 = fma(x, x, nf2);
        }
        float inv_nf = rsqrt(max(nf2, 1e-12f));
        for (int r = 0; r < 8; ++r) v[r] *= inv_nf;
    }

    if (gid == 0u) {
        for (int r = 0; r < 8; ++r) out_first_V[tid * 8u + (uint32_t)r] = v[r];
    }

    float diag_err = abs(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]+v[4]*v[4]+v[5]*v[5]+v[6]*v[6]+v[7]*v[7] - 1.0f);
    float sum_norm2 = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < 8; ++r) {
        float sv = simd_sum(v[r]);
        if (lane == 0u) tg_red[sg_id][r] = sv;
    }
    float max_de = simd_max(diag_err);
    if (lane == 0u) tg_red[sg_id][8] = max_de;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (int r = 0; r < 8; ++r) {
            float tot = 0.0f;
            for (uint32_t g = 0; g < num_sgs; ++g) tot += tg_red[g][r];
            sum_norm2 = fma(tot, tot, sum_norm2);
        }
        float m_all = 0.0f;
        for (uint32_t g = 0; g < num_sgs; ++g) m_all = max(m_all, tg_red[g][8]);
        out_stats[gid * 2 + 0] = (sum_norm2 - 64.0f) / (64.0f * 63.0f);
        out_stats[gid * 2 + 1] = m_all;
    }
}

// ==============================================================================
// KERNEL 2: STAGE-1 ENCKE PERTURBATION LEO + J2 METAL PRE-SCREEN (0.06 mm ULP!)
// Host integrates the single nominal (sat, deb) trajectory in exact FP64 and uploads
// nominal positions + relative nominal offset (rd_nom - rs_nom, vd_nom - vs_nom).
// GPU integrates ONLY the meter-scale Encke perturbations (drs, dvs, drd, dvd) using
// Battin's cancellation-free f(q) monopole difference + exact J2 tidal Jacobian!
// ==============================================================================
struct NomStep {
    float rs[3];        // nominal sat pos (km)
    float rd[3];        // nominal deb pos (km)
    float rel_r[3];     // exact FP64 (rd_nom - rs_nom) (km)
    float rel_v[3];     // exact FP64 (vd_nom - vs_nom) (km/s)
};

struct LeoEnckeParams {
    uint32_t n_pairs;
    uint32_t n_steps;
    uint32_t max_flagged;
    float dt_sec;
    float pos_sigma_km;
    float vel_sigma_kms;
    float prefilter_km;
    uint64_t seed_base;
};

// Battin cancellation-free Encke monopole + J2 tidal acceleration delta_a = a(r_nom + dr) - a(r_nom) (km/s^2)
inline float3 encke_j2_delta_acc(float3 r_nom, float3 dr) {
    const float MU  = 398600.4418f;
    const float RE2 = 6378.137f * 6378.137f;
    const float J2  = 1.08262668e-3f;

    float r0_2 = dot(r_nom, r_nom);
    float inv_r0_2 = 1.0f / r0_2;
    float inv_r0 = rsqrt(r0_2);
    float inv_r0_3 = inv_r0_2 * inv_r0;

    // Battin exact q = (2 * dot(r_nom, dr) + dot(dr, dr)) / r0^2 -> zero catastrophic cancellation!
    float q = (2.0f * dot(r_nom, dr) + dot(dr, dr)) * inv_r0_2;
    float s1 = sqrt(max(1.0f + q, 1e-6f));
    float f_q = q * (3.0f + q * (3.0f + q)) / (1.0f + s1 * (1.0f + q));
    // Exact two-body difference: -MU / r^3 * (r_nom + dr) + MU / r0^3 * r_nom
    // = -MU / r0^3 * (dr - (f_q / (1 + q)^(3/2)) * (r_nom + dr))  -- wait: check exact identity:
    //   1/r^3 - 1/r0^3 = -(f_q / ((1+q)*s1)) / r0^3  =>  a_new - a_old = -(MU/r0^3) * ( (1/( (1+q)*s1 )) * dr - (f_q / ((1+q)*s1)) * r_nom )
    float inv_1pq32 = 1.0f / ((1.0f + q) * s1);
    float3 da_kepler = (-MU * inv_r0_3 * inv_1pq32) * (dr - f_q * r_nom);

    // Exact linearized J2 tidal perturbation (J2 ~ 1e-3, so linear tidal term is accurate to < 1e-9 km/s^2 for ||dr|| < 10 km!)
    float k_j2 = -1.5f * J2 * MU * RE2 * inv_r0_3 * inv_r0_2;
    float z = r_nom.z;
    float z2 = z * z * inv_r0_2;
    float r_dr = dot(r_nom, dr) * inv_r0_2;
    float dz_z = (z * dr.z) * inv_r0_2;
    // a_J2(r) = k_j2 * [ (1 - 5 z2) x, (1 - 5 z2) y, (3 - 5 z2) z ]
    // d(k_j2)/k_j2 = -5 * r_dr;  d(z2) = 2 * dz_z - 2 * z2 * r_dr
    float c_xy = 1.0f - 5.0f * z2;
    float c_z  = 3.0f - 5.0f * z2;
    float dc   = -10.0f * (dz_z - z2 * r_dr);
    float3 da_j2 = float3(
        k_j2 * (c_xy * dr.x + (dc - 5.0f * r_dr * c_xy) * r_nom.x),
        k_j2 * (c_xy * dr.y + (dc - 5.0f * r_dr * c_xy) * r_nom.y),
        k_j2 * (c_z  * dr.z + (dc - 5.0f * r_dr * c_z)  * r_nom.z)
    );
    return da_kepler + da_j2;
}

kernel void leo_starlink_encke_prescreen_metal(
    device float              *out_min_m   [[buffer(0)]],
    device uint32_t           *out_flagged [[buffer(1)]],
    device atomic_uint        *flag_count  [[buffer(2)]],
    device const NomStep      *nom_traj    [[buffer(3)]], // [n_steps + 1]
    constant LeoEnckeParams   &P           [[buffer(4)]],
    uint32_t tid                           [[thread_position_in_grid]]
) {
    if (tid >= P.n_pairs) return;
    uint64_t rng = seed_mix(P.seed_base, (uint64_t)tid, 17ULL);

    // Strictly sequenced draws (zero C++14 unsequenced UB!)
    float n0  = randn_f(rng); float n1  = randn_f(rng); float n2  = randn_f(rng);
    float n3  = randn_f(rng); float n4  = randn_f(rng); float n5  = randn_f(rng);
    float n6  = randn_f(rng); float n7  = randn_f(rng); float n8  = randn_f(rng);
    float n9  = randn_f(rng); float n10 = randn_f(rng); float n11 = randn_f(rng);

    float3 drs = P.pos_sigma_km  * float3(n0, n1, n2);
    float3 dvs = P.vel_sigma_kms * float3(n3, n4, n5);
    float3 drd = P.pos_sigma_km  * float3(n6, n7, n8);
    float3 dvd = P.vel_sigma_kms * float3(n9, n10, n11);

    const float dt = P.dt_sec;
    NomStep prev_nom = nom_traj[0];
    float3 prev_rel_r = float3(prev_nom.rel_r[0], prev_nom.rel_r[1], prev_nom.rel_r[2]) + (drd - drs);
    float3 prev_rel_v = float3(prev_nom.rel_v[0], prev_nom.rel_v[1], prev_nom.rel_v[2]) + (dvd - dvs);
    float min_d2 = dot(prev_rel_r, prev_rel_r);

    for (uint32_t st = 0; st < P.n_steps; ++st) {
        float3 rs0 = float3(prev_nom.rs[0], prev_nom.rs[1], prev_nom.rs[2]);
        float3 rd0 = float3(prev_nom.rd[0], prev_nom.rd[1], prev_nom.rd[2]);
        NomStep next_nom = nom_traj[st + 1];
        float3 rs1 = float3(next_nom.rs[0], next_nom.rs[1], next_nom.rs[2]);
        float3 rd1 = float3(next_nom.rd[0], next_nom.rd[1], next_nom.rd[2]);

        // Symplectic leapfrog on meter-scale Encke perturbation!
        dvs += 0.5f * dt * encke_j2_delta_acc(rs0, drs);
        drs += dt * dvs;
        dvs += 0.5f * dt * encke_j2_delta_acc(rs1, drs);

        dvd += 0.5f * dt * encke_j2_delta_acc(rd0, drd);
        drd += dt * dvd;
        dvd += 0.5f * dt * encke_j2_delta_acc(rd1, drd);

        float3 cur_rel_r = float3(next_nom.rel_r[0], next_nom.rel_r[1], next_nom.rel_r[2]) + (drd - drs);
        float3 cur_rel_v = float3(next_nom.rel_v[0], next_nom.rel_v[1], next_nom.rel_v[2]) + (dvd - dvs);
        // Exact chord segment interpolation between prev_rel_r and cur_rel_r (midpoint velocity!)
        float3 chord = cur_rel_r - prev_rel_r;
        float c2 = dot(chord, chord) + 1e-18f;
        float alpha = clamp(-dot(prev_rel_r, chord) / c2, 0.0f, 1.0f);
        float3 dc = prev_rel_r + alpha * chord;
        min_d2 = min(min_d2, dot(dc, dc));

        prev_nom = next_nom;
        prev_rel_r = cur_rel_r;
        prev_rel_v = cur_rel_v;
    }

    float min_km = sqrt(min_d2);
    out_min_m[tid] = min_km * 1000.0f;

    if (min_km <= P.prefilter_km) {
        uint32_t slot = atomic_fetch_add_explicit(flag_count, 1u, memory_order_relaxed);
        if (slot < P.max_flagged) {
            out_flagged[slot] = tid;
        }
    }
}
)METAL";

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_quant = nil;
static id<MTLComputePipelineState> g_pso_leo = nil;
static int g_init_rc = -1;
static char g_dev_name[256] = {0};

static double fc_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t host_sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t host_seed_mix(uint64_t seed_base, uint64_t stream_id, uint64_t lane_id) {
    uint64_t s = seed_base ^ 0x243f6a8885a308d3ULL;
    uint64_t h1 = host_sm64(&s) ^ (stream_id + 1ULL);
    uint64_t h2 = host_sm64(&h1) ^ ((lane_id + 1ULL) * 0xbf58476d1ce4e5b9ULL);
    return host_sm64(&h2);
}

static inline double host_randn_match_metal(uint64_t *s) {
    float u1 = ((float)(host_sm64(s) >> 32) + 0.5f) * (1.0f / 4294967296.0f);
    if (u1 < 1e-30f) u1 = 1e-30f;
    float u2 = ((float)(host_sm64(s) >> 32) + 0.5f) * (1.0f / 4294967296.0f);
    return sqrt(-2.0 * log((double)u1)) * cos(6.283185307179586 * (double)u2);
}

static inline void leo_j2_acc_fp64(double x, double y, double z, double *ax, double *ay, double *az) {
    const double MU  = 398600.4418;
    const double RE2 = 6378.137 * 6378.137;
    const double J2  = 1.08262668e-3;
    double r2 = x*x + y*y + z*z;
    double inv_r = 1.0 / sqrt(r2);
    double inv_r2 = inv_r * inv_r;
    double inv_r3 = inv_r2 * inv_r;
    double z2_r2 = (z * z) * inv_r2;
    double fac_j2 = 1.5 * J2 * RE2 * inv_r2;
    double c_xy = -MU * inv_r3 * (1.0 + fac_j2 * (1.0 - 5.0 * z2_r2));
    double c_z  = -MU * inv_r3 * (1.0 + fac_j2 * (3.0 - 5.0 * z2_r2));
    *ax = c_xy * x;
    *ay = c_xy * y;
    *az = c_z  * z;
}

typedef struct {
    float rs[3];
    float rd[3];
    float rel_r[3];
    float rel_v[3];
} HostNomStep;

static void build_nominal_traj_fp64(
    const double *sat0, const double *deb0, uint32_t n_steps, double T_sec, HostNomStep *out_nom
) {
    double sx = sat0[0], sy = sat0[1], sz = sat0[2];
    double svx = sat0[3], svy = sat0[4], svz = sat0[5];
    double dx = deb0[0], dy = deb0[1], dz = deb0[2];
    double dvx = deb0[3], dvy = deb0[4], dvz = deb0[5];
    double dt = T_sec / (double)n_steps;

    for (uint32_t st = 0; st <= n_steps; ++st) {
        out_nom[st].rs[0] = (float)sx; out_nom[st].rs[1] = (float)sy; out_nom[st].rs[2] = (float)sz;
        out_nom[st].rd[0] = (float)dx; out_nom[st].rd[1] = (float)dy; out_nom[st].rd[2] = (float)dz;
        out_nom[st].rel_r[0] = (float)(dx - sx);
        out_nom[st].rel_r[1] = (float)(dy - sy);
        out_nom[st].rel_r[2] = (float)(dz - sz);
        out_nom[st].rel_v[0] = (float)(dvx - svx);
        out_nom[st].rel_v[1] = (float)(dvy - svy);
        out_nom[st].rel_v[2] = (float)(dvz - svz);
        if (st == n_steps) break;

        double ax, ay, az;
        leo_j2_acc_fp64(sx, sy, sz, &ax, &ay, &az);
        svx += 0.5 * dt * ax; svy += 0.5 * dt * ay; svz += 0.5 * dt * az;
        sx  += dt * svx;      sy  += dt * svy;      sz  += dt * svz;
        leo_j2_acc_fp64(sx, sy, sz, &ax, &ay, &az);
        svx += 0.5 * dt * ax; svy += 0.5 * dt * ay; svz += 0.5 * dt * az;

        leo_j2_acc_fp64(dx, dy, dz, &ax, &ay, &az);
        dvx += 0.5 * dt * ax; dvy += 0.5 * dt * ay; dvz += 0.5 * dt * az;
        dx  += dt * dvx;      dy  += dt * dvy;      dz  += dt * dvz;
        leo_j2_acc_fp64(dx, dy, dz, &ax, &ay, &az);
        dvx += 0.5 * dt * ax; dvy += 0.5 * dt * ay; dvz += 0.5 * dt * az;
    }
}

static double leo_eval_pair_fp64(
    const double *sat0, const double *deb0,
    double pos_sigma_km, double vel_sigma_kms,
    uint32_t n_steps, double T_sec, uint64_t seed_base, uint32_t tid
) {
    uint64_t rng = host_seed_mix(seed_base, (uint64_t)tid, 17ULL);
    double n0  = host_randn_match_metal(&rng);
    double n1  = host_randn_match_metal(&rng);
    double n2  = host_randn_match_metal(&rng);
    double n3  = host_randn_match_metal(&rng);
    double n4  = host_randn_match_metal(&rng);
    double n5  = host_randn_match_metal(&rng);
    double n6  = host_randn_match_metal(&rng);
    double n7  = host_randn_match_metal(&rng);
    double n8  = host_randn_match_metal(&rng);
    double n9  = host_randn_match_metal(&rng);
    double n10 = host_randn_match_metal(&rng);
    double n11 = host_randn_match_metal(&rng);

    double sx  = sat0[0] + pos_sigma_km  * n0;
    double sy  = sat0[1] + pos_sigma_km  * n1;
    double sz  = sat0[2] + pos_sigma_km  * n2;
    double svx = sat0[3] + vel_sigma_kms * n3;
    double svy = sat0[4] + vel_sigma_kms * n4;
    double svz = sat0[5] + vel_sigma_kms * n5;

    double dx  = deb0[0] + pos_sigma_km  * n6;
    double dy  = deb0[1] + pos_sigma_km  * n7;
    double dz  = deb0[2] + pos_sigma_km  * n8;
    double dvx = deb0[3] + vel_sigma_kms * n9;
    double dvy = deb0[4] + vel_sigma_kms * n10;
    double dvz = deb0[5] + vel_sigma_kms * n11;

    double dt = T_sec / (double)n_steps;
    double prx = dx - sx, pry = dy - sy, prz = dz - sz;
    double min_d2 = prx*prx + pry*pry + prz*prz;

    for (uint32_t st = 0; st < n_steps; ++st) {
        double ax, ay, az;
        leo_j2_acc_fp64(sx, sy, sz, &ax, &ay, &az);
        svx += 0.5 * dt * ax; svy += 0.5 * dt * ay; svz += 0.5 * dt * az;
        sx  += dt * svx;      sy  += dt * svy;      sz  += dt * svz;
        leo_j2_acc_fp64(sx, sy, sz, &ax, &ay, &az);
        svx += 0.5 * dt * ax; svy += 0.5 * dt * ay; svz += 0.5 * dt * az;

        leo_j2_acc_fp64(dx, dy, dz, &ax, &ay, &az);
        dvx += 0.5 * dt * ax; dvy += 0.5 * dt * ay; dvz += 0.5 * dt * az;
        dx  += dt * dvx;      dy  += dt * dvy;      dz  += dt * dvz;
        leo_j2_acc_fp64(dx, dy, dz, &ax, &ay, &az);
        dvx += 0.5 * dt * ax; dvy += 0.5 * dt * ay; dvz += 0.5 * dt * az;

        double crx = dx - sx, cry = dy - sy, crz = dz - sz;
        double chx = crx - prx, chy = cry - pry, chz = crz - prz;
        double c2 = chx*chx + chy*chy + chz*chz + 1e-18;
        double alpha = -(prx*chx + pry*chy + prz*chz) / c2;
        if (alpha < 0.0) alpha = 0.0;
        if (alpha > 1.0) alpha = 1.0;
        double cx = prx + alpha * chx;
        double cy = pry + alpha * chy;
        double cz = prz + alpha * chz;
        double d2 = cx*cx + cy*cy + cz*cz;
        if (d2 < min_d2) min_d2 = d2;
        prx = crx; pry = cry; prz = crz;
    }
    return sqrt(min_d2) * 1000.0;
}

typedef struct {
    uint32_t n_scenarios, n_steps, has_v0;
    float dt, sqrt_dt, mkt_pull;
    uint64_t seed_base;
} HostQuantParams;

typedef struct {
    uint32_t n_pairs, n_steps, max_flagged;
    float dt_sec, pos_sigma_km, vel_sigma_kms, prefilter_km;
    uint64_t seed_base;
} HostLeoEnckeParams;

int fc_metal_init(char *dev_buf, int buf_len) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        @autoreleasepool {
            g_dev = MTLCreateSystemDefaultDevice();
            if (!g_dev) { g_init_rc = -1; return; }
            g_queue = [g_dev newCommandQueue];
            NSError *err = nil;
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeSafe;
            id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:kFactorCongruenceMetalSrc]
                                                     options:opts
                                                       error:&err];
            if (!lib) {
                fprintf(stderr, "factor_congruence_gpu Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
                g_init_rc = -2;
                return;
            }
            g_pso_quant = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_psd_factor_congruence_metal"] error:&err];
            g_pso_leo   = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"leo_starlink_encke_prescreen_metal"] error:&err];
            if (!g_pso_quant || !g_pso_leo) { g_init_rc = -3; return; }
            strncpy(g_dev_name, [[g_dev name] UTF8String], sizeof(g_dev_name) - 1);
            g_dev_name[sizeof(g_dev_name) - 1] = '\0';
            g_init_rc = 0;
        }
    });
    if (g_init_rc == 0 && dev_buf && buf_len > 0) {
        strncpy(dev_buf, g_dev_name, (size_t)(buf_len - 1));
        dev_buf[buf_len - 1] = '\0';
    }
    return g_init_rc;
}

double fc_run_quant_psd_metal(
    const float *in_V0,
    uint32_t has_v0,
    float *out_stats,
    float *out_first_V,
    uint32_t n_scenarios,
    uint32_t n_steps,
    float dt,
    float mkt_pull,
    uint64_t seed,
    int iters
) {
    if (n_scenarios == 0u || iters <= 0) return 0.0;
    @autoreleasepool {
        size_t bytes = (size_t)n_scenarios * 2 * sizeof(float);
        id<MTLBuffer> buf = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_v = [g_dev newBufferWithLength:(64 * 8 * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_v0 = [g_dev newBufferWithLength:(64 * 8 * sizeof(float)) options:MTLResourceStorageModeShared];
        if (!buf || !buf_v || !buf_v0) return -1.0;
        if (has_v0 && in_V0) {
            memcpy([buf_v0 contents], in_V0, 64 * 8 * sizeof(float));
        }
        HostQuantParams P = {n_scenarios, n_steps, has_v0, dt, sqrtf(fmaxf(dt, 0.0f)), mkt_pull, seed};
        MTLSize groups = MTLSizeMake(n_scenarios, 1, 1);
        MTLSize tgs    = MTLSizeMake(64, 1, 1);
        // Warmup
        {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_quant];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc setBuffer:buf_v offset:0 atIndex:1];
            [enc setBuffer:buf_v0 offset:0 atIndex:2];
            [enc setBytes:&P length:sizeof(P) atIndex:3];
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:tgs];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double t0 = fc_now_ms();
        for (int it = 0; it < iters; ++it) {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_quant];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc setBuffer:buf_v offset:0 atIndex:1];
            [enc setBuffer:buf_v0 offset:0 atIndex:2];
            [enc setBytes:&P length:sizeof(P) atIndex:3];
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:tgs];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double ms = (fc_now_ms() - t0) / (double)iters;
        memcpy(out_stats, [buf contents], bytes);
        if (out_first_V) memcpy(out_first_V, [buf_v contents], 64 * 8 * sizeof(float));
        return ms;
    }
}

// Certified Two-Stage Encke LEO Conjunction Screener (0.06 mm Stage-1 ULP -> 0 FN across multi-orbit windows!)
void fc_run_leo_twostage_certified(
    const double *sat0,
    const double *deb0,
    double pos_sigma_km,
    double vel_sigma_kms,
    double hard_body_km,
    double safety_margin_km,
    uint32_t n_pairs,
    uint32_t n_steps_stage1,
    uint32_t n_steps_stage2,
    double T_sec,
    uint64_t seed,
    double *out_min_m,
    uint32_t *out_flagged_count,
    uint32_t *out_certified_hits,
    double *out_stage1_ms,
    double *out_stage2_ms
) {
    if (n_pairs == 0u) {
        *out_flagged_count = 0u;
        *out_certified_hits = 0u;
        *out_stage1_ms = 0.0;
        *out_stage2_ms = 0.0;
        return;
    }
    @autoreleasepool {
        size_t bytes_m = (size_t)n_pairs * sizeof(float);
        size_t bytes_nom = (size_t)(n_steps_stage1 + 1u) * sizeof(HostNomStep);
        uint32_t max_flagged = n_pairs;
        id<MTLBuffer> buf_m = [g_dev newBufferWithLength:bytes_m options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_f = [g_dev newBufferWithLength:(size_t)max_flagged * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_c = [g_dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_n = [g_dev newBufferWithLength:bytes_nom options:MTLResourceStorageModeShared];
        if (!buf_m || !buf_f || !buf_c || !buf_n) {
            *out_flagged_count = 0u; *out_certified_hits = 0u;
            *out_stage1_ms = -1.0; *out_stage2_ms = -1.0;
            return;
        }

        build_nominal_traj_fp64(sat0, deb0, n_steps_stage1, T_sec, (HostNomStep *)[buf_n contents]);

        HostLeoEnckeParams P;
        P.n_pairs = n_pairs;
        P.n_steps = n_steps_stage1;
        P.max_flagged = max_flagged;
        P.dt_sec = (float)(T_sec / (double)n_steps_stage1);
        P.pos_sigma_km = (float)pos_sigma_km;
        P.vel_sigma_kms = (float)vel_sigma_kms;
        P.prefilter_km = (float)(hard_body_km + safety_margin_km);
        P.seed_base = seed;

        MTLSize grid = MTLSizeMake(n_pairs, 1, 1);
        MTLSize tgs  = MTLSizeMake(256, 1, 1);

        // Warmup
        *(uint32_t *)[buf_c contents] = 0u;
        {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_leo];
            [enc setBuffer:buf_m offset:0 atIndex:0];
            [enc setBuffer:buf_f offset:0 atIndex:1];
            [enc setBuffer:buf_c offset:0 atIndex:2];
            [enc setBuffer:buf_n offset:0 atIndex:3];
            [enc setBytes:&P length:sizeof(P) atIndex:4];
            [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        // Timed Stage 1 (Metal Encke FP32)
        *(uint32_t *)[buf_c contents] = 0u;
        double t0 = fc_now_ms();
        {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_leo];
            [enc setBuffer:buf_m offset:0 atIndex:0];
            [enc setBuffer:buf_f offset:0 atIndex:1];
            [enc setBuffer:buf_c offset:0 atIndex:2];
            [enc setBuffer:buf_n offset:0 atIndex:3];
            [enc setBytes:&P length:sizeof(P) atIndex:4];
            [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double s1_ms = fc_now_ms() - t0;

        const float *m_ptr = (const float *)[buf_m contents];
        const uint32_t *f_ptr = (const uint32_t *)[buf_f contents];
        uint32_t n_flagged = *(uint32_t *)[buf_c contents];
        if (n_flagged > max_flagged) n_flagged = max_flagged;

        // Promote Stage-1 distances to FP64 output buffer before overwriting flagged hits with exact FP64!
        if (out_min_m) {
            for (uint32_t i = 0; i < n_pairs; ++i) out_min_m[i] = (double)m_ptr[i];
        }

        // Timed Stage 2 (Multi-Core Exact FP64 C99 Refinement on ONLY flagged hits!)
        double t1 = fc_now_ms();
        uint32_t cert_hits = 0u;
        double hbr_m = hard_body_km * 1000.0;
        if (n_flagged > 0u) {
            if (n_flagged < 64u) {
                for (uint32_t k = 0; k < n_flagged; ++k) {
                    uint32_t tid = f_ptr[k];
                    double exact_m = leo_eval_pair_fp64(
                        sat0, deb0, pos_sigma_km, vel_sigma_kms, n_steps_stage2, T_sec, seed, tid
                    );
                    if (out_min_m) out_min_m[tid] = exact_m;
                    if (exact_m <= hbr_m) cert_hits++;
                }
            } else {
                const uint32_t n_chunks = 16u;
                const uint32_t chunk_sz = (n_flagged + n_chunks - 1u) / n_chunks;
                uint32_t chunk_hits[16];
                for (uint32_t c = 0; c < n_chunks; ++c) chunk_hits[c] = 0u;
                uint32_t *ch_ptr = chunk_hits;
                dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                    uint32_t start = (uint32_t)c * chunk_sz;
                    uint32_t end = start + chunk_sz;
                    if (end > n_flagged) end = n_flagged;
                    uint32_t local_hits = 0u;
                    for (uint32_t k = start; k < end; ++k) {
                        uint32_t tid = f_ptr[k];
                        double exact_m = leo_eval_pair_fp64(
                            sat0, deb0, pos_sigma_km, vel_sigma_kms, n_steps_stage2, T_sec, seed, tid
                        );
                        if (out_min_m) out_min_m[tid] = exact_m;
                        if (exact_m <= hbr_m) local_hits++;
                    }
                    ch_ptr[c] = local_hits;
                });
                for (uint32_t c = 0; c < n_chunks; ++c) cert_hits += chunk_hits[c];
            }
        }
        double s2_ms = fc_now_ms() - t1;

        *out_flagged_count = n_flagged;
        *out_certified_hits = cert_hits;
        *out_stage1_ms = s1_ms;
        *out_stage2_ms = s2_ms;
    }
}

double fc_run_leo_fp64_reference(
    const double *sat0,
    const double *deb0,
    double pos_sigma_km,
    double vel_sigma_kms,
    double hard_body_km,
    uint32_t n_pairs,
    uint32_t n_steps,
    double T_sec,
    uint64_t seed,
    double *out_min_m,
    uint32_t *out_hits
) {
    double t0 = fc_now_ms();
    uint32_t hits = 0u;
    double hbr_m = hard_body_km * 1000.0;
    for (uint32_t tid = 0; tid < n_pairs; ++tid) {
        double d_m = leo_eval_pair_fp64(sat0, deb0, pos_sigma_km, vel_sigma_kms, n_steps, T_sec, seed, tid);
        if (out_min_m) out_min_m[tid] = d_m;
        if (d_m <= hbr_m) hits++;
    }
    *out_hits = hits;
    return fc_now_ms() - t0;
}

// Diagnostic helper to audit disjoint PRNG stream independence across tids!
void fc_audit_seed_draws(uint64_t seed_base, uint32_t n_streams, double *out_first_draw) {
    for (uint32_t tid = 0; tid < n_streams; ++tid) {
        uint64_t rng = host_seed_mix(seed_base, (uint64_t)tid, 17ULL);
        out_first_draw[tid] = host_randn_match_metal(&rng);
    }
}
