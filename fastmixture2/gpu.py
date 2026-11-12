"""Maximum-likelihood ancestry estimation on NVIDIA GPUs."""

__author__ = "Jonas Meisner"

import os
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, nullcontext
from contextvars import ContextVar
from functools import partial
from math import isfinite
from time import perf_counter

from fastmixture2 import defaults, kernels, plink
from fastmixture2.functions import (
    _bootSettings,
    _zalScore,
    _zalSolve,
    finishRun,
    logInfo,
    printProgress,
    simplexBasis,
    startRun,
    zalRestart,
    zalState,
)

_CUDA_SOURCE = r"""
#define FM_K %(components)d
#define FM_BLOCK %(block_size)d
#define FM_HESSIAN (FM_K * (FM_K + 1) / 2)
#define FM_STATS (FM_K + FM_HESSIAN)
#define FM_Q_SIZE (FM_K + 2)
#define FM_P_SIZE (FM_K + 1)
#if FM_K == 8 || FM_K >= 10
#define FM_STAT_INDEX(index) (index)
#else
#define FM_STAT_INDEX(index) ((index) * FM_BLOCK)
#endif

#ifndef FM_GL_FLAT_HELPER
#define FM_GL_FLAT_HELPER
__device__ __forceinline__ bool gl_flat_triplet(float l0, float l1, float l2) {
    return l0 == l1 && l1 == l2;
}
__device__ __forceinline__ bool gl_flat(const float *gl) {
    return gl_flat_triplet(gl[0], gl[1], gl[2]);
}
#endif

// Evaluate signed GL derivatives in the selected statistics precision.
template <typename T>
__device__ __forceinline__ void gl_derivatives(
        const float *gl, T h, T &score, T &weight) {
    h = fmin(fmax(h, T(1e-5)), T(1) - T(1e-5));
    const T u = T(1) - h;
    const T l0 = T(gl[0]), l1 = T(gl[1]), l2 = T(gl[2]);
    const T a = l0 - T(2) * l1 + l2;
    const T den = fmax(
        l0 * u * u + T(2) * l1 * h * u + l2 * h * h,
        T(sizeof(T) == 4 ? 1e-30 : 1e-300)
    );
    score = (T(2) * (l1 - l0) + T(2) * a * h) / den;
    weight = score * score - T(2) * a / den;
}

// Form signed FP32 GL weights with exact boundary probabilities.
extern "C" __global__ void likelihood_weights32(
        const void *G, int M, int N, int L, int m0, int n0,
        float *s, float *w, const double *P, const double *Q) {
    const long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= (long long)M * N) return;
    const int i = z / N, j = z %% N;
    const float *gl = (const float *)G + ((long long)(m0 + i) * L + n0 + j) * 3;
    if (signbit(gl[0]) || gl_flat(gl)) {
        s[z] = w[z] = 0.0f;
        return;
    }
    if (s[z] < 1e-3f || s[z] > 1.0f - 1e-3f) {
        double h = 0.0, a, b;
        for (int k = 0; k < FM_K; ++k) h += P[(long long)i * FM_K + k] * Q[(long long)j * FM_K + k];
        gl_derivatives(gl, h, a, b);
        s[z] = float(a);
        w[z] = float(b);
    } else {
        float a, b;
        gl_derivatives(gl, s[z], a, b);
        s[z] = a;
        w[z] = b;
    }
}

// Index the packed upper Hessian triangle.
__device__ __forceinline__ int hess_idx(int row, int col) {
    return row * FM_K - row * (row - 1) / 2 + col - row;
}

// Decode one PLINK two-bit genotype.
__device__ __forceinline__ int decode_geno(
        const unsigned char *row, int sample) {
    const unsigned char code =
        (row[sample >> 2] >> (2 * (sample & 3))) & 3;
    return code == 0 ? 2 : (code == 2 ? 1 : (code == 3 ? 0 : 9));
}

// Hash one genotype entry for reproducible CV assignment.
__device__ __forceinline__ unsigned long long fold_hash(
        unsigned long long index, unsigned long long seed) {
    unsigned long long x = index + seed + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Mask one packed genotype tile without touching host storage.
extern "C" __global__ void mask_packed_fold(
        unsigned char *B, int M, int N, int L, long long m0,
        int fold, int folds, unsigned long long seed) {
    const long long size = (long long)M * L;
    for (long long index =
            (long long)blockIdx.x * blockDim.x + threadIdx.x;
            index < size;
            index += (long long)blockDim.x * gridDim.x) {
        const int m = (int)(index / L);
        const int byte = (int)(index - (long long)m * L);
        unsigned char val = B[index];
        #pragma unroll
        for (int pos = 0; pos < 4; ++pos) {
            const int n = 4 * byte + pos;
            if (n < N) {
                const unsigned long long entry =
                    ((unsigned long long)(m0 + m) * N) + n;
                const unsigned long long assigned =
                    __umul64hi(fold_hash(entry, seed), (unsigned long long)folds);
                if (assigned == (unsigned long long)fold) {
                    const int shift = 2 * pos;
                    val = (val & ~(3U << shift)) | (1U << shift);
                }
            }
        }
        B[index] = val;
    }
}

// Mark held-out likelihood triplets in private device storage.
extern "C" __global__ void mask_likelihood_fold(
        float *gl, int M, int N, long long m0,
        int fold, int folds, unsigned long long seed) {
    const long long size = (long long)M * N;
    for (long long z =
            (long long)blockIdx.x * blockDim.x + threadIdx.x;
            z < size;
            z += (long long)blockDim.x * gridDim.x) {
        const int m = (int)(z / N);
        const int n = (int)(z - (long long)m * N);
        const unsigned long long entry =
            ((unsigned long long)(m0 + m) * N) + n;
        const unsigned long long assigned =
            __umul64hi(fold_hash(entry, seed), (unsigned long long)folds);
        if (assigned == (unsigned long long)fold) {
            // Preserve float32 payloads with an idempotent sign-bit tag
            gl[3 * z] = __uint_as_float(__float_as_uint(gl[3 * z]) | 0x80000000U);
            gl[3 * z + 1] = __uint_as_float(
                __float_as_uint(gl[3 * z + 1]) | 0x80000000U
            );
        }
    }
}

// Count observed alleles in one resident or streamed packed tile.
extern "C" __global__ void count_packed_samples(
        const unsigned char *B, int M, int N, int L, double *out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double val = 0.0;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        val += decode_geno(B + (long long)m * L, n) == 9 ? 0.0 : 2.0;
    }
    for (int d = 16; d > 0; d >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, d);
    }
    extern __shared__ double shared[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) shared[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = lane < FM_BLOCK / 32 ? shared[lane] : 0.0;
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, d);
        }
        if (lane == 0) out[n] += val;
    }
}

#if FM_K <= 16
// Sweep one quadratic-program tableau pivot.
__device__ __forceinline__ void sweep(
        double *tab, int n, int piv, double *tmp,
        bool undo) {
    const double p = tab[piv * n + piv];
    if (p == 0.0) return;
    const double inv = 1.0 / p;
    for (int i = 0; i < n; ++i) {
        tmp[i] = tab[i * n + piv];
        tab[i * n + piv] = 0.0;
        tab[piv * n + i] = 0.0;
    }
    tmp[piv] = undo ? 1.0 : -1.0;
    for (int i = 0; i < n; ++i) {
        const double val = inv * tmp[i];
        for (int j = 0; j < n; ++j) {
            tab[j * n + i] -= val * tmp[j];
        }
    }
}

// Solve one bounded active-set quadratic program.
__device__ __forceinline__ int solve_qp(
        double *dlt, double *tab, const double *x,
        int n, int c, double *diag, double *tmp, unsigned char *swept) {
    const int size = n + c + 1;
    const double eps = 1e-12;
    const double rank = 1e-12;
    const double tol = 1e-8;
    for (int i = 0; i < n; ++i) dlt[i] = 0.0;
    for (int i = 0; i < size; ++i) {
        diag[i] = tab[i * size + i];
    }

    // Sweep free coordinates and equality constraints
    for (int i = 0; i < n; ++i) {
        if (diag[i] <= 0.0 || tab[i * size + i] < diag[i] * rank) return 0;
        sweep(tab, size, i, tmp, false);
        swept[i] = 1;
    }
    for (int i = n; i < n + c; ++i) {
        if (tab[i * size + i] >= 0.0) return 0;
        sweep(tab, size, i, tmp, false);
    }

    // Walk to each bound until the active set is stationary
    for (int it = 1; it <= 1000; ++it) {
        double step = 1.0;
        int hit = -1;
        for (int i = 0; i < n; ++i) {
            if (swept[i]) {
                const double d = tab[i * size + size - 1];
                const double lim = d > 0.0
                    ? 1.0 - x[i] - dlt[i] : -x[i] - dlt[i];
                if (fabs(d) > 1e-10) {
                    const double cand = lim / d;
                    if (cand < step) {
                        step = fmax(cand, 0.0);
                        hit = i;
                    }
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            if (swept[i]) {
                const double d = tab[i * size + size - 1];
                dlt[i] += step * d;
                tab[i * size + size - 1] = (1.0 - step) * d;
                tab[(size - 1) * size + i] = tab[i * size + size - 1];
            }
        }

        // Bind only the blocking coordinate using a scale-relative pivot test
        if (hit >= 0 && fabs(tab[hit * size + hit]) * diag[hit] > tol) {
            sweep(tab, size, hit, tmp, true);
            swept[hit] = 0;
            continue;
        }

        bool again = false;
        for (int i = 0; i < n; ++i) {
            const double d = tab[i * size + size - 1];
            const bool viol =
                (d > 0.0 && x[i] + dlt[i] <= eps) ||
                (d < 0.0 && x[i] + dlt[i] >= 1.0 - eps);
            if (!swept[i] && viol) {
                sweep(tab, size, i, tmp, false);
                swept[i] = 1;
                again = true;
                break;
            }
        }
        if (!again) return it;
    }
    return 0;
}

#endif

// Constrain one ancestry row for the selected input model.
#if %(clip_q)d
__device__ __forceinline__ void project_q(double *x) {
    double total = 0.0;
    for (int i = 0; i < FM_K; ++i) {
        x[i] = fmin(fmax(x[i], 1e-5), 1.0 - 1e-5);
        total += x[i];
    }
    for (int i = 0; i < FM_K; ++i) {
        x[i] = total > 0.0 ? x[i] / total : 1.0 / FM_K;
    }
}

#else
__device__ __forceinline__ void project_q(double *x) {
    const double floor = 1e-5;
    const double target = 1.0 - FM_K * floor;
    double total = 0.0;
    double tau = 0.0;
    int idx[FM_K];
    for (int i = 0; i < FM_K; ++i) {
        x[i] -= floor;
        idx[i] = i;
    }
    for (int i = 1; i < FM_K; ++i) {
        const int key = idx[i];
        const double val = x[key];
        int j = i - 1;
        while (j >= 0 && x[idx[j]] < val) {
            idx[j + 1] = idx[j];
            --j;
        }
        idx[j + 1] = key;
    }
    bool found = false;
    for (int i = 0; i < FM_K - 1; ++i) {
        total += x[idx[i]];
        tau = (total - target) / (i + 1);
        if (tau >= x[idx[i + 1]]) {
            found = true;
            break;
        }
    }
    if (!found) {
        tau = (total + x[idx[FM_K - 1]] - target) / FM_K;
    }
    for (int i = 0; i < FM_K; ++i) {
        x[i] = fmax(x[i] - tau, 0.0) + floor;
    }
}

#endif

#if FM_K <= 16
// Keep P solves separate to preserve native reduced statistics.
__device__ __noinline__ void solve_p(
        const double *hess, const double *grad,
        const double *x, double *out) {
    double tab[FM_P_SIZE * FM_P_SIZE];
    double diag[FM_P_SIZE];
    double tmp[FM_P_SIZE];
    unsigned char swept[FM_K];
    double dlt[FM_K];
    for (int i = 0; i < FM_P_SIZE * FM_P_SIZE; ++i) tab[i] = 0.0;
    for (int k = 0; k < FM_K; ++k) {
        for (int l = 0; l < FM_K; ++l) {
            tab[k * FM_P_SIZE + l] = hess[k * FM_K + l];
        }
        tab[k * FM_P_SIZE + FM_K] = grad[k];
        tab[FM_K * FM_P_SIZE + k] = grad[k];
    }
    solve_qp(dlt, tab, x, FM_K, 0, diag, tmp, swept);
    for (int k = 0; k < FM_K; ++k) {
        out[k] = fmin(fmax(x[k] + dlt[k], 1e-5), 1.0 - 1e-5);
    }
}

// Keep Q solves separate to preserve native reduced statistics.
__device__ __noinline__ void solve_q(
        const double *hess, const double *grad,
        const double *x, const double *basis, double *out) {
    double tab[FM_Q_SIZE * FM_Q_SIZE];
    double diag[FM_Q_SIZE];
    double tmp[FM_Q_SIZE];
    unsigned char swept[FM_K];
    double dlt[FM_K];
    double a[FM_K];
    double b[FM_K];
    for (int i = 0; i < FM_Q_SIZE * FM_Q_SIZE; ++i) tab[i] = 0.0;
    for (int i = 0; i < FM_K; ++i) {
        a[i] = 0.0;
        for (int j = 0; j < FM_K; ++j) {
            a[i] += hess[i * FM_K + j] * basis[j * FM_K];
        }
    }
    for (int i = 0; i < FM_K; ++i) {
        b[i] = 0.0;
        for (int j = 0; j < FM_K; ++j) {
            b[i] += basis[i * FM_K + j] * a[j];
        }
    }
    double norm = 0.0;
    for (int i = 0; i < FM_K; ++i) norm += fabs(b[i]);
    double reg = 2.0 * (norm - 2.0 * fabs(b[0])) / FM_K;
    reg = fmax(reg, 0.0);
    for (int i = 0; i < FM_K; ++i) {
        for (int j = 0; j < FM_K; ++j) {
            tab[i * FM_Q_SIZE + j] = hess[i * FM_K + j] + reg;
        }
        tab[i * FM_Q_SIZE + FM_K] = 1.0;
        tab[FM_K * FM_Q_SIZE + i] = 1.0;
        tab[i * FM_Q_SIZE + FM_K + 1] = grad[i];
        tab[(FM_K + 1) * FM_Q_SIZE + i] = grad[i];
    }
    double sum = 0.0;
    for (int i = 0; i < FM_K; ++i) sum += x[i];
    tab[FM_K * FM_Q_SIZE + FM_K + 1] = 1.0 - sum;
    tab[(FM_K + 1) * FM_Q_SIZE + FM_K] = 1.0 - sum;
    solve_qp(dlt, tab, x, FM_K, 1, diag, tmp, swept);
    for (int k = 0; k < FM_K; ++k) out[k] = x[k] + dlt[k];
    project_q(out);
}

// Accumulate P or Q statistics in float64.
template <bool q_side>
__device__ __forceinline__ void statistics(
        const double *q, const double *p, double geno,
        double *grad, double *hess) {
    const double *x = q_side ? p : q;
    double prob = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) prob += q[k] * p[k];
    prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);
    const double inv = 1.0 / (prob * (1.0 - prob));
    const double ih = (1.0 - prob) * inv;
    const double ia = prob * inv;
    const double s1 = geno * ih;
    const double s0 = (2.0 - geno) * ia;
    const double score = s1 - s0;
    const double weight = s1 * ih + s0 * ia;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        grad[k] += score * x[k];
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] += weight * x[k] * x[l];
        }
    }
}

// Accumulate P or Q statistics in float32.
#if FM_K <= 3
template <bool q_side>
__device__ __forceinline__ void statistics32(
        const double *q, const double *p, float geno,
        float *grad, float *hess) {
    const double *x = q_side ? p : q;
    float prob = 0.0f;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        prob += (float)q[k] * (float)p[k];
    }
    prob = fmaxf(fminf(prob, 1.0f - 1e-7f), 1e-7f);
    float s1 = 0.0f;
    float s0 = 0.0f;
    float w1 = 0.0f;
    float w0 = 0.0f;
    if (geno >= 1.0f) {
        const float inv = 1.0f / prob;
        s1 = geno * inv;
        w1 = s1 * inv;
    }
    if (geno <= 1.0f) {
        const float inv = 1.0f / (1.0f - prob);
        s0 = (2.0f - geno) * inv;
        w0 = s0 * inv;
    }
    const float score = s1 - s0;
    const float weight = w1 + w0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const float xk = (float)x[k];
        grad[k] += score * xk;
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            const float xl = (float)x[l];
            hess[hess_idx(k, l)] += weight * xk * xl;
        }
    }
}
#endif

// Reduce float32 or float64 statistics across one block.
template <typename T>
__device__ __forceinline__ void reduce_stats(
        T *shared, const T *grad, const T *hess) {
    const int thread = threadIdx.x;
#if FM_K == 8 || FM_K >= 10
    const int lane = thread & 31;
    const int warp = thread >> 5;
    const int warps = FM_BLOCK / 32;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        T val = grad[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, d);
        }
        if (lane == 0) shared[k * warps + warp] = val;
    }
    #pragma unroll
    for (int k = 0; k < FM_HESSIAN; ++k) {
        T val = hess[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, d);
        }
        if (lane == 0) shared[(FM_K + k) * warps + warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int s = 0; s < FM_STATS; ++s) {
            T val = lane < warps ? shared[s * warps + lane] : T(0);
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                val += __shfl_down_sync(0xffffffffu, val, d);
            }
            if (lane == 0) shared[s] = val;
        }
    }
#else
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        shared[k * FM_BLOCK + thread] = grad[k];
    }
    #pragma unroll
    for (int k = 0; k < FM_HESSIAN; ++k) {
        shared[(FM_K + k) * FM_BLOCK + thread] = hess[k];
    }
    __syncthreads();
    for (int d = FM_BLOCK / 2; d > 0; d >>= 1) {
        if (thread < d) {
            #pragma unroll
            for (int s = 0; s < FM_STATS; ++s) {
                shared[s * FM_BLOCK + thread] += shared[s * FM_BLOCK + thread + d];
            }
        }
        __syncthreads();
    }
#endif
}

#endif

// Update Q from resident packed genotypes.
#if FM_K <= 16
extern "C" __global__ void update_q_packed(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, const double *basis,
        double *Q_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double grad[FM_K] = {0.0};
    double hess[FM_HESSIAN] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const int geno = decode_geno(
            B + (long long)m * L, n
        );
        if (geno != 9) {
            statistics<true>(
                q, P + (long long)m * FM_K, (double)geno, grad, hess
            );
        }
    }
    extern __shared__ double shared[];
    reduce_stats(shared, grad, hess);
    if (threadIdx.x == 0) {
        double g[FM_K];
        double H[FM_K * FM_K];
        for (int k = 0; k < FM_K; ++k) {
            g[k] = shared[FM_STAT_INDEX(k)];
            for (int l = k; l < FM_K; ++l) {
                const double val = shared[FM_STAT_INDEX(FM_K + hess_idx(k, l))];
                H[k * FM_K + l] = val;
                H[l * FM_K + k] = val;
            }
        }
        solve_q(H, g, q, basis, Q_out + (long long)n * FM_K);
    }
}

// Update Q with resident float32 statistics.
#if FM_K <= 3
extern "C" __global__ __launch_bounds__(FM_BLOCK) void update_q_packed_fp32(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, const double *basis,
        double *Q_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    float grad[FM_K] = {0.0f};
    float hess[FM_HESSIAN] = {0.0f};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const int geno = decode_geno(
            B + (long long)m * L, n
        );
        if (geno != 9) {
            statistics32<true>(
                q, P + (long long)m * FM_K, (float)geno, grad, hess
            );
        }
    }
    extern __shared__ float sh32[];
    reduce_stats(sh32, grad, hess);
    if (threadIdx.x == 0) {
        double g[FM_K];
        double H[FM_K * FM_K];
        for (int k = 0; k < FM_K; ++k) {
            g[k] = (double)sh32[FM_STAT_INDEX(k)];
            for (int l = k; l < FM_K; ++l) {
                const double val =
                    (double)sh32[FM_STAT_INDEX(FM_K + hess_idx(k, l))];
                H[k * FM_K + l] = val;
                H[l * FM_K + k] = val;
            }
        }
        solve_q(H, g, q, basis, Q_out + (long long)n * FM_K);
    }
}
#endif

// Accumulate tile statistics into float64 sums.
template <typename T>
__device__ __forceinline__ void accumulate_q_packed_impl(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q,
        double *grad_out, double *hess_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    T grad[FM_K] = {0.0};
    T hess[FM_HESSIAN] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const int geno = decode_geno(
            B + (long long)m * L, n
        );
        if (geno != 9) {
#if FM_K <= 3
            if constexpr (sizeof(T) == sizeof(float)) {
                statistics32<true>(
                    q, P + (long long)m * FM_K, (float)geno, grad, hess
                );
            } else
#endif
            {
                statistics<true>(
                    q, P + (long long)m * FM_K, (double)geno, grad, hess
                );
            }
        }
    }
    extern __shared__ double sh_q[];
    T *shared = reinterpret_cast<T *>(sh_q);
    reduce_stats(shared, grad, hess);
    if (threadIdx.x == 0) {
        double *g = grad_out + (long long)n * FM_K;
        double *H = hess_out + (long long)n * FM_HESSIAN;
        for (int k = 0; k < FM_K; ++k) {
            g[k] += shared[FM_STAT_INDEX(k)];
        }
        for (int index = 0; index < FM_HESSIAN; ++index) {
            H[index] += shared[FM_STAT_INDEX(FM_K + index)];
        }
    }
}

extern "C" __global__ void accumulate_q_packed(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q,
        double *grad, double *hess) {
    accumulate_q_packed_impl<double>(B, M, N, L, P, Q, grad, hess);
}

#if FM_K <= 3
extern "C" __global__ void accumulate_q_packed_fp32(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q,
        double *grad, double *hess) {
    accumulate_q_packed_impl<float>(B, M, N, L, P, Q, grad, hess);
}
#endif

__device__ __forceinline__ void trust_proposal(const double *x, double *out);

// Solve accumulated Q statistics.
extern "C" __global__ void solve_q_statistics(
        int N, const double *Q, const double *basis,
        const double *grad, const double *hess, double *Q_out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const double *q = Q + (long long)n * FM_K;
    const double *g = grad + (long long)n * FM_K;
    const double *H0 = hess + (long long)n * FM_HESSIAN;
    double H[FM_K * FM_K];
    for (int k = 0; k < FM_K; ++k) {
        for (int l = k; l < FM_K; ++l) {
            const double val = H0[hess_idx(k, l)];
            H[k * FM_K + l] = val;
            H[l * FM_K + k] = val;
        }
    }
    solve_q(
        H, g, q, basis, Q_out + (long long)n * FM_K
    );
#if !%(clip_q)d
    trust_proposal(q, Q_out + (long long)n * FM_K);
    project_q(Q_out + (long long)n * FM_K);
#endif
}

// Update P from resident packed genotypes.
extern "C" __global__ void update_p_packed(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *P_out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    double grad[FM_K] = {0.0};
    double hess[FM_HESSIAN] = {0.0};
    const unsigned char *row = B + (long long)m * L;
    const double *p = P + (long long)m * FM_K;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const int geno = decode_geno(row, n);
        if (geno != 9) {
            statistics<false>(
                Q + (long long)n * FM_K, p, (double)geno, grad, hess
            );
        }
    }
    extern __shared__ double shared[];
    reduce_stats(shared, grad, hess);
    if (threadIdx.x == 0) {
        double g[FM_K];
        double H[FM_K * FM_K];
        for (int k = 0; k < FM_K; ++k) {
            g[k] = shared[FM_STAT_INDEX(k)];
            for (int l = k; l < FM_K; ++l) {
                const double val = shared[FM_STAT_INDEX(FM_K + hess_idx(k, l))];
                H[k * FM_K + l] = val;
                H[l * FM_K + k] = val;
            }
        }
        solve_p(H, g, p, P_out + (long long)m * FM_K);
    }
}

// Update P with resident float32 statistics.
#if FM_K <= 3
extern "C" __global__ __launch_bounds__(FM_BLOCK) void update_p_packed_fp32(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *P_out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    float grad[FM_K] = {0.0f};
    float hess[FM_HESSIAN] = {0.0f};
    const unsigned char *row = B + (long long)m * L;
    const double *p = P + (long long)m * FM_K;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const int geno = decode_geno(row, n);
        if (geno != 9) {
            statistics32<false>(
                Q + (long long)n * FM_K, p, (float)geno, grad, hess
            );
        }
    }
    extern __shared__ float sh32[];
    reduce_stats(sh32, grad, hess);
    if (threadIdx.x == 0) {
        double g[FM_K];
        double H[FM_K * FM_K];
        for (int k = 0; k < FM_K; ++k) {
            g[k] = (double)sh32[FM_STAT_INDEX(k)];
            for (int l = k; l < FM_K; ++l) {
                const double val =
                    (double)sh32[FM_STAT_INDEX(FM_K + hess_idx(k, l))];
                H[k * FM_K + l] = val;
                H[l * FM_K + k] = val;
            }
        }
        solve_p(H, g, p, P_out + (long long)m * FM_K);
    }
}
#endif

// Convert one probability tile to called-genotype score and curvature.
extern "C" __global__ void packed_weights32(
        const unsigned char *B, int M, int N, int L, int m0, int n0,
        float *score, float *weight) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)M * N) return;
    const int m = (int)(i / N);
    const int n = (int)(i - (long long)m * N);
    const int g = decode_geno(B + (long long)(m0 + m) * L, n0 + n);
    if (g == 9) {
        score[i] = weight[i] = 0.0f;
        return;
    }
    const float h = fmaxf(fminf(score[i], 1.0f - 1e-7f), 1e-7f);
    float s1 = 0.0f, s0 = 0.0f, w1 = 0.0f, w0 = 0.0f;
    if (g >= 1) {
        const float inv = 1.0f / h;
        s1 = (float)g * inv;
        w1 = s1 * inv;
    }
    if (g <= 1) {
        const float inv = 1.0f / (1.0f - h);
        s0 = (float)(2 - g) * inv;
        w0 = s0 * inv;
    }
    score[i] = s1 - s0;
    weight[i] = w1 + w0;
}

// Pack one float32 feature tile's upper outer products.
extern "C" __global__ void outer32(int N, const float *X, float *out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float *x = X + (long long)n * FM_K;
    for (int k = 0; k < FM_K; ++k) {
        for (int l = k; l < FM_K; ++l) {
            out[(long long)n * FM_HESSIAN + hess_idx(k, l)] = x[k] * x[l];
        }
    }
}

// Solve one tile's accumulated P statistics in float64.
extern "C" __global__ void solve_p_statistics(
        int M, const double *P, const double *grad, const double *hess,
        double *out) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    double H[FM_K * FM_K];
    for (int k = 0; k < FM_K; ++k) {
        for (int l = k; l < FM_K; ++l) {
            const double v = hess[(long long)m * FM_HESSIAN + hess_idx(k, l)];
            H[k * FM_K + l] = v;
            H[l * FM_K + k] = v;
        }
    }
    solve_p(H, grad + (long long)m * FM_K, P + (long long)m * FM_K,
            out + (long long)m * FM_K);
#if !%(clip_q)d
    const double *p = P + (long long)m * FM_K;
    double *o = out + (long long)m * FM_K;
    trust_proposal(p, o);
    for (int k = 0; k < FM_K; ++k) o[k] = fmin(fmax(o[k], 1e-5), 1.0 - 1e-5);
#endif
}

// Accumulate SQP likelihood statistics with exact boundary probabilities.
template <typename T>
__device__ __forceinline__ void like_stats(
        const float *gl, const double *p, const double *q,
        const double *feature, T *grad, T *hess) {
    if (signbit(gl[0]) || gl_flat(gl)) return;
    T h = T(0), score, weight;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) h += T(p[k]) * T(q[k]);
    if (sizeof(T) == 4 && (h < 1e-3f || h > 1.0f - 1e-3f)) {
        // Recompute extreme probabilities before taking their complement.
        double h64 = 0.0, s, w;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h64 += p[k] * q[k];
        gl_derivatives(gl, h64, s, w);
        score = T(s);
        weight = T(w);
    } else gl_derivatives(gl, h, score, weight);
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        grad[k] += score * T(feature[k]);
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] += weight * T(feature[k]) * T(feature[l]);
        }
    }
}

// Bound one SQP trust proposal.
__device__ __forceinline__ void trust_proposal(
        const double *x, double *out) {
    double w = 0.0;
    for (int k = 0; k < FM_K; ++k) {
        w = fmax(w, fabs(out[k] - x[k]));
    }
    const double scale = fmin(
        1.0, %(likelihood_trust_radius).17g / fmax(w, 1e-300)
    );
    for (int k = 0; k < FM_K; ++k) {
        out[k] = x[k] + scale * (out[k] - x[k]);
    }
}

// Apply native SQP maps with mixed statistics and float64 constrained solves.
template <typename T, bool q_side>
__device__ void sqp_likelihood(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, const double *__restrict__ basis, double *__restrict__ out) {
    const int i = blockIdx.x;
    if (i >= (q_side ? N : M)) return;
    T grad[FM_K] = {0};
    T hess[FM_HESSIAN] = {0};
    const double *x = (q_side ? Q : P) + (long long)i * FM_K;
    for (int j = threadIdx.x; j < (q_side ? M : N); j += FM_BLOCK) {
        const double *p = q_side ? P + (long long)j * FM_K : x;
        const double *q = q_side ? x : Q + (long long)j * FM_K;
        const long long z = q_side ? (long long)j * N + i : (long long)i * N + j;
        like_stats(gl + z * 3, p, q, q_side ? p : q, grad, hess);
    }
    extern __shared__ unsigned char like_shared[];
    T *stat = reinterpret_cast<T *>(like_shared);
    reduce_stats(stat, grad, hess);
    if (threadIdx.x == 0) {
        double g[FM_K];
        double H[FM_K * FM_K];
        double *o = out + (long long)i * FM_K;
        for (int k = 0; k < FM_K; ++k) {
            g[k] = double(stat[FM_STAT_INDEX(k)]);
            for (int l = k; l < FM_K; ++l) {
                const double v = double(stat[FM_STAT_INDEX(FM_K + hess_idx(k, l))]);
                H[k * FM_K + l] = H[l * FM_K + k] = v;
            }
        }
        if constexpr (q_side) solve_q(H, g, x, basis, o);
        else solve_p(H, g, x, o);
        trust_proposal(x, o);
        if constexpr (q_side) project_q(o);
        else for (int k = 0; k < FM_K; ++k) o[k] = fmin(fmax(o[k], 1e-5), 1.0 - 1e-5);
    }
}

extern "C" __global__ void sqp_p_likelihood(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, double *__restrict__ out) {
    sqp_likelihood<double, false>(gl, M, N, P, Q, nullptr, out);
}
extern "C" __global__ void sqp_q_likelihood(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q,
        const double *__restrict__ basis, double *__restrict__ out) {
    sqp_likelihood<double, true>(gl, M, N, P, Q, basis, out);
}
#if FM_K <= 3
extern "C" __global__ void sqp_p_likelihood_fp32(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, double *__restrict__ out) {
    sqp_likelihood<float, false>(gl, M, N, P, Q, nullptr, out);
}
extern "C" __global__ void sqp_q_likelihood_fp32(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q,
        const double *__restrict__ basis, double *__restrict__ out) {
    sqp_likelihood<float, true>(gl, M, N, P, Q, basis, out);
}
#endif

// Accumulate one tile of SQP Q statistics.
template <typename T>
__device__ __forceinline__ void accumulate_q_sqp_likelihood_impl(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, double *__restrict__ grad_out, double *__restrict__ hess_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    T grad[FM_K] = {0.0};
    T hess[FM_HESSIAN] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        like_stats(gl + ((long long)m * N + n) * 3, p, q, p, grad, hess);
    }
    extern __shared__ double sh_stats[];
    T *stat = reinterpret_cast<T *>(sh_stats);
    reduce_stats(stat, grad, hess);
    if (threadIdx.x == 0) {
        for (int k = 0; k < FM_K; ++k) {
            grad_out[(long long)n * FM_K + k] += stat[FM_STAT_INDEX(k)];
        }
        for (int k = 0; k < FM_HESSIAN; ++k) {
            hess_out[(long long)n * FM_HESSIAN + k] += stat[FM_STAT_INDEX(FM_K + k)];
        }
    }
}

extern "C" __global__ void accumulate_q_sqp_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *grad, double *hess) {
    accumulate_q_sqp_likelihood_impl<double>(gl, M, N, P, Q, grad, hess);
}

#if FM_K <= 3
extern "C" __global__ void accumulate_q_sqp_likelihood_fp32(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *grad, double *hess) {
    accumulate_q_sqp_likelihood_impl<float>(gl, M, N, P, Q, grad, hess);
}
#endif

#endif

// Evaluate exact packed-genotype log-likelihood rows.
extern "C" __global__ void packed_loglike(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *L_row) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const unsigned char *row = B + (long long)m * L;
    const double *p = P + (long long)m * FM_K;
    double val = 0.0, prod = 1.0;
    int count = 0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const int geno = decode_geno(row, n);
        if (geno != 9) {
            const double *q = Q + (long long)n * FM_K;
            double prob = 0.0;
            int k = 0;

            // Keep four ordered terms in each high-K loop.
            #pragma unroll
            for (; k + 4 <= FM_K; k += 4) {
                prob += p[k] * q[k];
                prob += p[k + 1] * q[k + 1];
                prob += p[k + 2] * q[k + 2];
                prob += p[k + 3] * q[k + 3];
            }
            for (; k < FM_K; ++k) prob += p[k] * q[k];
            prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);

            if (N <= FM_BLOCK) {
                const double v = geno == 0 ? 1.0 - prob
                    : geno == 2 ? prob : prob * (1.0 - prob);
                val += (geno == 1 ? 1.0 : 2.0) * log(v);
            } else {
                // Fifteen terms stay normal at the 1e-20 probability bound.
                const double u = 1.0 - prob;
                prod *= geno == 0 ? u * u : geno == 2 ? prob * prob : prob * u;
                if (++count == 15) {
                    val += log(prod);
                    prod = 1.0;
                    count = 0;
                }
            }
        }
    }
    if (count) val += log(prod);
    for (int d = 16; d > 0; d >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, d);
    }
    extern __shared__ double shared[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) shared[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = lane < FM_BLOCK / 32 ? shared[lane] : 0.0;
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, d);
        }
        if (lane == 0) L_row[m] = val;
    }
}

#if FM_K == 16
// Share Q across four independent marker reductions.
extern "C" __global__ void packed_loglike_shared(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *L_row) {
    const int first = blockIdx.x * 4;
    if (first >= M) return;
    const int tid = threadIdx.x %% FM_BLOCK;
    const int group = threadIdx.x / FM_BLOCK;
    const int m = first + group;
    __shared__ double ps[4 * FM_K];
    __shared__ double qs[FM_K * FM_BLOCK];
    for (int i = threadIdx.x; i < 4 * FM_K; i += 4 * FM_BLOCK) {
        ps[i] = first + i / FM_K < M ? P[(long long)first * FM_K + i] : 0.0;
    }
    __syncthreads();
    const double *p = ps + group * FM_K;
    double val = 0.0, prod = 1.0;
    int count = 0;
    for (int n0 = 0; n0 < N; n0 += FM_BLOCK) {
        for (int i = threadIdx.x; i < FM_BLOCK * FM_K; i += 4 * FM_BLOCK) {
            const int n = n0 + i / FM_K;
            qs[(i %% FM_K) * FM_BLOCK + i / FM_K] =
                n < N ? Q[(long long)n * FM_K + i %% FM_K] : 0.0;
        }
        __syncthreads();
        const int n = n0 + tid;
        if (m < M && n < N) {
            const int geno = decode_geno(B + (long long)m * L, n);
            if (geno != 9) {
                double prob = 0.0;
                #pragma unroll
                for (int k = 0; k < FM_K; k += 4) {
                    prob += p[k] * qs[k * FM_BLOCK + tid];
                    prob += p[k + 1] * qs[(k + 1) * FM_BLOCK + tid];
                    prob += p[k + 2] * qs[(k + 2) * FM_BLOCK + tid];
                    prob += p[k + 3] * qs[(k + 3) * FM_BLOCK + tid];
                }
                prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);
                if (N <= FM_BLOCK) {
                    const double v = geno == 0 ? 1.0 - prob
                        : geno == 2 ? prob : prob * (1.0 - prob);
                    val += (geno == 1 ? 1.0 : 2.0) * log(v);
                } else {
                    const double u = 1.0 - prob;
                    prod *= geno == 0 ? u * u : geno == 2 ? prob * prob : prob * u;
                    if (++count == 15) {
                        val += log(prod);
                        prod = 1.0;
                        count = 0;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (count) val += log(prod);
    for (int d = 16; d > 0; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
    extern __shared__ double shared[];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int warps = FM_BLOCK / 32;
    if (lane == 0) shared[group * warps + warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = lane < warps ? shared[group * warps + lane] : 0.0;
        for (int d = 16; d > 0; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
        if (lane == 0 && m < M) L_row[m] = val;
    }
}
#endif

// Evaluate held-out packed-genotype deviance rows.
extern "C" __global__ void deviance_fold_packed(
        const unsigned char *B, int M, int N, int L, long long m0,
        const double *P, const double *Q, int fold, int folds,
        unsigned long long seed, double *out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const unsigned char *row = B + (long long)m * L;
    const double *p = P + (long long)m * FM_K;
    double dev = 0.0;
    double count = 0.0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const int geno = decode_geno(row, n);
        const unsigned long long entry =
            ((unsigned long long)(m0 + m) * N) + n;
        const unsigned long long assigned =
            __umul64hi(fold_hash(entry, seed), (unsigned long long)folds);
        if (geno != 9 && assigned == (unsigned long long)fold) {
            const double *q = Q + (long long)n * FM_K;
            double h = 0.0;
            #pragma unroll
            for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
            h *= 2.0;
            const double d = (double)geno;
            dev += d * log(fmax(d / h, 1e-10));
            dev += (2.0 - d) * log(fmax((2.0 - d) / (2.0 - h), 1e-10));
            count += 1.0;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        dev += __shfl_down_sync(0xffffffff, dev, d);
        count += __shfl_down_sync(0xffffffff, count, d);
    }
    extern __shared__ double shared[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = FM_BLOCK / 32;
    if (lane == 0) {
        shared[warp] = dev;
        shared[warps + warp] = count;
    }
    __syncthreads();
    if (warp == 0) {
        dev = lane < warps ? shared[lane] : 0.0;
        count = lane < warps ? shared[warps + lane] : 0.0;
        for (int d = 16; d > 0; d >>= 1) {
            dev += __shfl_down_sync(0xffffffff, dev, d);
            count += __shfl_down_sync(0xffffffff, count, d);
        }
        if (lane == 0) {
            out[2 * m] = dev;
            out[2 * m + 1] = count;
        }
    }
}

// Accumulate FP32 gradient and packed curvature in one FP64 pass.
extern "C" __global__ void add_stats32(
        const float *x, int ng, int nh, double *g, double *h, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng + nh) return;
    double *out = i < ng ? g + i : h + i - ng;
    *out = first ? (double)x[i] : *out + (double)x[i];
}

"""

_TILED_CUDA_SOURCE = r"""
// Decode scores and signed curvature in bounded probability tiles.
template <typename T, bool selected = false>
__device__ void tile_weights_impl(
        const void *data, int M, int N, int L, int m0, int n0,
        T *score, T *weight, const unsigned int *rows = nullptr,
        const unsigned int *counts = nullptr, bool q_side = false) {
    const long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= (long long)M * N) return;
    const int m = m0 + z / N;
    const int n = n0 + z %% N;
    const unsigned int row = selected ? rows[m] : m;
#if %(clip_q)d
    const int g = decode_geno((const unsigned char *)data + (long long)row * L, n);
    if (g == 9) {
        score[z] = weight[z] = T(0);
        return;
    }
    const T eps = sizeof(T) == 4 ? T(1e-7) : T(1e-10);
    const T h = min(max(score[z], eps), T(1) - eps);
    if constexpr (sizeof(T) == 4) {
        // Reuse float reciprocals as in the resident mixed path.
        const T x = g >= 1 ? T(1) / h : T(0);
        const T y = g <= 1 ? T(1) / (T(1) - h) : T(0);
        const T a = T(g) * x;
        const T b = T(2 - g) * y;
        score[z] = a - b;
        weight[z] = a * x + b * y;
    } else {
        const T a = g >= 1 ? T(g) / h : T(0);
        const T b = g <= 1 ? T(2 - g) / (T(1) - h) : T(0);
        score[z] = a - b;
        weight[z] = a / h + b / (T(1) - h);
    }
#else
    const float *gl = (const float *)data + ((long long)row * L + n) * 3;
    if (signbit(gl[0]) || gl_flat(gl)) {
        score[z] = weight[z] = T(0);
        return;
    }
    T s, w;
    gl_derivatives(gl, score[z], s, w);
    score[z] = s;
    weight[z] = w;
#endif
    if (selected && q_side) {
        score[z] *= T(counts[m]);
        weight[z] *= T(counts[m]);
    }
}

extern "C" __global__ void tile_weights(
        const void *G, int M, int N, int L, int m0, int n0, double *s, double *w) {
    tile_weights_impl(G, M, N, L, m0, n0, s, w);
}
extern "C" __global__ void tile_weights32(
        const void *G, int M, int N, int L, int m0, int n0, float *s, float *w) {
    tile_weights_impl(G, M, N, L, m0, n0, s, w);
}

// Form packed feature products without a K-squared array per thread.
template <typename T>
__device__ void tile_outer_impl(int N, const T *X, T *out) {
    const int k = threadIdx.x;
    if (blockIdx.x >= N || k >= FM_K) return;
    const T *x = X + (long long)blockIdx.x * FM_K;
    T *z = out + (long long)blockIdx.x * FM_HESSIAN;
    for (int l = k; l < FM_K; ++l) z[hess_idx(k, l)] = x[k] * x[l];
}
extern "C" __global__ void tile_outer(int N, const double *X, double *out) {
    tile_outer_impl(N, X, out);
}
extern "C" __global__ void tile_outer32(int N, const float *X, float *out) {
    tile_outer_impl(N, X, out);
}

// Round source features before forming their float32 outer products.
extern "C" __global__ void tile_cast_outer32(
        int N, const double *X, float *cast, float *out) {
    const int k = threadIdx.x;
    if (blockIdx.x >= N) return;
    __shared__ float x[FM_K];
    const long long row = (long long)blockIdx.x * FM_K;
    if (k < FM_K) cast[row + k] = x[k] = __double2float_rn(X[row + k]);
    __syncthreads();
    if (k >= FM_K) return;
    float *z = out + (long long)blockIdx.x * FM_HESSIAN;
    for (int l = k; l < FM_K; ++l) z[hess_idx(k, l)] = x[k] * x[l];
}

// Sweep a tableau cooperatively and cache scaled pivots.
__device__ void tile_sweep(
        double *tab, int n, int piv, double *tmp, double *v, bool undo) {
    const double inv = 1.0 / tab[piv * n + piv];
    for (int i = threadIdx.x; i < n; i += blockDim.x) tmp[i] = tab[i * n + piv];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        tab[i * n + piv] = 0.0;
        tab[piv * n + i] = 0.0;
        v[i] = inv * (i == piv ? (undo ? 1.0 : -1.0) : tmp[i]);
    }
    if (threadIdx.x == 0) tmp[piv] = undo ? 1.0 : -1.0;
    __syncthreads();
    for (int z = threadIdx.x; z < n * n; z += blockDim.x) {
        tab[z] -= v[z %% n] * tmp[z / n];
    }
    __syncthreads();
}

#if FM_K >= 8
// Preserve first nonnegative hits and last negative hits in parallel scans.
__device__ __forceinline__ bool tile_hit(double a, int i, double b, int j) {
    return j >= 0 && (i < 0 || (b < 0.0 ? a >= 0.0 || j > i
        : a >= 0.0 && (b < a || (b == a && j < i))));
}
#endif

// Advance the active set to its blocking bound.
__device__ __forceinline__ void tile_step(
        double *tab, int n, const double *x, const unsigned char *swept,
        double *dlt, double *tmp, double *a, double &step, int &piv) {
    const int k = threadIdx.x, last = n - 1;
#if FM_K >= 8
    double v = 1.0;
    int hit = -1;
    if (k < FM_K && swept[k]) {
        const double d = tab[k * n + last];
        const double lim = d > 0.0 ? 1.0 - x[k] - dlt[k] : -x[k] - dlt[k];
        if (fabs(d) > 1e-10 && lim / d < 1.0) v = lim / d, hit = k;
    }
    for (int d = 16; d > 0; d >>= 1) {
        const double z = __shfl_down_sync(0xffffffff, v, d);
        const int i = __shfl_down_sync(0xffffffff, hit, d);
        if (tile_hit(v, hit, z, i)) v = z, hit = i;
    }
    if ((k & 31) == 0 && k < FM_K) tmp[k >> 5] = v, a[k >> 5] = hit;
    __syncthreads();
    if (k == 0) {
        double v = 1.0;
        piv = -1;
        for (int i = 0; i < (FM_K + 31) / 32; ++i) {
            const int j = (int)a[i];
            if (tile_hit(v, piv, tmp[i], j)) v = tmp[i], piv = j;
        }
        step = fmax(v, 0.0);
    }
    __syncthreads();
    if (k < FM_K && swept[k]) {
        const double d = tab[k * n + last];
        dlt[k] += step * d;
        tab[k * n + last] = tab[last * n + k] = (1.0 - step) * d;
    }
    __syncthreads();
#else
    if (k == 0) {
        step = 1.0;
        piv = -1;
        for (int i = 0; i < FM_K; ++i) {
            const double d = tab[i * n + last];
            const double lim = d > 0.0 ? 1.0 - x[i] - dlt[i] : -x[i] - dlt[i];
            if (swept[i] && fabs(d) > 1e-10 && lim / d < step) {
                step = fmax(lim / d, 0.0);
                piv = i;
            }
        }
        for (int i = 0; i < FM_K; ++i) {
            if (swept[i]) {
                const double d = tab[i * n + last];
                dlt[i] += step * d;
                tab[i * n + last] = tab[last * n + i] = (1.0 - step) * d;
            }
        }
    }
#endif
}

// Share one active-set solve across a block with bounded tableau storage.
extern "C" __global__ void tile_solve(
        int N, int q_side, const double *X, const double *basis,
        const double *grad, const double *hess, double *tables, double *out) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int k = threadIdx.x;
    const int n = FM_K + q_side + 1;
    const int last = n - 1;
    const double *x = X + (long long)row * FM_K;
    const double *h = hess + (long long)row * FM_HESSIAN;
    const double *g = grad + (long long)row * FM_K;
#if FM_K >= 24 && FM_K <= 56
    __shared__ double storage[FM_Q_SIZE * FM_Q_SIZE];
    double *tab = storage;
#else
    double *tab = tables + (long long)row * FM_Q_SIZE * FM_Q_SIZE;
#endif
    double *o = out + (long long)row * FM_K;
    __shared__ double diag[FM_Q_SIZE], tmp[FM_Q_SIZE], dlt[FM_K], a[FM_Q_SIZE];
    __shared__ unsigned char swept[FM_K];
    __shared__ double reg, step;
    __shared__ int piv, undo, good;
    if (k < FM_K) {
        a[k] = 0.0;
        dlt[k] = 0.0;
        swept[k] = 0;
        if (q_side) {
            for (int j = 0; j < FM_K; ++j) {
                a[k] += h[hess_idx(min(k, j), max(k, j))] * basis[j * FM_K];
            }
        }
    }
    __syncthreads();
    if (q_side) {
        if (k < FM_K) {
            double b = 0.0;
            for (int j = 0; j < FM_K; ++j) b += basis[k * FM_K + j] * a[j];
            tmp[k] = b;
        }
        __syncthreads();
    }
    if (k == 0) {
        reg = 0.0;
        if (q_side) {
            double norm = 0.0, b0 = 0.0;
            for (int i = 0; i < FM_K; ++i) {
                const double b = tmp[i];
                norm += fabs(b);
                if (i == 0) b0 = b;
            }
            reg = fmax(2.0 * (norm - 2.0 * fabs(b0)) / FM_K, 0.0);
        }
        good = 1;
    }
    __syncthreads();
    for (int z = k; z < n * n; z += blockDim.x) {
        const int i = z / n, j = z %% n;
        double v = 0.0;
        if (i < FM_K && j < FM_K) v = h[hess_idx(min(i, j), max(i, j))] + reg;
        else if (i < FM_K && j == last) v = g[i];
        else if (j < FM_K && i == last) v = g[j];
        else if (q_side && ((i < FM_K && j == FM_K) || (j < FM_K && i == FM_K))) v = 1.0;
        tab[z] = v;
    }
    __syncthreads();
    if (k == 0 && q_side) {
        double sum = 0.0;
        for (int i = 0; i < FM_K; ++i) sum += x[i];
        tab[FM_K * n + last] = tab[last * n + FM_K] = 1.0 - sum;
    }
    for (int i = k; i < n; i += blockDim.x) diag[i] = tab[i * n + i];
    __syncthreads();
    for (int i = 0; i < FM_K + q_side; ++i) {
        if (k == 0) good = i < FM_K
            ? diag[i] > 0.0 && tab[i * n + i] >= diag[i] * 1e-12
            : tab[i * n + i] < 0.0;
        __syncthreads();
        if (!good) break;
        tile_sweep(tab, n, i, tmp, a, false);
        if (k == 0 && i < FM_K) swept[i] = 1;
        __syncthreads();
    }
    for (int it = 0; good && it < 1000; ++it) {
        tile_step(tab, n, x, swept, dlt, tmp, a, step, piv);
        if (k == 0) {
            undo = piv >= 0 && fabs(tab[piv * n + piv]) * diag[piv] > 1e-8;
            if (!undo) {
                piv = -1;
                for (int i = 0; i < FM_K; ++i) {
                    const double d = tab[i * n + last];
                    const bool viol = (d > 0.0 && x[i] + dlt[i] <= 1e-12)
                        || (d < 0.0 && x[i] + dlt[i] >= 1.0 - 1e-12);
                    if (!swept[i] && viol) { piv = i; break; }
                }
            }
        }
        __syncthreads();
        if (piv < 0) break;
        tile_sweep(tab, n, piv, tmp, a, undo);
        if (k == 0) swept[piv] = !undo;
        __syncthreads();
    }
    if (k == 0) {
        for (int i = 0; i < FM_K; ++i) o[i] = q_side ? x[i] + dlt[i]
            : fmin(fmax(x[i] + dlt[i], 1e-5), 1.0 - 1e-5);
        if (q_side) project_q(o);
#if !%(clip_q)d
        double w = 0.0;
        for (int i = 0; i < FM_K; ++i) w = fmax(w, fabs(o[i] - x[i]));
        const double scale = fmin(1.0, %(likelihood_trust_radius).17g / fmax(w, 1e-300));
        for (int i = 0; i < FM_K; ++i) o[i] = x[i] + scale * (o[i] - x[i]);
        if (q_side) project_q(o);
        else for (int i = 0; i < FM_K; ++i) o[i] = fmin(fmax(o[i], 1e-5), 1.0 - 1e-5);
#endif
    }
}
"""


_AUX_CUDA_SOURCE = r"""
// Return float32 posterior dosage for one likelihood triplet.
__device__ __forceinline__ float gl_dosagef(
        const float *gl, float h) {
    h = fminf(fmaxf(h, 1e-5f), 1.0f - 1e-5f);
    const float u = 1.0f - h;
    const float l0 = gl[0];
    const float l1 = gl[1];
    const float l2 = gl[2];
    const float w0 = l0 * u * u;
    const float w1 = 2.0f * l1 * h * u;
    const float w2 = l2 * h * h;
    return (w1 + 2.0f * w2) / fmaxf(w0 + w1 + w2, 1e-30f);
}

// Decode and center one packed genotype tile.
extern "C" __global__ void decode_centered_packed(
        const unsigned char *B, int M, int N, int L,
        const float *freq, float *X) {
    const long long size = (long long)M * N;
    for (long long index =
            (long long)blockIdx.x * blockDim.x + threadIdx.x;
            index < size;
            index += (long long)blockDim.x * gridDim.x) {
        const int m = (int)(index / N);
        const int n = (int)(index - (long long)m * N);
        const int code = (B[(long long)m * L + (n >> 2)] >> (2 * (n & 3))) & 3;
        const int geno = code == 0 ? 2 : (code == 2 ? 1 : (code == 3 ? 0 : 9));
        X[index] = geno == 9
            ? 0.0f
            : (float)geno - 2.0f * freq[m];
    }
}

// Center posterior dosages for randomized SVD.
extern "C" __global__ void center_likelihood(
        const float *gl, int M, int N, const float *freq,
        float *X) {
    const long long size = (long long)M * N;
    for (long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            z < size; z += (long long)blockDim.x * gridDim.x) {
        const int m = (int)(z / N);
        const float p = freq[m];
        const float *x = gl + 3 * z;
        X[z] = (x[0] == x[1] && x[1] == x[2]) ? 0.0f : gl_dosagef(x, p) - 2.0f * p;
    }
}

// Estimate pooled marker frequencies from likelihoods.
extern "C" __global__ void estimate_likelihood_freq(
        const float *gl, int M, int N, float *freq) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ double partial[128];
    __shared__ double p;
    __shared__ int done;
    __shared__ int observed;
    if (threadIdx.x == 0) {
        p = 0.3;
        done = 0;
        observed = 0;
    }
    __syncthreads();
    for (int it = 0; it < 20; ++it) {
        double total = 0.0;
        float chunk = 0.0f;
        int count = 0;
        int n_obs = 0;
        const float p32 = (float)p;
        for (int n = threadIdx.x; n < N; n += blockDim.x) {
            const float *x = gl + ((long long)m * N + n) * 3;
            const bool flat = (x[0] == x[1] && x[1] == x[2]);
            if (it == 0) n_obs += !flat;
            chunk += flat ? 0.0f : gl_dosagef(x, p32);
            if (++count == 16) {
                total += (double)chunk;
                chunk = 0.0f;
                count = 0;
            }
        }
        total += (double)chunk;
        if (it == 0) atomicAdd(&observed, n_obs);
        partial[threadIdx.x] = total;
        __syncthreads();
        for (int d = blockDim.x / 2; d > 0; d >>= 1) {
            if (threadIdx.x < d) partial[threadIdx.x] += partial[threadIdx.x + d];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const double next = observed
                ? fmin(fmax(partial[0] / (2.0 * observed), 1e-5), 1.0 - 1e-5) : -1.0;
            done = !observed || fabs(next - p) <= 1e-8;
            p = next;
        }
        __syncthreads();
        if (done) break;
    }
    if (threadIdx.x == 0) freq[m] = (float)p;
}

// Reduce a small row-major result without transferring its partial sums.
extern "C" __global__ void sum_rows(
        const double *x, int rows, int cols, double *out) {
    const int j = threadIdx.x;
    if (j >= cols) return;
    double z = 0.0;
    for (int i = 0; i < rows; ++i) z += x[i * cols + j];
    out[j] = z;
}

// Store new secants while accumulating the depth-three Gram system.
template <bool weighted>
__device__ void zal_products_impl(
        float *up, float *vp, long long jp,
        float *uq, float *vq, long long jq,
        int depth, int sel, double *out, const unsigned int *w, int K,
        const double *p, const double *p1, const double *p2,
        const double *q, const double *q1, const double *q2, int slot, int mixed) {
    __shared__ double partial[12 * 256];
    double acc[12] = {0.0};
    const long long total = jp + jq;
    for (long long col = blockIdx.x * blockDim.x + threadIdx.x;
            col < total; col += (long long)blockDim.x * gridDim.x) {
        const bool p_side = col < jp;
        float *u = p_side ? up : uq;
        float *v = p_side ? vp : vq;
        const long long width = p_side ? jp : jq;
        const long long j = p_side ? col : col - jp;
        if (slot >= 0) {
            const double *a = p_side ? p : q;
            const double *b = p_side ? p1 : q1;
            const double *c = p_side ? p2 : q2;
            const double x = b[j];
            const long long idx = (long long)slot * width + j;
            u[idx] = (float)(x - a[j]);
            v[idx] = (float)(c[j] - x);
        }
        const double ref = u[(long long)sel * width + j];
        for (int row = 0; row < depth; ++row) {
            const long long pos = (long long)row * width + j;
            double x = (double)u[pos];

            // Stabilize mixed proposals with residual secants.
            if (mixed) x += (double)(u[pos] - v[pos]);
            if (weighted && p_side) x *= (double)w[j / K];
            acc[depth * depth + row] -= x * ref;
            for (int k = 0; k < depth; ++k) {
                const long long idx = (long long)k * width + j;
                acc[row * depth + k] += x * (u[idx] - v[idx]);
            }
        }
    }
    const int stats = depth * depth + depth;
    for (int s = 0; s < stats; ++s) partial[s * 256 + threadIdx.x] = acc[s];
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            for (int s = 0; s < stats; ++s) {
                partial[s * 256 + threadIdx.x] += partial[s * 256 + threadIdx.x + step];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < stats; ++s) {
            out[(long long)blockIdx.x * stats + s] = partial[s * 256];
        }
    }
}

extern "C" __global__ void zal_products(
        float *up, float *vp, long long jp,
        float *uq, float *vq, long long jq,
        int depth, int sel, double *out,
        const double *p, const double *p1, const double *p2,
        const double *q, const double *q1, const double *q2, int slot, int mixed) {
    zal_products_impl<false>(
        up, vp, jp, uq, vq, jq, depth, sel, out, nullptr, 0,
        p, p1, p2, q, q1, q2, slot, mixed);
}

extern "C" __global__ void zal_products_w(
        float *up, float *vp, long long jp,
        float *uq, float *vq, long long jq,
        int depth, int sel, double *out, const unsigned int *w, int K,
        const double *p, const double *p1, const double *p2,
        const double *q, const double *q1, const double *q2, int slot, int mixed) {
    zal_products_impl<true>(
        up, vp, jp, uq, vq, jq, depth, sel, out, w, K,
        p, p1, p2, q, q1, q2, slot, mixed);
}

// Correct and clamp one flattened P proposal.
extern "C" __global__ void zal_correct_p(
        double *x, const float *v, const float *a,
        long long size, int depth) {
    for (long long j = blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        float d = 0.0f;
        for (int i = 0; i < depth; ++i) d += a[i] * v[(long long)i * size + j];
        const double y = x[j] - (double)d;
        x[j] = fmax(1e-5, fmin(y, 1.0 - 1e-5));
    }
}

// Correct and normalize one Q proposal row per warp.
extern "C" __global__ void zal_correct_q(
        double *x, const float *v, const float *a,
        int rows, int K, int depth) {
    const int row = blockIdx.x;
    const int k = threadIdx.x;
    if (row >= rows) return;
    const long long size = (long long)rows * K;
    const long long j = (long long)row * K + k;
    double y = 0.0;
    if (k < K) {
        float d = 0.0f;
        for (int i = 0; i < depth; ++i) d += a[i] * v[(long long)i * size + j];
        y = fmin(fmax(x[j] - (double)d, 1e-5), 1.0 - 1e-5);
    }
    double total = y;
    for (int step = 16; step > 0; step >>= 1) {
        total += __shfl_down_sync(0xffffffff, total, step);
    }
    total = __shfl_sync(0xffffffff, total, 0);
    if (k < K) x[j] = total > 0.0 ? y / total : 1.0 / K;
}

// Reduce the two scalar-QN products into one pair per block.
extern "C" __global__ void qn_products(
        const double *x, const double *x1, const double *x2,
        long long size, double *out) {
    __shared__ double sum1[256];
    __shared__ double sum2[256];
    double a = 0.0;
    double b = 0.0;
    for (long long j = blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        const double u = x1[j] - x[j];
        const double v = x2[j] - x1[j] - u;
        a += u * u;
        b += u * v;
    }
    sum1[threadIdx.x] = a;
    sum2[threadIdx.x] = b;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            sum1[threadIdx.x] += sum1[threadIdx.x + step];
            sum2[threadIdx.x] += sum2[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = sum1[0];
        out[2 * blockIdx.x + 1] = sum2[0];
    }
}

// Solve each scalar QN coefficient in the reduction's original row order.
extern "C" __global__ void qn_coefficients(
        const double *red, int np, int nq, double *out) {
    const int j = threadIdx.x;
    if (j >= 2) return;
    const int beg = j == 0 ? 0 : np;
    const int end = j == 0 ? np : np + nq;
    double a = 0.0;
    double b = 0.0;
    for (int i = beg; i < end; ++i) {
        a += red[2 * i];
        b += red[2 * i + 1];
    }
    const double c = b == 0.0 ? 1.0 : -a / b;
    out[j] = isfinite(c) ? fmin(fmax(c, 1.0), 100.0) : 1.0;
}

// Extrapolate and clamp one flattened P proposal.
extern "C" __global__ void qn_update_p(
        double *out, const double *x1, const double *x2,
        long long size, const double *coef) {
    const double c = coef[0];
    for (long long j = blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        const double y = (1.0 - c) * x1[j] + c * x2[j];
        out[j] = fmax(1e-5, fmin(y, 1.0 - 1e-5));
    }
}

// Blend two flattened parameter proposals.
extern "C" __global__ void blend(
        double *out, const double *a, const double *b,
        long long size, double c) {
    const double d = 1.0 - c;
    for (long long j = blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        out[j] = d * a[j] + c * b[j];
    }
}

// Extrapolate, clamp, and normalize one Q proposal row per warp.
extern "C" __global__ void qn_update_q(
        double *out, const double *x1, const double *x2,
        int rows, int K, const double *coef) {
    const double c = coef[0];
    const int row = blockIdx.x;
    const int k = threadIdx.x;
    if (row >= rows) return;
    const long long j = (long long)row * K + k;
    double y = 0.0;
    if (k < K) {
        y = (1.0 - c) * x1[j] + c * x2[j];
        y = fmax(1e-5, fmin(y, 1.0 - 1e-5));
    }
    double total = y;
    for (int step = 16; step > 0; step >>= 1) {
        total += __shfl_down_sync(0xffffffff, total, step);
    }
    total = __shfl_sync(0xffffffff, total, 0);
    if (k < K) out[j] = total > 0.0 ? y / total : 1.0 / K;
}

// Normalize a wide ancestry row using strided warp components.
__device__ void normalize_q_wide(double *x, int K, double total) {
    for (int step = 16; step > 0; step >>= 1) {
        total += __shfl_down_sync(0xffffffff, total, step);
    }
    total = __shfl_sync(0xffffffff, total, 0);
    for (int k = threadIdx.x; k < K; k += 32) {
        x[k] = total > 0.0 ? x[k] / total : 1.0 / K;
    }
}

// Correct all components of a wide ZAL proposal.
extern "C" __global__ void zal_correct_q_wide(
        double *x, const float *v, const float *a,
        int rows, int K, int depth) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const long long size = (long long)rows * K;
    double total = 0.0;
    for (int k = threadIdx.x; k < K; k += 32) {
        const long long j = (long long)row * K + k;
        float d = 0.0f;
        for (int i = 0; i < depth; ++i) d += a[i] * v[(long long)i * size + j];
        x[j] = fmin(fmax(x[j] - (double)d, 1e-5), 1.0 - 1e-5);
        total += x[j];
    }
    normalize_q_wide(x + (long long)row * K, K, total);
}

// Extrapolate all components of a wide scalar-QN proposal.
extern "C" __global__ void qn_update_q_wide(
        double *out, const double *x1, const double *x2,
        int rows, int K, const double *coef) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const double c = coef[0];
    double total = 0.0;
    for (int k = threadIdx.x; k < K; k += 32) {
        const long long j = (long long)row * K + k;
        out[j] = fmin(fmax((1.0 - c) * x1[j] + c * x2[j], 1e-5), 1.0 - 1e-5);
        total += out[j];
    }
    normalize_q_wide(out + (long long)row * K, K, total);
}

// Restore compact supervised Q rows.
extern "C" __global__ void super_q(
        double *q, const long long *idx, const unsigned char *label,
        long long rows, int K) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            i < rows; i += (long long)blockDim.x * gridDim.x) {
        double total = 0.0;
        const long long row = idx[i];
        const int fixed = (int)label[i] - 1;
        for (int k = 0; k < K; ++k) {
            const double x = k == fixed ? 1.0 - 1e-5 : 1e-5;
            q[row * K + k] = x;
            total += x;
        }
        for (int k = 0; k < K; ++k) q[row * K + k] /= total;
    }
}
"""

_AUX_KERNELS = {}
_CUDA_MODULES = {}
_CUDA_SCOPE = ContextVar("fastmixture2_cuda", default=None)


_LIKELIHOOD_CUDA_SOURCE = r"""
#define FM_K %(components)d
#define FM_BLOCK %(block_size)d
#if FM_K > 16
#define FM_GL_INDEX(k) (k)
#else
#define FM_GL_INDEX(k) ((k) * FM_BLOCK)
#endif

#ifndef FM_GL_FLAT_HELPER
#define FM_GL_FLAT_HELPER
__device__ __forceinline__ bool gl_flat_triplet(float l0, float l1, float l2) {
    return l0 == l1 && l1 == l2;
}
__device__ __forceinline__ bool gl_flat(const float *gl) {
    return gl_flat_triplet(gl[0], gl[1], gl[2]);
}
#endif

// Clamp one float64 likelihood probability.
__device__ __forceinline__ double gl_clamp(double x) {
    return fmin(fmax(x, 1e-5), 1.0 - 1e-5);
}

// Return posterior float64 EM weights at one probability.
__device__ __forceinline__ void gl_ratios(
        const float *gl, double h, double &a, double &b) {
    a = b = 0.0;
    if (signbit(gl[0]) || gl_flat(gl)) return;
    const double u = 1.0 - h;
    const double l0 = (double)gl[0], l1 = (double)gl[1], l2 = (double)gl[2];
    const double w1 = 2.0 * l1 * h * u, w2 = l2 * h * h;
    const double den = l0 * u * u + w1 + w2;
    if (den < 1e-300) {
        const double d = (w1 + 2.0 * w2) / 1e-300;
        a = d / h;
        b = (2.0 - d) / u;
        return;
    }
    const double inv = 2.0 / den;
    a = (l1 * u + l2 * h) * inv;
    b = (l0 * u + l1 * h) * inv;
}

// Form posterior EM weights for one informative triplet.
__device__ __forceinline__ void gl_weights(
        const float *gl, const double *p, const double *q, double &a, double &b) {
    a = b = 0.0;
    if (signbit(gl[0]) || gl_flat(gl)) return;
    double h = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
    gl_ratios(gl, gl_clamp(h), a, b);
}

// Skip parameter products for exactly uniform likelihoods.
__device__ __forceinline__ double gl_value(
        float l0f, float l1f, float l2f, const double *p, const double *q) {
    if (gl_flat_triplet(l0f, l1f, l2f)) return (double)l0f;
    double h = 0.0;
    int k = 0;

    // Keep four ordered terms in each high-K loop.
    #pragma unroll
    for (; k + 4 <= FM_K; k += 4) {
        h += p[k] * q[k];
        h += p[k + 1] * q[k + 1];
        h += p[k + 2] * q[k + 2];
        h += p[k + 3] * q[k + 3];
    }
    for (; k < FM_K; ++k) h += p[k] * q[k];
    h = gl_clamp(h);
    const double u = 1.0 - h;
    const double l0 = (double)l0f;
    const double l1 = (double)l1f;
    const double l2 = (double)l2f;
    const double den = l0 * u * u + 2.0 * l1 * h * u + l2 * h * h;
    return fmax(den, 1e-300);
}

// Reduce exact EM statistics in float64.
__device__ __forceinline__ void gl_reduce(
        double *shared, const double *val, int count) {
#if FM_K > 16
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = FM_BLOCK / 32;
    for (int k = 0; k < count; ++k) {
        double v = val[k];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
        if (lane == 0) shared[k * warps + warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        for (int k = 0; k < count; ++k) {
            double v = lane < warps ? shared[k * warps + lane] : 0.0;
            for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0) shared[k] = v;
        }
    }
    __syncthreads();
#else
    for (int k = 0; k < count; ++k) {
        shared[k * FM_BLOCK + threadIdx.x] = val[k];
    }
    __syncthreads();
    for (int d = FM_BLOCK / 2; d > 0; d >>= 1) {
        if (threadIdx.x < d) {
            for (int k = 0; k < count; ++k) {
                shared[k * FM_BLOCK + threadIdx.x] +=
                    shared[k * FM_BLOCK + threadIdx.x + d];
            }
        }
        __syncthreads();
    }
#endif
}

// Form exact EM weights from packed genotypes or likelihoods.
template <bool likelihood>
__device__ __forceinline__ bool em_weights(
        const void *data, int L, int m, int n,
        const double *p, const double *q, double &a, double &b) {
    if constexpr (likelihood) {
        const float *gl = (const float *)data + ((long long)m * L + n) * 3;
        if (signbit(gl[0]) || gl_flat(gl)) return false;
        gl_weights(gl, p, q, a, b);
    } else {
        const unsigned char *row = (const unsigned char *)data + (long long)m * L;
        const int code = (row[n >> 2] >> (2 * (n & 3))) & 3;
        if (code == 1) return false;
        const double d = code == 0 ? 2.0 : code == 2 ? 1.0 : 0.0;
        double h = 0.0;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
        const double inv = 1.0 / (h * (1.0 - h));
        a = d * (1.0 - h) * inv;
        b = (2.0 - d) * h * inv;
    }
    return true;
}

// Update P from exact EM statistics.
template <bool likelihood>
__device__ __forceinline__ void em_p(
        const void *data, int M, int N, int L, const double *P,
        const double *Q, double *P_out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    double stat[2 * FM_K] = {0.0};
    const double *p = P + (long long)m * FM_K;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const double *q = Q + (long long)n * FM_K;
        double a, b;
        if (!em_weights<likelihood>(data, L, m, n, p, q, a, b)) continue;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            stat[k] += q[k] * a;
            stat[FM_K + k] += q[k] * b;
        }
    }
    extern __shared__ double sh_gl64[];
    gl_reduce(sh_gl64, stat, 2 * FM_K);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            const double x = p[k];
            const double a = sh_gl64[FM_GL_INDEX(k)];
            const double b = sh_gl64[FM_GL_INDEX(FM_K + k)];
            const double den = x * (a - b) + b;
            P_out[(long long)m * FM_K + k] =
                den > 0.0 ? gl_clamp(x * a / den) : x;
        }
    }
}

// Normalize exact Q statistics with the shared bounds.
__device__ __forceinline__ void em_normalize(
        const double *q, const double *stat, int stride, double *out) {
    double sum = 0.0;
    double raw = 0.0;
    double x[FM_K];
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        x[k] = q[k] * stat[k * stride];
        raw += x[k];
    }
    if (raw > 0.0) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            x[k] = gl_clamp(x[k] / raw);
            sum += x[k];
        }
    }
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) out[k] = raw > 0.0 ? x[k] / sum : q[k];
}

// Update Q from exact EM statistics.
template <bool likelihood>
__device__ __forceinline__ void em_q(
        const void *data, int M, int N, int L, const double *P,
        const double *Q, double *Q_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double stat[FM_K] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        double a, b;
        if (!em_weights<likelihood>(data, L, m, n, p, q, a, b)) continue;
        const double c = a - b;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) stat[k] += p[k] * c + b;
    }
    extern __shared__ double sh_gl64[];
    gl_reduce(sh_gl64, stat, FM_K);
    if (threadIdx.x == 0) {
        em_normalize(q, sh_gl64, FM_GL_INDEX(1), Q_out + (long long)n * FM_K);
    }
}

extern "C" __global__ void update_p_likelihood(
        const float *G, int M, int N, const double *P,
        const double *Q, double *out) {
    em_p<true>(G, M, N, N, P, Q, out);
}

extern "C" __global__ void update_p_packed_em(
        const unsigned char *G, int M, int N, int L, const double *P,
        const double *Q, double *out) {
    em_p<false>(G, M, N, L, P, Q, out);
}

extern "C" __global__ void update_q_likelihood(
        const float *G, int M, int N, const double *P,
        const double *Q, double *out) {
    em_q<true>(G, M, N, N, P, Q, out);
}

extern "C" __global__ void update_q_packed_em(
        const unsigned char *G, int M, int N, int L, const double *P,
        const double *Q, double *out) {
    em_q<false>(G, M, N, L, P, Q, out);
}

// Accumulate exact streamed Q statistics for either input format.
template <bool likelihood>
__device__ __forceinline__ void em_accumulate_q(
        const void *data, int M, int N, int L, const double *P,
        const double *Q, double *out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double stat[FM_K] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        double a, b;
        if (!em_weights<likelihood>(data, L, m, n, p, q, a, b)) continue;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) stat[k] += p[k] * (a - b) + b;
    }
    extern __shared__ double sh_gl64[];
    gl_reduce(sh_gl64, stat, FM_K);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            out[(long long)n * FM_K + k] += sh_gl64[FM_GL_INDEX(k)];
        }
    }
}

extern "C" __global__ void accumulate_q_likelihood(
        const float *G, int M, int N, const double *P,
        const double *Q, double *out) {
    em_accumulate_q<true>(G, M, N, N, P, Q, out);
}

extern "C" __global__ void accumulate_q_packed_em(
        const unsigned char *G, int M, int N, int L, const double *P,
        const double *Q, double *out) {
    em_accumulate_q<false>(G, M, N, L, P, Q, out);
}

// Normalize accumulated exact EM statistics.
extern "C" __global__ void solve_q_em(
        int N, const double *Q, const double *stat, double *Q_out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const long long z = (long long)n * FM_K;
    em_normalize(Q + z, stat + z, 1, Q_out + z);
}

// Form bounded float64 EM ratio tiles for either input type.
extern "C" __global__ void em_tile_weights(
        const void *G, int L, int m0, int n0, int M, int N,
        double *a, double *b) {
    const long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= (long long)M * N) return;
    const int m = z / N, n = n0 + z %% N;
#if %(likelihood)d
    const float *gl = (const float *)G + ((long long)(m0 + m) * L + n) * 3;
    gl_ratios(gl, gl_clamp(a[z]), a[z], b[z]);
#else
    const int d = decode_geno((const unsigned char *)G + (long long)(m0 + m) * L, n);
    if (d == 9) {
        a[z] = b[z] = 0.0;
    } else {
        const double h = a[z];
        const double inv = 1.0 / (h * (1.0 - h));
        a[z] = d * (1.0 - h) * inv;
        b[z] = (2.0 - d) * h * inv;
    }
#endif
}

// Finish ancestral frequencies from float64 EM sums.
extern "C" __global__ void em_tile_p(
        int M, const double *P, const double *a, const double *b, double *out) {
    const long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= (long long)M * FM_K) return;
    const double x = P[z];
    const double den = x * (a[z] - b[z]) + b[z];
    out[z] = den > 0.0 ? gl_clamp(x * a[z] / den) : x;
}

// Evaluate exact genotype-likelihood log-likelihood rows.
extern "C" __global__ void likelihood_loglike(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const double *p = P + (long long)m * FM_K;
    double val = 0.0, prod = 1.0;
    int count = 0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const double *q = Q + (long long)n * FM_K;
        const float *x = gl + ((long long)m * N + n) * 3;
        if (signbit(x[0])) continue;
        const double v = gl_value(x[0], x[1], x[2], p, q);
        if (v < 1e-35) {
            // Keep tiny terms outside the bounded product.
            val += log(v);
            continue;
        }
        prod *= v;
        if (++count == 8) {
            val += log(prod);
            prod = 1.0;
            count = 0;
        }
    }
    if (count) val += log(prod);
    for (int d = 16; d > 0; d >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, d);
    }
    extern __shared__ double sh_like[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sh_like[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = lane < FM_BLOCK / 32 ? sh_like[lane] : 0.0;
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, d);
        }
        if (lane == 0) out[m] = val;
    }
}

// Count informative training entries.
extern "C" __global__ void count_likelihood_samples(
        const float *gl, int M, int N, double *out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double count = 0.0;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const float *x = gl + ((long long)m * N + n) * 3;
        if (!signbit(x[0]) && !gl_flat(x)) count += 2.0;
    }
    extern __shared__ double sh_info[];
    sh_info[threadIdx.x] = count;
    __syncthreads();
    for (int d = FM_BLOCK / 2; d > 0; d >>= 1) {
        if (threadIdx.x < d) sh_info[threadIdx.x] += sh_info[threadIdx.x + d];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[n] += sh_info[0];
}

// Evaluate held-out likelihood negative log likelihood rows.
extern "C" __global__ void deviance_fold_likelihood(
        const float *gl, int M, int N,
        const double *P, const double *Q, double *out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const double *p = P + (long long)m * FM_K;
    double dev = 0.0;
    double count = 0.0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const float *x = gl + ((long long)m * N + n) * 3;
        if (signbit(x[0])) {
            const float l0f = fabsf(x[0]);
            const float l1f = fabsf(x[1]);
            if (gl_flat_triplet(l0f, l1f, x[2])) continue;
            const double *q = Q + (long long)n * FM_K;
            dev -= log(gl_value(l0f, l1f, x[2], p, q));
            count += 1.0;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        dev += __shfl_down_sync(0xffffffff, dev, d);
        count += __shfl_down_sync(0xffffffff, count, d);
    }
    extern __shared__ double sh_fold[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = FM_BLOCK / 32;
    if (lane == 0) {
        sh_fold[warp] = dev;
        sh_fold[warps + warp] = count;
    }
    __syncthreads();
    if (warp == 0) {
        dev = lane < warps ? sh_fold[lane] : 0.0;
        count = lane < warps ? sh_fold[warps + lane] : 0.0;
        for (int d = 16; d > 0; d >>= 1) {
            dev += __shfl_down_sync(0xffffffff, dev, d);
            count += __shfl_down_sync(0xffffffff, count, d);
        }
        if (lane == 0) {
            out[2 * m] = dev;
            out[2 * m + 1] = count;
        }
    }
}

"""


### Accumulate the device ZAL Gram system
def _zalProducts(cp, up, vp, uq, vq, j, w=None, K=0, new=None, mixed=False):
    n = up.shape[0]
    nt = 256
    total = up.shape[1] + uq.shape[1]
    nb = min(256, (total + nt - 1) // nt)
    cols = n * n + n
    out = cp.empty((nb + 1, cols), dtype=cp.float64)
    kern = _auxKernels(cp)
    args = (
        up,
        vp,
        cp.int64(up.shape[1]),
        uq,
        vq,
        cp.int64(uq.shape[1]),
        cp.int32(n),
        cp.int32(j),
        out,
    )
    if w is not None:
        args += (w, cp.int32(K))
    args += (cp.uint64(0),) * 6 + (cp.int32(-1),) if new is None else (*new, cp.int32(j))
    args += (cp.int32(mixed),)
    kern["zal_products" if w is None else "zal_products_w"]((nb,), (nt,), args)
    res = out[-1]
    kern["sum_rows"]((1,), (32,), (out, cp.int32(nb), cp.int32(cols), res))
    res = res.get()
    return res[: n * n].reshape(n, n), res[n * n :]


### Apply and project the device ZAL correction
def _zalCorrect(cp, X, V, a, nrm=False):
    x = X.reshape(-1)
    if x.size == 0:
        return
    V = V.reshape(V.shape[0], -1)
    kern = _auxKernels(cp)
    if nrm:
        kern["zal_correct_q_wide" if X.shape[1] > 32 else "zal_correct_q"](
            (X.shape[0],),
            (32,),
            (x, V, a, cp.int32(X.shape[0]), cp.int32(X.shape[1]), cp.int32(V.shape[0])),
        )
        return
    nt = 256
    nb = min(65_535, (x.size + nt - 1) // nt)
    kern["zal_correct_p"]((nb,), (nt,), (x, V, a, cp.int64(x.size), cp.int32(V.shape[0])))


### Form one device ZAL proposal
def _zalExtrapolate(cp, p, q, p1, p2, q1, q2, S, w=None, base=None, mixed=False):
    i = S["i"]
    S["i"] = (i + 1) % S["d"]
    S["n"] = min(S["n"] + 1, S["d"])

    n = S["n"]
    up = S["up"][:n].reshape(n, -1)
    vp = S["vp"][:n].reshape(n, -1)
    uq = S["uq"][:n].reshape(n, -1)
    vq = S["vq"][:n].reshape(n, -1)
    A, b = _zalProducts(
        cp, up, vp, uq, vq, min(i, n - 1), w, q.shape[1], (p, p1, p2, q, q1, q2), mixed
    )
    a = _zalSolve(A, b)
    if a is None:
        zalRestart(S)
        return False

    a = cp.asarray(a)
    if base is not None:
        # Retain the first map only when extrapolation will overwrite it
        p0, q0 = base
        if p0 is not None:
            cp.copyto(p0, p1)
        cp.copyto(q0, q1)
    _zalCorrect(cp, p1, S["vp"][:n], a)
    _zalCorrect(cp, q1, S["vq"][:n], a, nrm=True)
    return True


### Import CuPy and validate one CUDA device
def _loadCupy():
    try:
        import cupy as cp
    except ImportError as err:
        raise ValueError("--gpu requires CuPy built for the installed CUDA toolkit") from err
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise ValueError("--gpu did not find a CUDA-capable device")
    except ValueError:
        raise
    except Exception as err:
        raise ValueError(f"CuPy could not initialize CUDA: {err}") from err
    return cp


### Reuse bounded host buffers and workers within one analysis
def _cudaScope(cp, stack, n):
    state = {}
    token = _CUDA_SCOPE.set(state)
    stack.callback(_closeCudaScope, cp, state, token)
    if n > 1:
        state["pool"] = stack.enter_context(ThreadPoolExecutor(max_workers=n - 1))


### Drop retained buffers after workers have stopped
def _closeCudaScope(cp, state, token):
    _releaseCuda(cp)
    _CUDA_SCOPE.reset(token)
    state.clear()
    _releaseCuda(cp, sync=False)


### Retain at most one input buffer pair within the tile limit
def _pinnedPair(cp, size):
    state = _CUDA_SCOPE.get()
    if state is None or size > defaults.GPU_TILE_BYTES:
        return cp.cuda.alloc_pinned_memory(size), cp.cuda.alloc_pinned_memory(size)
    pin = state.get("pin")
    if pin is None or pin[0] < size:
        state.pop("pin", None)
        pin = None
        cp.get_default_pinned_memory_pool().free_all_blocks()
        pin = size, (cp.cuda.alloc_pinned_memory(size), cp.cuda.alloc_pinned_memory(size))
        state["pin"] = pin
    return pin[1]


### Release unused CUDA allocations while preserving live scoped buffers
def _releaseCuda(cp, sync=True):
    if sync:
        try:
            cp.cuda.runtime.deviceSynchronize()
        except Exception:
            pass
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


### Release mixed-only buffers before permanent float64 refinement
def _releaseMixed(D):
    freed = False
    W = D.get("blas")
    if W is not None and "p" in W:
        for key in ("p", "q", "w", "z", "t", "weights", "outer", "add", "solve_p"):
            W.pop(key, None)
        freed = True
    W = D.get("tiled")
    if W is not None and "p32" in W:
        if D["mode"] == "streamed" and D["K"] <= 16:
            D.pop("tiled")
        else:
            for key in (
                "s32",
                "w32",
                "z32",
                "t32",
                "p32",
                "q32",
                "weights32",
                "outer32",
                "add",
                "cast_outer",
                "prod",
            ):
                W.pop(key, None)
        freed = True
    if freed:
        del W
        _releaseCuda(D["cp"], sync=False)


### Validate optimizer arrays before CUDA kernel launches
def _validateInputs(G, P, Q, q_nrm, y, gl=False, fixed=False):
    kernels.validateOptimizerState(G, P, Q, q_nrm, y, fixed=fixed, likelihood=gl, label="CUDA")


### Select the CUDA block and shared-memory layout
def _kernelConfiguration(K):
    if K > 16:
        return (128, 0, 128 * 8)
    stats = K + K * (K + 1) // 2
    n_max = max(1, (48 << 10) // (stats * 8))
    block = min(128, 1 << (n_max.bit_length() - 1))
    warp = K == 8 or K >= 10
    shared = stats * ((block // 32) if warp else block) * 8
    return (block, shared, block * 8)


### Format CUDA constants and bound high-K unrolling
def _kernelSource(src, K, block, gl):
    if K > 16:
        src = "\n".join(
            "#pragma unroll 1\n" + line if line.lstrip().startswith("for (") else line
            for line in src.splitlines()
            if "#pragma unroll" not in line
        )
    return src % {
        "components": K,
        "likelihood": int(gl),
        "clip_q": int(not gl),
        "block_size": block,
        "likelihood_trust_radius": defaults.LIKELIHOOD_TRUST_RADIUS,
    }


### Compile specialized kernels and optional fusion kernels
def _compileKernels(cp, K, block, names, gl=False, opt=False, aux=False):
    names = tuple(names)
    dev = cp.cuda.Device().id
    tiled = (not gl or opt) and (K > 16 or any(name.startswith("tile_") for name in names))
    key = (id(cp), dev, K, block, bool(gl), bool(opt), defaults.LIKELIHOOD_TRUST_RADIUS)
    ts = perf_counter()
    try:
        cached = _CUDA_MODULES.get((*key, tiled))
        if cached is None and not tiled:
            cached = _CUDA_MODULES.get((*key, True))
        mod = cached[1] if cached is not None and cached[0] is cp else None
        if mod is None:
            src = _CUDA_SOURCE + _LIKELIHOOD_CUDA_SOURCE
            if gl and not opt:
                src = _LIKELIHOOD_CUDA_SOURCE
            if tiled:
                src += _TILED_CUDA_SOURCE
            src = _kernelSource(src, K, block, gl)

            # Reuse each K-specialized module across CV folds and optimizer phases
            mod = cp.RawModule(code=src, options=("--std=c++17",))
            _CUDA_MODULES[(*key, tiled)] = (cp, mod)
        kern = {name: mod.get_function(name) for name in names}
    except Exception as err:
        raise ValueError(f"CuPy could not compile the fastmixture2 CUDA kernels: {err}") from err
    if aux:
        _auxKernels(cp)
    return kern, perf_counter() - ts


### Compile the layout-independent fusion kernels once per device
def _auxKernels(cp):
    dev = cp.cuda.Device().id
    key = (id(cp), dev)
    cached = _AUX_KERNELS.get(key)
    kern = cached[1] if cached is not None and cached[0] is cp else None
    if kern is None:
        names = (
            "decode_centered_packed",
            "center_likelihood",
            "estimate_likelihood_freq",
            "sum_rows",
            "zal_products",
            "zal_products_w",
            "zal_correct_p",
            "zal_correct_q",
            "zal_correct_q_wide",
            "qn_products",
            "qn_coefficients",
            "qn_update_p",
            "blend",
            "qn_update_q",
            "qn_update_q_wide",
            "super_q",
        )
        try:
            mod = cp.RawModule(
                code=_AUX_CUDA_SOURCE, options=("--std=c++17",), name_expressions=names
            )
            kern = {name: mod.get_function(name) for name in names}
        except Exception as err:
            raise ValueError(f"CuPy could not compile the fusion kernels: {err}") from err
        _AUX_KERNELS[key] = (cp, kern)
    return kern


### Load input directly into device storage
def _deviceData(cp, X):
    shape, dt, _ = plink.layout(X)
    out = cp.empty(shape, dtype=dt)
    _setDevice(out, X)
    return out


### Copy ordered host rows directly into device storage
def _setDevice(out, X, b=0):
    if not isinstance(X, dict):
        out.set(X[b : b + out.shape[0]])
        return
    chunk = max(1, defaults.GPU_TILE_BYTES // X["shape"][1])
    for i, x in plink.blocks(X, b, b + out.shape[0]):
        for j in range(0, len(x), chunk):
            e = min(j + chunk, len(x))
            out[i + j : i + e].set(x[j:e])


### Allocate one packed or likelihood SVD tile state
def _svdTiles(cp, np, G, f, K, max_bytes):
    gl = G.get("likelihoods", False)
    X = G["data"]
    shape, _, _ = plink.layout(X)
    M, N = shape[0], G["samples"]
    width = 16 * N if gl else 4 * N
    chunk = max(1, min(M, defaults.SVD_CHUNK_MARKERS, max_bytes // width))
    block, _, _ = _kernelConfiguration(K)
    kern = _auxKernels(cp)
    L = shape[1]
    shape = (chunk, *shape[1:])
    return {
        "np": np,
        "gl": gl,
        "G": X,
        "mapped": G.get("mapped", False),
        "M": M,
        "N": N,
        "L": L,
        "chunk": chunk,
        "block": block,
        "center": kern["center_likelihood"] if gl else kern["decode_centered_packed"],
        "estimate": kern.get("estimate_likelihood_freq"),
        "B": cp.empty(shape, dtype=cp.float32 if gl else cp.uint8),
        "f": cp.empty(chunk, dtype=cp.float32),
        "X": cp.empty((chunk, N), dtype=cp.float32),
        "f_host": f,
    }


### Estimate pooled likelihood frequencies on the device
def _svdFrequencies(T):
    np = T["np"]
    f = np.empty(T["M"], dtype=np.float32)
    for b in range(0, T["M"], T["chunk"]):
        e = min(b + T["chunk"], T["M"])
        m = e - b
        B = T["B"][:m]
        _setDevice(B, T["G"], b)
        x = T["f"][:m]
        T["estimate"]((m,), (T["block"],), (B, np.int32(m), np.int32(T["N"]), x))
        x.get(out=f[b:e])
    T["f_host"] = f
    return f


### Upload one sequential or selected SVD tile
def _svdCopy(T, B, f, b, e, s):
    np = T["np"]
    idx = slice(b, e) if s is None else s[b:e]
    if s is None:
        _setDevice(B, T["G"], b)
    else:
        B.set(np.ascontiguousarray(plink.takeRows(T["G"], idx)))
    f.set(np.ascontiguousarray(T["f_host"][idx], dtype=np.float32))


### Yield sequential or selected centered SVD tiles
def _svdRows(T, s=None, A=None):
    np = T["np"]
    if T["f_host"] is None:
        raise ValueError("Likelihood frequencies must be estimated first")
    M = T["M"] if s is None else s.shape[0]
    for b in range(0, M, T["chunk"]):
        e = min(b + T["chunk"], M)
        if A is not None and not isinstance(A, tuple):
            yield b, e, A[b:e]
            continue
        m = e - b
        if isinstance(A, tuple):
            B, f = A[0][b:e], A[1][b:e]
        else:
            B, f = T["B"][:m], T["f"][:m]
            _svdCopy(T, B, f, b, e, s)
        X = T["X"][:m]
        nt = 256
        cap = 65_535 if T["gl"] else 2_147_483_647
        nb = min(cap, (m * T["N"] + nt - 1) // nt)
        if T["gl"]:
            args = (B, np.int32(m), np.int32(T["N"]), f, X)
        else:
            args = (B, np.int32(m), np.int32(T["N"]), np.int32(T["L"]), f, X)
        T["center"]((nb,), (nt,), args)
        yield b, e, X


### Compute a thin device SVD through its Gram matrix
def _eigSVD(cp, X, K=None):
    v, V = cp.linalg.eigh(X.T @ X)
    n = v.shape[0] if K is None else K
    if n < 1 or n > v.shape[0]:
        raise ValueError("Initialization SVD rank exceeds its matrix dimensions")
    s = cp.arange(v.shape[0] - 1, v.shape[0] - n - 1, -1)
    S = cp.sqrt(cp.maximum(v[s], 0.0))
    tole = cp.finfo(S.dtype).eps * max(X.shape) * S[0]
    bad = S[-1] <= tole
    if bool(bad):
        # Retry the source SVD when the Gram matrix loses rank
        U, S, V = cp.linalg.svd(X, full_matrices=False)
        n = S.shape[0] if K is None else K
        bad = S[n - 1] <= cp.finfo(S.dtype).eps * max(X.shape) * S[0]
        if K is not None and bool(bad):
            raise ValueError("Initialization matrix is rank deficient for the selected K")
        return (
            cp.ascontiguousarray(U[:, :n]),
            cp.ascontiguousarray(S[:n]),
            cp.ascontiguousarray(V[:n].T),
        )
    V = V[:, s]
    U = X @ (V * (1.0 / S))
    return cp.ascontiguousarray(U), cp.ascontiguousarray(S), cp.ascontiguousarray(V)


### Compute tiled randomized SVD with cuBLAS
def _randomSVD(cp, np, tiles, s, K, power, rng, progress=None):
    M = tiles["M"] if s is None else s.shape[0]
    W = defaults.svdWidth(M, tiles["N"], K)
    R = cp.asarray(rng.standard_normal(size=(M, W), dtype=np.float32))
    A = cp.zeros((tiles["N"], W), dtype=cp.float32)
    T = cp.empty_like(A)
    B = None
    size = 4 * M * tiles["N"]
    work = sum(tiles[x].nbytes for x in ("B", "X", "f"))
    free, total = cp.cuda.runtime.memGetInfo()
    reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)

    # Reuse centered tiles when the selected matrix fits the workspace
    if size + work <= defaults.GPU_SVD_WORKSPACE_BYTES and size <= free - reserve:
        try:
            B = cp.empty((M, tiles["N"]), dtype=cp.float32)
        except cp.cuda.memory.OutOfMemoryError:
            pass
        if B is not None:
            for b, e, X in _svdRows(tiles, s):
                B[b:e] = X

    # Cache selected packed rows when their centered matrix does not fit
    size = M * (tiles["L"] + 4)
    if (
        B is None
        and not tiles["gl"]
        and size + work <= defaults.GPU_SVD_WORKSPACE_BYTES
        and size <= free - reserve
    ):
        try:
            B = (cp.empty((M, tiles["L"]), dtype=cp.uint8), cp.empty(M, dtype=cp.float32))
        except cp.cuda.memory.OutOfMemoryError:
            B = None
        if B is not None:
            for b in range(0, M, tiles["chunk"]):
                e = min(b + tiles["chunk"], M)
                _svdCopy(tiles, B[0][b:e], B[1][b:e], b, e, s)

    if progress is not None:
        progress("SVD range")
    for b, e, X in _svdRows(tiles, s, B):
        cp.matmul(X.T, R[b:e], out=T)
        A += T
    V, _, _ = _eigSVD(cp, A)
    A.fill(0.0)
    shift = 0.0

    if progress is not None and power:
        progress("SVD passes", 0, power)
    for it in range(power):
        for b, e, X in _svdRows(tiles, s, B):
            C = R[b:e]
            cp.matmul(X, V, out=C)
            cp.matmul(X.T, C, out=T)
            A += T
        if shift:
            cp.multiply(V, shift, out=T)
            A -= T
        V, S, _ = _eigSVD(cp, A)
        A.fill(0.0)
        v = float(S[-1].get())
        if v > shift:
            shift = 0.5 * (v + shift)
        if progress is not None:
            progress("SVD passes", it + 1, power)

    if progress is not None:
        progress("SVD factors")
    for b, e, X in _svdRows(tiles, s, B):
        cp.matmul(X, V, out=R[b:e])
    del A, T, B, X
    U, S, R0 = _eigSVD(cp, R, K)
    V = V @ R0
    return cp.asnumpy(U), cp.asnumpy(S), cp.asnumpy(V)


### Project all marker tiles onto the sample basis
def _projectSVD(cp, np, tiles, S, V):
    A = cp.asarray(np.ascontiguousarray(V * (1.0 / S)))
    U = np.empty((tiles["M"], V.shape[1]), dtype=np.float32)
    B = cp.empty((tiles["chunk"], V.shape[1]), dtype=cp.float32)
    for b, e, X in _svdRows(tiles):
        Y = B[: e - b]
        cp.matmul(X, A, out=Y)
        Y.get(out=U[b:e])
    return U


### Fit full-marker frequencies at fixed ancestry proportions
def _projectP(cp, np, utils, tiles, Q):
    A = cp.asarray(utils._projectCoef(Q).T, dtype=cp.float32, order="C")
    if (
        tiles.get("mapped", False)
        and tiles["chunk"] < min(tiles["M"], defaults.SVD_CHUNK_MARKERS)
        and (tiles["M"] + tiles["chunk"] - 1) // tiles["chunk"] >= defaults.GPU_PREFETCH_MIN_TILES
    ):
        P = _projectBuffered(cp, np, tiles, A)
        if P is not None:
            return P
    K = Q.shape[1]
    P = np.empty((tiles["M"], K), dtype=np.float64)
    B = cp.empty((tiles["chunk"], K), dtype=cp.float32)
    H = np.empty((tiles["chunk"], K), dtype=np.float32)
    for b, e, X in _svdRows(tiles):
        Y = B[: e - b]
        p = P[b:e]
        cp.matmul(X, A, out=Y)
        Y.get(out=H[: e - b])
        np.multiply(H[: e - b], 0.5, out=p, dtype=np.float64)
        p += tiles["f_host"][b:e, None]
        np.clip(p, 1e-5, 1.0 - 1e-5, out=p)
    return P


### Overlap projection input and output with bounded tile pairs
def _projectBuffered(cp, np, T, A):
    r, K, N = T["chunk"], A.shape[1], T["N"]
    try:
        Y = (cp.empty((r, K), cp.float32), cp.empty((r, K), cp.float32))
        mem = tuple(cp.cuda.alloc_pinned_memory(r * K * 4) for _ in range(2))
        host = tuple(np.frombuffer(x, np.float32, count=r * K).reshape(r, K) for x in mem)
        fmem = tuple(cp.cuda.alloc_pinned_memory(r * 4) for _ in range(2))
        fh = tuple(np.frombuffer(x, np.float32, count=r) for x in fmem)
        fd = (T["f"], cp.empty_like(T["f"]))
        done = tuple(cp.cuda.Event(disable_timing=True) for _ in range(2))
        ready = tuple(cp.cuda.Event(disable_timing=True) for _ in range(2))
        stream = cp.cuda.Stream(non_blocking=True)
    except (MemoryError, RuntimeError):
        return None
    D = {
        "cp": cp,
        "np": np,
        "B": T["B"],
        "G_host": T["G"],
        "M": T["M"],
        "N": N,
        "K": K,
        "fixed": False,
        "chunk": r,
    }
    _prepareAsyncTiles(D, cache=False)
    if not D.get("async_tiles", False):
        return None
    P = np.empty((T["M"], K))
    pending = [None, None]
    f = T["f_host"]

    def stage(b, e, i, stream):
        np.copyto(fh[i][: e - b], f[b:e])
        fd[i][: e - b].set(fh[i][: e - b], stream=stream)

    def finish(i):
        if pending[i] is None:
            return
        b, e = pending[i]
        done[i].synchronize()
        p = P[b:e]
        np.multiply(host[i][: e - b], 0.5, out=p, dtype=np.float64)
        p += f[b:e, None]
        np.clip(p, 1e-5, 1.0 - 1e-5, out=p)

    cur = cp.cuda.get_current_stream()
    try:
        for t, (b, e, m, B) in enumerate(_asyncDeviceTiles(D, stage=stage)):
            i = t & 1

            # Finish the previous output before reusing its tile
            finish(i)
            X = T["X"][:m]
            cap = 65_535 if T["gl"] else 2_147_483_647
            args = (B, np.int32(m), np.int32(N))
            if not T["gl"]:
                args += (np.int32(T["L"]),)
            T["center"]((min(cap, (m * N + 255) // 256),), (256,), (*args, fd[i][:m], X))
            cp.matmul(X, A, out=Y[i][:m])
            ready[i].record(cur)
            with stream:
                stream.wait_event(ready[i])
                Y[i][:m].get(out=host[i][:m], stream=stream, blocking=False)
                done[i].record(stream)
            pending[i] = b, e
        finish(0)
        finish(1)
    finally:
        D["copy_stream"].synchronize()
        cur.synchronize()
        stream.synchronize()
    return P


### Project full-marker P with shared initialization tiles
def projectP(G, f, Q):
    import numpy as np

    from fastmixture2 import utils

    if Q.shape[0] < defaults.GPU_SVD_MIN_SAMPLES:
        return utils._projectP(G, f, Q)
    cp = _loadCupy()
    try:
        T = _svdTiles(cp, np, G, f, Q.shape[1], defaults.GPU_SVD_WORKSPACE_BYTES)
        P = _projectP(cp, np, utils, T, Q)
        del T
        return P
    finally:
        _releaseCuda(cp)


### Initialize P/Q with CPU/CUDA SVD and ALS paths
def initializeUnsupervised(G, K, rng, strict=True, run=None):
    import numpy as np

    from fastmixture2 import utils

    M, N, _ = kernels.validateStorage(G, label="CUDA")
    if kernels.isFoldMasked(G):
        raise ValueError(
            "CUDA SVD initialization is not mask-aware. Initialize CV folds on the CPU"
        )
    K = defaults.validateK(K)
    if K > min(M, N):
        raise ValueError("K exceeds the data matrix dimensions")
    if run is not None:
        run.pop("init", None)
    f = G.get("freq")
    if f is not None:
        f = np.array(f, dtype=np.float32, order="C", copy=True)
        if f.shape != (M,):
            raise ValueError("Initialization frequencies do not match the markers")
    cp = _loadCupy()
    try:
        return _initializeUnsupervised(cp, np, utils, G, K, rng, strict, f, run)
    finally:
        _releaseCuda(cp)


### Initialize from pooled frequencies or SVD/ALS after validation
def _initializeUnsupervised(cp, np, utils, G, K, rng, strict, f, run=None):
    M, N = kernels.genotypeShape(G)
    gl = kernels.isLikelihood(G)
    fit = partial(likelihoodRun if gl else sqpRun, subset=True)
    if N < defaults.GPU_SVD_MIN_SAMPLES:
        if f is not None:
            G = {**G, "freq": np.ascontiguousarray(f, dtype=np.float32)}
        return utils.initializeUnsupervised(
            G, K, rng, strict=strict, run=run, fit=fit, limit=defaults.GPU_SVD_WORKSPACE_BYTES
        )

    progress = None if run is None else run.get("progress")
    if progress is not None:
        progress("Allele frequencies")
    T = None
    if gl and f is None:
        T = _svdTiles(cp, np, G, None, K, defaults.GPU_SVD_WORKSPACE_BYTES)
        f = _svdFrequencies(T)
        utils._saveFrequencyCache(G, f)
    elif f is None:
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(G, f, empty=-1.0)
    else:
        f = np.ascontiguousarray(f, dtype=np.float32)
    utils.prepareFrequencies(f, strict)
    if K == 1:
        return np.clip(f[:, None].astype(float), 1e-5, 1.0 - 1e-5), np.ones((N, 1))

    log = None if run is None else run.get("log")
    refine = utils._subsetMarkers(G, run)
    m = defaults.initializationMarkerCount(M)
    seed = None if run is None else run.get("seed")
    s = utils.initializationMarkers(M, m, rng, seed) if m < M else None
    if progress is not None:
        progress("SVD setup")
    if T is None:
        T = _svdTiles(cp, np, G, f, K, defaults.GPU_SVD_WORKSPACE_BYTES)
    U, S, V = _randomSVD(cp, np, T, s, K - 1, defaults.SVD_POWER_ITERATIONS, rng, progress=progress)
    if s is not None and not refine:
        if progress is not None:
            progress("Full-marker projection")
        U1 = _projectSVD(cp, np, T, S, V)
        del T
        _releaseCuda(cp, sync=False)
        U1[s] = U
        return utils.factorSub(
            U,
            U1,
            S,
            V,
            f,
            s,
            defaults.ALS_MAX_ITERATIONS,
            defaults.ALS_TOLERANCE,
            rng,
            gl=gl,
            log=log,
            progress=progress,
        )
    del T
    _releaseCuda(cp, sync=False)
    P, Q = utils.factorALS(
        U,
        S,
        V,
        f[s] if s is not None else f,
        defaults.ALS_MAX_ITERATIONS,
        defaults.ALS_TOLERANCE,
        rng,
        gl=gl,
        log=log,
        progress=progress,
    )
    del U, S, V
    if refine:
        utils._refineSubset(G, P, Q, s, run, fit, defaults.GPU_SVD_WORKSPACE_BYTES, rng=rng)
        if progress is not None:
            progress("Full-marker projection")
        T = _svdTiles(cp, np, G, f, K, defaults.GPU_SVD_WORKSPACE_BYTES)
        P0 = P
        P = _projectP(cp, np, utils, T, Q)
        P[s] = P0
    return P, Q


### Size bounded statistics and cooperative solver tiles
def _tiledRows(M, N, K, fp32=True, limit=None, rows=1024):
    limit = defaults.SQP_BLAS_WORKSPACE_BYTES if limit is None else limit
    kp = K * (K + 1) // 2
    r = min(rows, max(M, N))
    while r > 1:
        mn = min(r, M) * min(r, N)
        size = 8 * r * ((K + 2) ** 2 + K + 3 * kp) + 16 * mn
        if fp32:
            size += 4 * r * (4 * K + 3 * kp) + 8 * mn
        if size <= limit:
            break
        r //= 2
    return r


### Allocate bounded cuBLAS statistics and active-set storage
def _tiledWorkspace(D, kern, mixed=True, rows=None, fp64=True):
    cp, K = D["cp"], D["K"]
    streamed = D.get("mode") == "streamed"
    limit = defaults.SQP_BLAS_WORKSPACE_BYTES
    fp32 = mixed or not D.get("gl", False)
    if streamed:
        # Reserve optimizer state before growing streamed workspaces
        free, total = cp.cuda.runtime.memGetInfo()
        reserve = _optimizerBytes(D["M"], D["N"], K, D["fixed"])
        reserve += D.get("supervision_bytes", 0) + max(
            defaults.GPU_MEMORY_RESERVE_BYTES, total // 10
        )
        space = free - reserve
        limit = min(defaults.GPU_SQP_WORKSPACE_BYTES, max(limit, space))
        if not mixed and space >= defaults.GPU_SQP_WORKSPACE_BYTES + defaults.GPU_SQP_STAT_BYTES:
            fp32 = False
    if rows is None:
        rows = 8192 if streamed else 1024
        rows = _tiledRows(D["M"], D["N"], K, fp32, limit, rows)
    r = rows
    kp = K * (K + 1) // 2
    W = {
        "m": min(r, D.get("chunk", D["M"])),
        "n": r,
        "tab": cp.empty((1,) if 24 <= K <= 56 else (r, K + 2, K + 2), dtype=cp.float64),
        "solve": kern["tile_solve"],
    }
    mn = W["m"] * min(r, D["N"])
    for sfx, dtype in (("", cp.float64), ("32", cp.float32)):
        if (sfx and not mixed) or (not sfx and not fp64):
            continue
        for key, shape in (
            ("s", mn),
            ("w", mn),
            ("z", (r, kp)),
            ("t", r * (K + kp if sfx else kp)),
        ):
            W[key + sfx] = cp.empty(shape, dtype=dtype)
        W["weights" + sfx], W["outer" + sfx] = (
            kern["likelihood_weights32" if sfx and D.get("gl", False) else "tile_weights" + sfx],
            kern["tile_outer" + sfx],
        )
        if sfx:
            W["add"] = kern["add_stats32"]
            for key, shape in (("p32", (r, K)), ("q32", (r, K))):
                W[key] = cp.empty(shape, dtype=dtype)
            W["cast_outer"] = kern["tile_cast_outer32"]
    if "H_q" in D:
        W.update(qn=D["N"], g=D["g_q"], h=D["H_q"])
    else:
        qn = r
        if streamed:
            free, _ = cp.cuda.runtime.memGetInfo()
            size = min(defaults.GPU_SQP_STAT_BYTES, max(0, free - reserve))
            qn = min(D["N"], max(r, size // (8 * (K + kp)) // r * r))
            if qn < D["N"] and "B" in D and not D.get("supervision_bytes", 0):
                # Avoid another scan while reserving the second input buffer
                size = 8 * D["N"] * (K + kp)
                if (
                    size <= min(defaults.GPU_SQP_FULL_STAT_BYTES, max(1 << 30, free // 4))
                    and size + D["B"].nbytes <= free - reserve
                ):
                    qn = D["N"]
        W["qn"] = qn
        W["g"] = cp.empty((max(r, qn), K), dtype=cp.float64)
        W["h"] = cp.empty((max(r, qn), kp), dtype=cp.float64)
    if mixed and not D.get("fixed", False) and D["M"] > W["m"]:
        # Keep fixed-Q products within the tile workspace
        size = D["N"] * (K + kp)
        used = sum(
            x.nbytes
            for key, x in W.items()
            if hasattr(x, "nbytes") and (key not in ("g", "h") or not streamed)
        )
        if used + 4 * size <= limit:
            try:
                W["prod"] = cp.empty(size, dtype=cp.float32)
            except cp.cuda.memory.OutOfMemoryError:
                pass
    return W


### Allocate high-K CUDA storage
def _tiledBackend(
    cp,
    np,
    G,
    P,
    Q,
    gl=False,
    fixed=False,
    max_bytes=None,
    prefetch=None,
    supervision=0,
    exact=False,
    mixed=True,
):
    X = G["data"]
    shape, dt, size = plink.layout(X)
    M, K = P.shape
    N = Q.shape[0]
    block, _, like_mem = _kernelConfiguration(K)
    resident = max_bytes is None
    mixed = bool(mixed)
    names = ["tile_weights", "tile_outer", "tile_solve"]
    names.append("likelihood_loglike" if gl else "packed_loglike")
    if gl:
        names.extend(("update_q_likelihood", "count_likelihood_samples"))
        if not fixed:
            names.append("update_p_likelihood")
        if not resident:
            names.extend(("accumulate_q_likelihood", "solve_q_em"))
    if mixed:
        names.extend(
            (
                "add_stats32",
                "likelihood_weights32" if gl else "tile_weights32",
                "tile_outer32",
                "tile_cast_outer32",
            )
        )
    if "fold" in G:
        names.extend(
            ("mask_likelihood_fold", "deviance_fold_likelihood")
            if gl
            else ("mask_packed_fold", "count_packed_samples", "deviance_fold_packed")
        )
    kern, t_comp = _compileKernels(cp, K, block, names, gl=gl, opt=gl, aux=True)
    ts = perf_counter()
    D = {
        "cp": cp,
        "np": np,
        "M": M,
        "N": N,
        "K": K,
        "gl": gl,
        "fixed": fixed,
        "mixed": mixed,
        "L": N if gl else shape[1],
        "block": block,
        "like_mem": like_mem,
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "V": cp.asarray(simplexBasis(K)),
        "like": kern["likelihood_loglike" if gl else "packed_loglike"],
        "t_compile": t_comp,
        "supervision_bytes": supervision,
        "map": None if fixed else _tiledMap,
        "map_q": _tiledQMap,
    }
    if resident:
        D.update(
            mode="resident",
            G=_deviceData(cp, X),
            L_row=cp.empty(M, dtype=cp.float64),
            likelihood=_residentLikelihood,
        )
        D["dims"] = (
            (np.int32(M), np.int32(N)) if gl else (np.int32(M), np.int32(N), np.int32(D["L"]))
        )
    else:
        size = max(1, int(max_bytes)) if exact else defaults.gpuTileBytes(size, max_bytes)
        chunk = max(1, min(M, size // (12 * N if gl else shape[1])))
        D.update(
            mode="streamed",
            chunk=chunk,
            G_host=X,
            B=cp.empty((chunk, *shape[1:]), dtype=dt),
            L_row=cp.empty(chunk, dtype=cp.float64),
            likelihood=_streamedLikelihood,
        )
        D["dims"] = (np.int32(N),) if gl else (np.int32(N), np.int32(D["L"]))
    if gl:
        D.update(_emBackend(D, fixed, kern), sqp_q=_tiledQMap)
        if not fixed:
            D["sqp"] = _tiledMap
    D["tiled"] = _tiledWorkspace(D, kern, mixed=mixed)
    _prepareFold(D, G, kern)
    if resident:
        _maskFoldTile(D, 0, M, D["G"])
    else:
        if prefetch is None:
            prefetch = (M + D["chunk"] - 1) // D["chunk"] >= defaults.GPU_PREFETCH_MIN_TILES
        if prefetch and G.get("mapped", False):
            _prepareAsyncTiles(D)
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Accumulate tiled gradients and packed Hessians
def _tiledStats(
    D,
    B,
    p,
    q,
    m0,
    n0,
    g,
    h,
    q_side,
    mixed,
    u=None,
    wts=None,
    copy_p=True,
    copy_q=True,
    outer=True,
    prod=None,
):
    cp, np, W = D["cp"], D["np"], D["tiled"]
    sfx = "32" if mixed else ""
    m, n = p.shape[0], q.shape[0]
    p0, q0 = p, q
    x = p if q_side else q
    z = W["z" + sfx][: x.shape[0]] if prod is None or q_side else prod[1][n0 : n0 + n]
    outer = outer and (prod is None or q_side)
    fused = mixed and outer and (copy_p if q_side else copy_q)
    if mixed:
        pt = W["p32"][:m]
        qt = W["q32"][:n] if prod is None else prod[0][n0 : n0 + n]
        if fused:
            W["cast_outer"](
                (x.shape[0],), (128,), (np.int32(x.shape[0]), x, pt if q_side else qt, z)
            )
        if copy_p and not (fused and q_side):
            cp.copyto(pt, p, casting="unsafe")
        if copy_q and prod is None and not (fused and not q_side):
            cp.copyto(qt, q, casting="unsafe")
        p, q = pt, qt
    s, w = W["s" + sfx][: m * n].reshape(m, n), W["w" + sfx][: m * n].reshape(m, n)
    cp.matmul(p, q.T, out=s)
    args = (B, np.int32(m), np.int32(n), np.int32(D["L"]), np.int32(m0), np.int32(n0), s, w)
    if mixed and D.get("gl", False):
        args += (p0, q0)
    if u is not None:
        args += (u, wts, np.int32(q_side))
    W["weights" + sfx](((m * n + 255) // 256,), (256,), args)
    x = p if q_side else q
    ng, nh = g.size, h.size
    t = W["t" + sfx][:ng].reshape(g.shape)
    cp.matmul(s.T if q_side else s, x, out=t)
    if not mixed:
        g += t
    if outer and not fused:
        W["outer" + sfx]((x.shape[0],), (128,), (np.int32(x.shape[0]), x, z))
    off = ng if mixed else 0
    t = W["t" + sfx][off : off + nh].reshape(h.shape)
    cp.matmul(w.T if q_side else w, z, out=t)
    if mixed:
        W["add"](
            ((ng + nh + 255) // 256,),
            (256,),
            (W["t32"], np.int32(ng), np.int32(nh), g, h, np.int32(0)),
        )
    else:
        h += t


### Solve one tile using float64 active sets
def _tiledSolve(D, x, out, q_side, g, h):
    W, np = D["tiled"], D["np"]
    W["solve"](
        (x.shape[0],),
        (256 if D["K"] > 64 else 128,),
        (np.int32(x.shape[0]), np.int32(q_side), x, D["V"], g, h, W["tab"], out),
    )


### Accumulate Q statistics and solve each sample tile
def _tiledQMap(D, p, q, out, mixed=False):
    cp, W = D["cp"], D["tiled"]
    blas = cp.cuda.cublas
    handle = cp.cuda.device.get_cublas_handle()
    math = blas.getMathMode(handle)
    prod = None
    if mixed and "prod" in W:
        # Reuse the P-pass buffer for this fixed Q
        qt = W["prod"][: q.size].reshape(q.shape)
        cp.copyto(qt, q, casting="unsafe")
        prod = (qt, None)
    try:
        blas.setMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
        stop = D.get("q_stop", D["N"])
        for b in range(0, stop, W["qn"]):
            e = min(b + W["qn"], stop)
            g, h = W["g"][: e - b], W["h"][: e - b]
            g.fill(0)
            h.fill(0)
            qt = q[b:e]
            split = mixed and e - b > W["n"]
            if mixed and not split and prod is None:
                cp.copyto(W["q32"][: e - b], qt, casting="unsafe")
            parts = []
            for c in range(0, e - b, W["n"]):
                d = min(c + W["n"], e - b)
                parts.append((b + c, qt[c:d], g[c:d], h[c:d]))
            tiles = ((0, D["M"], D["M"], D["G"]),) if D["mode"] == "resident" else _backendTiles(D)
            for m0, m1, _, B in tiles:
                for i in range(m0, m1, W["m"]):
                    j = min(i + W["m"], m1)
                    pt = p[i:j]
                    for n0, qx, gx, hx in parts:
                        _tiledStats(
                            D,
                            B,
                            pt,
                            qx,
                            i - m0,
                            n0,
                            gx,
                            hx,
                            True,
                            mixed,
                            copy_p=n0 == b,
                            copy_q=split,
                            outer=n0 == b,
                            prod=prod,
                        )
            for n0, qx, gx, hx in parts:
                n1 = n0 + qx.shape[0]
                _tiledSolve(D, qx, out[n0:n1], True, gx, hx)
    finally:
        blas.setMathMode(handle, math)
    _superQ(D, out)


### Refresh Q casts and outer products once per P pass
def _pProducts(D, q):
    W = D["tiled"]
    x = W.get("prod")
    if x is None:
        return None
    n, k = q.shape
    qt = x[: n * k].reshape(n, k)
    z = x[n * k :].reshape(n, k * (k + 1) // 2)
    W["cast_outer"]((n,), (128,), (D["np"].int32(n), q, qt, z))
    return qt, z


### Apply one tiled P SQP map
def _tiledPMap(D, p, q, out, mixed=False):
    cp, W = D["cp"], D["tiled"]
    prod = _pProducts(D, q) if mixed else None
    blas = cp.cuda.cublas
    handle = cp.cuda.device.get_cublas_handle()
    math = blas.getMathMode(handle)
    try:
        blas.setMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
        tiles = ((0, D["M"], D["M"], D["G"]),) if D["mode"] == "resident" else _backendTiles(D)
        for m0, m1, _, B in tiles:
            for b in range(m0, m1, W["m"]):
                e = min(b + W["m"], m1)
                g, h = W["g"][: e - b], W["h"][: e - b]
                g.fill(0)
                h.fill(0)
                pt = p[b:e]
                if mixed:
                    cp.copyto(W["p32"][: e - b], pt, casting="unsafe")
                for i in range(0, D["N"], W["n"]):
                    j = min(i + W["n"], D["N"])
                    _tiledStats(
                        D, B, pt, q[i:j], b - m0, i, g, h, False, mixed, copy_p=False, prod=prod
                    )
                _tiledSolve(D, pt, out[b:e], False, g, h)
    finally:
        blas.setMathMode(handle, math)


### Apply one tiled Q/P SQP map
def _tiledMap(D, p, q, p_out, q_out, mixed=False):
    _tiledQMap(D, p, q, q_out, mixed)
    _tiledPMap(D, p, q_out, p_out, mixed)


### Select mixed cuBLAS by component count
def _useBlas(K):
    return 4 <= K <= 16


### Allocate one resident packed-genotype backend
def _residentBackend(cp, np, G, P, Q, mixed=False, fixed=False):
    if Q.shape[1] > 16:
        return _tiledBackend(cp, np, G, P, Q, fixed=fixed, mixed=mixed)
    M, K = P.shape
    N, L = Q.shape[0], plink.layout(G["data"])[0][1]
    block, sqp_mem, like_mem = _kernelConfiguration(K)
    names = ["update_q_packed", "packed_loglike"]
    if not fixed:
        names.append("update_p_packed")
    blas = mixed and _useBlas(K)
    if mixed and not blas:
        names.append("update_q_packed_fp32")
        if not fixed:
            names.append("update_p_packed_fp32")
    if blas:
        names.extend(
            (
                "add_stats32",
                "packed_weights32",
                "outer32",
                "solve_q_statistics",
                "accumulate_q_packed",
            )
        )
        if K >= 8:
            names.append("tile_solve")
        if not fixed:
            names.append("solve_p_statistics")
    if "fold" in G:
        names.extend(("mask_packed_fold", "count_packed_samples", "deviance_fold_packed"))
    kern, t_comp = _compileKernels(cp, K, block, names, aux=True)
    ts = perf_counter()
    D = {
        "cp": cp,
        "np": np,
        "mode": "resident",
        "M": M,
        "N": N,
        "K": K,
        "L": L,
        "block": block,
        "sqp_mem": sqp_mem,
        "like_mem": like_mem,
        "q_sqp": kern["update_q_packed"],
        "p_sqp": kern.get("update_p_packed"),
        "q_sqp32": kern.get("update_q_packed_fp32"),
        "p_sqp32": kern.get("update_p_packed_fp32"),
        "like": kern["packed_loglike"],
        "G": _deviceData(cp, G["data"]),
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "V": cp.asarray(simplexBasis(K)),
        "L_row": cp.empty(M, dtype=cp.float64),
        "dims": (np.int32(M), np.int32(N), np.int32(L)),
        "t_compile": t_comp,
        "map": None if fixed else _residentMap,
        "map_q": _residentQMap,
        "likelihood": _residentLikelihood,
    }
    _prepareFold(D, G, kern)
    _maskFoldTile(D, 0, M, D["G"])
    D["blas"] = _blasWorkspace(D, kern) if blas else None
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Apply one resident Q SQP map
def _residentQMap(D, p, q, q_out, mixed=False):
    W = D.get("blas")
    if mixed and W is not None:
        _blasMap(D, p, q, q_out, True)
    elif W is not None:
        _residentExactQMap(D, p, q, q_out)
    else:
        fn = D["q_sqp32"] if mixed else D["q_sqp"]
        shared = D["sqp_mem"] // 2 if mixed else D["sqp_mem"]
        fn(
            (D.get("q_stop", D["N"]),),
            (D["block"],),
            (D["G"], *D["dims"], p, q, D["V"], q_out),
            shared_mem=shared,
        )
    _superQ(D, q_out)


### Accumulate exact Q statistics before the shared packed solve
def _residentExactQMap(D, p, q, out):
    cp, np, W = D["cp"], D["np"], D["blas"]
    stop = D.get("q_stop", D["N"])
    step = max(4, W["g64"].shape[0] // 4 * 4)
    G = D["G"].reshape(-1)
    gl, fn = D.get("gl", False), W["solve"]
    tab = W["s"][: W["s"].size // 2 * 2].view(cp.float64) if fn is not None else None
    for b in range(0, stop, step):
        e = min(b + step, stop)
        n, x = e - b, q[b:e]
        g, h = W["g64"][:n], W["h64"][:n]
        g.fill(0)
        h.fill(0)
        B = G[3 * b :] if gl else G[b // 4 :]
        W["q_acc"]((n,), (D["block"],), (B, *D["dims"], p, x, g, h), shared_mem=D["sqp_mem"])
        if tab is not None and n * (D["K"] + 2) ** 2 <= tab.size:
            fn((n,), (64,), (np.int32(n), np.int32(1), x, D["V"], g, h, tab, out[b:e]))
        else:
            W["solve_q"](((n + 63) // 64,), (64,), (np.int32(n), x, D["V"], g, h, out[b:e]))


### Apply one resident Q/P SQP map
def _residentMap(D, p, q, p_out, q_out, mixed=False):
    _residentQMap(D, p, q, q_out, mixed)
    if mixed and D.get("blas") is not None:
        _blasMap(D, p, q_out, p_out, False, copy_p=False)
        return
    if not mixed and "tiled" in D:
        _tiledPMap(D, p, q_out, p_out)
        return
    fn = D["p_sqp32"] if mixed else D["p_sqp"]
    shared = D["sqp_mem"] // 2 if mixed else D["sqp_mem"]
    fn((D["M"],), (D["block"],), (D["G"], *D["dims"], p, q_out, p_out), shared_mem=shared)


### Allocate shared Q/P tiles and parameter mirrors
def _blasWorkspace(D, kern):
    cp = D["cp"]
    M, N, K = D["M"], D["N"], D["K"]
    kp = K * (K + 1) // 2
    n = min(N, 4096)

    # Grow marker tiles on narrow panels to reduce launch overhead
    m = min(M, 8192, max(2048, 2048 * 1024 // n))
    r = max(m, n)

    # Budget both statistics precisions, outer products and matmul temporaries
    size = defaults.SQP_BLAS_WORKSPACE_BYTES - 20 * r * (K + kp)
    m = min(m, max(1, size // (8 * n)))
    m = m // 128 * 128 if m >= 128 else m
    r = max(m, n)
    return {
        "m": m,
        "n": n,
        "p": cp.empty_like(D["P"], dtype=cp.float32),
        "q": cp.empty_like(D["Q"], dtype=cp.float32),
        "s": cp.empty(m * n, dtype=cp.float32),
        "w": cp.empty(m * n, dtype=cp.float32),
        "z": cp.empty((r, kp), dtype=cp.float32),
        "t": cp.empty(r * (K + kp), dtype=cp.float32),
        "g64": cp.empty((r, K), dtype=cp.float64),
        "h64": cp.empty((r, kp), dtype=cp.float64),
        "weights": kern["likelihood_weights32" if D.get("gl", False) else "packed_weights32"],
        "outer": kern["outer32"],
        "add": kern["add_stats32"],
        "q_acc": kern[
            "accumulate_q_sqp_likelihood" if D.get("gl", False) else "accumulate_q_packed"
        ],
        "solve_q": kern["solve_q_statistics"],
        "solve_p": kern.get("solve_p_statistics"),
        "solve": kern.get("tile_solve"),
    }


### Accumulate bounded cuBLAS statistics for float64 solves
def _blasMap(D, p, q, out, q_side, copy_p=True):
    cp, np, W = D["cp"], D["np"], D["blas"]
    if copy_p:
        cp.copyto(W["p"], p, casting="unsafe")
    cp.copyto(W["q"], q, casting="unsafe")
    blas = cp.cuda.cublas
    handle = cp.cuda.device.get_cublas_handle()
    mode, math = blas.getPointerMode(handle), blas.getMathMode(handle)
    owner, source = (D.get("q_stop", D["N"]), D["M"]) if q_side else (D["M"], D["N"])
    step, tile = (W["n"], W["m"]) if q_side else (W["m"], W["n"])
    once = not q_side and D["N"] <= W["n"]

    # Reuse frequency scratch for float64 solve tables
    fn = W["solve"]
    tab = W["s"][: W["s"].size // 2 * 2].view(cp.float64) if fn is not None else None
    try:
        blas.setPointerMode(handle, blas.CUBLAS_POINTER_MODE_HOST)
        blas.setMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
        if once:
            W["outer"](
                ((D["N"] + 127) // 128,), (128,), (np.int32(D["N"]), W["q"], W["z"][: D["N"]])
            )
        for b in range(0, owner, step):
            e = min(b + step, owner)
            g64, h64 = W["g64"][: e - b], W["h64"][: e - b]
            ng, nh = g64.size, h64.size
            g = W["t"][:ng].reshape(g64.shape)
            h = W["t"][ng : ng + nh].reshape(h64.shape)
            for i in range(0, source, tile):
                j = min(i + tile, source)
                m0, n0 = (i, b) if q_side else (b, i)
                pm, qn = (j - i, e - b) if q_side else (e - b, j - i)
                pt, qt = W["p"][m0 : m0 + pm], W["q"][n0 : n0 + qn]
                s, w = W["s"][: pm * qn].reshape(pm, qn), W["w"][: pm * qn].reshape(pm, qn)
                cp.matmul(pt, qt.T, out=s)
                args = (
                    D["G"],
                    np.int32(pm),
                    np.int32(qn),
                    np.int32(D["L"]),
                    np.int32(m0),
                    np.int32(n0),
                    s,
                    w,
                )
                if D.get("gl", False):
                    args += (p[m0 : m0 + pm], q[n0 : n0 + qn])
                W["weights"](((pm * qn + 255) // 256,), (256,), args)
                x = pt if q_side else qt
                cp.matmul(s.T if q_side else s, x, out=g)
                z = W["z"][: x.shape[0]]
                if not once:
                    W["outer"](((x.shape[0] + 127) // 128,), (128,), (np.int32(x.shape[0]), x, z))
                cp.matmul(w.T if q_side else w, z, out=h)
                W["add"](
                    ((ng + nh + 255) // 256,),
                    (256,),
                    (W["t"], np.int32(ng), np.int32(nh), g64, h64, np.int32(i == 0)),
                )
            x = q[b:e] if q_side else p[b:e]
            if tab is not None and (e - b) * (D["K"] + 2) ** 2 <= tab.size:
                fn(
                    (e - b,),
                    (64,),
                    (np.int32(e - b), np.int32(q_side), x, D["V"], g64, h64, tab, out[b:e]),
                )
            else:
                args = (
                    (np.int32(e - b), x, D["V"], g64, h64, out[b:e])
                    if q_side
                    else (np.int32(e - b), x, g64, h64, out[b:e])
                )
                W["solve_q" if q_side else "solve_p"](((e - b + 63) // 64,), (64,), args)
    finally:
        blas.setPointerMode(handle, mode)
        blas.setMathMode(handle, math)


### Score one data tile with the matching marker batch
def _scoreTile(D, B, p, q, out):
    gl = D.get("gl", False)
    fn, rows = D["like"], 1
    if not gl and D["K"] == 16 and D["N"] >= 1024:
        if "like_shared" not in D:
            kern, _ = _compileKernels(D["cp"], D["K"], D["block"], ("packed_loglike_shared",))
            D["like_shared"] = kern["packed_loglike_shared"]
        fn, rows = D["like_shared"], 4
    np, m = D["np"], out.size
    dims = (np.int32(m), np.int32(D["N"]))
    if not gl:
        dims += (np.int32(D["L"]),)
    fn(
        ((m + rows - 1) // rows,),
        (D["block"] * rows,),
        (B, *dims, p, q, out),
        shared_mem=D["like_mem"],
    )


### Evaluate one resident data likelihood
def _residentLikelihood(D, p, q):
    _scoreTile(D, D["G"], p, q, D["L_row"])
    return float(D["cp"].sum(D["L_row"]).get())


### Yield device tiles through one reusable buffer
def _deviceTiles(B, G, chunk):
    M = plink.layout(G)[0][0]
    for b in range(0, M, chunk):
        e = min(b + chunk, M)
        m = e - b
        X = B[:m]
        _setDevice(X, G, b)
        yield b, e, m, X


### Allocate pinned host and device tile pairs
def _prepareAsyncTiles(D, cache=True):
    cp, np = D["cp"], D["np"]
    B = D["B"]
    free, total = cp.cuda.runtime.memGetInfo()
    work = _optimizerBytes(D["M"], D["N"], D["K"], D["fixed"])
    reserve = (
        work + D.get("supervision_bytes", 0) + max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
    )
    if free < B.nbytes + reserve:
        # Fall back to the direct buffer when prefetch is unavailable
        return
    try:
        size = int(np.prod(B.shape, dtype=np.int64))
        n_bytes = B.nbytes
        mem = _pinnedPair(cp, n_bytes)
        host = tuple(np.frombuffer(x, dtype=B.dtype, count=size).reshape(B.shape) for x in mem)
        D.update(
            {
                "async_tiles": True,
                "B": (B, cp.empty_like(B)),
                "B_host": host,
                "pin_mem": mem,
                "copy_stream": cp.cuda.Stream(non_blocking=True),
                "copy_done": (cp.cuda.Event(), cp.cuda.Event()),
                "compute_done": (cp.cuda.Event(), cp.cuda.Event()),
                "tile_copied": [False, False],
                "tile_used": [False, False],
            }
        )
        if not cache:
            return

        # Cache complete and final partial tiles when VRAM permits
        free, _ = cp.cuda.runtime.memGetInfo()
        space = max(0, free - reserve)
        n_tiles = min(D["M"] // D["chunk"], space // B.nbytes)
        if D["M"] % D["chunk"] and space >= plink.layout(D["G_host"])[2]:
            n_tiles += 1
        while n_tiles:
            rows = min(D["M"], n_tiles * D["chunk"])
            try:
                D["G_cache"] = cp.empty((rows, *B.shape[1:]), dtype=B.dtype)
                D["cache_rows"] = rows
                D["cache_ready"] = False
                break
            except cp.cuda.memory.OutOfMemoryError:
                n_tiles //= 2
    except (MemoryError, RuntimeError):
        # Restore synchronous tiles after stream or event setup fails
        for key in (
            "async_tiles",
            "pin_mem",
            "copy_stream",
            "copy_done",
            "compute_done",
            "tile_copied",
            "tile_used",
            "G_cache",
            "cache_rows",
            "cache_ready",
        ):
            D.pop(key, None)
        D["B"] = B
        D["B_host"] = None
        scope = _CUDA_SCOPE.get()
        if scope is not None:
            scope.pop("pin", None)
        mem = host = None
        _releaseCuda(cp, sync=False)


### Stage disjoint rows in pinned buffers
def _copyRows(np, H, X, b, pool, n):
    if isinstance(X, dict):
        if pool is None:
            plink.copyRows(X, H, b)
            return ()
        r = max(1, (H.shape[0] + n - 1) // n)
        return [
            pool.submit(plink.copyRows, X, H[i : i + r], b + i) for i in range(0, H.shape[0], r)
        ]
    X = X[b : b + H.shape[0]]
    if pool is None:
        np.copyto(H, X)
        return ()
    r = max(1, (X.shape[0] + n - 1) // n)
    return [pool.submit(np.copyto, H[i : i + r], X[i : i + r]) for i in range(0, X.shape[0], r)]


### Overlap copies and kernels within the requested CPU budget
def _asyncDeviceTiles(D, start=0, fill_cache=False, stage=None):
    cp, np = D["cp"], D["np"]
    G, M, chunk = D["G_host"], D["M"], D["chunk"]
    if start >= M:
        return
    bounds = range(start, M, chunk)
    cur = cp.cuda.get_current_stream()
    n = int(os.environ.get("OMP_NUM_THREADS", "1"))
    scope = _CUDA_SCOPE.get() or {}
    pool = (D.get("copy_pool") or scope.get("pool")) if n > 1 else None
    ctx = nullcontext(pool) if pool is not None or n < 2 else ThreadPoolExecutor(max_workers=n - 1)
    with ctx as pool:
        b = bounds[0]
        e = min(b + chunk, M)
        m, slot = e - b, 0
        if D["tile_copied"][slot]:
            D["copy_done"][slot].synchronize()
        _copyRows(np, D["B_host"][slot][:m], G, b, None, 1)
        with D["copy_stream"]:
            if D["tile_used"][slot]:
                D["copy_stream"].wait_event(D["compute_done"][slot])
            D["B"][slot][:m].set(D["B_host"][slot][:m], stream=D["copy_stream"])
            if stage is not None:
                stage(b, e, slot, D["copy_stream"])
            D["copy_done"][slot].record(D["copy_stream"])
        D["tile_copied"][slot] = True

        jobs = ()
        try:
            for i in range(len(bounds)):
                if i + 1 < len(bounds):
                    b1 = bounds[i + 1]
                    e1 = min(b1 + chunk, M)
                    m1, slot1 = e1 - b1, 1 - slot
                    if D["tile_copied"][slot1]:
                        D["copy_done"][slot1].synchronize()
                    jobs = _copyRows(np, D["B_host"][slot1][:m1], G, b1, pool, n - 1)
                cur.wait_event(D["copy_done"][slot])
                try:
                    yield b, e, m, D["B"][slot][:m]
                    if fill_cache and b < D.get("cache_rows", 0):
                        cp.copyto(D["G_cache"][b:e], D["B"][slot][:m])
                finally:
                    D["compute_done"][slot].record(cur)
                    D["tile_used"][slot] = True
                if i + 1 < len(bounds):
                    for job in jobs:
                        job.result()
                    with D["copy_stream"]:
                        if D["tile_used"][slot1]:
                            D["copy_stream"].wait_event(D["compute_done"][slot1])
                        D["B"][slot1][:m1].set(D["B_host"][slot1][:m1], stream=D["copy_stream"])
                        if stage is not None:
                            stage(b1, e1, slot1, D["copy_stream"])
                        D["copy_done"][slot1].record(D["copy_stream"])
                    D["tile_copied"][slot1] = True
                    b, e, m, slot = b1, e1, m1, slot1
        finally:
            wait(jobs)


### Allocate one streamed packed-genotype backend
def _streamedBackend(
    cp,
    np,
    G,
    P,
    Q,
    max_bytes=defaults.GPU_TILE_BYTES,
    prefetch=None,
    fixed=False,
    supervision=0,
    exact=False,
    mixed=False,
):
    if Q.shape[1] > 16:
        return _tiledBackend(
            cp,
            np,
            G,
            P,
            Q,
            fixed=fixed,
            max_bytes=max_bytes,
            prefetch=prefetch,
            supervision=supervision,
            exact=exact,
            mixed=mixed,
        )
    X = G["data"]
    shape, _, size = plink.layout(X)
    M, K = P.shape
    N, L = Q.shape[0], shape[1]
    max_bytes = max(1, int(max_bytes)) if exact else defaults.gpuTileBytes(size, max_bytes)
    chunk = max(1, min(M, max_bytes // L))
    H = K * (K + 1) // 2
    block, stats_mem, like_mem = _kernelConfiguration(K)
    names = ["accumulate_q_packed", "solve_q_statistics", "packed_loglike"]
    if not fixed:
        names.append("update_p_packed")
    blas = mixed and _useBlas(K)
    if blas:
        names.extend(
            ("add_stats32", "tile_solve", "tile_weights32", "tile_outer32", "tile_cast_outer32")
        )
    elif mixed:
        names.append("accumulate_q_packed_fp32")
        if not fixed:
            names.append("update_p_packed_fp32")
    if "fold" in G:
        names.extend(("mask_packed_fold", "count_packed_samples", "deviance_fold_packed"))
    kern, t_comp = _compileKernels(cp, K, block, names, aux=True)
    ts = perf_counter()
    if prefetch is None:
        prefetch = (M + chunk - 1) // chunk >= defaults.GPU_PREFETCH_MIN_TILES
    prefetch = bool(prefetch and G.get("mapped", False))
    n = max(N, _tiledRows(M, N, K, True, defaults.GPU_SQP_WORKSPACE_BYTES, 8192)) if blas else N
    D = {
        "cp": cp,
        "np": np,
        "mode": "streamed",
        "fixed": fixed,
        "mixed": mixed,
        "M": M,
        "N": N,
        "K": K,
        "L": L,
        "dims": (np.int32(N), np.int32(L)),
        "chunk": chunk,
        "block": block,
        "stats_mem": stats_mem,
        "like_mem": like_mem,
        "q_acc": kern["accumulate_q_packed"],
        "q_acc32": kern.get("accumulate_q_packed_fp32"),
        "q_solve": kern["solve_q_statistics"],
        "p_map": kern.get("update_p_packed"),
        "p_map32": kern.get("update_p_packed_fp32"),
        "like": kern["packed_loglike"],
        "G_host": X,
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "V": cp.asarray(simplexBasis(K)),
        "B": cp.empty((chunk, L), dtype=cp.uint8),
        "g_q": cp.empty((n, K), dtype=cp.float64),
        "H_q": cp.empty((n, H), dtype=cp.float64),
        "L_row": cp.empty(chunk, dtype=cp.float64),
        "supervision_bytes": supervision,
        "t_compile": t_comp,
        "map": None if fixed else _streamedMap,
        "map_q": _streamedQMap,
        "likelihood": _streamedLikelihood,
    }
    if blas:
        D["tiled"] = _tiledWorkspace(D, kern, mixed=True, fp64=False)
    _prepareFold(D, G, kern)
    if prefetch:
        _prepareAsyncTiles(D)
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Attach likelihood counts and optional CV masking
def _prepareFold(D, G, kern):
    gl = D.get("gl", False)
    if gl or "fold" in G:
        D.update(
            train_nrm=D["cp"].empty(D["N"], dtype=D["cp"].float64),
            fold_count=kern["count_likelihood_samples" if gl else "count_packed_samples"],
        )
    if "fold" not in G:
        return
    D.update(
        fold_mask=kern["mask_likelihood_fold" if gl else "mask_packed_fold"],
        fold=int(G["fold"]),
        folds=int(G["folds"]),
        fold_seed=int(G["fold_seed"]),
        cv_rows=D["cp"].empty(
            (D["M"] if D["mode"] == "resident" else D["chunk"], 2), dtype=D["cp"].float64
        ),
        fold_deviance=kern["deviance_fold_likelihood" if gl else "deviance_fold_packed"],
    )
    if not gl:
        D["G_raw"] = G["data"]


### Mask one resident or streamed genotype tile in place
def _maskFoldTile(D, b, m, B):
    mask = D.get("fold_mask")
    if mask is None:
        return
    gl = D.get("gl", False)
    nt = 256
    size = m * (D["N"] if gl else D["L"])
    nb = min(65_535, (size + nt - 1) // nt)
    np = D["np"]
    args = (B, np.int32(m), np.int32(D["N"]))
    if not gl:
        args += (np.int32(D["L"]),)
    args += (np.int64(b), np.int32(D["fold"]), np.int32(D["folds"]), np.uint64(D["fold_seed"]))
    mask((nb,), (nt,), args)


### Mask fresh device tiles while preserving cached masked prefixes
def _foldTiles(D, tiles):
    with closing(tiles):
        for b, e, m, B in tiles:
            _maskFoldTile(D, b, m, B)
            yield b, e, m, B


### Count training entries on the device
def _foldCounts(D):
    np = D["np"]
    gl = D.get("gl", False)
    out, count = D["train_nrm"], D["fold_count"]
    out.fill(0.0)
    if D["mode"] == "resident":
        tiles = ((0, D["M"], D["M"], D["G"]),)
    else:
        tiles = _backendTiles(D)
    for _, _, m, B in tiles:
        args = (
            (B, np.int32(m), np.int32(D["N"]), out)
            if gl
            else (B, np.int32(m), np.int32(D["N"]), np.int32(D["L"]), out)
        )
        count((D["N"],), (D["block"],), args, shared_mem=D["like_mem"])
    return out


### Count entries for stopping normalization
def _fitNormalization(D, q_nrm, run):
    cp, np = D["cp"], D["np"]
    gl = D.get("gl", False)
    if not gl and ("fold_count" not in D or run.get("host_fold_nrm", False)):
        return float(np.sum(q_nrm) / 2.0)
    nrm = _foldCounts(D)
    if (not gl or "fold" in D) and bool(cp.any(nrm == 0.0).get()):
        kind = "informative training entries" if gl else "observed genotypes"
        raise ValueError(f"A CV fold leaves a sample without {kind}. Reduce --cv")
    return float(cp.sum(nrm).get() / 2.0)


### Evaluate exact held-out deviance on original device tiles
def _foldDeviance(D, p, q):
    cp, np = D["cp"], D["np"]
    gl = D.get("gl", False)
    val = cp.zeros(2, dtype=cp.float64)
    if gl:
        tiles = ((0, D["M"], D["M"], D["G"]),) if D["mode"] == "resident" else _backendTiles(D)
    elif D["mode"] == "resident":
        _setDevice(D["G"], D["G_raw"])
        tiles = ((0, D["M"], D["M"], D["G"]),)
    else:
        cp.cuda.runtime.deviceSynchronize()
        B = D["B"][0] if isinstance(D["B"], tuple) else D["B"]
        tiles = _deviceTiles(B, D["G_raw"], D["chunk"])
    for b, e, m, B in tiles:
        rows = D["cv_rows"][:m]
        if gl:
            D["fold_deviance"](
                (m,),
                (D["block"],),
                (B, np.int32(m), np.int32(D["N"]), p[b:e], q, rows),
                shared_mem=D["like_mem"],
            )
            val += cp.sum(rows, axis=0)
            continue
        D["fold_deviance"](
            (m,),
            (D["block"],),
            (
                B,
                np.int32(m),
                np.int32(D["N"]),
                np.int32(D["L"]),
                np.int64(b),
                p[b:e],
                q,
                np.int32(D["fold"]),
                np.int32(D["folds"]),
                np.uint64(D["fold_seed"]),
                rows,
            ),
            shared_mem=D["like_mem"],
        )
        val += cp.sum(rows, axis=0)
    dev, count = val.get()
    return float(dev), int(count)


### Yield device tiles for one streamed backend
def _backendTiles(D):
    plink.mappedAdvice(D.get("G_host"), D.get("np"), "MADV_SEQUENTIAL")
    try:
        if D.get("async_tiles", False):
            rows = D.get("cache_rows", 0)
            if rows and D.get("cache_ready", False):
                for b in range(0, rows, D["chunk"]):
                    e = min(b + D["chunk"], rows)
                    yield b, e, e - b, D["G_cache"][b:e]
                yield from _foldTiles(D, _asyncDeviceTiles(D, rows))
            else:
                yield from _foldTiles(D, _asyncDeviceTiles(D, fill_cache=bool(rows)))
                if rows:
                    D["cache_ready"] = True
            return
        tiles = _deviceTiles(D["B"], D["G_host"], D["chunk"])
        yield from _foldTiles(D, tiles)
    finally:
        plink.mappedAdvice(D.get("G_host"), D.get("np"), "MADV_NORMAL")


### Apply one streamed Q SQP map
def _streamedQMap(D, p, q, q_out, mixed=False):
    if mixed and "tiled" in D:
        _tiledQMap(D, p, q, q_out, True)
        return
    D["g_q"].fill(0.0)
    D["H_q"].fill(0.0)
    fn = D["q_acc32"] if mixed else D["q_acc"]
    shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
    stop = D.get("q_stop", D["N"])

    # Q statistics span all marker tiles and are solved once
    for b, e, m, B in _backendTiles(D):
        fn(
            (stop,),
            (D["block"],),
            (B, D["np"].int32(m), *D["dims"], p[b:e], q, D["g_q"], D["H_q"]),
            shared_mem=shared,
        )
    block = 64
    D["q_solve"](
        ((stop + block - 1) // block,),
        (block,),
        (D["np"].int32(stop), q, D["V"], D["g_q"], D["H_q"], q_out),
    )
    _superQ(D, q_out)


### Apply one streamed Q/P SQP map
def _streamedMap(D, p, q, p_out, q_out, mixed=False):
    if mixed and "tiled" in D:
        _tiledMap(D, p, q, p_out, q_out, True)
        return
    _streamedQMap(D, p, q, q_out, mixed)
    _streamedPMap(D, p, q_out, p_out, mixed)


### Apply one native streamed P SQP map
def _streamedPMap(D, p, q, out, mixed=False):
    fn = D["p_map32"] if mixed else D["p_map"]
    shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
    for b, e, m, B in _backendTiles(D):
        fn(
            (m,),
            (D["block"],),
            (B, D["np"].int32(m), *D["dims"], p[b:e], q, out[b:e]),
            shared_mem=shared,
        )


### Evaluate one streamed data likelihood
def _streamedLikelihood(D, p, q):
    L = D["cp"].zeros((), dtype=D["cp"].float64)
    for b, e, m, B in _backendTiles(D):
        rows = D["L_row"][:m]
        _scoreTile(D, B, p[b:e], q, rows)
        L += D["cp"].sum(rows)
    return float(L.get())


### Allocate one resident likelihood backend
def _likelihoodResidentBackend(cp, np, G, P, Q, fixed=False, mixed=False):
    if Q.shape[1] > 16:
        return _tiledBackend(cp, np, G, P, Q, gl=True, fixed=fixed, mixed=mixed)
    M, K = P.shape
    N = Q.shape[0]
    block, sqp_mem, like_mem = _kernelConfiguration(K)
    blas = mixed and _useBlas(K)

    # Keep exact P updates within one sample tile and the shared scratch cap
    tile = not fixed and K >= 8 and N <= 1024
    names = [
        "update_q_likelihood",
        "count_likelihood_samples",
        "likelihood_loglike",
        "sqp_q_likelihood",
    ]
    if not fixed:
        names.extend(("update_p_likelihood", "sqp_p_likelihood"))
    if mixed and not blas:
        names.append("sqp_q_likelihood_fp32")
        if not fixed:
            names.append("sqp_p_likelihood_fp32")
    if blas:
        names.extend(
            (
                "add_stats32",
                "likelihood_weights32",
                "outer32",
                "solve_q_statistics",
                "accumulate_q_sqp_likelihood",
            )
        )
        if not fixed:
            names.append("solve_p_statistics")
    if tile:
        names.extend(("tile_weights", "tile_outer"))
    if tile or (blas and K >= 8):
        names.append("tile_solve")
    if "fold" in G:
        names.extend(("mask_likelihood_fold", "deviance_fold_likelihood"))
    kern, t_comp = _compileKernels(cp, K, block, names, gl=True, opt=True, aux=True)
    ts = perf_counter()
    D = {
        "cp": cp,
        "np": np,
        "mode": "resident",
        "gl": True,
        "M": M,
        "N": N,
        "K": K,
        "L": N,
        "block": block,
        "sqp_mem": sqp_mem,
        "like_mem": like_mem,
        "q_sqp": kern["sqp_q_likelihood"],
        "q_sqp32": kern.get("sqp_q_likelihood_fp32"),
        "like": kern["likelihood_loglike"],
        "G": _deviceData(cp, G["data"]),
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "V": cp.asarray(simplexBasis(K)),
        "L_row": cp.empty(M, dtype=cp.float64),
        "dims": (np.int32(M), np.int32(N)),
        "t_compile": t_comp,
        "likelihood": _residentLikelihood,
        "sqp_q": _residentQMap,
    }
    if not fixed:
        D.update(
            p_sqp=kern["sqp_p_likelihood"],
            p_sqp32=kern.get("sqp_p_likelihood_fp32"),
            sqp=_residentMap,
        )
    D.update(_emBackend(D, fixed, kern))
    _prepareFold(D, G, kern)
    _maskFoldTile(D, 0, M, D["G"])
    D["blas"] = _blasWorkspace(D, kern) if blas else None
    if tile:
        D["tiled"] = _tiledWorkspace(D, kern, mixed=False)
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Apply resident EM updates on independent streams
def _residentEmMap(D, p, q, p_out, q_out):
    E = D.get("em", D)
    args = (D["G"], *D["dims"], p, q)
    cur = D["cp"].cuda.get_current_stream()
    E["map_ready"].record(cur)
    E["q_stream"].wait_event(E["map_ready"])
    with E["q_stream"]:
        E["q_map"]((D.get("q_stop", D["N"]),), (D["block"],), (*args, q_out), shared_mem=E["q_mem"])
        E["q_done"].record(E["q_stream"])
    E["p_map"]((D["M"],), (D["block"],), (*args, p_out), shared_mem=E["p_mem"])
    cur.wait_event(E["q_done"])


### Apply one resident fixed-P EM update
def _residentEmQMap(D, p, q, q_out):
    E = D.get("em", D)
    E["q_map"](
        (D.get("q_stop", D["N"]),),
        (D["block"],),
        (D["G"], *D["dims"], p, q, q_out),
        shared_mem=E["q_mem"],
    )


### Allocate one streamed likelihood backend
def _likelihoodStreamedBackend(
    cp,
    np,
    G,
    P,
    Q,
    max_bytes=defaults.GPU_TILE_BYTES,
    prefetch=None,
    fixed=False,
    supervision=0,
    exact=False,
    mixed=False,
):
    if Q.shape[1] > 16:
        return _tiledBackend(
            cp,
            np,
            G,
            P,
            Q,
            gl=True,
            fixed=fixed,
            max_bytes=max_bytes,
            prefetch=prefetch,
            supervision=supervision,
            exact=exact,
            mixed=mixed,
        )
    X = G["data"]
    M, K = P.shape
    N = Q.shape[0]
    max_bytes = max(1, int(max_bytes)) if exact else defaults.gpuTileBytes(X.nbytes, max_bytes)
    chunk = max(1, min(M, max_bytes // (12 * N)))
    block, sqp_mem, like_mem = _kernelConfiguration(K)
    names = [
        "accumulate_q_likelihood",
        "solve_q_em",
        "likelihood_loglike",
        "count_likelihood_samples",
        "accumulate_q_sqp_likelihood",
        "solve_q_statistics",
    ]
    if not fixed:
        names.extend(("update_p_likelihood", "sqp_p_likelihood"))
    blas = mixed and _useBlas(K)
    if blas:
        names.extend(
            (
                "add_stats32",
                "tile_solve",
                "likelihood_weights32",
                "tile_outer32",
                "tile_cast_outer32",
            )
        )
    elif mixed:
        names.append("accumulate_q_sqp_likelihood_fp32")
        if not fixed:
            names.append("sqp_p_likelihood_fp32")
    if "fold" in G:
        names.extend(("mask_likelihood_fold", "deviance_fold_likelihood"))
    kern, t_comp = _compileKernels(cp, K, block, names, gl=True, opt=True, aux=True)
    ts = perf_counter()
    if prefetch is None:
        prefetch = (M + chunk - 1) // chunk >= defaults.GPU_PREFETCH_MIN_TILES
    prefetch = bool(prefetch and G.get("mapped", False))
    n = max(N, _tiledRows(M, N, K, True, defaults.GPU_SQP_WORKSPACE_BYTES, 8192)) if blas else N
    D = {
        "cp": cp,
        "np": np,
        "mode": "streamed",
        "gl": True,
        "fixed": fixed,
        "mixed": mixed,
        "M": M,
        "N": N,
        "K": K,
        "L": N,
        "dims": (np.int32(N),),
        "chunk": chunk,
        "block": block,
        "like_mem": like_mem,
        "stats_mem": sqp_mem,
        "q_acc": kern["accumulate_q_sqp_likelihood"],
        "q_acc32": kern.get("accumulate_q_sqp_likelihood_fp32"),
        "q_solve": kern["solve_q_statistics"],
        "like": kern["likelihood_loglike"],
        "G_host": X,
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "B": cp.empty((chunk, N, 3), dtype=cp.float32),
        "g_q": cp.empty((n, K), dtype=cp.float64),
        "H_q": cp.empty((n, K * (K + 1) // 2), dtype=cp.float64),
        "V": cp.asarray(simplexBasis(K)),
        "L_row": cp.empty(chunk, dtype=cp.float64),
        "supervision_bytes": supervision,
        "t_compile": t_comp,
        "sqp_q": _streamedQMap,
        "likelihood": _streamedLikelihood,
    }
    if not fixed:
        D.update(
            p_map=kern["sqp_p_likelihood"],
            p_map32=kern.get("sqp_p_likelihood_fp32"),
            sqp=_streamedMap,
        )
    D.update(_emBackend(D, fixed, kern))
    if blas:
        D["tiled"] = _tiledWorkspace(D, kern, mixed=True, fp64=False)
    _prepareFold(D, G, kern)
    if prefetch:
        _prepareAsyncTiles(D)
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Accumulate and solve one exact streamed EM map
def _streamedEmMap(D, p, q, p_out, q_out):
    E = D.get("em", D)
    stop = D.get("q_stop", D["N"])
    q_out.fill(0.0)
    for b, e, m, B in _backendTiles(D):
        args = (B, D["np"].int32(m), *D["dims"], p[b:e], q)
        E["q_em"]((stop,), (D["block"],), (*args, q_out), shared_mem=E["q_mem"])
        if p_out is not None:
            E["p_em"]((m,), (D["block"],), (*args, p_out[b:e]), shared_mem=E["p_mem"])
    block = 128
    E["q_em_solve"](
        ((stop + block - 1) // block,), (block,), (D["np"].int32(stop), q, q_out, q_out)
    )


### Apply one streamed fixed-P EM update
def _streamedEmQMap(D, p, q, q_out):
    _streamedEmMap(D, p, q, None, q_out)


### Extrapolate Q and optional P with separate device coefficients
def _qn(cp, q, q1, q2, qo, p=None, p1=None, p2=None, po=None):
    nt = 256
    n_p = 0 if p is None else min(256, (p.size + nt - 1) // nt)
    n_q = min(256, (q.size + nt - 1) // nt)
    red = cp.empty((n_p + n_q + 1, 2), dtype=cp.float64)
    c = red[-1]
    kern = _auxKernels(cp)
    if n_p:
        kern["qn_products"]((n_p,), (nt,), (p, p1, p2, cp.int64(p.size), red))
    kern["qn_products"]((n_q,), (nt,), (q, q1, q2, cp.int64(q.size), red[n_p:]))
    kern["qn_coefficients"]((1,), (32,), (red, cp.int32(n_p), cp.int32(n_q), c))
    if n_p:
        nb = min(65_535, (po.size + nt - 1) // nt)
        kern["qn_update_p"]((nb,), (nt,), (po, p1, p2, cp.int64(po.size), c))
    kern["qn_update_q_wide" if qo.shape[1] > 32 else "qn_update_q"](
        (qo.shape[0],), (32,), (qo, q1, q2, cp.int32(qo.shape[0]), cp.int32(qo.shape[1]), c[1:])
    )


### Store ancestry labels or a frozen tail of fitted Q rows
def _prepareSupervision(D, y):
    if y is None:
        return
    np, cp = D["np"], D["cp"]
    if y.ndim == 2:
        D["q_stop"] = D["N"] - y.shape[0]
        D["y_idx"] = D["q_stop"]
        D["y_val"] = cp.asarray(y)
        return
    idx = np.flatnonzero(y)
    if idx.size:
        D["y_idx"] = cp.asarray(idx)
        D["y_val"] = cp.asarray(np.ascontiguousarray(y[idx], dtype=np.uint8))


### Restore fixed Q rows after one device proposal
def _superQ(D, q):
    if "y_idx" not in D:
        return
    cp = D["cp"]
    idx, val = D["y_idx"], D["y_val"]
    if val.ndim == 2:
        cp.copyto(q[idx:], val)
        return
    nt = 256
    nb = min(65_535, (idx.size + nt - 1) // nt)
    _auxKernels(cp)["super_q"]((nb,), (nt,), (q, idx, val, cp.int64(idx.size), cp.int32(D["K"])))


### Blend two device parameter proposals
def _blend(cp, out, a, b, c):
    nt = 256
    nb = min(65_535, (out.size + nt - 1) // nt)
    _auxKernels(cp)["blend"]((nb,), (nt,), (out, a, b, cp.int64(out.size), cp.float64(c)))


### Estimate CUDA proposal and acceleration storage
def _optimizerBytes(M, N, K, fixed=False):
    n = N * K + (0 if fixed else M * K)

    # Two float64 proposals plus two float32 secant histories per depth
    return n * (16 + 8 * defaults.ZAL_DEPTH)


### Return compact device supervision storage
def _supervisionBytes(np, y):
    return 0 if y is None else y.nbytes if y.ndim == 2 else 9 * int(np.count_nonzero(y))


### Allocate optimizer state before accepting one CUDA storage plan
def _prepareOptimizer(D, y, fixed):
    cp, p, q = D["cp"], D["P"], D["Q"]
    D["p1"], D["p2"] = (None, None) if fixed else (cp.empty_like(p), cp.empty_like(p))
    D["q1"], D["q2"] = cp.empty_like(q), cp.empty_like(q)
    D["Z"] = zalState(p[:0] if fixed else p, q, lib=cp)
    _prepareSupervision(D, y)
    return D


### Retry streamed allocation with smaller tiles
def _streamedRetry(cp, np, streamed, G, P, Q, run, fixed, supervision, y=None, mixed=False):
    shape, _, size = plink.layout(G["data"])
    row = size // shape[0]
    size = defaults.gpuTileBytes(size)
    while True:
        try:
            D = streamed(
                cp,
                np,
                G,
                P,
                Q,
                max_bytes=size,
                fixed=fixed,
                supervision=supervision,
                exact=True,
                mixed=mixed,
            )
            return _prepareOptimizer(D, y, fixed)
        except cp.cuda.memory.OutOfMemoryError:
            D = None

        # Release arrays after the failed constructor returns
        _releaseCuda(cp)
        if size <= row:
            if mixed:
                mixed = False
                continue
            kind = "likelihood" if kernels.isLikelihood(G) else "packed genotype"
            raise ValueError(
                f"CUDA memory is insufficient for one {kind} marker tile and optimizer state"
            )
        size = max(row, size // 2)
        logInfo(run, f"CUDA tile allocation exhausted. Retrying with {size / 2**20:.1f} MiB")


### Select the matching resident or streamed CUDA backend
def _selectBackend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
    # Release prior fits before sizing resident storage
    cp.get_default_memory_pool().free_all_blocks()
    free, total = cp.cuda.runtime.memGetInfo()
    reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
    y_bytes = _supervisionBytes(np, y)
    params = 8 * (P.size + Q.size) + _optimizerBytes(P.shape[0], Q.shape[0], Q.shape[1], fixed)
    n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
    mixed = not run.get("off", 0) and run.get("iter", 0) > n_tail
    if mixed and _useBlas(Q.shape[1]):
        params += 4 * (P.size + Q.size)
    fold = 0
    if "fold" in G:
        fold = (0 if gl else 8 * Q.shape[0]) + 16 * P.shape[0]
    nrm_bytes = 8 * Q.shape[0] if gl else 0
    size = plink.layout(G["data"])[2]
    need = size + params + y_bytes + fold + nrm_bytes + 8 * P.shape[0] + (64 << 20)
    res = _likelihoodResidentBackend if gl else _residentBackend
    stream = _likelihoodStreamedBackend if gl else _streamedBackend
    if need + reserve <= free:
        try:
            D = res(cp, np, G, P, Q, mixed=mixed, fixed=fixed)
            return _prepareOptimizer(D, y, fixed)
        except cp.cuda.memory.OutOfMemoryError:
            D = None

        # Release partial resident allocations before streaming
        _releaseCuda(cp)
        logInfo(run, "CUDA resident allocation exhausted. Using streamed storage")
    return _streamedRetry(cp, np, stream, G, P, Q, run, fixed, y_bytes, y, mixed=mixed)


### Record one CUDA backend configuration
def _cudaInfo(cp, D, run):
    if run.get("log") is None:
        return
    dev = cp.cuda.Device()
    prop = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = prop.get("name", "CUDA device")
    if isinstance(name, bytes):
        name = name.decode(errors="replace")
    logInfo(run, f"CUDA backend: {name} | {D['mode']}")
    logInfo(
        run,
        f"CUDA setup: compile {D['t_compile']:.2f} s | allocation/transfer {D['t_transfer']:.2f} s",
    )
    if D["mode"] == "streamed":
        size = D["chunk"] * (D["N"] * 12 if D.get("gl", False) else D["L"])
        mode = "pinned double-buffer" if D.get("async_tiles", False) else "single-buffer"
        logInfo(run, f"CUDA tiles: {D['chunk']} SNPs | {size / 2**20:.1f} MiB | {mode}")
        rows = D.get("cache_rows", 0)
        if rows:
            size = D["G_cache"].nbytes / 2**30
            logInfo(run, f"CUDA tile cache: {rows} SNPs | {size:.2f} GiB")


### Fuse streamed mixed maps within shared statistics buffers
def _streamedPair(D, p, q, p1, p2, q1, q2):
    W = D.get("tiled")
    if D.get("mode") != "streamed":
        return False
    if W is None:
        if "H_q" not in D or D.get("p_map32") is None:
            return False
        _streamedQMap(D, p, q, q1, True)
        D["g_q"].fill(0)
        D["H_q"].fill(0)
        shared = D["stats_mem"] // 2
        stop = D.get("q_stop", D["N"])
        for b, e, m, B in _backendTiles(D):
            D["p_map32"](
                (m,),
                (D["block"],),
                (B, D["np"].int32(m), *D["dims"], p[b:e], q1, p1[b:e]),
                shared_mem=shared,
            )
            D["q_acc32"](
                (stop,),
                (D["block"],),
                (B, D["np"].int32(m), *D["dims"], p1[b:e], q1, D["g_q"], D["H_q"]),
                shared_mem=shared,
            )
        D["q_solve"](
            ((stop + 63) // 64,), (64,), (D["np"].int32(stop), q1, D["V"], D["g_q"], D["H_q"], q2)
        )
        _superQ(D, q2)
        _streamedPMap(D, p1, q2, p2, True)
        return True
    K, r = D["K"], W["m"]
    kp = K * (K + 1) // 2
    if W["qn"] < D["N"] or p2.size < r * (K + kp):
        return False
    cp = D["cp"]
    stop = D.get("q_stop", D["N"])
    split = D["N"] > W["n"]

    # P2 is unused until the second P pass
    work = p2.reshape(-1)
    pg = work[: r * K].reshape(r, K)
    ph = work[r * K : r * (K + kp)].reshape(r, kp)
    g2, h2 = W["g"], W["h"]
    _streamedQMap(D, p, q, q1, True)
    prod = _pProducts(D, q1)
    g2.fill(0)
    h2.fill(0)
    parts = []
    for i in range(0, stop, W["n"]):
        j = min(i + W["n"], stop)
        parts.append((i, q1[i:j], g2[i:j], h2[i:j]))
    blas = cp.cuda.cublas
    handle = cp.cuda.device.get_cublas_handle()
    math = blas.getMathMode(handle)
    try:
        blas.setMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
        for m0, m1, _, B in _backendTiles(D):
            for b in range(m0, m1, W["m"]):
                e = min(b + W["m"], m1)
                g, h = pg[: e - b], ph[: e - b]
                g.fill(0)
                h.fill(0)
                pt, po = p[b:e], p1[b:e]
                cp.copyto(W["p32"][: e - b], pt, casting="unsafe")
                for i in range(0, D["N"], W["n"]):
                    j = min(i + W["n"], D["N"])
                    _tiledStats(
                        D, B, pt, q1[i:j], b - m0, i, g, h, False, True, copy_p=False, prod=prod
                    )
                _tiledSolve(D, pt, po, False, g, h)
                for i, qx, gx, hx in parts:
                    _tiledStats(
                        D,
                        B,
                        po,
                        qx,
                        b - m0,
                        i,
                        gx,
                        hx,
                        True,
                        True,
                        copy_p=i == 0,
                        copy_q=split,
                        outer=i == 0,
                        prod=prod,
                    )
        for i, qx, gx, hx in parts:
            _tiledSolve(D, qx, q2[i : i + qx.shape[0]], True, gx, hx)
    finally:
        blas.setMathMode(handle, math)
    _superQ(D, q2)
    _tiledPMap(D, p1, q2, p2, True)
    return True


### Form and exactly score one device proposal
def _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed=False, tol=0.0):
    gl = D.get("gl", False)
    if gl and not mixed and "base" not in D:
        # Retain the first map only for exact GL backtracking
        D["base"] = None
        size = q.nbytes + (0 if fixed else p.nbytes)
        free, total = cp.cuda.runtime.memGetInfo()
        if (
            size <= defaults.SQP_BLAS_WORKSPACE_BYTES
            and size + max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10) <= free
        ):
            try:
                a = None if fixed else cp.empty_like(p)
                D["base"] = a, cp.empty_like(q)
            except cp.cuda.memory.OutOfMemoryError:
                a = None
    base = D.get("base") if gl and not mixed else None

    # First and second SQP maps
    if fixed:
        fn = D["sqp_q"] if gl else D["map_q"]
        fn(D, p, q, q1, mixed)
        fn(D, p, q1, q2, mixed)
        E = Z["up"][0]
        ok = _zalExtrapolate(cp, E, q, E, E, q1, q2, Z, base=base, mixed=mixed)
    else:
        fn = D["sqp"] if gl else D["map"]
        if not mixed or not _streamedPair(D, p, q, p1, p2, q1, q2):
            fn(D, p, q, p1, q1, mixed)
            fn(D, p1, q1, p2, q2, mixed)
        ok = _zalExtrapolate(cp, p, q, p1, p2, q1, q2, Z, base=base, mixed=mixed)

    # ZAL extrapolation with exact scoring
    _superQ(D, q1)
    L1, first = _zalScore(D, p, p1, p2, q1, q2, Z, D["likelihood"], L, ok, tol)
    if gl and not mixed and not kernels.scoreImproves(L1, L):
        return _likelihoodBacktrackProposal(
            D, p, q, p1, p2, q1, q2, L, fixed, base=base if ok else (p1, q1)
        )
    return L1, first


### Allocate bounded float64 EM contractions
def _emWorkspace(D):
    cp, K = D["cp"], D["K"]
    n = min(D["N"], 4096)
    size = defaults.SQP_BLAS_WORKSPACE_BYTES - 8 * n * (K + 1)
    m = min(D["M"], 2048, max(1, size // (16 * n + 32 * K)))
    m = m // 32 * 32 if m >= 32 else m
    kern, _ = _compileKernels(
        cp,
        K,
        D["block"],
        ("em_tile_weights", "em_tile_p", "solve_q_em"),
        gl=D.get("gl", False),
        opt=D.get("gl", False),
    )
    return {
        "m": m,
        "n": n,
        "a": cp.empty(m * n, dtype=cp.float64),
        "b": cp.empty(m * n, dtype=cp.float64),
        "pa": cp.empty((m, K), dtype=cp.float64),
        "pb": cp.empty((m, K), dtype=cp.float64),
        "ta": cp.empty((m, K), dtype=cp.float64),
        "tb": cp.empty((m, K), dtype=cp.float64),
        "tq": cp.empty((n, K), dtype=cp.float64),
        "sum": cp.empty(n, dtype=cp.float64),
        **kern,
    }


### Share probability tiles between exact P and Q EM updates
def _blasEmMap(D, p, q, p_out, q_out):
    cp, np = D["cp"], D["np"]
    E = D.get("em", D)
    if "em_blas" not in E:
        E["em_blas"] = _emWorkspace(D)
    W = E["em_blas"]
    if D["mode"] == "resident":
        tiles = ((0, D["M"], D["M"], D["G"]),)
    else:
        tiles = _backendTiles(D)
    q_out.fill(0.0)
    for b, e, _, B in tiles:
        for i in range(b, e, W["m"]):
            j = min(e, i + W["m"])
            pt = p[i:j]
            pa, pb = W["pa"][: j - i], W["pb"][: j - i]
            if p_out is not None:
                pa.fill(0.0)
                pb.fill(0.0)
            for n0 in range(0, D["N"], W["n"]):
                n1 = min(D["N"], n0 + W["n"])
                qt = q[n0:n1]
                size = (j - i) * (n1 - n0)
                a = W["a"][:size].reshape(j - i, n1 - n0)
                c = W["b"][:size].reshape(a.shape)
                cp.matmul(pt, qt.T, out=a)
                W["em_tile_weights"](
                    ((size + 255) // 256,),
                    (256,),
                    (
                        B,
                        np.int32(D["L"]),
                        np.int32(i - b),
                        np.int32(n0),
                        np.int32(j - i),
                        np.int32(n1 - n0),
                        a,
                        c,
                    ),
                )
                if p_out is not None:
                    ta, tb = W["ta"][: j - i], W["tb"][: j - i]
                    cp.matmul(a, qt, out=ta)
                    cp.matmul(c, qt, out=tb)
                    pa += ta
                    pb += tb
                s, t = W["sum"][: n1 - n0], W["tq"][: n1 - n0]
                cp.sum(c, axis=0, out=s)
                a -= c
                cp.matmul(a.T, pt, out=t)
                t += s[:, None]
                q_out[n0:n1] += t
            if p_out is not None:
                W["em_tile_p"](
                    ((pa.size + 255) // 256,), (256,), (np.int32(j - i), pt, pa, pb, p_out[i:j])
                )
    W["solve_q_em"](((D["N"] + 63) // 64,), (64,), (np.int32(D["N"]), q, q_out, q_out))


### Project Q at fixed P using the shared exact EM tiles
def _blasEmQMap(D, p, q, q_out):
    _blasEmMap(D, p, q, None, q_out)


### Prepare EM kernels with shared input and proposal buffers
def _emBackend(D, fixed, kern=None):
    cp, K, block = D["cp"], D["K"], D["block"]
    if K > 16 and D["M"] * D["N"] >= 1 << 20:
        E = {"map_q": _blasEmQMap}
        if not fixed:
            E["map"] = _blasEmMap
        return E
    resident = D["mode"] == "resident"
    gl = D.get("gl", False)
    sfx = "likelihood" if gl else "packed_em"
    q_name = ("update_q_" if resident else "accumulate_q_") + sfx
    p_name = "update_p_" + sfx
    if kern is None:
        names = [q_name]
        if not resident:
            names.append("solve_q_em")
        if not fixed:
            names.append(p_name)
        kern, _ = _compileKernels(cp, K, block, names, gl=gl, opt=gl)
    size = K * (block // 32 if K > 16 else block) * 8
    E = {"q_mem": size}
    if resident:
        E.update(map_q=_residentEmQMap, q_map=kern[q_name])
        if not fixed:
            E.update(
                map=_residentEmMap,
                p_map=kern[p_name],
                q_stream=cp.cuda.Stream(non_blocking=True),
                map_ready=cp.cuda.Event(disable_timing=True),
                q_done=cp.cuda.Event(disable_timing=True),
            )
    else:
        E.update(map_q=_streamedEmQMap, q_em=kern[q_name], q_em_solve=kern["solve_q_em"])
        if not fixed:
            E.update(map=_streamedEmMap, p_em=kern[p_name])
    if not fixed:
        E["p_mem"] = 2 * size
    return E


### Keep exact EM/QN on CUDA with a CPU escape on allocation failure
def _emProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed=False, tol=0.0):
    try:
        # GL backends already own exact EM maps
        if not D.get("gl", False) and "em" not in D:
            D["em"] = _emBackend(D, fixed)
        return _gpuEmProposal(D, p, q, p1, p2, q1, q2, L, fixed, tol)
    except D["cp"].cuda.memory.OutOfMemoryError:
        D.pop("em", None)
        D.pop("em_blas", None)
        _releaseCuda(D["cp"])
    return _cpuEmProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tol)


### Form one exact CPU EM/QN escape from a stalled quadratic map
def _cpuEmProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed=False, tol=0.0):
    from fastmixture2.functions import quasi

    cp, np = D["cp"], D["np"]
    try:
        # Fixed P already has an unchanged host copy
        P0, Q0 = P if fixed else cp.asnumpy(p), cp.asnumpy(q)
        Q1, Q2 = np.empty_like(Q0), np.empty_like(Q0)
        T = np.zeros_like(Q0)
        P1, P2 = (None, None) if fixed else (np.empty_like(P0), np.empty_like(P0))
        quasi(G, P0, Q0, T, P1, P2, Q1, Q2, y)
        if not fixed:
            p1.set(P0)
        q1.set(Q0)
        _superQ(D, q1)
    except MemoryError:
        return float("-inf"), False

    L1 = D["likelihood"](D, p if fixed else p1, q1)
    first = kernels.scoreImproves(L1, L)
    if first and L1 - L > tol:
        return L1, True

    # Compare the second EM map when acceleration stalls or gains little
    if not fixed:
        p2.set(P2)
    q2.set(Q2)
    _superQ(D, q2)
    L2 = D["likelihood"](D, p if fixed else p2, q2)
    if not first or (isfinite(L2) and L2 > L1):
        return L2, False
    return L1, True


### Form and exactly score one device EM/QN proposal
def _gpuEmProposal(D, p, q, p1, p2, q1, q2, L, fixed=False, tol=0.0):
    E = D.get("em", D)
    if fixed:
        E["map_q"](D, p, q, q1)
        _superQ(D, q1)
        E["map_q"](D, p, q1, q2)
        _superQ(D, q2)
        _qn(D["cp"], q, q1, q2, q1)
    else:
        E["map"](D, p, q, p1, q1)
        _superQ(D, q1)
        E["map"](D, p1, q1, p2, q2)
        _superQ(D, q2)
        _qn(D["cp"], q, q1, q2, q1, p, p1, p2, p1)
    _superQ(D, q1)
    L1 = D["likelihood"](D, p if fixed else p1, q1)
    first = kernels.scoreImproves(L1, L)
    if first and L1 - L > tol:
        return L1, True

    # Compare the second EM map before accepting a small accelerated gain
    L2 = D["likelihood"](D, p if fixed else p2, q2)
    if not first or (isfinite(L2) and L2 > L1):
        return L2, False
    return L1, True


### Form and exactly safeguard one SQP proposal
def _likelihoodBacktrackProposal(D, p, q, p1, p2, q1, q2, L, fixed, base=None):
    if base is not None:
        a, b = base
        if not fixed and a is not p1:
            D["cp"].copyto(p1, a)
        if b is not q1:
            D["cp"].copyto(q1, b)
    else:
        if fixed:
            D["sqp_q"](D, p, q, q1)
        else:
            D["sqp"](D, p, q, p1, q1)
    L1 = D["likelihood"](D, p if fixed else p1, q1)
    if kernels.scoreImproves(L1, L):
        return L1, True
    for z in range(1, defaults.LIKELIHOOD_BACKTRACK_STEPS + 1):
        step = 0.5**z
        if not fixed:
            _blend(D["cp"], p2, p, p1, step)
        _blend(D["cp"], q2, q, q1, step)
        _superQ(D, q2)
        L1 = D["likelihood"](D, p if fixed else p2, q2)
        if kernels.scoreImproves(L1, L):
            return L1, False
    return L1, False


### Validate and run a CUDA fit, then release its buffers
def _cudaRun(fn, G, P, Q, q_nrm, y, run, L0, fixed, gl=False):
    import numpy as np

    _validateInputs(G, P, Q, q_nrm, y, gl=gl, fixed=fixed)
    if L0 is not None and not np.isfinite(L0):
        raise ValueError("CUDA initial log-likelihood must be finite")
    cp = _loadCupy()
    try:
        n = int(os.environ.get("OMP_NUM_THREADS", "1"))
        pool = (_CUDA_SCOPE.get() or {}).get("pool") if n > 1 else None
        ctx = (
            nullcontext(pool)
            if pool is not None or n < 2
            else ThreadPoolExecutor(max_workers=n - 1)
        )
        with ctx as pool:
            run = {**run, "_copy_pool": pool}
            return fn(cp, np, G, P, Q, q_nrm, y, run, L0, fixed)
    finally:
        _releaseCuda(cp)


### Copy back, checkpoint, and report one completed CUDA fit
def _finishCuda(D, P, Q, p, q, L, n, conv, status, ts, save, last, fixed, run):
    cv = _foldDeviance(D, p, q) if "fold_deviance" in D else None
    if not fixed:
        p.get(out=P)
    q.get(out=Q)
    if save is not None and n != last:
        save(P, Q, L, n)
    sec = perf_counter() - ts
    res = finishRun(run, L, n, conv, status, sec)
    if cv is not None:
        res.update(cv_dev=cv[0], cv_count=cv[1])
    return res


### Run likelihood SQP/ZAL with automatic CUDA storage
def likelihoodRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    if subset:
        run = {**run, "subset": True}
    return _cudaRun(_likelihoodRun, G, P, Q, q_nrm, y, run, L0, fixed, gl=True)


### Run validated likelihood SQP/ZAL on one CUDA device
def _likelihoodRun(cp, np, G, P, Q, q_nrm, y, run, L0, fixed):
    D = _selectBackend(cp, np, G, P, Q, run, gl=True, fixed=fixed, y=y)
    D["copy_pool"] = run.get("_copy_pool")
    _superQ(D, D["Q"])
    _cudaInfo(cp, D, run)

    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
    mixed = D.get("mixed", D["mode"] == "resident")
    n_mixed = max(0, n_it - n_tail) if mixed and not off else 0
    sub = bool(run.get("subset", False))
    nrm = _fitNormalization(D, q_nrm, run)
    p, q = D["P"], D["Q"]
    L = D["likelihood"](D, p, q) if L0 is None or "y_idx" in D else float(L0)
    p1, p2, q1, q2 = D["p1"], D["p2"], D["q1"], D["q2"]
    Z = D["Z"]
    save = run.get("save")
    last = -1
    if save is not None:
        if "y_idx" in D:
            q.get(out=Q)
        save(P, Q, L, off)
        last = off

    ts = perf_counter()
    quiet = run.get("quiet", False)
    startRun(run, L, fixed, bool(n_mixed), cuda=True)
    lap = perf_counter()
    conv = False
    it = 0
    status = "iteration limit"
    win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
    win_n, win_L = 0, L
    for it in range(1, n_it + 1):
        mixed = it <= n_mixed
        if not mixed:
            _releaseMixed(D)
        L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed, tole * nrm)
        if sub and not kernels.scoreImproves(L1, L):
            status = "subset handoff"
            break

        if mixed and not kernels.scoreImproves(L1, L):
            # Retry weak mixed proposals before exact EM/QN rescue
            zalRestart(Z)
            mixed = False
            n_mixed = it - 1
            _releaseMixed(D)
            L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, False, fixed, tole * nrm)
            logInfo(run, f"Iteration {off + it}: switching to float64 SQP statistics (no gain)")
        if not kernels.scoreImproves(L1, L):
            L1, first = _emProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tole * nrm)
            if np.isfinite(L1) and L1 >= L:
                zalRestart(Z)
                if kernels.scoreImproves(L1, L):
                    logInfo(run, f"Iteration {off + it}: accepted EM/QN rescue")
        if not np.isfinite(L1) or (L1 < L and kernels.scoreImproves(L, L1)):
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = max(0.0, L1 - L)

        # Keep accepted buffers on scoring roundoff
        if L1 >= L:
            if first:
                if not fixed:
                    p, p1 = p1, p
                q, q1 = q1, q
            else:
                if not fixed:
                    p, p2 = p2, p
                q, q2 = q2, q
            L = L1

        if sub and (dL <= tole * nrm or (mixed and it == n_mixed)):
            status = "subset handoff"
            break

        if mixed:
            # Confirm small gains with exact statistics before convergence
            win_n = 0
            if dL <= tole * nrm:
                n_mixed = it
                zalRestart(Z)
                logInfo(
                    run, f"Iteration {off + it}: switching to float64 SQP statistics (small gain)"
                )
        else:
            # Confirm a quiet window with an independent float64 EM map
            if win_n == 0:
                win_L = L - dL
            win_n += 1
            if win_n == win:
                if L - win_L <= win * tole * nrm:
                    if fixed:
                        D["map_q"](D, p, q, q1)
                    else:
                        D["map"](D, p, q, p1, q1)
                    _superQ(D, q1)
                    L1 = D["likelihood"](D, p if fixed else p1, q1)
                    if kernels.scoreImproves(L1, L) and L1 - L > tole * nrm:
                        if not fixed:
                            p, p1 = p1, p
                        q, q1 = q1, q
                        L = L1
                        zalRestart(Z)
                        logInfo(run, f"Iteration {off + it}: accepted final EM improvement")
                    elif not np.isfinite(L1):
                        status = "numerical failure"
                        break
                    else:
                        conv = True
                        status = "converged"
                win_n = 0
        n = off + it
        if save is not None and n % defaults.CHECKPOINT_INTERVAL == 0:
            if not fixed:
                p.get(out=P)
            q.get(out=Q)
            save(P, Q, L, n)
            last = n
        if it % check == 0:
            now = perf_counter()
            if not quiet:
                printProgress(n, L, now - lap)
            elif "phase" in run and run.get("progress") is not None:
                run["progress"](run["phase"], it, n_it)
            lap = now
        if conv:
            break

    n = off + it
    return _finishCuda(D, P, Q, p, q, L, n, conv, status, ts, save, last, fixed, run)


### Run SQP/ZAL with automatic CUDA storage
def sqpRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    if subset:
        run = {**run, "subset": True}
    return _cudaRun(_sqpRun, G, P, Q, q_nrm, y, run, L0, fixed)


### Run validated SQP/ZAL on one CUDA device
def _sqpRun(cp, np, G, P, Q, q_nrm, y, run, L0, fixed):
    D = _selectBackend(cp, np, G, P, Q, run, fixed=fixed, y=y)
    D["copy_pool"] = run.get("_copy_pool")
    _superQ(D, D["Q"])
    _cudaInfo(cp, D, run)

    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
    mixed = D.get("mixed", D["mode"] == "resident")
    n_mixed = max(0, n_it - n_tail) if mixed and not off else 0
    n_exact = n_tail if n_mixed else 1
    sub = bool(run.get("subset", False))
    nrm = _fitNormalization(D, q_nrm, run)
    p, q = D["P"], D["Q"]
    L = D["likelihood"](D, p, q) if L0 is None or "y_idx" in D else float(L0)
    p1, p2, q1, q2 = D["p1"], D["p2"], D["q1"], D["q2"]
    Z = D["Z"]
    save = run.get("save")
    last = -1
    if save is not None:
        if "y_idx" in D:
            q.get(out=Q)
        save(P, Q, L, off)
        last = off

    quiet = run.get("quiet", False)
    startRun(run, L, fixed, bool(n_mixed), cuda=True)
    ts = perf_counter()
    lap = ts
    conv = False
    status = "iteration limit"
    exact = 0
    it = 0
    for it in range(1, n_it + 1):
        mixed = it <= n_mixed
        if not mixed:
            _releaseMixed(D)
        rescued = False
        L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed, tole * nrm)

        if sub and not kernels.scoreImproves(L1, L):
            status = "subset handoff"
            break

        # Retry an unsafe mixed map using full float64 statistics
        if mixed and not kernels.scoreImproves(L1, L):
            zalRestart(Z)
            _releaseMixed(D)
            L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, False, fixed, tole * nrm)
            mixed = False
            n_mixed = it - 1

            logInfo(run, f"Iteration {off + it}: switching to float64 SQP statistics (no gain)")

        if not kernels.scoreImproves(L1, L):
            # Try exact EM/QN before declaring an SQP stall
            rescued = True
            L1, first = _emProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tole * nrm)
            if np.isfinite(L1) and L1 >= L:
                zalRestart(Z)
                mixed = False
                n_mixed = it - 1
                if kernels.scoreImproves(L1, L):
                    logInfo(run, f"Iteration {off + it}: accepted EM/QN rescue")
        if not np.isfinite(L1) or (L1 < L and kernels.scoreImproves(L, L1)):
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = max(0.0, L1 - L)

        # Keep accepted buffers on scoring roundoff
        if L1 >= L:
            if first:
                if not fixed:
                    p, p1 = p1, p
                q, q1 = q1, q
            else:
                if not fixed:
                    p, p2 = p2, p
                q, q2 = q2, q
            L = L1
        exact = 0 if mixed else exact + 1

        if sub and (dL <= tole * nrm or (mixed and it == n_mixed)):
            status = "subset handoff"
            break

        # Check convergence against the exact EM/QN map
        if not mixed and not rescued and exact >= n_exact and dL <= tole * nrm:
            L1, first = _emProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tole * nrm)
            if kernels.scoreImproves(L1, L):
                if first:
                    if not fixed:
                        p, p1 = p1, p
                    q, q1 = q1, q
                else:
                    if not fixed:
                        p, p2 = p2, p
                    q, q2 = q2, q
                dL += L1 - L
                L = L1
                zalRestart(Z)
                logInfo(run, f"Iteration {off + it}: accepted final EM/QN improvement")
            elif not np.isfinite(L1):
                status = "numerical failure"
                break
        n = off + it
        if save is not None and n % defaults.CHECKPOINT_INTERVAL == 0:
            if not fixed:
                p.get(out=P)
            q.get(out=Q)
            save(P, Q, L, n)
            last = n
        if it == 1 or it % check == 0:
            now = perf_counter()
            if not quiet:
                printProgress(n, L, now - lap)
            elif "phase" in run and run.get("progress") is not None:
                run["progress"](run["phase"], it, n_it)
            lap = now
        below = dL <= tole * nrm
        if mixed:
            # Confirm small gains with float64 statistics
            if below:
                n_mixed = it
                zalRestart(Z)
                logInfo(run, f"Iteration {n}: switching to float64 SQP statistics (small gain)")
            continue
        if below and exact >= n_exact:
            conv = True
            status = "converged"
            break

    n = off + it
    return _finishCuda(D, P, Q, p, q, L, n, conv, status, ts, save, last, fixed, run)


_BOOT_CUDA_SOURCE = r"""
#define BK %(components)d
#define GL %(likelihood)d
#if GL
#define DATA float
#else
#define DATA unsigned char
#endif

// Decode selected rows and weight only the shared Q statistics.
extern "C" __global__ void boot_weights(
        const void *G, int M, int N, int L, int m0, int n0,
        double *score, double *weight, const unsigned int *rows,
        const unsigned int *counts, int q_side) {
    tile_weights_impl<double, true>(
        G, M, N, L, m0, n0, score, weight, rows, counts, q_side != 0
    );
}

// Identify entries that contribute to bootstrap EM statistics.
__device__ bool boot_observed(const DATA *G, unsigned int row, int i,
        int N, int stride) {
#if GL
    const float *g = G + ((long long)row * N + i) * 3;
    return !signbit(g[0]) && !gl_flat(g);
#else
    return decode_geno(G + (long long)row * stride, i) != 9;
#endif
}

// Reduce one statistic without atomics.
__device__ double boot_sum(double x) {
    __shared__ double buf[128];
    const int t = threadIdx.x;
    buf[t] = x;
    __syncthreads();
    if (t < 64) buf[t] += buf[t + 64];
    __syncthreads();
    if (t < 32) {
        x = buf[t] + buf[t + 32];
        for (int s = 16; s; s >>= 1) x += __shfl_down_sync(0xffffffff, x, s);
        if (t == 0) buf[0] = x;
    }
    __syncthreads();
    x = buf[0];
    __syncthreads();
    return x;
}

// Score one entry, retaining uniform GL constants.
__device__ double boot_entry(const DATA *G, unsigned int row, int i,
        int N, int stride, double h) {
    const double u = 1.0 - h;
#if GL
    const float *g = G + ((long long)row * N + i) * 3;
    if (signbit(g[0])) return 0.0;
    if (gl_flat(g)) return log(fmax((double)g[0], 1e-300));
    const double a = g[0] * u * u;
    const double b = 2.0 * g[1] * h * u;
    const double c = g[2] * h * h;
    const double den = fmax(a + b + c, 1e-300);
    return log(den);
#else
    const int code = (G[(long long)row * stride + (i >> 2)] >> (2 * (i & 3))) & 3;
    if (code == 1) return 0.0;
    const double d = code == 0 ? 2.0 : (code == 2 ? 1.0 : 0.0);
    return d * log(h) + (2.0 - d) * log(u);
#endif
}

// Form posterior EM weights for an observed bootstrap entry.
__device__ void boot_ratios(const DATA *G, unsigned int row, int i,
        int N, int stride, double h, double &a, double &b) {
#if GL
    const float *g = G + ((long long)row * N + i) * 3;
    gl_ratios(g, h, a, b);
#else
    const double d = decode_geno(G + (long long)row * stride, i);
    a = b = 0.0;
    if (d == 9.0) return;
    a = d / h;
    b = (2.0 - d) / (1.0 - h);
#endif
}

// Form compact P maps or weighted row likelihoods.
template <bool score>
__device__ void boot_p_impl(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    for (int j = blockIdx.x; j < M; j += gridDim.x) {
        const double *pj = p + (long long)j * BK;
        if (w[j] == 0) {
            if (score) {
                if (threadIdx.x == 0) out[j] = 0.0;
            } else {
                for (int k = threadIdx.x; k < BK; k += 128)
                    out[(long long)j * BK + k] = pj[k];
            }
            continue;
        }
        double a[BK] = {}, b[BK] = {}, L = 0.0;
        for (int i = threadIdx.x; i < N; i += 128) {
            if (!score && !boot_observed(G, s[j], i, N, stride)) continue;
            const double *qi = q + (long long)i * BK;
            double h = 0.0;
            for (int k = 0; k < BK; ++k) h += pj[k] * qi[k];
            h = fmax(1e-5, fmin(h, 1.0 - 1e-5));
            if (score) L += boot_entry(G, s[j], i, N, stride, h);
            else {
                double x, y;
                boot_ratios(G, s[j], i, N, stride, h, x, y);
                for (int k = 0; k < BK; ++k) {
                    a[k] += qi[k] * x;
                    b[k] += qi[k] * y;
                }
            }
        }
        if (score) {
            L = boot_sum(L);
            if (threadIdx.x == 0) out[j] = w[j] * L;
        } else {
            for (int k = 0; k < BK; ++k) {
                const double x = boot_sum(a[k]), y = boot_sum(b[k]);
                const double den = pj[k] * (x - y) + y;
                if (threadIdx.x == 0)
                    out[(long long)j * BK + k] = den > 0.0
                        ? fmax(1e-5, fmin(pj[k] * x / den, 1.0 - 1e-5)) : pj[k];
            }
        }
    }
}

extern "C" __global__ void boot_p(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    boot_p_impl<false>(G, s, w, p, q, out, M, N, stride);
}

extern "C" __global__ void boot_score(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    boot_p_impl<true>(G, s, w, p, q, out, M, N, stride);
}

// Accumulate weighted Q statistics across streamed marker tiles.
extern "C" __global__ void boot_q(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    for (int i = blockIdx.x; i < N; i += gridDim.x) {
        const double *qi = q + (long long)i * BK;
        double a[BK] = {};
        for (int j = threadIdx.x; j < M; j += 128) {
            if (w[j] == 0 || !boot_observed(G, s[j], i, N, stride)) continue;
            const double *pj = p + (long long)j * BK;
            double h = 0.0;
            for (int k = 0; k < BK; ++k) h += pj[k] * qi[k];
            h = fmax(1e-5, fmin(h, 1.0 - 1e-5));
            double x, y;
            boot_ratios(G, s[j], i, N, stride, h, x, y);
            for (int k = 0; k < BK; ++k) a[k] += w[j] * (pj[k] * (x - y) + y);
        }
        for (int k = 0; k < BK; ++k) {
            const double x = boot_sum(a[k]);
            if (threadIdx.x == 0) out[(long long)i * BK + k] += x;
        }
    }
}

// Normalize one Q map by its weighted informative statistics.
extern "C" __global__ void boot_solve(const double *q, const double *t,
        double *out, int N) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
            i += blockDim.x * gridDim.x) {
        double sum = 0.0;
        const long long z = (long long)i * BK;
        double den = 0.0;
        for (int k = 0; k < BK; ++k) den += q[z+k] * t[z+k];
        if (!(den > 0.0)) {
            for (int k = 0; k < BK; ++k) out[z+k] = q[z+k];
            continue;
        }
        for (int k = 0; k < BK; ++k) {
            const double x = fmax(1e-5, fmin(q[z+k] * t[z+k] / den, 1.0 - 1e-5));
            out[z+k] = x;
            sum += x;
        }
        for (int k = 0; k < BK; ++k) out[z+k] /= sum;
    }
}

// Weight the P secants by marker multiplicity.
extern "C" __global__ void boot_products(const double *p, const double *p1,
        const double *p2, const unsigned int *w, long long size, double *out) {
    double a = 0.0, b = 0.0;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        const double u = p1[j] - p[j], v = p2[j] - p1[j] - u;
        a += w[j / BK] * u * u;
        b += w[j / BK] * u * v;
    }
    a = boot_sum(a);
    b = boot_sum(b);
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = a;
        out[2 * blockIdx.x + 1] = b;
    }
}
"""


### Allocate reusable weighted-bootstrap buffers
def _bootBackend(cp, np, G, P, Q, y, run):
    M, N = kernels.genotypeShape(G)
    K, fixed = Q.shape[1], run.get("fixed", False)
    gl = kernels.isLikelihood(G)
    key = ("bootstrap", id(cp), cp.cuda.Device().id, K, gl)
    if key not in _CUDA_MODULES:
        src = _CUDA_SOURCE + (_LIKELIHOOD_CUDA_SOURCE if gl else "")
        src += _TILED_CUDA_SOURCE + _BOOT_CUDA_SOURCE
        src = _kernelSource(src, K, _kernelConfiguration(K)[0], gl)
        _CUDA_MODULES[key] = (cp, cp.RawModule(code=src, options=("--std=c++17",)))
    mod = _CUDA_MODULES[key][1]
    D = {"cp": cp, "np": np, "M": M, "N": N, "K": K, "gl": gl, "fixed": fixed}
    D["kern"] = {
        n: mod.get_function(n)
        for n in ("boot_p", "boot_score", "boot_q", "boot_solve", "boot_products")
    }
    _auxKernels(cp)
    D["P"] = cp.empty_like(P)
    if not fixed:
        D["P1"], D["P2"] = cp.empty_like(P), cp.empty_like(P)
    D["Q0"] = cp.asarray(Q)
    for name in ("Q", "Q1", "Q2", "T"):
        D[name] = cp.empty_like(Q)
    for name in ("avg", "var"):
        D[name] = cp.zeros_like(Q)
    D["w"] = cp.empty(M, cp.uint32)
    D["L_row"] = cp.empty(M, cp.float64)
    D["L"] = N if gl else plink.layout(G["data"])[0][1]
    D["red"] = cp.empty((513, 2), cp.float64)
    D["stride"] = np.int32(0 if gl else D["L"])
    D["V"] = cp.asarray(simplexBasis(K))
    D["Z0"] = zalState(P[:0] if fixed else P, Q, lib=cp)
    D["Z"] = D["Z0"].copy()
    _prepareSupervision(D, y)
    _superQ(D, D["Q0"])
    kern = {n: mod.get_function(n) for n in ("tile_outer", "tile_solve")}
    kern["tile_weights"] = mod.get_function("boot_weights")
    r = _tiledRows(M, N, K, not gl)
    while True:
        try:
            D["tiled"] = _tiledWorkspace(D, kern, mixed=False, rows=r)
            break
        except cp.cuda.memory.OutOfMemoryError:
            cp.get_default_memory_pool().free_all_blocks()
            if r == 1:
                raise
            r = max(1, r // 2)
    D["gq"] = D["hq"] = None
    kp = K * (K + 1) // 2
    if 8 * N * (K + kp) <= defaults.GPU_BOOT_STAT_BYTES:
        try:
            D["gq"] = cp.empty((N, K), cp.float64)
            D["hq"] = cp.empty((N, kp), cp.float64)
        except cp.cuda.memory.OutOfMemoryError:
            D["gq"] = D["hq"] = None
            cp.get_default_memory_pool().free_all_blocks()

    # Retain genotypes when they fit, otherwise gather only sampled rows
    src = G["data"]
    shape, dt, size = plink.layout(src)
    free = cp.cuda.runtime.memGetInfo()[0]
    cap = run.get("boot_bytes", min(256 << 20, int(free * 0.25)))
    if size <= int(free * 0.75) and "boot_bytes" not in run:
        try:
            D["G"] = _deviceData(cp, src)
            D["s"] = cp.empty(M, cp.uint32)
            return D
        except cp.cuda.memory.OutOfMemoryError:
            D.pop("G", None)
            D.pop("s", None)
            cp.get_default_memory_pool().free_all_blocks()
    row = size // shape[0]
    if cap < row and "boot_bytes" not in run and D["gq"] is not None:
        D["gq"] = D["hq"] = None
        cp.get_default_memory_pool().free_all_blocks()
        free = cp.cuda.runtime.memGetInfo()[0]
        cap = min(256 << 20, int(free * 0.25))
    if cap < row:
        raise ValueError("CUDA bootstrap has insufficient memory for one input row")
    chunk = min(M, cap // row)
    while True:
        try:
            D["B"] = cp.empty((chunk, *shape[1:]), dt)
            D["idx"] = cp.arange(chunk, dtype=cp.uint32)
            break
        except cp.cuda.memory.OutOfMemoryError:
            D.pop("B", None)
            D.pop("idx", None)
            if chunk == 1:
                if D["gq"] is None:
                    raise
                D["gq"] = D["hq"] = None
            else:
                chunk = max(1, chunk // 2)
            cp.get_default_memory_pool().free_all_blocks()
    D["H"] = np.empty(D["B"].shape, dt)
    D["src"], D["chunk"] = src, chunk
    return D


### Traverse unique sampled markers using bounded transfer buffers
def _bootTiles(D):
    U = len(D["u"])
    if "G" in D:
        yield 0, U, D["G"], D["s"][:U]
        return
    cp = D["cp"]
    for b in range(0, U, D["chunk"]):
        e = min(U, b + D["chunk"])
        H, B = D["H"][: e - b], D["B"][: e - b]
        plink.takeRows(D["src"], D["u"][b:e], out=H)
        B.set(H)
        cp.cuda.get_current_stream().synchronize()
        yield b, e, B, D["idx"][: e - b]


### Score or map one weighted bootstrap state
def _bootScan(D, p, q, p1=None, q1=None):
    cp, np = D["cp"], D["np"]
    score = q1 is None
    N, kern = D["N"], D["kern"]
    if not score:
        D["T"].fill(0)
    for b, e, G, s in _bootTiles(D):
        args = (G, s, D["w"][b:e], p[b:e], q)
        dims = (np.int32(e - b), np.int32(N), D["stride"])
        if score or p1 is not None:
            out = D["L_row"][b:e] if score else p1[b:e]
            kern["boot_score" if score else "boot_p"](
                (min(65535, e - b),), (128,), (*args, out, *dims)
            )
        if not score:
            kern["boot_q"]((min(65535, N),), (128,), (*args, D["T"], *dims))
    if score:
        return cp.sum(D["L_row"][: len(D["u"])]).item()
    kern["boot_solve"]((min(65535, (N + 127) // 128),), (128,), (q, D["T"], q1, np.int32(N)))
    _superQ(D, q1)


### Apply selected-row Q/P SQP maps with weighted Q statistics
def _bootSqpMap(D, p, q, p1, q1):
    cp, W = D["cp"], D["tiled"]
    blas = cp.cuda.cublas
    handle = cp.cuda.device.get_cublas_handle()
    math = blas.getMathMode(handle)
    try:
        blas.setMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
        if D["gq"] is not None:
            D["gq"].fill(0)
            D["hq"].fill(0)
            for m0, m1, G, u in _bootTiles(D):
                w = D["w"][m0:m1]
                for i in range(m0, m1, W["m"]):
                    j = min(i + W["m"], m1)
                    for b in range(0, D["N"], W["n"]):
                        e = min(b + W["n"], D["N"])
                        _tiledStats(
                            D,
                            G,
                            p[i:j],
                            q[b:e],
                            i - m0,
                            b,
                            D["gq"][b:e],
                            D["hq"][b:e],
                            True,
                            False,
                            u,
                            w,
                        )
        for b in range(0, D["N"], W["n"]):
            e = min(b + W["n"], D["N"])
            if D["gq"] is not None:
                g, h = D["gq"][b:e], D["hq"][b:e]
            else:
                g, h = W["g"][: e - b], W["h"][: e - b]
                g.fill(0)
                h.fill(0)
                for m0, m1, G, u in _bootTiles(D):
                    w = D["w"][m0:m1]
                    for i in range(m0, m1, W["m"]):
                        j = min(i + W["m"], m1)
                        _tiledStats(D, G, p[i:j], q[b:e], i - m0, b, g, h, True, False, u, w)
            _tiledSolve(D, q[b:e], q1[b:e], True, g, h)
        _superQ(D, q1)
        if p1 is None:
            return
        for m0, m1, G, u in _bootTiles(D):
            w = D["w"][m0:m1]
            for b in range(m0, m1, W["m"]):
                e = min(b + W["m"], m1)
                g, h = W["g"][: e - b], W["h"][: e - b]
                g.fill(0)
                h.fill(0)
                for i in range(0, D["N"], W["n"]):
                    j = min(i + W["n"], D["N"])
                    _tiledStats(D, G, p[b:e], q1[i:j], b - m0, i, g, h, False, False, u, w)
                _tiledSolve(D, p[b:e], p1[b:e], False, g, h)
    finally:
        blas.setMathMode(handle, math)


### Reuse contiguous compact P history for each bootstrap draw
def _bootHistory(D):
    Z = D["Z0"].copy()
    if not D["fixed"]:
        n, k = len(D["u"]), D["K"]
        for key in ("up", "vp"):
            Z[key] = Z[key].reshape(-1)[: Z["d"] * n * k].reshape(Z["d"], n, k)
    D["Z"] = Z


### Extrapolate compact P and Q with reusable device reductions
def _bootQN(D, p, p1, p2, q, q1, q2):
    cp, np = D["cp"], D["np"]
    kern, red = _auxKernels(cp), D["red"]
    n_p = 0 if D["fixed"] else min(256, (p.size + 127) // 128)
    n_q = min(256, (q.size + 255) // 256)
    c = red[-1]
    if n_p:
        D["kern"]["boot_products"]((n_p,), (128,), (p, p1, p2, D["w"], np.int64(p.size), red))
    kern["qn_products"]((n_q,), (256,), (q, q1, q2, np.int64(q.size), red[n_p:]))
    kern["qn_coefficients"]((1,), (32,), (red, np.int32(n_p), np.int32(n_q), c))
    if n_p:
        kern["qn_update_p"](
            (min(65535, (p.size + 255) // 256),), (256,), (p1, p1, p2, np.int64(p.size), c)
        )
    kern["qn_update_q_wide" if D["K"] > 32 else "qn_update_q"](
        (D["N"],), (32,), (q1, q1, q2, np.int32(D["N"]), np.int32(D["K"]), c[1:])
    )
    _superQ(D, q1)


### Safeguard weighted EM/QN escape maps
def _bootEmStep(D, L):
    cp, U = D["cp"], len(D["u"])
    p, q, q1, q2 = D["P"][:U], D["Q"], D["Q1"], D["Q2"]
    fixed = D["fixed"]
    D["status"] = "stalled optimization"
    p1, p2 = (None, None) if fixed else (D["P1"][:U], D["P2"][:U])
    _bootScan(D, p, q, p1, q1)
    L1 = _bootScan(D, p if fixed else p1, q1)
    if not isfinite(L1):
        D["status"] = "numerical failure"
        return L
    _bootScan(D, p if fixed else p1, q1, p2, q2)
    L2 = _bootScan(D, p if fixed else p2, q2)
    first = True
    if isfinite(L2) and L2 >= L1:
        _bootQN(D, p, p1, p2, q, q1, q2)
        L3 = _bootScan(D, p if fixed else p1, q1)
        first = kernels.scoreImproves(L3, max(L, L2))
        L1 = L3 if first else L2
    if kernels.scoreImproves(L1, L):
        if not fixed:
            cp.copyto(p, p1 if first else p2)
        cp.copyto(q, q1 if first else q2)
        D["status"] = "accepted"
        return L1
    return L


### Safeguard weighted SQP/ZAL with exact scores and an EM/QN escape
def _bootStep(D, L):
    cp, U = D["cp"], len(D["u"])
    p, q, q1, q2 = D["P"][:U], D["Q"], D["Q1"], D["Q2"]
    fixed = D["fixed"]
    if not fixed and D["Z"]["up"].shape[1] != U:
        _bootHistory(D)
    Z = D["Z"]
    p1, p2 = (None, None) if fixed else (D["P1"][:U], D["P2"][:U])
    _bootSqpMap(D, p, q, p1, q1)
    L1 = _bootScan(D, p if fixed else p1, q1)
    if not isfinite(L1) or L1 < L:
        zalRestart(Z)
        return _bootEmStep(D, L)
    _bootSqpMap(D, p if fixed else p1, q1, p2, q2)
    L2 = _bootScan(D, p if fixed else p2, q2)
    first = True
    if isfinite(L2) and L2 >= L1:
        E = Z["up"][0] if fixed else p
        ok = _zalExtrapolate(
            cp, E, q, E if fixed else p1, E if fixed else p2, q1, q2, Z, D["w"][:U]
        )
        _superQ(D, q1)
        L3 = _bootScan(D, p if fixed else p1, q1) if ok else float("-inf")
        first = kernels.scoreImproves(L3, max(L, L2))
        L1 = L3 if first else L2
        if not first:
            zalRestart(Z)
    else:
        zalRestart(Z)
    if kernels.scoreImproves(L1, L):
        if not fixed:
            cp.copyto(p, p1 if first else p2)
        cp.copyto(q, q1 if first else q2)
        D["status"] = "accepted"
        return L1
    zalRestart(Z)
    return _bootEmStep(D, L)


### Run moving-block bootstrap on CUDA and release its device buffers
def bootRun(G, P, Q, y, rng, run):
    import numpy as np

    _bootSettings(run)
    M, N = kernels.genotypeShape(G)
    kernels.validateOptimizerState(
        G,
        P,
        Q,
        np.full(N, 2.0 * M),
        y,
        fixed=run.get("fixed", False),
        likelihood=kernels.isLikelihood(G),
        label="CUDA",
        write=False,
    )
    if kernels.isFoldMasked(G):
        raise ValueError("Bootstrap and CV cannot be combined")
    if run["boot"] < 2:
        raise ValueError("Bootstrap uncertainty requires at least two replicates")
    cp = _loadCupy()
    try:
        return _bootRun(cp, np, G, P, Q, y, rng, run)
    finally:
        _releaseCuda(cp)


### Accumulate Q uncertainty online without copying replicates to the host
def _bootRun(cp, np, G, P, Q, y, rng, run):
    from fastmixture2.functions import bootLoop

    D = _bootBackend(cp, np, G, P, Q, y, run)
    run = dict(run)
    run["boot_status"] = lambda: D.get("status", "accepted")
    if run.get("boot_tole") is not None:
        run["boot_count"] = lambda u, w: kernels.stoppingCountWeighted(G, u, w)
    S = tuple(D[n] for n in ("Q", "Q1", "Q2", "avg", "var"))
    mode = "resident" if "G" in D else "streamed"

    ### Upload compact sampled rows and restore the accepted Q
    def reset(u, w):
        D["u"] = u
        if "s" in D:
            D["s"][: len(u)].set(u)
        D["w"][: len(u)].set(w)
        p = D["P"][: len(u)]
        p.set(P[u])
        cp.copyto(D["Q"], D["Q0"])
        _bootHistory(D)
        D["status"] = "accepted"
        return _bootScan(D, p, D["Q"])

    ### Apply one safeguarded device refit
    def step(L, _u, _w):
        return _bootStep(D, L)

    return bootLoop(D["M"], S, rng, run, reset, step, cp, f"CUDA ({mode})")
