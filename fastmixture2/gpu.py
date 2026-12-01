"""Maximum-likelihood ancestry estimation on NVIDIA GPUs."""

__author__ = "Jonas Meisner"

import os
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from functools import partial
from math import isfinite
from time import perf_counter

from fastmixture2 import defaults, kernels, plink
from fastmixture2.functions import (
    _emMap,
    _swapAccepted,
    _validateBoot,
    _zalScore,
    _zalSolve,
    finishRun,
    logInfo,
    printProgress,
    startRun,
    zalRestart,
    zalState,
)

_CUDA_COMMON = r"""
#ifndef FM_COMMON_HELPERS
#define FM_COMMON_HELPERS
#define FM_K %(components)d
#define FM_BLOCK %(block_size)d
#define FM_Q_TILE (FM_K > 44 ? 32 : FM_K)

// Return a quiet double NaN without relying on host math macros
__device__ __forceinline__ double fm_qnan() {
    return __longlong_as_double(0x7ff8000000000000LL);
}

__device__ __forceinline__ bool gl_flat_triplet(float l0, float l1, float l2) {
    return l0 == l1 && l1 == l2;
}
__device__ __forceinline__ bool gl_flat(const float *gl) {
    return gl_flat_triplet(gl[0], gl[1], gl[2]);
}

// Reduce one value across threads in a block into thread 0
__device__ __forceinline__ double block_sum(
        double val, double *shared, int tid = threadIdx.x, int width = blockDim.x) {
    for (int d = 16; d > 0; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) shared[warp] = val;
    __syncthreads();
    if (warp == 0) {
        const int warps = width >> 5;
        val = lane < warps ? shared[lane] : 0.0;
        for (int d = warps >> 1; d > 0; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
    }
    return val;
}

// Decode one packed PLINK call
__device__ __forceinline__ int decode_geno(const unsigned char *row, int i) {
    const unsigned char g = (row[i >> 2] >> (2 * (i & 3))) & 3;
    return g == 0 ? 2 : (g == 2 ? 1 : (g == 3 ? 0 : 9));
}

// Accumulate a 4-way unrolled dot product with fixed Q stride
template <int stride = 1>
__device__ __forceinline__ double dot4(
        const double *p, const double *q, int width = FM_K, double h = 0.0) {
    int k = 0;
    #pragma unroll
    for (; k + 4 <= width; k += 4) {
        h += p[k] * q[k * stride];
        h += p[k + 1] * q[(k + 1) * stride];
        h += p[k + 2] * q[(k + 2) * stride];
        h += p[k + 3] * q[(k + 3) * stride];
    }
    for (; k < width; ++k) h += p[k] * q[k * stride];
    return h;
}

// Fifteen binomial factors stay normal at the 1e-20 probability bound
__device__ __forceinline__ void packed_score_group(
        int g, double h, double &val, double &prod, int &count) {
    const double u = 1.0 - h;
    prod *= g == 0 ? u * u : g == 2 ? h * h : h * u;
    if (++count == 15) {
        val += log(prod);
        prod = 1.0;
        count = 0;
    }
}

// Flush accumulated linear homozygote and heterozygote products safely
__device__ __forceinline__ void flush_packed_score(
        double &val, double &p2, double &p1) {
    const double prod = (p2 * p2) * p1;
    if (prod != 1.0) {
        val += prod >= 1e-300 ? log(prod) : 2.0 * log(p2) + log(p1);
    }
    p2 = 1.0;
    p1 = 1.0;
}

// Accumulate one call into linear homozygote or heterozygote products
__device__ __forceinline__ void packed_score_step(
        int g, double h, double &val, double &p2, double &p1) {
    if (h >= 1e-10 && h <= 1.0 - 1e-10) {
        if (g == 0) p2 *= 1.0 - h;
        else if (g == 2) p2 *= h;
        else p1 *= h * (1.0 - h);
        return;
    }
    if (!isfinite(h)) {
        val = fm_qnan();
        return;
    }
    h = h < 1e-10 ? 1e-10 : 1.0 - 1e-10;
    if (g == 0) p2 *= 1.0 - h;
    else if (g == 2) p2 *= h;
    else p1 *= h * (1.0 - h);
}

// Clamp one float64 likelihood probability
__device__ __forceinline__ double gl_clamp(double x) {
    return fmin(fmax(x, 1e-5), 1.0 - 1e-5);
}

// Normalize exact Q statistics with the shared bounds
__device__ __forceinline__ void em_normalize(
        const double *q, const double *stat, int stride, double *out) {
    double raw = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) raw += q[k] * stat[k * stride];
    if (!(raw > 0.0)) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) out[k] = q[k];
        return;
    }
    const double inv_raw = 1.0 / raw;
    double sum = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const double x = gl_clamp(q[k] * stat[k * stride] * inv_raw);
        out[k] = x;
        sum += x;
    }
    const double inv_sum = 1.0 / sum;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) out[k] *= inv_sum;
}

// Evaluate one informative likelihood triplet at its allele probability
__device__ __forceinline__ double gl_value_prob(
        float l0f, float l1f, float l2f, double h) {
    if (!isfinite(h)) return fm_qnan();
    h = gl_clamp(h);
    const double u = 1.0 - h;
    const double l0 = (double)l0f, l1 = (double)l1f, l2 = (double)l2f;
    return fmax(l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300);
}

// Skip parameter products for exactly uniform likelihoods
template <int stride = 1>
__device__ __forceinline__ double gl_value(
        float l0f, float l1f, float l2f, const double *p, const double *q) {
    if (gl_flat_triplet(l0f, l1f, l2f)) return fmax((double)l0f, 1e-300);
    return gl_value_prob(l0f, l1f, l2f, dot4<stride>(p, q));
}

// Keep tiny terms outside the bounded product
__device__ __forceinline__ void gl_score_group(
        double v, double &val, double &prod, int &count) {
    if (!isfinite(v)) {
        val = fm_qnan();
        return;
    }
    if (v < 1e-35) {
        val += log(v);
        return;
    }
    prod *= v;
    if (++count == 8) {
        val += log(prod);
        prod = 1.0;
        count = 0;
    }
}

// Evaluate exact packed-genotype or likelihood log-likelihood rows
template <bool likelihood>
__device__ __forceinline__ void loglike_impl(
        const void *data, int M, int N, int L,
        const double *P, const double *Q, double *out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const double *p = P + (long long)m * FM_K;
    double val = 0.0;
    if constexpr (likelihood) {
        double prod = 1.0;
        int count = 0;
        for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
            const float *x = (const float *)data + ((long long)m * N + n) * 3;
            if (signbit(x[0])) continue;
            const double *q = Q + (long long)n * FM_K;
            gl_score_group(gl_value(x[0], x[1], x[2], p, q), val, prod, count);
        }
        if (count) val += log(prod);
    } else {
        double pv[FM_K <= 16 ? FM_K : 1];
        if constexpr (FM_K <= 16) {
            #pragma unroll
            for (int k = 0; k < FM_K; ++k) pv[k] = p[k];
        }
        const double *prow = FM_K <= 16 ? pv : p;
        const unsigned char *row = (const unsigned char *)data + (long long)m * L;
        double p2 = 1.0, p1 = 1.0;
        int step = 0;
        for (int n0 = 0; n0 < N; n0 += FM_BLOCK) {
            const int n = n0 + threadIdx.x;
            if (n < N) {
                const int geno = decode_geno(row, n);
                if (geno != 9) {
                    const double *q = Q + (long long)n * FM_K;
                    packed_score_step(geno, dot4<1>(prow, q), val, p2, p1);
                }
            }
            if (++step == 30) {
                flush_packed_score(val, p2, p1);
                step = 0;
            }
        }
        if (step) flush_packed_score(val, p2, p1);
    }
    extern __shared__ double sh_ll[];
    val = block_sum(val, sh_ll);
    if (threadIdx.x == 0) out[m] = val;
}

#if FM_K >= 16
// Share Q slabs across four independent marker reductions
template <bool likelihood, bool weighted = false>
__device__ __forceinline__ void loglike_shared_impl(
        const void *data, int M, int N, int L,
        const double *P, const double *Q, double *out,
        const unsigned int *s = nullptr, const unsigned int *w = nullptr) {
    const long long first = (long long)blockIdx.x * 4;
    if (first >= M) return;
    const int tid = threadIdx.x %% FM_BLOCK;
    const int group = threadIdx.x / FM_BLOCK;
    const long long m = first + group;
    unsigned int wm = 1U;
    if constexpr (weighted) {
        wm = m < M ? w[m] : 0U;
    }
    const bool active = m < M && (!weighted || wm != 0U);
    long long row = 0;
    if (active) {
        if constexpr (weighted) row = (long long)s[m];
        else row = m;
    }
    __shared__ double ps[4 * FM_K];
    __shared__ double qs[FM_Q_TILE * (FM_BLOCK + 1)];
    for (int i = threadIdx.x; i < 4 * FM_K; i += 4 * FM_BLOCK) {
        ps[i] = first + i / FM_K < M ? P[first * FM_K + i] : 0.0;
    }
    __syncthreads();
    const double *p = ps + group * FM_K;
    double val = 0.0, prod = 1.0, p1 = 1.0;
    int count = 0;
    for (int n0 = 0; n0 < N; n0 += FM_BLOCK) {
        const int n = n0 + tid;
        int geno = 9;
        float l0f = 0.0f, l1f = 0.0f, l2f = 0.0f;
        bool obs = false, flat = false;
        if constexpr (likelihood) {
            if (active && n < N) {
                const float *x = (const float *)data + (row * N + n) * 3;
                l0f = x[0];
                if (!signbit(l0f)) {
                    l1f = x[1];
                    l2f = x[2];
                    obs = true;
                    flat = gl_flat_triplet(l0f, l1f, l2f);
                }
            }
        } else {
            geno = (active && n < N)
                ? decode_geno((const unsigned char *)data + row * L, n) : 9;
            obs = geno != 9;
        }
        double h = 0.0;
        for (int k0 = 0; k0 < FM_K; k0 += FM_Q_TILE) {
            const int kw = FM_K - k0 < FM_Q_TILE ? FM_K - k0 : FM_Q_TILE;
            if (kw == FM_Q_TILE) {
                for (int i = threadIdx.x; i < FM_BLOCK * FM_Q_TILE; i += 4 * FM_BLOCK) {
                    const int dn = i / FM_Q_TILE, dk = i %% FM_Q_TILE;
                    const int qn = n0 + dn;
                    qs[dk * (FM_BLOCK + 1) + dn] =
                        qn < N ? Q[(long long)qn * FM_K + k0 + dk] : 0.0;
                }
            } else if constexpr (FM_K %% FM_Q_TILE != 0) {
                constexpr int rem = FM_K %% FM_Q_TILE ? FM_K %% FM_Q_TILE : 1;
                for (int i = threadIdx.x; i < FM_BLOCK * rem; i += 4 * FM_BLOCK) {
                    const int dn = i / rem, dk = i %% rem;
                    const int qn = n0 + dn;
                    qs[dk * (FM_BLOCK + 1) + dn] =
                        qn < N ? Q[(long long)qn * FM_K + k0 + dk] : 0.0;
                }
            }
            __syncthreads();
            if (obs && !flat) h = dot4<FM_BLOCK + 1>(p + k0, qs + tid, kw, h);
            __syncthreads();
        }
        if (obs) {
            if constexpr (likelihood) {
                gl_score_group(
                    flat ? fmax((double)l0f, 1e-300) : gl_value_prob(l0f, l1f, l2f, h),
                    val, prod, count
                );
            } else if constexpr (weighted) {
                if (!isfinite(h)) val = fm_qnan();
                else packed_score_group(geno, gl_clamp(h), val, prod, count);
            } else {
                packed_score_step(geno, h, val, prod, p1);
            }
        }
        if constexpr (!likelihood && !weighted) {
            if (++count == 30) {
                flush_packed_score(val, prod, p1);
                count = 0;
            }
        }
    }
    if constexpr (!likelihood && !weighted) {
        if (count) flush_packed_score(val, prod, p1);
    } else if (count) {
        val += log(prod);
    }
    extern __shared__ double sh_ll[];
    val = block_sum(val, sh_ll + group * (FM_BLOCK / 32), tid, FM_BLOCK);
    if (tid == 0 && m < M) {
        if constexpr (weighted) out[m] = active ? (double)wm * val : 0.0;
        else out[m] = val;
    }
}
#endif

// Count observed alleles or informative likelihood triplets per sample
template <bool likelihood>
__device__ __forceinline__ void count_samples_impl(
        const void *data, int M, int N, int L, double *out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const long long n = (long long)blockIdx.x * 32 + lane;
    unsigned int count = 0;
    if (n < N) {
        for (int m = warp; m < M; m += warps) {
            if constexpr (likelihood) {
                const float *x = (const float *)data + ((long long)m * N + n) * 3;
                if (!signbit(x[0]) && !gl_flat(x)) ++count;
            } else {
                const unsigned char *row = (const unsigned char *)data + (long long)m * L;
                count += (unsigned int)(decode_geno(row, (int)n) != 9);
            }
        }
    }
    extern __shared__ unsigned int sh_cnt[];
    sh_cnt[threadIdx.x] = count;
    __syncthreads();
    if (warp == 0 && n < N) {
        unsigned int total = 0;
        for (int w = 0; w < warps; ++w) total += sh_cnt[w * 32 + lane];
        out[n] += 2.0 * (double)total;
    }
}
#endif
"""

_CUDA_SOURCE = (
    _CUDA_COMMON
    + r"""
#define FM_HESSIAN (FM_K * (FM_K + 1) / 2)
#define FM_STATS (FM_K + FM_HESSIAN)
#define FM_Q_SIZE (FM_K + 2)
#define FM_P_SIZE (FM_K + 1)
#if FM_K >= 8
#define FM_STAT_INDEX(index) (index)
#else
#define FM_STAT_INDEX(index) ((index) * FM_BLOCK)
#endif

// Compute signed GL gradients and curvature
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
    const T c = T(2) / den;
    score = ((l1 - l0) + a * h) * c;
    weight = score * score - a * c;
}

// Index the packed upper Hessian triangle
__device__ __forceinline__ int hess_idx(int i, int j) {
    return i * FM_K - i * (i - 1) / 2 + j - i;
}

// Form the score and curvature of one observed call in float32 or float64
template <typename T>
__device__ __forceinline__ void packed_derivatives(int g, T h, T &s, T &w) {
    const T eps = sizeof(T) == 4 ? T(1e-7) : T(1e-10);
    h = fmax(fmin(h, T(1) - eps), eps);
    const T u = T(1) - h;
    const T inv = T(1) / (h * u);
    const T ih = u * inv, ia = h * inv;
    const T s1 = T(g) * ih, s0 = T(2 - g) * ia;
    s = s1 - s0;
    w = s1 * ih + s0 * ia;
}

// Decode scores and signed curvature in bounded probability tiles
template <typename T, bool selected = false, bool indexed = false>
__device__ void tile_weights_impl(
        const void *data, int M, int N, int L, int m0, int n0,
        T *score, T *weight, const double *P = nullptr, const double *Q = nullptr,
        const unsigned int *rows = nullptr, const unsigned int *counts = nullptr,
        bool q_side = false, const int *col_idx = nullptr) {
    const long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)M * N;
    if (z >= total) return;
    const int i = total <= 0xffffffffLL
        ? (int)((unsigned int)z / (unsigned int)N) : (int)(z / N);
    const int j = (int)(z - (long long)i * N);
    const int m = m0 + i;
    const int n = indexed ? col_idx[j] : (n0 + j);
    if constexpr (selected) {
        if (counts[m] == 0) {
            score[z] = weight[z] = T(0);
            return;
        }
    }
    const unsigned int row = selected ? rows[m] : m;
#if !%(likelihood)d
    (void)P;
    (void)Q;
    const int g = decode_geno((const unsigned char *)data + (long long)row * L, n);
    if (g == 9) {
        score[z] = weight[z] = T(0);
        return;
    }
    packed_derivatives(g, score[z], score[z], weight[z]);
#else
    const float *gl = (const float *)data + ((long long)row * L + n) * 3;
    if (signbit(gl[0]) || gl_flat(gl)) {
        score[z] = weight[z] = T(0);
        return;
    }
    T s, w;
    if constexpr (sizeof(T) == 4) {
        if (!(score[z] >= 1e-3f && score[z] <= 1.0f - 1e-3f)) {
            double h = 0.0, ad, bd;
            for (int k = 0; k < FM_K; ++k) {
                h += P[(long long)i * FM_K + k] * Q[(long long)j * FM_K + k];
            }
            gl_derivatives(gl, h, ad, bd);
            s = T(ad);
            w = T(bd);
        } else {
            gl_derivatives(gl, score[z], s, w);
        }
    } else {
        (void)P;
        (void)Q;
        gl_derivatives(gl, score[z], s, w);
    }
    score[z] = s;
    weight[z] = w;
#endif
    if constexpr (selected) {
        if (q_side) {
            score[z] *= T(counts[m]);
            weight[z] *= T(counts[m]);
        }
    }
}

#if %(likelihood)d
extern "C" __global__ void likelihood_weights32(
        const void *G, int M, int N, int L, int m0, int n0,
        float *s, float *w, const double *P, const double *Q) {
    tile_weights_impl<float, false>(G, M, N, L, m0, n0, s, w, P, Q);
}
#endif

// Hash one genotype entry for reproducible CV assignment
__device__ __forceinline__ unsigned long long fold_hash(
        unsigned long long index, unsigned long long seed) {
    unsigned long long x = index + seed + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Return whether one genotype entry belongs to the held-out CV fold
__device__ __forceinline__ bool fold_masked(
        long long m, int n, int N, int fold, int folds, unsigned long long seed) {
    const unsigned long long entry = (unsigned long long)m * N + n;
    return __umul64hi(fold_hash(entry, seed), (unsigned long long)folds)
        == (unsigned long long)fold;
}

#if !%(likelihood)d
// Convert one probability tile to called-genotype score and curvature
extern "C" __global__ void tile_weights32(
        const void *G, int M, int N, int L, int m0, int n0, float *s, float *w) {
    tile_weights_impl<float, false>(G, M, N, L, m0, n0, s, w);
}

extern "C" __global__ void weights32_idx(
        const void *G, int M, int N, int L, int m0, const int *idx, float *s, float *w) {
    tile_weights_impl<float, false, true>(
        G, M, N, L, m0, 0, s, w, nullptr, nullptr, nullptr, nullptr, false, idx
    );
}

// Mask held-out calls in the device tile
extern "C" __global__ void mask_packed_fold(
        unsigned char *B, int M, int N, int L, long long m0,
        int fold, int folds, unsigned long long seed) {
    const long long size = (long long)M * L;
    for (long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            z < size; z += (long long)blockDim.x * gridDim.x) {
        const int m = (int)(z / L);
        const int b = (int)(z - (long long)m * L);
        unsigned char v = B[z];
        #pragma unroll
        for (int pos = 0; pos < 4; ++pos) {
            const int n = 4 * b + pos;
            if (n < N && fold_masked(m0 + m, n, N, fold, folds, seed)) {
                const int shift = 2 * pos;
                v = (v & ~(3U << shift)) | (1U << shift);
            }
        }
        B[z] = v;
    }
}

// Count observed alleles in one resident or streamed packed tile
extern "C" __global__ void count_packed_samples(
        const unsigned char *B, int M, int N, int L, double *out) {
    count_samples_impl<false>(B, M, N, L, out);
}
#else
// Mark held-out likelihood triplets in private device storage
extern "C" __global__ void mask_likelihood_fold(
        float *gl, int M, int N, long long m0,
        int fold, int folds, unsigned long long seed) {
    const long long size = (long long)M * N;
    for (long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            z < size; z += (long long)blockDim.x * gridDim.x) {
        const int m = (int)(z / N);
        const int n = (int)(z - (long long)m * N);
        if (fold_masked(m0 + m, n, N, fold, folds, seed)) {
            // Preserve float32 payloads with an idempotent sign-bit tag
            gl[3 * z] = __uint_as_float(__float_as_uint(gl[3 * z]) | 0x80000000U);
        }
    }
}
#endif

#if FM_K <= 16
// Sweep one quadratic-program tableau pivot
__device__ __forceinline__ void sweep(
        double *tab, int n, int piv, double *tmp,
        bool undo) {
    const double p = tab[piv * n + piv];
    if (!isfinite(p) || p == 0.0) return;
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

// Solve one bounded active-set quadratic program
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
        const double pv = tab[i * size + i];
        if (!isfinite(diag[i]) || diag[i] <= 0.0 || !isfinite(pv) || pv < diag[i] * rank) return 0;
        sweep(tab, size, i, tmp, false);
        swept[i] = 1;
    }
    for (int i = n; i < n + c; ++i) {
        const double pv = tab[i * size + i];
        if (!isfinite(pv) || pv >= 0.0) return 0;
        sweep(tab, size, i, tmp, false);
    }

    // Walk to each bound until the active set is stationary
    for (int it = 1; it <= 1000; ++it) {
        double step = 1.0;
        int hit = -1;
        for (int i = 0; i < n; ++i) {
            if (swept[i]) {
                const double d = tab[i * size + size - 1];
                if (!isfinite(d)) return 0;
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
        if (hit >= 0) {
            const double pv = tab[hit * size + hit];
            if (isfinite(pv) && fabs(pv) * diag[hit] > tol) {
                sweep(tab, size, hit, tmp, true);
                swept[hit] = 0;
                continue;
            }
        }

        bool again = false;
        for (int i = 0; i < n; ++i) {
            const double d = tab[i * size + size - 1];
            if (!isfinite(d)) return 0;
            const bool viol =
                (d > 0.0 && x[i] + dlt[i] <= eps) ||
                (d < 0.0 && x[i] + dlt[i] >= 1.0 - eps);
            if (!swept[i] && viol) {
                const double pv = tab[i * size + i];
                if (!isfinite(pv) || pv < diag[i] * rank) continue;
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

// Constrain one ancestry row for the selected input model
#if !%(likelihood)d
__device__ __forceinline__ void project_q(double *x) {
    double total = 0.0;
    for (int i = 0; i < FM_K; ++i) {
        x[i] = fmin(fmax(x[i], 1e-5), 1.0 - 1e-5);
        total += x[i];
    }
    const double inv = total > 0.0 ? 1.0 / total : 0.0;
    const double unif = 1.0 / FM_K;
    for (int i = 0; i < FM_K; ++i) {
        x[i] = total > 0.0 ? x[i] * inv : unif;
    }
}

#else
__device__ __forceinline__ void project_q_buf(double *x, int *idx) {
    const double floor = 1e-5;
    const double target = 1.0 - FM_K * floor;
    double total = 0.0;
    double tau = 0.0;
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

__device__ __forceinline__ void project_q(double *x) {
    int idx[FM_K];
    project_q_buf(x, idx);
}

#endif

// Bound one SQP trust proposal
__device__ __forceinline__ bool trust_proposal(const double *x, double *out) {
    double w = 0.0;
    for (int k = 0; k < FM_K; ++k) {
        w = fmax(w, fabs(out[k] - x[k]));
    }
    if (!(w > %(likelihood_trust_radius).17g)) return false;
    const double scale = %(likelihood_trust_radius).17g / w;
    for (int k = 0; k < FM_K; ++k) {
        out[k] = x[k] + scale * (out[k] - x[k]);
    }
    return true;
}

#if FM_K <= 16
// Keep P solves separate to preserve native reduced statistics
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

// Keep Q solves separate to preserve native reduced statistics
__device__ __noinline__ void solve_q(
        const double *hess, const double *grad, const double *x, double *out) {
    double tab[FM_Q_SIZE * FM_Q_SIZE];
    double diag[FM_Q_SIZE];
    double tmp[FM_Q_SIZE];
    unsigned char swept[FM_K];
    double dlt[FM_K];
    double a[FM_K];
    for (int i = 0; i < FM_Q_SIZE * FM_Q_SIZE; ++i) tab[i] = 0.0;
    const double sk = sqrt((double)FM_K);
    const double inv_sk = -1.0 / sk;
    double sa = 0.0;
    for (int i = 0; i < FM_K; ++i) {
        double rs = 0.0;
        for (int j = 0; j < FM_K; ++j) rs += hess[i * FM_K + j];
        a[i] = inv_sk * rs;
        sa += a[i];
    }
    const double scale = (sa + sk * a[0]) / (sk * (1.0 + sk));
    const double b0 = -sa / sk;
    double norm = fabs(b0);
    for (int i = 1; i < FM_K; ++i) norm += fabs(a[i] - scale);
    double reg = fmax(2.0 * (norm - 2.0 * fabs(b0)) / FM_K, 0.0);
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

// Accumulate called-genotype P or Q statistics in float32 or float64
template <typename T, bool q_side>
__device__ __forceinline__ void packed_stats(
        const double *q, const double *p, int geno,
        T *grad, T *hess) {
    const double *x = q_side ? p : q;
    T prob = T(0);
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) prob += T(q[k]) * T(p[k]);
    T score, weight;
    packed_derivatives(geno, prob, score, weight);
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const T xk = T(x[k]), wx = weight * xk;
        grad[k] += score * xk;
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] += wx * T(x[l]);
        }
    }
}

// Accumulate SQP likelihood statistics with exact boundary probabilities
template <typename T>
__device__ __forceinline__ void like_stats(
        const float *gl, const double *p, const double *q,
        const double *feature, T *grad, T *hess) {
    if (signbit(gl[0]) || gl_flat(gl)) return;
    T h = T(0), score, weight;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) h += T(p[k]) * T(q[k]);
    if (sizeof(T) == 4 && !(h >= 1e-3f && h <= 1.0f - 1e-3f)) {
        // Recompute extreme probabilities before taking their complement
        double h64 = 0.0, s, w;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h64 += p[k] * q[k];
        gl_derivatives(gl, h64, s, w);
        score = T(s);
        weight = T(w);
    } else gl_derivatives(gl, h, score, weight);
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const T fk = T(feature[k]), wf = weight * fk;
        grad[k] += score * fk;
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] += wf * T(feature[l]);
        }
    }
}

// Reduce float32 or float64 statistics across one block
template <typename T>
__device__ __forceinline__ void reduce_stats(
        T *shared, const T *grad, const T *hess) {
    const int thread = threadIdx.x;
#if FM_K >= 8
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
            for (int d = warps >> 1; d > 0; d >>= 1) {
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

// Solve one constrained QP and optionally apply the GL trust-region clip
template <bool q_side, bool trust>
__device__ __forceinline__ void solve_and_trust(
        double *H, const double *g, const double *x, double *out) {
    if constexpr (q_side) solve_q(H, g, x, out);
    else solve_p(H, g, x, out);
    if constexpr (trust) {
        if (trust_proposal(x, out)) {
            if constexpr (q_side) project_q(out);
            else for (int k = 0; k < FM_K; ++k) out[k] = gl_clamp(out[k]);
        }
    }
}

// Apply native SQP updates or accumulate Q statistics for either input format
template <typename T, bool likelihood, bool q_side, bool accumulate, bool indexed = false>
__device__ __forceinline__ void sqp_native(
        const void *__restrict__ data, int M, int N, int L,
        const double *__restrict__ P, const double *__restrict__ Q,
        double *__restrict__ out, double *__restrict__ hess_out = nullptr,
        const int *__restrict__ col_idx = nullptr) {
    const int i = blockIdx.x;
    if (i >= (q_side ? N : M)) return;
    const int col = (q_side && indexed) ? col_idx[i] : i;
    T grad[FM_K] = {0};
    T hess[FM_HESSIAN] = {0};
    const double *x = (q_side ? Q : P) + (long long)i * FM_K;
    const unsigned char *row = (!likelihood && !q_side)
        ? (const unsigned char *)data + (long long)i * L : nullptr;
    for (int j = threadIdx.x; j < (q_side ? M : N); j += FM_BLOCK) {
        const double *q = q_side ? x : Q + (long long)j * FM_K;
        const double *p = q_side ? P + (long long)j * FM_K : x;
        if constexpr (likelihood) {
            const long long z = q_side ? (long long)j * N + i : (long long)i * N + j;
            like_stats((const float *)data + z * 3, p, q, q_side ? p : q, grad, hess);
        } else {
            const int geno = decode_geno(
                q_side ? (const unsigned char *)data + (long long)j * L : row,
                q_side ? col : j
            );
            if (geno != 9) packed_stats<T, q_side>(q, p, geno, grad, hess);
        }
    }
    extern __shared__ unsigned char sqp_shared[];
    T *stat = reinterpret_cast<T *>(sqp_shared);
    reduce_stats(stat, grad, hess);
    if (threadIdx.x == 0) {
        if constexpr (accumulate) {
            double *g = out + (long long)i * FM_K;
            double *H = hess_out + (long long)i * FM_HESSIAN;
            for (int k = 0; k < FM_K; ++k) g[k] += (double)stat[FM_STAT_INDEX(k)];
            for (int k = 0; k < FM_HESSIAN; ++k) {
                H[k] += (double)stat[FM_STAT_INDEX(FM_K + k)];
            }
        } else {
            double g[FM_K];
            double H[FM_K * FM_K];
            for (int k = 0; k < FM_K; ++k) {
                g[k] = (double)stat[FM_STAT_INDEX(k)];
                for (int l = k; l < FM_K; ++l) {
                    const double v = (double)stat[FM_STAT_INDEX(FM_K + hess_idx(k, l))];
                    H[k * FM_K + l] = H[l * FM_K + k] = v;
                }
            }
            solve_and_trust<q_side, likelihood>(H, g, x, out + (long long)i * FM_K);
        }
    }
}

// Solve accumulated P or Q statistics in float64
template <bool q_side>
__device__ __forceinline__ void solve_statistics_impl(
        int count, const double *X, const double *grad, const double *hess, double *out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double *H0 = hess + i * FM_HESSIAN;
    double H[FM_K * FM_K];
    for (int k = 0; k < FM_K; ++k) {
        for (int l = k; l < FM_K; ++l) {
            const double v = H0[hess_idx(k, l)];
            H[k * FM_K + l] = H[l * FM_K + k] = v;
        }
    }
    solve_and_trust<q_side, %(likelihood)d != 0>(
        H, grad + i * FM_K, X + i * FM_K, out + i * FM_K
    );
}

extern "C" __global__ void solve_q_statistics(
        int N, const double *Q,
        const double *grad, const double *hess, double *Q_out) {
    solve_statistics_impl<true>(N, Q, grad, hess, Q_out);
}

extern "C" __global__ void solve_p_statistics(
        int M, const double *P, const double *grad, const double *hess,
        double *out) {
    solve_statistics_impl<false>(M, P, grad, hess, out);
}

// Pack one float32 feature tile's upper outer products
extern "C" __global__ void outer32(int N, const float *X, float *out) {
    const int lane = threadIdx.x & 15, grp = threadIdx.x >> 4;
    const long long n = (long long)blockIdx.x * (blockDim.x >> 4) + grp;
    const bool valid = n < N;
    const float *src = X + n * FM_K;
    float *dst = out + n * FM_HESSIAN;
    const float xl = (valid && lane < FM_K) ? src[lane] : 0.0f;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const float xk = __shfl_sync(0xffffffffu, xl, k, 16);
        if (valid && lane >= k && lane < FM_K) {
            dst[hess_idx(k, lane)] = xk * xl;
        }
    }
}

#if !%(likelihood)d
extern "C" __global__ void update_q_packed(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *Q_out) {
    sqp_native<double, false, true, false>(B, M, N, L, P, Q, Q_out);
}

extern "C" __global__ void accumulate_q_packed(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *grad, double *hess) {
    sqp_native<double, false, true, true>(B, M, N, L, P, Q, grad, hess);
}

extern "C" __global__ void update_p_packed(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *P_out) {
    sqp_native<double, false, false, false>(B, M, N, L, P, Q, P_out);
}

extern "C" __global__ void update_q_packed_idx(
        const unsigned char *B, int M, int N, int L, const int *idx,
        const double *P, const double *Q, double *Q_out) {
    sqp_native<double, false, true, false, true>(B, M, N, L, P, Q, Q_out, nullptr, idx);
}

extern "C" __global__ void accumulate_q_packed_idx(
        const unsigned char *B, int M, int N, int L, const int *idx,
        const double *P, const double *Q, double *grad, double *hess) {
    sqp_native<double, false, true, true, true>(B, M, N, L, P, Q, grad, hess, idx);
}

#if FM_K <= 3
extern "C" __global__ __launch_bounds__(FM_BLOCK) void update_q_packed_fp32(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *Q_out) {
    sqp_native<float, false, true, false>(B, M, N, L, P, Q, Q_out);
}

extern "C" __global__ void accumulate_q_packed_fp32(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *grad, double *hess) {
    sqp_native<float, false, true, true>(B, M, N, L, P, Q, grad, hess);
}

extern "C" __global__ __launch_bounds__(FM_BLOCK) void update_p_packed_fp32(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *P_out) {
    sqp_native<float, false, false, false>(B, M, N, L, P, Q, P_out);
}

extern "C" __global__ __launch_bounds__(FM_BLOCK) void update_q_packed_fp32_idx(
        const unsigned char *B, int M, int N, int L, const int *idx,
        const double *P, const double *Q, double *Q_out) {
    sqp_native<float, false, true, false, true>(B, M, N, L, P, Q, Q_out, nullptr, idx);
}

extern "C" __global__ void accumulate_q_packed_fp32_idx(
        const unsigned char *B, int M, int N, int L, const int *idx,
        const double *P, const double *Q, double *grad, double *hess) {
    sqp_native<float, false, true, true, true>(B, M, N, L, P, Q, grad, hess, idx);
}
#endif

#if 2 <= FM_K && FM_K <= 12
// Accumulate one observed call without materializing probability or weight tiles
template <int stride = 1>
__device__ __forceinline__ void fused_stats32(
        int g, const float *x, const float *y, float *a) {
    if (g == 9) return;
    float h = 0.0f;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) h += x[k * stride] * y[k];
    float s, w;
    packed_derivatives(g, h, s, w);
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const float xk = x[k * stride], wx = w * xk;
        a[k] += s * xk;
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            a[FM_K + hess_idx(k, l)] += wx * x[l * stride];
        }
    }
}

// Four warps share 32 samples and accumulate a contiguous marker slice
extern "C" __global__ void fused_q_stats32(
        const unsigned char *B, int M, int N, int L, int m0, int n0,
        const int *idx, const float *P, const float *Q, float *out) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int groups = gridDim.y;
    const int m_beg = (int)(((long long)blockIdx.y * M) / groups);
    const int m_end = (int)(((long long)(blockIdx.y + 1) * M) / groups);
    const int c = blockIdx.x * 32, n = c + lane;
    const int col = n < N ? (idx ? idx[n] : n0 + n) : 0;
    __shared__ union {
        struct {
            float p[128 * FM_K];
            float q[32 * FM_K];
        } in;
        float a[3][FM_STATS][32];
    } sh;
    for (int i = t; i < min(32, N - c) * FM_K; i += 128) sh.in.q[i] = Q[(long long)c * FM_K + i];
    __syncthreads();
    float x[FM_K];
    if (n < N) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) x[k] = sh.in.q[lane * FM_K + k];
    }
    float s[FM_STATS] = {};
    for (int j0 = m_beg; j0 < m_end; j0 += 128) {
        const int m1 = min(128, m_end - j0);
        for (int i = t; i < m1 * FM_K; i += 128) sh.in.p[i] = P[(long long)j0 * FM_K + i];
        __syncthreads();
        if (n < N) {
            for (int j = warp; j < m1; j += 4) {
                const int g = decode_geno(B + (long long)(m0 + j0 + j) * L, col);
                fused_stats32<1>(g, sh.in.p + j * FM_K, x, s);
            }
        }
        __syncthreads();
    }
    if (m_beg >= m_end) __syncthreads();
    if (n < N && warp) {
        #pragma unroll
        for (int k = 0; k < FM_STATS; ++k) sh.a[warp - 1][k][lane] = s[k];
    }
    __syncthreads();
    if (warp == 0 && n < N) {
        float *z = out + ((long long)blockIdx.y * N + n) * FM_STATS;
        #pragma unroll
        for (int k = 0; k < FM_STATS; ++k) {
            z[k] = s[k] + sh.a[0][k][lane] + sh.a[1][k][lane] + sh.a[2][k][lane];
        }
    }
}

// Each warp accumulates one marker over shared sample tiles into float64 stats
extern "C" __global__ void fused_p_stats32(
        const unsigned char *B, int M, int N, int L, int m0, int n0,
        const float *P, const float *Q, double *g64, double *h64, int first) {
    const int t = threadIdx.x, lane = t & 31;
    const int m = blockIdx.x * 4 + (t >> 5);
    __shared__ float q[FM_K * 513];
    float x[FM_K], s[FM_STATS] = {};
    if (m < M) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) x[k] = P[(long long)m * FM_K + k];
    }
    const unsigned char *row = m < M ? B + (long long)(m0 + m) * L : nullptr;
    for (int b = 0; b < N; b += 512) {
        const int n = min(512, N - b);
        for (int i = t; i < n * FM_K; i += 128) {
            q[(i %% FM_K) * 513 + i / FM_K] = Q[(long long)b * FM_K + i];
        }
        __syncthreads();
        if (m < M) {
            for (int j = lane; j < n; j += 32) {
                fused_stats32<513>(decode_geno(row, n0 + b + j), q + j, x, s);
            }
        }
        __syncthreads();
    }
    if (m >= M) return;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        #pragma unroll
        for (int k = 0; k < FM_STATS; ++k) s[k] += __shfl_down_sync(0xffffffff, s[k], d);
    }
    if (lane == 0) {
        double *g = g64 + (long long)m * FM_K;
        double *h = h64 + (long long)m * FM_HESSIAN;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            g[k] = first ? (double)s[k] : g[k] + (double)s[k];
        }
        #pragma unroll
        for (int k = 0; k < FM_HESSIAN; ++k) {
            h[k] = first ? (double)s[FM_K + k] : h[k] + (double)s[FM_K + k];
        }
    }
}
#endif
#else
extern "C" __global__ void sqp_p_likelihood(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, double *__restrict__ out) {
    sqp_native<double, true, false, false>(gl, M, N, N, P, Q, out);
}

extern "C" __global__ void sqp_q_likelihood(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, double *__restrict__ out) {
    sqp_native<double, true, true, false>(gl, M, N, N, P, Q, out);
}

extern "C" __global__ void accumulate_q_sqp_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *grad, double *hess) {
    sqp_native<double, true, true, true>(gl, M, N, N, P, Q, grad, hess);
}

#if FM_K <= 3
extern "C" __global__ __launch_bounds__(FM_BLOCK) void sqp_p_likelihood_fp32(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, double *__restrict__ out) {
    sqp_native<float, true, false, false>(gl, M, N, N, P, Q, out);
}

extern "C" __global__ __launch_bounds__(FM_BLOCK) void sqp_q_likelihood_fp32(
        const float *__restrict__ gl, int M, int N, const double *__restrict__ P,
        const double *__restrict__ Q, double *__restrict__ out) {
    sqp_native<float, true, true, false>(gl, M, N, N, P, Q, out);
}

extern "C" __global__ void accumulate_q_sqp_likelihood_fp32(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *grad, double *hess) {
    sqp_native<float, true, true, true>(gl, M, N, N, P, Q, grad, hess);
}
#endif
#endif

#if FM_K <= 12
// Reduce source groups in float64 before the constrained solve
extern "C" __global__ void fused_reduce32(
        const float *x, int groups, int rows, double *g, double *h, int first) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long size = (long long)rows * FM_STATS;
    if (i >= size) return;
    double s = 0.0;
    for (int j = 0; j < groups; ++j) s += (double)x[(long long)j * size + i];
    const long long r = i / FM_STATS;
    const int k = (int)(i - r * FM_STATS);
    double *out = k < FM_K ? g + r * FM_K + k : h + r * FM_HESSIAN + k - FM_K;
    *out = first ? s : *out + s;
}
#endif

#if FM_K <= 3
// Coalesce float32 Q-side statistics across 32 contiguous samples per 2D tile
extern "C" __global__ void coalesced_q_fp32(
        const void *__restrict__ data, int M, int N, int L, int rows, int n0,
        const int *__restrict__ idx,
        const double *__restrict__ P, const double *__restrict__ Q,
        float *__restrict__ parts) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int n = blockIdx.x * 32 + lane;
    const int col = n < rows ? (idx ? idx[n] : n0 + n) : 0;
    const int m_beg = (int)(((long long)blockIdx.y * M) / gridDim.y);
    const int m_end = (int)(((long long)(blockIdx.y + 1) * M) / gridDim.y);
    __shared__ union {
        float p[64 * FM_K];
        float a[3][FM_STATS][32];
    } sh;
    float q32[FM_K];
#if %(likelihood)d
    double q64[FM_K];
#endif
    if (n < rows) {
        const double *qn = Q + (long long)col * FM_K;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
#if %(likelihood)d
            q64[k] = qn[k];
#endif
            q32[k] = (float)qn[k];
        }
    }
    float s[FM_STATS] = {};
    for (int j0 = m_beg; j0 < m_end; j0 += 64) {
        const int jm = min(64, m_end - j0);
        for (int i = t; i < jm * FM_K; i += 128) sh.p[i] = (float)P[(long long)j0 * FM_K + i];
        __syncthreads();
        if (n < rows) {
            for (int j = warp; j < jm; j += 4) {
                const float *pj = sh.p + j * FM_K;
                float sv, wv;
#if %(likelihood)d
                (void)L;
                const float *gl = (const float *)data + ((long long)(j0 + j) * N + col) * 3;
                if (signbit(gl[0]) || gl_flat(gl)) continue;
                float h = 0.0f;
                #pragma unroll
                for (int k = 0; k < FM_K; ++k) h += pj[k] * q32[k];
                if (!(h >= 1e-3f && h <= 1.0f - 1e-3f)) {
                    double h64 = 0.0, sd, wd;
                    const double *pd = P + (long long)(j0 + j) * FM_K;
                    #pragma unroll
                    for (int k = 0; k < FM_K; ++k) h64 += pd[k] * q64[k];
                    gl_derivatives(gl, h64, sd, wd);
                    sv = (float)sd;
                    wv = (float)wd;
                } else {
                    gl_derivatives(gl, h, sv, wv);
                }
#else
                (void)N;
                const int g = decode_geno(
                    (const unsigned char *)data + (long long)(j0 + j) * L, col
                );
                if (g == 9) continue;
                float h = 0.0f;
                #pragma unroll
                for (int k = 0; k < FM_K; ++k) h += pj[k] * q32[k];
                packed_derivatives(g, h, sv, wv);
#endif
                #pragma unroll
                for (int k = 0; k < FM_K; ++k) {
                    const float xk = pj[k], wx = wv * xk;
                    s[k] += sv * xk;
                    #pragma unroll
                    for (int l = k; l < FM_K; ++l) s[FM_K + hess_idx(k, l)] += wx * pj[l];
                }
            }
        }
        __syncthreads();
    }
    if (n < rows && warp) {
        #pragma unroll
        for (int k = 0; k < FM_STATS; ++k) sh.a[warp - 1][k][lane] = s[k];
    }
    __syncthreads();
    if (n < rows && warp == 0) {
        float *dst = parts + ((long long)blockIdx.y * rows + n) * FM_STATS;
        #pragma unroll
        for (int k = 0; k < FM_STATS; ++k) {
            dst[k] = s[k] + sh.a[0][k][lane] + sh.a[1][k][lane] + sh.a[2][k][lane];
        }
    }
}
#endif

#endif

// Evaluate exact packed-genotype log-likelihood rows
extern "C" __global__ void packed_loglike(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *L_row) {
    loglike_impl<false>(B, M, N, L, P, Q, L_row);
}

#if FM_K >= 16
// Share Q slabs across four independent marker reductions
extern "C" __global__ void packed_loglike_shared(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *L_row) {
    loglike_shared_impl<false>(B, M, N, L, P, Q, L_row);
}
#endif

#if !%(likelihood)d
// Evaluate held-out packed-genotype deviance rows
extern "C" __global__ void deviance_fold_packed(
        const unsigned char *B, int M, int N, int L, long long m0,
        const double *P, const double *Q, int fold, int folds,
        unsigned long long seed, double *out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const unsigned char *row = B + (long long)m * L;
    const double *p = P + (long long)m * FM_K;
    double dev = 0.0, prod = 1.0;
    int terms = 0;
    double count = 0.0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const int geno = decode_geno(row, n);
        if (geno == 9 || !fold_masked(m0 + m, n, N, fold, folds, seed)) continue;
        const double *q = Q + (long long)n * FM_K;
        double h = 0.0;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
        if (!isfinite(h)) {
            dev = fm_qnan();
            count += 1.0;
            continue;
        }
        const double u = 1.0 - h;
        const double v = geno == 0 ? u * u : geno == 2 ? h * h : 4.0 * h * u;

        // Keep products normal and score nearly saturated calls directly
        if (h >= 1e-9 && h <= 1.0 - 1e-9 && v <= 0.999) {
            prod *= v;
            if (++terms == 16) {
                dev -= log(prod);
                prod = 1.0;
                terms = 0;
            }
        } else {
            h *= 2.0;
            const double d = (double)geno;
            if (geno > 0) dev += d * log(fmax(d / h, 1e-10));
            if (geno < 2) dev += (2.0 - d) * log(fmax((2.0 - d) / (2.0 - h), 1e-10));
        }
        count += 1.0;
    }
    if (terms) dev -= log(prod);
    extern __shared__ double shared[];
    dev = block_sum(dev, shared);
    count = block_sum(count, shared + FM_BLOCK / 32);
    if (threadIdx.x == 0) {
        out[2LL * m] = dev;
        out[2LL * m + 1] = count;
    }
}
#endif

// Accumulate FP32 gradient and packed curvature in one FP64 pass
extern "C" __global__ void add_stats32(
        const float *x, int ng, int nh, double *g, double *h, int first) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)ng + nh) return;
    double *out = i < ng ? g + i : h + i - ng;
    *out = first ? (double)x[i] : *out + (double)x[i];
}

"""
)

_TILED_CUDA_SOURCE = r"""
extern "C" __global__ void tile_weights(
        const void *G, int M, int N, int L, int m0, int n0, double *s, double *w) {
    tile_weights_impl(G, M, N, L, m0, n0, s, w);
}

#if !%(likelihood)d
extern "C" __global__ void tile_weights_idx(
        const void *G, int M, int N, int L, int m0, const int *idx, double *s, double *w) {
    tile_weights_impl<double, false, true>(
        G, M, N, L, m0, 0, s, w, nullptr, nullptr, nullptr, nullptr, false, idx
    );
}
#endif

// Write packed upper outer products with coalesced warp stores
template <typename T>
__device__ __forceinline__ void tile_outer_write(const T *xs, T *z) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, warps = blockDim.x >> 5;
    for (int k = warp; k < FM_K; k += warps) {
        const T xk = xs[k];
        const int base = hess_idx(k, k);
        for (int l = k + lane; l < FM_K; l += 32) {
            z[base + (l - k)] = xk * xs[l];
        }
    }
}

// Form packed feature products without a K-squared array per thread
template <typename T>
__device__ void tile_outer_impl(int N, const T *X, T *out) {
    if (blockIdx.x >= N) return;
    __shared__ T xs[FM_K];
    const T *x = X + (long long)blockIdx.x * FM_K;
    for (int k = threadIdx.x; k < FM_K; k += blockDim.x) xs[k] = x[k];
    __syncthreads();
    tile_outer_write(xs, out + (long long)blockIdx.x * FM_HESSIAN);
}
extern "C" __global__ void tile_outer(int N, const double *X, double *out) {
    tile_outer_impl(N, X, out);
}
extern "C" __global__ void tile_outer32(int N, const float *X, float *out) {
    tile_outer_impl(N, X, out);
}

// Round source features before forming their float32 outer products
extern "C" __global__ void tile_cast_outer32(
        int N, const double *X, float *cast, float *out) {
    if (blockIdx.x >= N) return;
    __shared__ float x[FM_K];
    const long long row = (long long)blockIdx.x * FM_K;
    for (int k = threadIdx.x; k < FM_K; k += blockDim.x) {
        cast[row + k] = x[k] = __double2float_rn(X[row + k]);
    }
    __syncthreads();
    tile_outer_write(x, out + (long long)blockIdx.x * FM_HESSIAN);
}

// Sweep a tableau cooperatively without a separate zeroing pass
__device__ void tile_sweep(
        double *tab, int n, int piv, double *tmp, double *a, bool undo) {
    const double p = tab[piv * n + piv];
    if (!isfinite(p) || p == 0.0) { __syncthreads(); return; }
    const double inv = threadIdx.x < n ? 1.0 / p : 0.0;
    const double sgn = undo ? 1.0 : -1.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = i == piv ? sgn : tab[i * n + piv];
        tmp[i] = v;
        a[i] = inv * v;
    }
    __syncthreads();
    const int total = n * n;
    const int di = blockDim.x / n, dj = blockDim.x - di * n;
    int i = threadIdx.x / n, j = threadIdx.x - i * n;
    for (int z = threadIdx.x; z < total; z += blockDim.x) {
        const double cur = (i == piv || j == piv) ? 0.0 : tab[z];
        tab[z] = cur - a[j] * tmp[i];
        i += di;
        j += dj;
        if (j >= n) { j -= n; ++i; }
    }
    __syncthreads();
}

#if FM_K >= 8
// Preserve first nonnegative hits and last negative hits in parallel scans
__device__ __forceinline__ bool tile_hit(double a, int i, double b, int j) {
    return j >= 0 && (i < 0 || (b < 0.0 ? a >= 0.0 || j > i
        : a >= 0.0 && (b < a || (b == a && j < i))));
}
#endif

// Advance the active set to its blocking bound
__device__ __forceinline__ void tile_step(
        double *tab, int n, const double *x, const unsigned char *swept,
        double *dlt, double *tmp, double *a, double &step, int &piv, int &good) {
    const int k = threadIdx.x, last = n - 1;
#if FM_K >= 8
    double v = 1.0;
    int hit = -1;
    bool ok = true;
    for (int j = k; j < FM_K; j += blockDim.x) {
        if (!swept[j]) continue;
        const double d = tab[j * n + last];
        if (!isfinite(d)) {
            ok = false;
        } else {
            const double lim = d > 0.0 ? 1.0 - x[j] - dlt[j] : -x[j] - dlt[j];
            if (fabs(d) > 1e-10 && lim / d < 1.0 && tile_hit(v, hit, lim / d, j)) {
                v = lim / d;
                hit = j;
            }
        }
    }
    if (!__syncthreads_and(ok)) {
        if (k == 0) good = 0, piv = -1;
        __syncthreads();
        return;
    }
    for (int d = 16; d > 0; d >>= 1) {
        const double z = __shfl_down_sync(0xffffffff, v, d);
        const int i = __shfl_down_sync(0xffffffff, hit, d);
        if (tile_hit(v, hit, z, i)) v = z, hit = i;
    }
#if FM_K > 32
    const int nw = min((int)(blockDim.x >> 5), (FM_K + 31) / 32);
    if ((k & 31) == 0 && (k >> 5) < nw) tmp[k >> 5] = v, a[k >> 5] = hit;
    __syncthreads();
    if (k == 0) {
        double v = 1.0;
        piv = -1;
        for (int i = 0; i < nw; ++i) {
            const int j = (int)a[i];
            if (tile_hit(v, piv, tmp[i], j)) v = tmp[i], piv = j;
        }
        step = fmax(v, 0.0);
    }
#else
    if (k == 0) {
        piv = hit;
        step = fmax(v, 0.0);
    }
#endif
    __syncthreads();
    for (int j = k; j < FM_K; j += blockDim.x) {
        if (swept[j]) {
            const double d = tab[j * n + last];
            dlt[j] += step * d;
            tab[j * n + last] = tab[last * n + j] = (1.0 - step) * d;
        }
    }
    __syncthreads();
#else
    if (k == 0) {
        step = 1.0;
        piv = -1;
        for (int i = 0; i < FM_K; ++i) {
            if (!swept[i]) continue;
            const double d = tab[i * n + last];
            if (!isfinite(d)) {
                good = 0;
                piv = -1;
                return;
            }
            const double lim = d > 0.0 ? 1.0 - x[i] - dlt[i] : -x[i] - dlt[i];
            if (fabs(d) > 1e-10 && lim / d < step) {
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

#if FM_K >= 16
#if FM_K <= 255
typedef unsigned char fm_idx_t;
#else
typedef unsigned short fm_idx_t;
#endif

// Traverse an upper triangle (r <= c < dim) cooperatively across block threads
template <typename Fn>
__device__ __forceinline__ void tile_tri_for(int dim, int k, Fn body) {
    const int tri = dim * (dim + 1) / 2;
    const int even = 1 - (dim & 1);
    const int w = dim + even;
    const float inv_w = 1.0f / (float)w;
    int dp = (int)((float)blockDim.x * inv_w);
    int dq = blockDim.x - dp * w;
    if (dq >= w) { dq -= w; ++dp; }
    else if (dq < 0) { dq += w; --dp; }
    int p = (int)((float)k * inv_w);
    int q = k - p * w;
    if (q >= w) { q -= w; ++p; }
    else if (q < 0) { q += w; --p; }
    for (int z = k; z < tri; z += blockDim.x) {
        int r, c;
        if (q >= p + even) {
            r = p;
            c = q - even;
        } else {
            r = dim - even - p;
            c = dim - 1 - q;
        }
        body(r, c);
        p += dp;
        q += dq;
        if (q >= w) { q -= w; ++p; }
    }
}

// Evaluate one KKT stationarity residual across a power-of-two lane subgroup
__device__ __forceinline__ void tile_kkt_row(
        bool active, int k_row, int k_sub, int grp, double nu, const double *g,
        const double *h, double reg, const double *dlt, double &mu, double &z) {
    mu = 0.0;
    z = 0.0;
    if (active) {
        mu = k_sub == 0 ? (nu - g[k_row]) : 0.0;
        z = k_sub == 0 ? (fabs(nu) + fabs(g[k_row])) : 0.0;
        for (int j = k_sub; j < FM_K; j += grp) {
            const double term =
                (h[hess_idx(min(k_row, j), max(k_row, j))] + reg) * dlt[j];
            mu += term;
            z += fabs(term);
        }
    }
    for (int d = grp >> 1; d > 0; d >>= 1) {
        mu += __shfl_down_sync(0xffffffff, mu, d);
        z += __shfl_down_sync(0xffffffff, z, d);
    }
}

// Solve a bounded positive-definite QP cooperatively with U^T D U active sets
__device__ bool tile_pdqp(
        double *tab, int q_side, const double *x, const double *g,
        const double *h, double reg, double rhs_eq, double *diag,
        double *tmp, double *a, double *dlt, unsigned char *swept,
        fm_idx_t *fr, double &step, int &piv) {
    if (blockDim.x < FM_K || (blockDim.x & 31)) return false;
    const int k = threadIdx.x;
    bool valid = true;
    for (int i = k; i < FM_K; i += blockDim.x) {
        const double dg = h[hess_idx(i, i)] + reg;
        diag[i] = dg;
        swept[i] = 0;
        dlt[i] = 0.0;
        if (!isfinite(dg) || !(dg > 0.0) || !isfinite(x[i]) || x[i] < 0.0 || x[i] > 1.0) {
            valid = false;
        }
    }
    if (k == 0 && q_side && !isfinite(rhs_eq)) valid = false;
    if (!__syncthreads_and(valid)) return false;

    // Assign power-of-two lane groups per row for warp reductions
    const int grp_sh = blockDim.x >= 8 * FM_K ? 3
        : (blockDim.x >= 4 * FM_K ? 2 : (blockDim.x >= 2 * FM_K ? 1 : 0));
    const int grp = 1 << grp_sh;
    const int k_row = k >> grp_sh;
    const int k_sub = k & (grp - 1);

    for (int it = 0; it < 8; ++it) {
        if (k == 0) {
            int nf = 0;
            double sb = 0.0;
            for (int i = 0; i < FM_K; ++i) {
                if (!swept[i]) {
                    fr[nf++] = (fm_idx_t)i;
                } else {
                    const double di = swept[i] == 1 ? -x[i] : 1.0 - x[i];
                    dlt[i] = di;
                    sb += di;
                }
            }
            piv = nf;
            tmp[FM_K] = sb;
            a[FM_K] = 0.0;
        }
        __syncthreads();
        const int nf = piv;
        if (!nf && q_side) return false;

        if (nf) {
            // Odd stride avoids shared-memory bank conflicts in column backward solves
            const int ld = nf | 1;
            tile_tri_for(nf, k, [&](int r, int c) {
                tab[r * ld + c] = h[hess_idx((int)fr[r], (int)fr[c])] + reg;
            });
            __syncthreads();

            // Cooperative U^T D U factorization with single-thread reciprocal
            for (int j = 0; j < nf; ++j) {
                bool ok_fac = true;
                if (k == 0) {
                    const double pv = tab[j * ld + j];
                    if (!isfinite(pv) || !(pv > diag[(int)fr[j]] * 1e-12)) {
                        ok_fac = false;
                    } else {
                        const double inv = 1.0 / pv;
                        if (!isfinite(inv)) {
                            ok_fac = false;
                        } else {
                            tab[j * ld + j] = inv;
                            step = inv;
                        }
                    }
                }
                if (!__syncthreads_and(ok_fac)) return false;
                const int m = nf - 1 - j;
                if (!m) break;
                const double inv = step;
                for (int c = j + 1 + k; c < nf; c += blockDim.x) {
                    const double v = tab[j * ld + c];
                    const double u = v * inv;
                    tmp[c] = v;
                    a[c] = u;
                    tab[j * ld + c] = u;
                }
                __syncthreads();
                tile_tri_for(m, k, [&](int r, int c) {
                    const int ii = j + 1 + r, cc = j + 1 + c;
                    tab[ii * ld + cc] -= tmp[ii] * a[cc];
                });
                __syncthreads();
            }

            // Assemble free-variable RHS across lane groups
            if (nf == FM_K) {
                for (int r = k; r < nf; r += blockDim.x) {
                    tmp[r] = g[r];
                    if (q_side) a[r] = 1.0;
                }
            } else {
                double z = 0.0;
                if (k_row < nf) {
                    const int ia = (int)fr[k_row];
                    z = k_sub == 0 ? g[ia] : 0.0;
                    for (int i = k_sub; i < FM_K; i += grp) {
                        if (swept[i]) {
                            z -= (h[hess_idx(min(ia, i), max(ia, i))] + reg) * dlt[i];
                        }
                    }
                }
                for (int d = grp >> 1; d > 0; d >>= 1) {
                    z += __shfl_down_sync(0xffffffff, z, d);
                }
                if (k_row < nf && k_sub == 0) {
                    tmp[k_row] = z;
                    if (q_side) a[k_row] = 1.0;
                }
            }
            __syncthreads();

            // Block-parallel forward, diagonal, and backward U^T D U solves
            for (int i = 0; i < nf - 1; ++i) {
                const double zb = tmp[i];
                const double zv = q_side ? a[i] : 0.0;
                for (int c = i + 1 + k; c < nf; c += blockDim.x) {
                    const double u = tab[i * ld + c];
                    tmp[c] -= u * zb;
                    if (q_side) a[c] -= u * zv;
                }
                __syncthreads();
            }
            for (int i = k; i < nf; i += blockDim.x) {
                const double inv = tab[i * ld + i];
                tmp[i] *= inv;
                if (q_side) a[i] *= inv;
            }
            __syncthreads();
            for (int i = nf - 1; i > 0; --i) {
                const double zb = tmp[i];
                const double zv = q_side ? a[i] : 0.0;
                for (int r = k; r < i; r += blockDim.x) {
                    const double u = tab[r * ld + i];
                    tmp[r] -= u * zb;
                    if (q_side) a[r] -= u * zv;
                }
                __syncthreads();
            }

            if (q_side) {
                bool ok_eq = true;
                if (k == 0) {
                    double su = 0.0, sv = 0.0;
                    for (int r = 0; r < nf; ++r) {
                        su += tmp[r];
                        sv += a[r];
                    }
                    if (!isfinite(sv) || !(sv > 0.0)) {
                        ok_eq = false;
                    } else {
                        const double nv = (su + tmp[FM_K] - rhs_eq) / sv;
                        if (!isfinite(nv)) ok_eq = false;
                        else a[FM_K] = nv;
                    }
                }
                if (!__syncthreads_and(ok_eq)) return false;
            }
            const double nu = q_side ? a[FM_K] : 0.0;
            bool fin_d = true;
            for (int r = k; r < nf; r += blockDim.x) {
                const double dv = tmp[r] - (q_side ? nu * a[r] : 0.0);
                dlt[(int)fr[r]] = dv;
                if (!isfinite(dv)) fin_d = false;
            }
            if (!__syncthreads_and(fin_d)) return false;
        }

        // Parallel primal-dual active-set check and KKT verification
        const double nu = q_side ? a[FM_K] : 0.0;
        bool row_fin = true, row_ok = true, row_chg = false;
        int ns_loc = 0;
        const int st = k_row < FM_K ? (int)swept[k_row] : 0;
        double mu, z;
        tile_kkt_row(k_row < FM_K && st != 0, k_row, k_sub, grp, nu, g, h, reg, dlt, mu, z);
        if (k_row < FM_K && k_sub == 0) {
            int ns = st;
            if (!st) {
                if (dlt[k_row] < -x[k_row]) ns = 1;
                else if (dlt[k_row] > 1.0 - x[k_row]) ns = 2;
                if (ns) row_ok = false;
            } else {
                if (!isfinite(mu) || !isfinite(z)) row_fin = false;
                const double tol = 1e-12 * z + 0x1p-1022;
                if ((st == 1 ? -mu : mu) > tol) {
                    ns = 0;
                    row_ok = false;
                }
            }
            if (ns != st) row_chg = true;
            ns_loc = ns;
        }
        if (!__syncthreads_and(row_fin)) return false;
        if (__syncthreads_and(row_ok)) {
            bool kkt_ok = true;
            double mu2, z2;
            tile_kkt_row(k_row < FM_K && st == 0, k_row, k_sub, grp, nu, g, h, reg, dlt, mu2, z2);
            if (k_row < FM_K && k_sub == 0 && st == 0) {
                if (!isfinite(mu2) || !isfinite(z2) || fabs(mu2) > 1e-12 * z2 + 0x1p-1022) {
                    kkt_ok = false;
                }
            }
            if (k == 0 && q_side) {
                double sd = 0.0, ad = 0.0;
                for (int i = 0; i < FM_K; ++i) {
                    sd += dlt[i];
                    ad += fabs(dlt[i]);
                }
                if (fabs(sd - rhs_eq) > 1e-12 * (1.0 + ad + fabs(rhs_eq))) kkt_ok = false;
            }
            return __syncthreads_and(kkt_ok);
        }
        if (__syncthreads_and(!row_chg)) return false;
        if (k_row < FM_K && k_sub == 0) swept[k_row] = (unsigned char)ns_loc;
        __syncthreads();
    }
    return false;
}
#endif

// Share one active-set solve across a block with bounded tableau storage
extern "C" __global__ void tile_solve(
        int N, int q_side, const double *X,
        const double *grad, const double *hess, double *tables, double *out) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int k = threadIdx.x;
    const int n = FM_K + q_side + 1;
    const int last = n - 1;
    const double *x = X + (long long)row * FM_K;
    const double *h = hess + (long long)row * FM_HESSIAN;
    const double *g = grad + (long long)row * FM_K;
#if FM_K <= 74
    __shared__ double storage[FM_Q_SIZE * FM_Q_SIZE];
    double *tab = storage;
#else
    extern __shared__ double storage[];
    double *tab = tables == nullptr ? storage : tables + (long long)row * FM_Q_SIZE * FM_Q_SIZE;
#endif
    double *o = out + (long long)row * FM_K;
    __shared__ double diag[FM_Q_SIZE], tmp[FM_Q_SIZE], dlt[FM_K];
    __shared__ union {
        double a[FM_Q_SIZE];
        int idx[FM_K];
    } scratch;
    double *a = scratch.a;
    __shared__ unsigned char swept[FM_K];
#if FM_K >= 16
    __shared__ fm_idx_t fr[FM_K];
#endif
    __shared__ double reg, rhs_eq, step;
    __shared__ int piv, undo, good;
    for (int i = k; i < FM_K; i += blockDim.x) {
        dlt[i] = 0.0;
        swept[i] = 0;
        if (q_side) {
            double rs = 0.0;
            for (int j = 0; j < FM_K; ++j) {
                rs += h[hess_idx(min(i, j), max(i, j))];
            }
            a[i] = (-1.0 / sqrt((double)FM_K)) * rs;
        }
    }
    __syncthreads();
    if (k == 0) {
        reg = 0.0;
        rhs_eq = 0.0;
        if (q_side) {
            const double sk = sqrt((double)FM_K);
            double sa = 0.0, x_sum = 0.0;
            for (int i = 0; i < FM_K; ++i) {
                sa += a[i];
                x_sum += x[i];
            }
            const double scale = (sa + sk * a[0]) / (sk * (1.0 + sk));
            const double b0 = -sa / sk;
            double norm = fabs(b0);
            for (int i = 1; i < FM_K; ++i) norm += fabs(a[i] - scale);
            reg = fmax(2.0 * (norm - 2.0 * fabs(b0)) / FM_K, 0.0);
            rhs_eq = 1.0 - x_sum;
        }
        good = 1;
    }
    __syncthreads();
    bool solved = false;
#if FM_K >= 16
    solved = tile_pdqp(
        tab, q_side, x, g, h, reg, rhs_eq, diag, tmp, a, dlt, swept, fr, step, piv);
    if (!solved) {
        for (int i = k; i < FM_K; i += blockDim.x) {
            dlt[i] = 0.0;
            swept[i] = 0;
        }
        __syncthreads();
    }
#endif
    if (!solved) {
        const int di = blockDim.x / n, dj = blockDim.x - di * n;
        int i = k / n, j = k - i * n;
        for (int z = k; z < n * n; z += blockDim.x) {
            double v = 0.0;
            if (i < FM_K && j < FM_K) v = h[hess_idx(min(i, j), max(i, j))] + reg;
            else if (i < FM_K && j == last) v = g[i];
            else if (j < FM_K && i == last) v = g[j];
            else if (q_side && ((i < FM_K && j == FM_K) || (j < FM_K && i == FM_K))) v = 1.0;
            else if (q_side && ((i == FM_K && j == last) || (j == FM_K && i == last))) v = rhs_eq;
            tab[z] = v;
            if (i == j) diag[i] = v;
            i += di;
            j += dj;
            if (j >= n) { j -= n; ++i; }
        }
        __syncthreads();
        int ok = 1;
        for (int i = 0; i < FM_K + q_side; ++i) {
            if (k == 0) {
                const double pv = tab[i * n + i];
                good = i < FM_K
                    ? (isfinite(diag[i]) && diag[i] > 0.0 && isfinite(pv) && pv >= diag[i] * 1e-12)
                    : (isfinite(pv) && pv < 0.0);
                if (good && i < FM_K) swept[i] = 1;
            }
            __syncthreads();
            ok = good;
            if (!ok) break;
            tile_sweep(tab, n, i, tmp, a, false);
        }
        for (int it = 0; ok && it < 1000; ++it) {
            tile_step(tab, n, x, swept, dlt, tmp, a, step, piv, good);
            if (k == 0 && good) {
                const double pv = piv >= 0 ? tab[piv * n + piv] : 0.0;
                undo = piv >= 0 && isfinite(pv) && fabs(pv) * diag[piv] > 1e-8;
                if (!undo) {
                    piv = -1;
                    for (int i = 0; i < FM_K; ++i) {
                        const double d = tab[i * n + last];
                        if (!isfinite(d)) {
                            good = 0;
                            piv = -1;
                            break;
                        }
                        const bool viol = (d > 0.0 && x[i] + dlt[i] <= 1e-12)
                            || (d < 0.0 && x[i] + dlt[i] >= 1.0 - 1e-12);
                        if (!swept[i] && viol) {
                            const double pv = tab[i * n + i];
                            if (isfinite(pv) && pv >= diag[i] * 1e-12) { piv = i; break; }
                        }
                    }
                }
                if (piv >= 0) swept[piv] = !undo;
            }
            __syncthreads();
            if (!good || piv < 0) break;
            tile_sweep(tab, n, piv, tmp, a, undo);
        }
    }
    if (k == 0) {
        for (int i = 0; i < FM_K; ++i) tmp[i] = q_side ? x[i] + dlt[i]
            : fmin(fmax(x[i] + dlt[i], 1e-5), 1.0 - 1e-5);
#if %(likelihood)d
        if (q_side) project_q_buf(tmp, scratch.idx);
        if (trust_proposal(x, tmp)) {
            if (q_side) {
                project_q_buf(tmp, scratch.idx);
            } else {
                for (int i = 0; i < FM_K; ++i) tmp[i] = fmin(fmax(tmp[i], 1e-5), 1.0 - 1e-5);
            }
        }
#else
        if (q_side) project_q(tmp);
#endif
    }
    __syncthreads();
    for (int i = k; i < FM_K; i += blockDim.x) o[i] = tmp[i];
}
"""


_AUX_CUDA_SOURCE = r"""
// Center an observed packed call and mean-impute missing calls
__device__ __forceinline__ float centered_call(int code, float p) {
    return code == 1 ? 0.0f : (code == 0 ? 2.0f : (code == 2 ? 1.0f : 0.0f)) - p;
}

// Write or accumulate one tiled output row of BK4 float4 accumulators
template <int BK4, bool ADD = false>
__device__ __forceinline__ void write_tile_row(
        const float4 *acc, float *dst, int k0, int K) {
    #pragma unroll
    for (int k = 0; k < BK4; ++k) {
        const int c = k * 4;
        if (ADD) {
            if (k0 + c < K) dst[c] += acc[k].x;
            if (k0 + c + 1 < K) dst[c + 1] += acc[k].y;
            if (k0 + c + 2 < K) dst[c + 2] += acc[k].z;
            if (k0 + c + 3 < K) dst[c + 3] += acc[k].w;
        } else {
            if (k0 + c < K) dst[c] = acc[k].x;
            if (k0 + c + 1 < K) dst[c + 1] = acc[k].y;
            if (k0 + c + 2 < K) dst[c + 2] = acc[k].z;
            if (k0 + c + 3 < K) dst[c + 3] = acc[k].w;
        }
    }
}

// Fused A = X @ Q on packed 2-bit B without materializing dense centered X
// 128 threads, BM=256 markers (2 per thread), BN=128 samples (32 bytes), zero warp reduction
template <int BK>
__device__ void packed_xq_impl(
        const unsigned char *__restrict__ B, int M, int N, int L_bytes, int K,
        const float *__restrict__ freq, const float *__restrict__ Q, float *__restrict__ A,
        int split_n, int n_per_split) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_base = blockIdx.x * 256;
    const int k0 = blockIdx.z * BK;
    const long long n0 = (long long)blockIdx.y * n_per_split;
    if (n0 >= N) return;
    const int n_start = (int)n0;
    const int n_end = (int)min((long long)N, n0 + n_per_split);

    __shared__ float lut[4][256];
    __shared__ alignas(16) float Q_sh[128][BK];
    __shared__ alignas(16) unsigned char B_sh[256][36];

    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int lr = g * 128 + tid;
        const int gm = m_base + lr;
        float v0 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (gm < M) {
            const float c = 2.0f * freq[gm];
            v0 = 2.0f - c;
            v2 = 1.0f - c;
            v3 = -c;
        }
        lut[0][lr] = v0;
        lut[1][lr] = 0.0f;
        lut[2][lr] = v2;
        lut[3][lr] = v3;
    }

    constexpr int BK4 = BK / 4;
    float4 acc0[BK4], acc1[BK4];
    #pragma unroll
    for (int k = 0; k < BK4; ++k) {
        acc0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const bool vec_q = (k0 + BK <= K) && ((K & 3) == 0)
        && (reinterpret_cast<unsigned long long>(Q) & 15ULL) == 0;
    const int q_elems = 128 * BK;

    for (int nb = n_start; nb < n_end; nb += 128) {
        const int bn = min(128, n_end - nb);
        const int b_byte = nb >> 2;
        const int n_bytes = (bn + 3) >> 2;

        if (vec_q && bn == 128) {
            const int q_vec = q_elems >> 2;
            for (int idx = tid; idx < q_vec; idx += 128) {
                const int r = idx / BK4;
                const int c4 = idx % BK4;
                *reinterpret_cast<float4 *>(&Q_sh[r][c4 * 4]) =
                    *reinterpret_cast<const float4 *>(Q + (long long)(nb + r) * K + (k0 + c4 * 4));
            }
        } else {
            for (int idx = tid; idx < q_elems; idx += 128) {
                const int r = idx / BK;
                const int c = idx % BK;
                Q_sh[r][c] = (r < bn && (k0 + c) < K)
                    ? Q[(long long)(nb + r) * K + (k0 + c)] : 0.0f;
            }
        }

        for (int r = warp; r < 256; r += 4) {
            const int gm = m_base + r;
            unsigned char bval = 0x55;
            if (gm < M && lane < n_bytes) {
                bval = B[(long long)gm * L_bytes + b_byte + lane];
            }
            B_sh[r][lane] = bval;
        }
        __syncthreads();

        #pragma unroll 2
        for (int bi = 0; bi < 32; ++bi) {
            const unsigned int b0 = (unsigned int)B_sh[tid][bi];
            const unsigned int b1 = (unsigned int)B_sh[tid + 128][bi];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float x0 = lut[(b0 >> (2 * s)) & 3][tid];
                const float x1 = lut[(b1 >> (2 * s)) & 3][tid + 128];
                const float4 *q4 = reinterpret_cast<const float4 *>(&Q_sh[bi * 4 + s][0]);
                #pragma unroll
                for (int k = 0; k < BK4; ++k) {
                    const float4 qv = q4[k];
                    acc0[k].x = fmaf(x0, qv.x, acc0[k].x);
                    acc0[k].y = fmaf(x0, qv.y, acc0[k].y);
                    acc0[k].z = fmaf(x0, qv.z, acc0[k].z);
                    acc0[k].w = fmaf(x0, qv.w, acc0[k].w);
                    acc1[k].x = fmaf(x1, qv.x, acc1[k].x);
                    acc1[k].y = fmaf(x1, qv.y, acc1[k].y);
                    acc1[k].z = fmaf(x1, qv.z, acc1[k].z);
                    acc1[k].w = fmaf(x1, qv.w, acc1[k].w);
                }
            }
        }
        __syncthreads();
    }

    const long long off = split_n == 1 ? 0LL : (long long)blockIdx.y * M * K;
    const int gm0 = m_base + tid;
    if (gm0 < M) {
        write_tile_row<BK4>(acc0, A + off + (long long)gm0 * K + k0, k0, K);
    }
    const int gm1 = m_base + 128 + tid;
    if (gm1 < M) {
        write_tile_row<BK4>(acc1, A + off + (long long)gm1 * K + k0, k0, K);
    }
}

template <int BK, int BK4>
__device__ __forceinline__ void write_xta_sample(
        const float4 *acc, int gn, int N, int k0, int K,
        float *H, float *H_part, long long off, int split_m, int add_mode) {
    if (gn >= N) return;
    if (split_m == 1) {
        float *dst = H + (long long)gn * K + k0;
        if (add_mode) write_tile_row<BK4, true>(acc, dst, k0, K);
        else write_tile_row<BK4>(acc, dst, k0, K);
    } else {
        write_tile_row<BK4>(acc, H_part + off + (long long)gn * K + k0, k0, K);
    }
}

// Fused H =/+= X^T @ A on packed 2-bit B without materializing dense centered X
// 128 threads, BN=512 samples (4 samples = 1 byte per thread), BM=64 markers
template <int BK>
__device__ void packed_xta_impl(
        const unsigned char *__restrict__ B, int M, int N, int L_bytes, int K,
        const float *__restrict__ freq, const float *__restrict__ A,
        float *__restrict__ H, float *__restrict__ H_part,
        int split_m, int m_per_split, int add_mode) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = blockIdx.x * 512;
    const int my_n = n_base + tid * 4;
    const int k0 = blockIdx.z * BK;

    const long long m0 = (long long)blockIdx.y * m_per_split;
    if (m0 >= M) return;
    const int m_start = (int)m0;
    const int m_end = (int)min((long long)M, m0 + m_per_split);

    __shared__ alignas(16) float A_sh[64][BK];
    __shared__ float lut_sh[64][4];
    __shared__ unsigned char B_sh[64][128];

    constexpr int BK4 = BK / 4;
    float4 acc0[BK4], acc1[BK4], acc2[BK4], acc3[BK4];
    #pragma unroll
    for (int k = 0; k < BK4; ++k) {
        acc0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc2[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc3[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int byte_base = n_base >> 2;
    const int n_bytes = min(128, L_bytes - byte_base);
    const int a_elems = 64 * BK;
    const bool vec_a = (k0 + BK <= K) && ((K & 3) == 0)
        && (reinterpret_cast<unsigned long long>(A) & 15ULL) == 0;

    for (int mb = m_start; mb < m_end; mb += 64) {
        const int bm = min(64, m_end - mb);

        if (tid < 64) {
            float v0 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (tid < bm) {
                const float c = 2.0f * freq[mb + tid];
                v0 = 2.0f - c;
                v2 = 1.0f - c;
                v3 = -c;
            }
            lut_sh[tid][0] = v0;
            lut_sh[tid][1] = 0.0f;
            lut_sh[tid][2] = v2;
            lut_sh[tid][3] = v3;
        }

        if (vec_a && bm == 64) {
            const int a_vec = a_elems >> 2;
            for (int idx = tid; idx < a_vec; idx += 128) {
                const int r = idx / BK4;
                const int c4 = idx % BK4;
                *reinterpret_cast<float4 *>(&A_sh[r][c4 * 4]) =
                    *reinterpret_cast<const float4 *>(A + (long long)(mb + r) * K + (k0 + c4 * 4));
            }
        } else {
            for (int idx = tid; idx < a_elems; idx += 128) {
                const int r = idx / BK;
                const int c = idx % BK;
                A_sh[r][c] = (r < bm && (k0 + c) < K)
                    ? A[(long long)(mb + r) * K + (k0 + c)] : 0.0f;
            }
        }

        #pragma unroll
        for (int r = warp; r < 64; r += 4) {
            const int gm = mb + r;
            unsigned char b0 = 0x55, b1 = 0x55, b2 = 0x55, b3 = 0x55;
            if (r < bm) {
                const unsigned char *src = B + (long long)gm * L_bytes + byte_base;
                if (lane < n_bytes) b0 = src[lane];
                if (lane + 32 < n_bytes) b1 = src[lane + 32];
                if (lane + 64 < n_bytes) b2 = src[lane + 64];
                if (lane + 96 < n_bytes) b3 = src[lane + 96];
            }
            B_sh[r][lane] = b0;
            B_sh[r][lane + 32] = b1;
            B_sh[r][lane + 64] = b2;
            B_sh[r][lane + 96] = b3;
        }
        __syncthreads();

        #pragma unroll 4
        for (int j = 0; j < bm; ++j) {
            const unsigned int bv = (unsigned int)B_sh[j][tid];
            const float x0 = lut_sh[j][bv & 3];
            const float x1 = lut_sh[j][(bv >> 2) & 3];
            const float x2 = lut_sh[j][(bv >> 4) & 3];
            const float x3 = lut_sh[j][(bv >> 6) & 3];
            const float4 *a4 = reinterpret_cast<const float4 *>(&A_sh[j][0]);
            #pragma unroll
            for (int k = 0; k < BK4; ++k) {
                const float4 av = a4[k];
                acc0[k].x = fmaf(x0, av.x, acc0[k].x);
                acc0[k].y = fmaf(x0, av.y, acc0[k].y);
                acc0[k].z = fmaf(x0, av.z, acc0[k].z);
                acc0[k].w = fmaf(x0, av.w, acc0[k].w);
                acc1[k].x = fmaf(x1, av.x, acc1[k].x);
                acc1[k].y = fmaf(x1, av.y, acc1[k].y);
                acc1[k].z = fmaf(x1, av.z, acc1[k].z);
                acc1[k].w = fmaf(x1, av.w, acc1[k].w);
                acc2[k].x = fmaf(x2, av.x, acc2[k].x);
                acc2[k].y = fmaf(x2, av.y, acc2[k].y);
                acc2[k].z = fmaf(x2, av.z, acc2[k].z);
                acc2[k].w = fmaf(x2, av.w, acc2[k].w);
                acc3[k].x = fmaf(x3, av.x, acc3[k].x);
                acc3[k].y = fmaf(x3, av.y, acc3[k].y);
                acc3[k].z = fmaf(x3, av.z, acc3[k].z);
                acc3[k].w = fmaf(x3, av.w, acc3[k].w);
            }
        }
        __syncthreads();
    }

    const long long off = (long long)blockIdx.y * N * K;
    write_xta_sample<BK, BK4>(acc0, my_n + 0, N, k0, K, H, H_part, off, split_m, add_mode);
    write_xta_sample<BK, BK4>(acc1, my_n + 1, N, k0, K, H, H_part, off, split_m, add_mode);
    write_xta_sample<BK, BK4>(acc2, my_n + 2, N, k0, K, H, H_part, off, split_m, add_mode);
    write_xta_sample<BK, BK4>(acc3, my_n + 3, N, k0, K, H, H_part, off, split_m, add_mode);
}

#define FM_INST_FUSED(BK)                                                            \
extern "C" __global__ void packed_xq_##BK(                                           \
        const unsigned char *B, int M, int N, int L_bytes, int K,                    \
        const float *freq, const float *Q, float *A,                                 \
        int split_n, int n_per_split) {                                              \
    packed_xq_impl<BK>(B, M, N, L_bytes, K, freq, Q, A, split_n, n_per_split);       \
}                                                                                    \
extern "C" __global__ void packed_xta_##BK(                                          \
        const unsigned char *B, int M, int N, int L_bytes, int K,                    \
        const float *freq, const float *A, float *H, float *H_part,                  \
        int split_m, int m_per_split, int add_mode) {                                \
    packed_xta_impl<BK>(                                                             \
        B, M, N, L_bytes, K, freq, A, H, H_part, split_m, m_per_split, add_mode);    \
}
FM_INST_FUSED(8)
FM_INST_FUSED(12)
FM_INST_FUSED(16)
FM_INST_FUSED(20)
#undef FM_INST_FUSED

// Return float32 posterior dosage for one likelihood triplet from raw weights
__device__ __forceinline__ float gl_dosagef_weights(
        const float *gl, float uu, float pu2, float pp) {
    const float w0 = gl[0] * uu;
    const float w1 = gl[1] * pu2;
    const float w2 = gl[2] * pp;
    return (w1 + 2.0f * w2) / fmaxf(w0 + w1 + w2, 1e-30f);
}

// Return float32 posterior dosage at one raw allele frequency
__device__ __forceinline__ float gl_dosagef_raw(const float *gl, float h) {
    const float u = 1.0f - h;
    return gl_dosagef_weights(gl, u * u, 2.0f * h * u, h * h);
}

// Decode and center one packed tile (four samples per thread)
extern "C" __global__ void decode_centered_packed(
        const unsigned char *B, int M, int N, int L,
        const float *freq, float *X) {
    const long long bytes = (long long)M * L;
    const bool vec4 = (N & 3) == 0 && ((long long)L << 2) == N
        && (reinterpret_cast<unsigned long long>(X) & 15ULL) == 0;
    for (long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            z < bytes; z += (long long)blockDim.x * gridDim.x) {
        const int m = bytes <= 0xffffffffLL
            ? (int)((unsigned int)z / (unsigned int)L) : (int)(z / L);
        const int j = (int)(z - (long long)m * L);
        const int n = j << 2;
        const int c = B[z];
        const float p = 2.0f * freq[m];
        const float x0 = centered_call(c & 3, p);
        const float x1 = centered_call((c >> 2) & 3, p);
        const float x2 = centered_call((c >> 4) & 3, p);
        const float x3 = centered_call(c >> 6, p);
        const long long base = (long long)m * N + n;
        if (vec4) {
            reinterpret_cast<float4 *>(X)[base >> 2] = make_float4(x0, x1, x2, x3);
        } else {
            if (n < N) X[base] = x0;
            if (n + 1 < N) X[base + 1] = x1;
            if (n + 2 < N) X[base + 2] = x2;
            if (n + 3 < N) X[base + 3] = x3;
        }
    }
}

// Center posterior dosages for randomized SVD
extern "C" __global__ void center_likelihood(
        const float *gl, int M, int N, const float *freq,
        float *X) {
    const long long size = (long long)M * N;
    for (long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            z < size; z += (long long)blockDim.x * gridDim.x) {
        const int m = size <= 0xffffffffLL
            ? (int)((unsigned int)z / (unsigned int)N) : (int)(z / N);
        const float p = freq[m];
        const float *x = gl + 3 * z;
        X[z] = (x[0] == x[1] && x[1] == x[2]) ? 0.0f : gl_dosagef_raw(x, p) - 2.0f * p;
    }
}

// Estimate pooled marker frequencies from likelihoods
extern "C" __global__ void estimate_likelihood_freq(
        const float *gl, int M, int N, float *freq) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warps = blockDim.x >> 5;
    __shared__ double partial[32];
    __shared__ int obs_s[32];
    __shared__ double p;
    __shared__ int done;
    __shared__ int observed;
    if (tid == 0) {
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
        const float h = fminf(fmaxf((float)p, 1e-5f), 1.0f - 1e-5f);
        const float u = 1.0f - h;
        const float uu = u * u, pu2 = 2.0f * h * u, pp = h * h;
        for (int n = tid; n < N; n += blockDim.x) {
            const float *x = gl + ((long long)m * N + n) * 3;
            const bool flat = (x[0] == x[1] && x[1] == x[2]);
            if (it == 0) n_obs += !flat;
            chunk += flat ? 0.0f : gl_dosagef_weights(x, uu, pu2, pp);
            if (++count == 16) {
                total += (double)chunk;
                chunk = 0.0f;
                count = 0;
            }
        }
        total += (double)chunk;
        for (int d = 16; d > 0; d >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, d);
            if (it == 0) n_obs += __shfl_down_sync(0xffffffff, n_obs, d);
        }
        if (lane == 0) {
            partial[warp] = total;
            if (it == 0) obs_s[warp] = n_obs;
        }
        __syncthreads();
        if (tid == 0) {
            double sum = 0.0;
            for (int w = 0; w < warps; ++w) sum += partial[w];
            if (it == 0) {
                int obs = 0;
                for (int w = 0; w < warps; ++w) obs += obs_s[w];
                observed = obs;
            }
            const double next = observed
                ? fmin(fmax(sum / (2.0 * observed), 1e-5), 1.0 - 1e-5) : -1.0;
            done = !observed || fabs(next - p) <= 1e-8;
            p = next;
        }
        __syncthreads();
        if (done) break;
    }
    if (tid == 0) freq[m] = (float)p;
}

// Reduce a small row-major result without transferring its partial sums
extern "C" __global__ void sum_rows(
        const double *x, int rows, int cols, double *out) {
    const int j = threadIdx.x;
    if (j >= cols) return;
    double z = 0.0;
    for (int i = 0; i < rows; ++i) z += x[i * cols + j];
    out[j] = z;
}

// Store new secants while accumulating the depth-three Gram system
template <bool weighted, int depth>
__device__ __forceinline__ void zal_products_impl(
        float *__restrict__ up, float *__restrict__ vp, long long jp,
        float *__restrict__ uq, float *__restrict__ vq, long long jq,
        int sel, double *__restrict__ out, const unsigned int *__restrict__ w, int K,
        const double *p, const double *p1, const double *p2,
        const double *q, const double *q1, const double *q2, int slot, int mixed) {
    constexpr int stats = depth * depth + depth;
    __shared__ double partial[stats][32];
    double acc[stats];
    #pragma unroll
    for (int s = 0; s < stats; ++s) acc[s] = 0.0;
    const long long total = jp + jq;
    const bool small_p = jp <= 0x7fffffffLL;
    for (long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            col < total; col += (long long)blockDim.x * gridDim.x) {
        const bool p_side = col < jp;
        float *__restrict__ u = p_side ? up : uq;
        float *__restrict__ v = p_side ? vp : vq;
        const long long width = p_side ? jp : jq;
        const long long j = p_side ? col : col - jp;
        double wt = 1.0;
        if constexpr (weighted) {
            if (p_side) {
                const long long r = small_p
                    ? (long long)((unsigned int)j / (unsigned int)K)
                    : (j / K);
                wt = (double)w[r];
            }
        }
        float us = 0.0f, vs = 0.0f;
        if (slot >= 0) {
            const long long idx = (long long)slot * width + j;
            if constexpr (weighted) {
                if (p_side && wt == 0.0) {
                    u[idx] = 0.0f;
                    v[idx] = 0.0f;
                    continue;
                }
            }
            const double *a = p_side ? p : q;
            const double *b = p_side ? p1 : q1;
            const double *c = p_side ? p2 : q2;
            const double x = b[j];
            us = (float)(x - a[j]);
            vs = (float)(c[j] - x);
            u[idx] = us;
            v[idx] = vs;
        } else if constexpr (weighted) {
            if (p_side && wt == 0.0) continue;
        }
        float uu[depth];
        double diff[depth];
        #pragma unroll
        for (int r = 0; r < depth; ++r) {
            float ur, vr;
            if (slot == r) {
                ur = us;
                vr = vs;
            } else {
                const long long pos = (long long)r * width + j;
                ur = u[pos];
                vr = v[pos];
            }
            uu[r] = ur;
            diff[r] = (double)(ur - vr);
        }
        double ref = (double)uu[0];
        if constexpr (depth == 2) {
            if (sel == 1) ref = (double)uu[1];
        } else if constexpr (depth == 3) {
            if (sel == 1) ref = (double)uu[1];
            else if (sel == 2) ref = (double)uu[2];
        }
        #pragma unroll
        for (int row = 0; row < depth; ++row) {
            double x = (double)uu[row];

            // Stabilize mixed proposals with residual secants
            if (mixed) x += diff[row];
            if constexpr (weighted) {
                if (p_side) x *= wt;
            }
            acc[depth * depth + row] -= x * ref;
            #pragma unroll
            for (int k = 0; k < depth; ++k) {
                acc[row * depth + k] += x * diff[k];
            }
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    #pragma unroll
    for (int s = 0; s < stats; ++s) {
        double v = acc[s];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
        if (lane == 0) partial[s][warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int s = 0; s < stats; ++s) {
            double v = lane < warps ? partial[s][lane] : 0.0;
            for (int d = warps >> 1; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0) out[(long long)blockIdx.x * stats + s] = v;
        }
    }
}

#define FM_DEFINE_ZAL_PRODUCTS(DEPTH) \
extern "C" __global__ void zal_products_##DEPTH( \
        float *up, float *vp, long long jp, \
        float *uq, float *vq, long long jq, \
        int sel, double *out, \
        const double *p, const double *p1, const double *p2, \
        const double *q, const double *q1, const double *q2, int slot, int mixed) { \
    zal_products_impl<false, DEPTH>( \
        up, vp, jp, uq, vq, jq, sel, out, nullptr, 0, \
        p, p1, p2, q, q1, q2, slot, mixed); \
} \
extern "C" __global__ void zal_products_w_##DEPTH( \
        float *up, float *vp, long long jp, \
        float *uq, float *vq, long long jq, \
        int sel, double *out, const unsigned int *w, int K, \
        const double *p, const double *p1, const double *p2, \
        const double *q, const double *q1, const double *q2, int slot, int mixed) { \
    zal_products_impl<true, DEPTH>( \
        up, vp, jp, uq, vq, jq, sel, out, w, K, \
        p, p1, p2, q, q1, q2, slot, mixed); \
}
FM_DEFINE_ZAL_PRODUCTS(1)
FM_DEFINE_ZAL_PRODUCTS(2)
FM_DEFINE_ZAL_PRODUCTS(3)
#undef FM_DEFINE_ZAL_PRODUCTS

// Correct and clamp one flattened P proposal
extern "C" __global__ void zal_correct_p(
        double *x, const float *v, const float *a,
        long long size, int depth) {
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        float d = 0.0f;
        for (int i = 0; i < depth; ++i) d += a[i] * v[(long long)i * size + j];
        const double y = x[j] - (double)d;
        x[j] = fmax(1e-5, fmin(y, 1.0 - 1e-5));
    }
}

// Correct or extrapolate, clamp, and normalize one Q row per warp
template <bool zal, bool wide>
__device__ __forceinline__ void update_q_impl(
        double *out, const double *x1, const double *x2,
        const float *v, const float *a, const double *coef,
        int rows, int K, int depth) {
    const long long row = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const long long base = row * K;
    const long long size = (long long)rows * K;
    const double c = zal ? 0.0 : coef[0];
    double total = 0.0, y0 = 0.0;
    for (int k = lane; k < (wide ? K : 32); k += 32) {
        if (k < K) {
            const long long j = base + k;
            double y;
            if constexpr (zal) {
                float d = 0.0f;
                for (int i = 0; i < depth; ++i) d += a[i] * v[(long long)i * size + j];
                y = out[j] - (double)d;
            } else {
                y = (1.0 - c) * x1[j] + c * x2[j];
            }
            y = fmin(fmax(y, 1e-5), 1.0 - 1e-5);
            if constexpr (wide) out[j] = y;
            else y0 = y;
            total += y;
        }
        if constexpr (!wide) break;
    }
    for (int step = 16; step > 0; step >>= 1) {
        total += __shfl_down_sync(0xffffffff, total, step);
    }
    total = __shfl_sync(0xffffffff, total, 0);
    const double inv = total > 0.0 ? 1.0 / total : 0.0;
    const double unif = 1.0 / K;
    if constexpr (wide) {
        for (int k = lane; k < K; k += 32) {
            out[base + k] = total > 0.0 ? out[base + k] * inv : unif;
        }
    } else if (lane < K) {
        out[base + lane] = total > 0.0 ? y0 * inv : unif;
    }
}

extern "C" __global__ void zal_correct_q(
        double *x, const float *v, const float *a, int rows, int K, int depth) {
    update_q_impl<true, false>(x, nullptr, nullptr, v, a, nullptr, rows, K, depth);
}

extern "C" __global__ void zal_correct_q_wide(
        double *x, const float *v, const float *a, int rows, int K, int depth) {
    update_q_impl<true, true>(x, nullptr, nullptr, v, a, nullptr, rows, K, depth);
}

// Reduce scalar-QN products into one pair per block with optional marker weights
template <bool weighted>
__device__ __forceinline__ void qn_products_impl(
        const double *x, const double *x1, const double *x2,
        long long size, double *out, const unsigned int *w = nullptr, int K = 1) {
    __shared__ double sum1[32], sum2[32];
    double a = 0.0, b = 0.0;
    const bool small = size <= 0x7fffffffLL;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        const double u = x1[j] - x[j];
        const double v = x2[j] - x1[j] - u;
        double m = 1.0;
        if constexpr (weighted) {
            const long long r = small
                ? (long long)((unsigned int)j / (unsigned int)K)
                : (j / K);
            m = (double)w[r];
        }
        a += m * u * u;
        b += m * u * v;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int d = 16; d > 0; d >>= 1) {
        a += __shfl_down_sync(0xffffffff, a, d);
        b += __shfl_down_sync(0xffffffff, b, d);
    }
    if (lane == 0) {
        sum1[warp] = a;
        sum2[warp] = b;
    }
    __syncthreads();
    if (warp == 0) {
        a = lane < warps ? sum1[lane] : 0.0;
        b = lane < warps ? sum2[lane] : 0.0;
        for (int d = warps >> 1; d > 0; d >>= 1) {
            a += __shfl_down_sync(0xffffffff, a, d);
            b += __shfl_down_sync(0xffffffff, b, d);
        }
        if (lane == 0) {
            out[2 * blockIdx.x] = a;
            out[2 * blockIdx.x + 1] = b;
        }
    }
}

extern "C" __global__ void qn_products(
        const double *x, const double *x1, const double *x2,
        long long size, double *out) {
    qn_products_impl<false>(x, x1, x2, size, out);
}

extern "C" __global__ void qn_products_w(
        const double *x, const double *x1, const double *x2,
        const unsigned int *w, int K, long long size, double *out) {
    qn_products_impl<true>(x, x1, x2, size, out, w, K);
}

// Solve each scalar QN coefficient in the reduction's original row order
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

// Extrapolate and clamp one flattened P proposal
extern "C" __global__ void qn_update_p(
        double *out, const double *x1, const double *x2,
        long long size, const double *coef) {
    const double c = coef[0];
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        const double y = (1.0 - c) * x1[j] + c * x2[j];
        out[j] = fmax(1e-5, fmin(y, 1.0 - 1e-5));
    }
}

// Blend two flattened parameter proposals
extern "C" __global__ void blend(
        double *out, const double *a, const double *b,
        long long size, double c) {
    const double d = 1.0 - c;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            j < size; j += (long long)blockDim.x * gridDim.x) {
        out[j] = d * a[j] + c * b[j];
    }
}

extern "C" __global__ void qn_update_q(
        double *out, const double *x1, const double *x2,
        int rows, int K, const double *coef) {
    update_q_impl<false, false>(out, x1, x2, nullptr, nullptr, coef, rows, K, 0);
}

extern "C" __global__ void qn_update_q_wide(
        double *out, const double *x1, const double *x2,
        int rows, int K, const double *coef) {
    update_q_impl<false, true>(out, x1, x2, nullptr, nullptr, coef, rows, K, 0);
}

// Restore compact supervised Q rows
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

struct alignas(8) fm_df2 {
    float x;
    float y;
};

#ifdef __CUDA_ARCH__
__device__ __forceinline__ float fm_df_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fm_df_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float fm_df_mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fm_df_fma_rn(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
#else
__device__ __forceinline__ float fm_df_add(float a, float b) { return a + b; }
__device__ __forceinline__ float fm_df_sub(float a, float b) { return a - b; }
__device__ __forceinline__ float fm_df_mul_rn(float a, float b) { return a * b; }
__device__ __forceinline__ float fm_df_fma_rn(float a, float b, float c) {
    return fmaf(a, b, c);
}
#endif

__device__ __forceinline__ int fm_aux_decode_geno(const unsigned char *row, int i) {
    const unsigned char g = (row[i >> 2] >> (2 * (i & 3))) & 3;
    return g == 0 ? 2 : (g == 2 ? 1 : (g == 3 ? 0 : 9));
}

__device__ __forceinline__ void fm_df_mul(float &ah, float &al, float bh, float bl) {
    const float ph = fm_df_mul_rn(ah, bh);
    float pl = fm_df_fma_rn(ah, bh, -ph);
    pl = fm_df_fma_rn(ah, bl, pl);
    pl = fm_df_fma_rn(al, bh, pl);
    const float sh = fm_df_add(ph, pl);
    al = fm_df_add(fm_df_sub(ph, sh), pl);
    ah = sh;
}

__device__ __forceinline__ void fm_df_sub1(float hh, float hl, float &uh, float &ul) {
    const float nh = -hh;
    const float s = fm_df_add(1.0f, nh);
    const float v = fm_df_sub(s, 1.0f);
    const float e = fm_df_add(fm_df_sub(1.0f, fm_df_sub(s, v)), fm_df_sub(nh, v));
    const float t = fm_df_sub(e, hl);
    uh = fm_df_add(s, t);
    ul = fm_df_add(fm_df_sub(s, uh), t);
}

__device__ __forceinline__ double fm_df_exact_call(
        int g, const double *p, const double *q, int K) {
    double h = 0.0;
    for (int k = 0; k < K; ++k) h += p[k] * q[k];
    if (!isfinite(h)) return __longlong_as_double(0x7ff8000000000000LL);
    h = fmin(fmax(h, 1e-10), 1.0 - 1e-10);
    return g == 0 ? 2.0 * log(1.0 - h) : (g == 2 ? 2.0 * log(h) : log(h * (1.0 - h)));
}

__device__ __forceinline__ bool fm_df_split(double x, fm_df2 &out) {
    if (!(x >= 0.0 && x <= 1e12)) {
        out = {0.0f, 0.0f};
        return false;
    }
    const float hi = __double2float_rn(x);
    out = {hi, __double2float_rn(x - (double)hi)};
    return true;
}

__device__ __forceinline__ void fm_df_rescale(
        float &ph, float &pl, long long &exp2_sum, long long delta) {
    if (ph < 1e-20f) {
        ph *= 18446744073709551616.0f;
        pl *= 18446744073709551616.0f;
        exp2_sum -= delta;
    }
}

// Split float64 values into double-float pairs and flag out-of-range inputs
extern "C" __global__ void split_f64_df(
        const double *src, float *dst, long long n, int *bad) {
    fm_df2 *out = reinterpret_cast<fm_df2 *>(dst);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            i < n; i += (long long)blockDim.x * gridDim.x) {
        if (!fm_df_split(src[i], out[i])) {
#ifdef __CUDA_ARCH__
            atomicExch(bad, 1);
#else
            bad[0] = 1;
#endif
        }
    }
}

// Evaluate packed-genotype log-likelihood using double-float arithmetic on low-FP64 GPUs
extern "C" __global__ void __launch_bounds__(512) packed_loglike_df(
        const unsigned char *B, int M, int N, int L, int K,
        const double *P, const double *Q, const float *Q_df_raw, const int *q_bad,
        double *out) {
    constexpr int QT = 16;
    const long long first = (long long)blockIdx.x * 4;
    if (first >= M) return;
    const int tid = threadIdx.x & 127;
    const int grp = threadIdx.x >> 7;
    const long long m = first + grp;
    const int n_m = (M - first) < 4 ? (int)(M - first) : 4;
    const bool active = m < M;
    const fm_df2 *Q_df = reinterpret_cast<const fm_df2 *>(Q_df_raw);

    __shared__ fm_df2 qs[QT][129];
    __shared__ double sh_red[4][4];
    extern __shared__ float smem[];
    fm_df2 *ps = reinterpret_cast<fm_df2 *>(smem);

    int ok = q_bad[0] == 0;
    for (int i = threadIdx.x; i < n_m * K; i += 512) {
        if (!fm_df_split(P[(long long)first * K + i], ps[i])) ok = 0;
    }
    const bool fallback = !__syncthreads_and(ok);

    const unsigned char *row = active ? B + (long long)m * L : nullptr;
    const fm_df2 *prow = ps + grp * K;
    double val = 0.0;
    float p2h = 1.0f, p2l = 0.0f, p1h = 1.0f, p1l = 0.0f;
    long long exp2_sum = 0;

    for (int n0 = 0; n0 < N; n0 += 128) {
        const int n = n0 + tid;
        const int g = (active && n < N) ? fm_aux_decode_geno(row, n) : 9;
        if (fallback) {
            if (g != 9) {
                val += fm_df_exact_call(
                    g, P + (long long)m * K, Q + (long long)n * K, K
                );
            }
            continue;
        }
        float sh = 0.0f, sl = 0.0f;
        const int n_tile = (N - n0) < 128 ? (N - n0) : 128;
        for (int k0 = 0; k0 < K; k0 += QT) {
            const int kw = (K - k0) < QT ? (K - k0) : QT;
            const int tot = n_tile * kw;
            if (kw == QT) {
                for (int idx = threadIdx.x; idx < tot; idx += 512) {
                    const int dn = idx >> 4;
                    const int dk = idx & 15;
                    qs[dk][dn] = Q_df[(long long)(n0 + dn) * K + k0 + dk];
                }
            } else {
                const float inv_kw = 1.0f / (float)kw;
                for (int idx = threadIdx.x; idx < tot; idx += 512) {
                    int dn = (int)((float)idx * inv_kw);
                    int dk = idx - dn * kw;
                    if (dk >= kw) { dk -= kw; ++dn; }
                    else if (dk < 0) { dk += kw; --dn; }
                    qs[dk][dn] = Q_df[(long long)(n0 + dn) * K + k0 + dk];
                }
            }
            __syncthreads();
            if (g != 9) {
                for (int dk = 0; dk < kw; ++dk) {
                    const fm_df2 pk = prow[k0 + dk];
                    const fm_df2 qk = qs[dk][tid];
                    const float p_hi = fm_df_mul_rn(pk.x, qk.x);
                    float p_lo = fm_df_fma_rn(pk.x, qk.x, -p_hi);
                    p_lo = fm_df_fma_rn(pk.x, qk.y, p_lo);
                    p_lo = fm_df_fma_rn(pk.y, qk.x, p_lo);
                    const float s = fm_df_add(sh, p_hi);
                    const float v = fm_df_sub(s, sh);
                    const float e = fm_df_add(
                        fm_df_sub(sh, fm_df_sub(s, v)), fm_df_sub(p_hi, v)
                    );
                    sh = s;
                    sl = fm_df_add(sl, fm_df_add(e, p_lo));
                }
            }
            __syncthreads();
        }
        if (g != 9) {
            const float hs = fm_df_add(sh, sl);
            const float hl = fm_df_add(fm_df_sub(sh, hs), sl);
            if (!(hs >= 0.01f && hs <= 0.99f)) {
                val += fm_df_exact_call(
                    g, P + m * K, Q + (long long)n * K, K
                );
            } else if (g == 2) {
                fm_df_mul(p2h, p2l, hs, hl);
                fm_df_rescale(p2h, p2l, exp2_sum, 128LL);
            } else if (g == 0) {
                float uh, ul;
                fm_df_sub1(hs, hl, uh, ul);
                fm_df_mul(p2h, p2l, uh, ul);
                fm_df_rescale(p2h, p2l, exp2_sum, 128LL);
            } else {
                float uh, ul;
                fm_df_sub1(hs, hl, uh, ul);
                fm_df_mul(uh, ul, hs, hl);
                fm_df_mul(p1h, p1l, uh, ul);
                fm_df_rescale(p1h, p1l, exp2_sum, 64LL);
            }
        }
    }
    if (!fallback) {
        const double d2 = (double)p2h + (double)p2l;
        const double d1 = (double)p1h + (double)p1l;
        val += 2.0 * log(d2) + log(d1)
            + (double)exp2_sum * 0.693147180559945309417232121458176568;
    }
    for (int d = 16; d > 0; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sh_red[grp][warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = lane < 4 ? sh_red[grp][lane] : 0.0;
        for (int d = 2; d > 0; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
        if (active && tid == 0) out[m] = val;
    }
}
"""

_AUX_KERNELS = {}
_FUSED_BKS = (8, 12, 16, 20)
_FUSED_MAX_K = 64
_FUSED_MIN_SAMPLES = 256
_CUDA_MODULES = {}
_CUDA_SCOPE = ContextVar("fastmixture2_cuda", default=None)


_LIKELIHOOD_CUDA_SOURCE = (
    _CUDA_COMMON
    + r"""
#if FM_K > 16
#define FM_GL_INDEX(k) (k)
#else
#define FM_GL_INDEX(k) ((k) * FM_BLOCK)
#endif

// Return posterior float64 EM weights at one probability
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

// Form posterior EM weights for one informative triplet
__device__ __forceinline__ void gl_weights(
        const float *gl, const double *p, const double *q, double &a, double &b) {
    a = b = 0.0;
    if (signbit(gl[0]) || gl_flat(gl)) return;
    double h = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
    gl_ratios(gl, gl_clamp(h), a, b);
}

// Reduce exact EM statistics in float64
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
            for (int d = warps >> 1; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0) shared[k] = v;
        }
    }
#else
    for (int k = 0; k < count; ++k) {
        shared[k * FM_BLOCK + threadIdx.x] = val[k];
    }
    __syncthreads();
    for (int d = FM_BLOCK / 2; d >= 32; d >>= 1) {
        if (threadIdx.x < d) {
            for (int k = 0; k < count; ++k) {
                shared[k * FM_BLOCK + threadIdx.x] +=
                    shared[k * FM_BLOCK + threadIdx.x + d];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        for (int k = 0; k < count; ++k) {
            double v = shared[k * FM_BLOCK + threadIdx.x];
            for (int d = 16; d > 0; d >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, d);
            }
            if (threadIdx.x == 0) shared[k * FM_BLOCK] = v;
        }
    }
#endif
}

// Form exact EM weights from packed genotypes or likelihoods
template <bool likelihood>
__device__ __forceinline__ bool em_weights(
        const void *data, int L, int m, int n,
        const double *p, const double *q, double &a, double &b) {
    if constexpr (likelihood) {
        const float *gl = (const float *)data + ((long long)m * L + n) * 3;
        if (signbit(gl[0]) || gl_flat(gl)) return false;
        gl_weights(gl, p, q, a, b);
    } else {
        const int d = decode_geno((const unsigned char *)data + (long long)m * L, n);
        if (d == 9) return false;
        double h = 0.0;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
        h = fmax(fmin(h, 1.0 - 1e-10), 1e-10);
        const double u = 1.0 - h;
        const double inv = 1.0 / (h * u);
        a = (double)d * u * inv;
        b = (double)(2 - d) * h * inv;
    }
    return true;
}

// Update P from exact EM statistics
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

// Accumulate or solve exact Q statistics for either input format
template <bool likelihood, bool solve, bool indexed = false>
__device__ __forceinline__ void em_q_impl(
        const void *data, int M, int N, int L, const double *P,
        const double *Q, double *out, const int *col_idx = nullptr) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int col = indexed ? col_idx[n] : n;
    double stat[FM_K] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        double a, b;
        if (!em_weights<likelihood>(data, L, m, col, p, q, a, b)) continue;
        const double c = a - b;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) stat[k] += p[k] * c + b;
    }
    extern __shared__ double sh_gl64[];
    gl_reduce(sh_gl64, stat, FM_K);
    if (threadIdx.x == 0) {
        if constexpr (solve) {
            em_normalize(q, sh_gl64, FM_GL_INDEX(1), out + (long long)n * FM_K);
        } else {
            #pragma unroll
            for (int k = 0; k < FM_K; ++k) {
                out[(long long)n * FM_K + k] += sh_gl64[FM_GL_INDEX(k)];
            }
        }
    }
}

#if %(likelihood)d
extern "C" __global__ void update_p_likelihood(
        const float *G, int M, int N, const double *P,
        const double *Q, double *out) {
    em_p<true>(G, M, N, N, P, Q, out);
}

extern "C" __global__ void update_q_likelihood(
        const float *G, int M, int N, const double *P,
        const double *Q, double *out) {
    em_q_impl<true, true>(G, M, N, N, P, Q, out);
}

extern "C" __global__ void accumulate_q_likelihood(
        const float *G, int M, int N, const double *P,
        const double *Q, double *out) {
    em_q_impl<true, false>(G, M, N, N, P, Q, out);
}
#else
extern "C" __global__ void update_p_packed_em(
        const unsigned char *G, int M, int N, int L, const double *P,
        const double *Q, double *out) {
    em_p<false>(G, M, N, L, P, Q, out);
}

extern "C" __global__ void update_q_packed_em(
        const unsigned char *G, int M, int N, int L, const double *P,
        const double *Q, double *out) {
    em_q_impl<false, true>(G, M, N, L, P, Q, out);
}

extern "C" __global__ void accumulate_q_packed_em(
        const unsigned char *G, int M, int N, int L, const double *P,
        const double *Q, double *out) {
    em_q_impl<false, false>(G, M, N, L, P, Q, out);
}

extern "C" __global__ void update_q_packed_em_idx(
        const unsigned char *G, int M, int N, int L, const int *idx,
        const double *P, const double *Q, double *out) {
    em_q_impl<false, true, true>(G, M, N, L, P, Q, out, idx);
}

extern "C" __global__ void accumulate_q_packed_em_idx(
        const unsigned char *G, int M, int N, int L, const int *idx,
        const double *P, const double *Q, double *out) {
    em_q_impl<false, false, true>(G, M, N, L, P, Q, out, idx);
}
#endif

// Normalize accumulated exact EM statistics
extern "C" __global__ void solve_q_em(
        int N, const double *Q, const double *stat, double *Q_out) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const long long z = n * FM_K;
    em_normalize(Q + z, stat + z, 1, Q_out + z);
}

// Form bounded float64 EM ratio tiles for either input type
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
        const double h = fmax(fmin(a[z], 1.0 - 1e-10), 1e-10);
        const double u = 1.0 - h;
        const double inv = 1.0 / (h * u);
        a[z] = d * u * inv;
        b[z] = (2.0 - d) * h * inv;
    }
#endif
}

// Finish ancestral frequencies from float64 EM sums
extern "C" __global__ void em_tile_p(
        int M, const double *P, const double *a, const double *b, double *out) {
    const long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= (long long)M * FM_K) return;
    const double x = P[z];
    const double den = x * (a[z] - b[z]) + b[z];
    out[z] = den > 0.0 ? gl_clamp(x * a[z] / den) : x;
}

// Score genotype likelihoods in float64
extern "C" __global__ void likelihood_loglike(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *out) {
    loglike_impl<true>(gl, M, N, N, P, Q, out);
}

#if FM_K >= 16
// Share Q slabs across four independent likelihood marker reductions
extern "C" __global__ void likelihood_loglike_shared(
        const float *gl, int M, int N,
        const double *P, const double *Q, double *out) {
    loglike_shared_impl<true>(gl, M, N, N, P, Q, out);
}
#endif

#if %(likelihood)d
// Count informative training entries
extern "C" __global__ void count_likelihood_samples(
        const float *gl, int M, int N, double *out) {
    count_samples_impl<true>(gl, M, N, N, out);
}

// Score held-out likelihood triplets
extern "C" __global__ void deviance_fold_likelihood(
        const float *gl, int M, int N,
        const double *P, const double *Q, double *out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const double *p = P + (long long)m * FM_K;
    double val = 0.0, prod = 1.0;
    int terms = 0;
    double count = 0.0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const float *x = gl + ((long long)m * N + n) * 3;
        if (signbit(x[0])) {
            const float l0f = fabsf(x[0]);
            if (gl_flat_triplet(l0f, x[1], x[2])) continue;
            const double *q = Q + (long long)n * FM_K;
            gl_score_group(gl_value(l0f, x[1], x[2], p, q), val, prod, terms);
            count += 1.0;
        }
    }
    if (terms) val += log(prod);
    extern __shared__ double sh_fold[];
    const double dev = block_sum(-val, sh_fold);
    count = block_sum(count, sh_fold + FM_BLOCK / 32);
    if (threadIdx.x == 0) {
        out[2LL * m] = dev;
        out[2LL * m + 1] = count;
    }
}
#endif

"""
)


### Accumulate the device ZAL Gram system
def _zalProducts(cp, up, vp, uq, vq, j, w=None, K=0, new=None, mixed=False, state=None):
    n = up.shape[0]
    nt = 256
    total = up.shape[1] + uq.shape[1]
    nb = min(1024, (total + nt - 1) // nt)
    cols = n * n + n
    need = (nb + 1) * cols
    if state is not None:
        red = state.get("red")
        if red is None or red.size < need:
            d = state["d"]
            red = cp.empty(max(need, (nb + 1) * (d * d + d)), dtype=cp.float64)
            state["red"] = red
        out = red[:need].reshape(nb + 1, cols)
    else:
        out = cp.empty((nb + 1, cols), dtype=cp.float64)
    kern = _auxKernels(cp)
    args = (up, vp, cp.int64(up.shape[1]), uq, vq, cp.int64(uq.shape[1]), cp.int32(j), out)
    if w is not None:
        args += (w, cp.int32(K))
    args += (cp.uint64(0),) * 6 + (cp.int32(-1),) if new is None else (*new, cp.int32(j))
    args += (cp.int32(mixed),)
    sfx = "_w" if w is not None else ""
    kern[f"zal_products{sfx}_{n}"]((nb,), (nt,), args)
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
            ((X.shape[0] + 3) // 4,),
            (128,),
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
        cp, up, vp, uq, vq, i, w, q.shape[1], (p, p1, p2, q, q1, q2), mixed, state=S
    )
    a = _zalSolve(A, b)
    if a is None:
        zalRestart(S)
        return False

    if hasattr(cp, "empty"):
        if "a" not in S or S["a"].size < S["d"]:
            S["a"] = cp.empty(S["d"], dtype=cp.float32)
        if hasattr(S["a"], "set"):
            a_dev = S["a"][:n]
            a_dev.set(a.astype(cp.float32, copy=False))
        else:
            a_dev = cp.asarray(a, dtype=cp.float32)
    else:
        a_dev = cp.asarray(a, dtype=cp.float32)
    if base is not None:
        # Retain the first map only when extrapolation will overwrite it
        p0, q0 = base
        if p0 is not None:
            cp.copyto(p0, p1)
        cp.copyto(q0, q1)
    _zalCorrect(cp, p1, S["vp"][:n], a_dev)
    _zalCorrect(cp, q1, S["vq"][:n], a_dev, nrm=True)
    return True


### Fall back to in-memory CuPy kernel caching when the default cache path is unwritable
def _ensureCupyCache():
    if os.environ.get("CUPY_CACHE_DIR") or os.environ.get("CUPY_CACHE_IN_MEMORY"):
        return
    try:
        cur = os.path.expanduser(os.path.join("~", ".cupy", "kernel_cache"))
        while cur and not os.path.exists(cur):
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        if not cur or not os.access(cur, os.W_OK | os.X_OK):
            os.environ["CUPY_CACHE_IN_MEMORY"] = "1"
    except OSError:
        os.environ["CUPY_CACHE_IN_MEMORY"] = "1"


### Import CuPy and validate one CUDA device
def _loadCupy():
    _ensureCupyCache()
    try:
        import cupy as cp
    except (ImportError, OSError, RuntimeError) as err:
        if isinstance(err, ModuleNotFoundError) and err.name == "cupy":
            raise ValueError("--gpu requires CuPy built for the installed CUDA toolkit") from err
        raise ValueError(
            f"--gpu requires CuPy built for the installed CUDA toolkit: {err}"
        ) from err
    try:
        if getattr(cp.cuda.runtime, "is_hip", False):
            raise ValueError("--gpu requires NVIDIA CUDA (ROCm/HIP is not supported)")
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise ValueError("--gpu did not find a CUDA-capable device")
        dev = cp.cuda.Device()
        cc = getattr(dev, "compute_capability", None)
        if cc is not None and int(cc) < 30:
            raise ValueError(f"--gpu requires CUDA compute capability >= 3.0 (found {cc})")
        if hasattr(cp.cuda.runtime, "memGetInfo"):
            cp.cuda.runtime.memGetInfo()
    except ValueError:
        raise
    except Exception as err:
        raise ValueError(f"CuPy could not initialize CUDA: {err}") from err
    return cp


### Reuse bounded host buffers and workers within one analysis
def _cudaScope(cp, stack, n, max_k=0):
    state = {"max_k": max_k} if max_k > 0 else {}
    token = _CUDA_SCOPE.set(state)
    stack.callback(_closeCudaScope, cp, state, token)
    if n > 1:
        state["pool"] = stack.enter_context(ThreadPoolExecutor(max_workers=min(n - 1, 16)))


### Bind reusable device input to the full host snapshot
def _cudaInput(G):
    _CUDA_SCOPE.get().setdefault("source", G["data"])


### Find the retained input for this device and source
def _inputScope(cp, X):
    state = _CUDA_SCOPE.get()
    if state is not None and state.get("source") is X and X is not None:
        dev = cp.cuda.Device().id
        if state.get("device", dev) == dev:
            return state


### Count retained bytes when sizing a replacement workspace
def _inputBytes(state, cp=None):
    B = None if state is None else state.get("input")
    if B is None:
        return 0
    if cp is not None:
        dev = cp.cuda.Device().id
        if state.get("device", dev) != dev:
            return 0
    return B.nbytes


### Evict a retained panel before retrying an allocation
def _dropInput(cp):
    state = _CUDA_SCOPE.get()
    if state is None:
        return False
    dev = cp.cuda.Device().id
    if state.get("device", dev) != dev:
        return False
    if state.pop("input", None) is not None:
        _releaseCuda(cp)
        return True
    return False


### Drop retained buffers after workers have stopped
def _closeCudaScope(cp, state, token):
    dev_id = state.get("device")
    ctx = cp.cuda.Device(dev_id) if dev_id is not None and hasattr(cp.cuda, "Device") else None
    try:
        with ctx if ctx is not None else nullcontext():
            with suppress(Exception):
                cp.cuda.runtime.deviceSynchronize()
            _CUDA_SCOPE.reset(token)
            token = None
            state.clear()
            _releaseCuda(cp, sync=False)
    finally:
        if token is not None:
            _CUDA_SCOPE.reset(token)
        state.clear()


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


### Set cuBLAS default math and optional host pointer mode
@contextmanager
def _cublasDefault(cp, active=True, host_ptr=False):
    cuda = getattr(cp, "cuda", None)
    blas = getattr(cuda, "cublas", None)
    dev = getattr(cuda, "device", None)
    if (
        not active
        or blas is None
        or not hasattr(dev, "get_cublas_handle")
        or not hasattr(blas, "getMathMode")
        or not hasattr(blas, "setMathMode")
        or not hasattr(blas, "CUBLAS_DEFAULT_MATH")
    ):
        yield
        return
    ptr_ok = (
        host_ptr
        and hasattr(blas, "getPointerMode")
        and hasattr(blas, "setPointerMode")
        and hasattr(blas, "CUBLAS_POINTER_MODE_HOST")
    )
    handle = dev.get_cublas_handle()
    math = blas.getMathMode(handle)
    mode = blas.getPointerMode(handle) if ptr_ok else None
    changed_ptr = False
    changed_math = False
    try:
        if ptr_ok and mode != blas.CUBLAS_POINTER_MODE_HOST:
            blas.setPointerMode(handle, blas.CUBLAS_POINTER_MODE_HOST)
            changed_ptr = True
        if math != blas.CUBLAS_DEFAULT_MATH:
            blas.setMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
            changed_math = True
        yield
    finally:
        if changed_ptr:
            with suppress(Exception):
                blas.setPointerMode(handle, mode)
        if changed_math:
            with suppress(Exception):
                blas.setMathMode(handle, math)


### Reuse an existing copy pool or create a bounded host worker pool
def _copyPool(D=None):
    raw = os.environ.get("OMP_NUM_THREADS", "1").split(",", 1)[0].strip()
    try:
        n = max(1, int(raw))
    except ValueError:
        n = 1
    workers = min(n - 1, 16)
    scope = _CUDA_SCOPE.get() or {}
    pool = (
        ((None if D is None else D.get("copy_pool")) or scope.get("pool")) if workers > 0 else None
    )
    ctx = (
        nullcontext(pool)
        if pool is not None or workers < 1
        else ThreadPoolExecutor(max_workers=workers)
    )
    return workers + 1, ctx


### Allocate paired pinned host buffers, device tiles, stream, and sync events
def _allocAsyncPair(cp, np, B, cache=False):
    b2 = cp.empty_like(B)
    sync = {
        "copy_stream": cp.cuda.Stream(non_blocking=True),
        "copy_done": tuple(cp.cuda.Event(disable_timing=True) for _ in range(2)),
        "compute_done": tuple(cp.cuda.Event(disable_timing=True) for _ in range(2)),
        "tile_copied": [False, False],
        "tile_used": [False, False],
    }
    if cache:
        sync.update(cache_done=cp.cuda.Event(disable_timing=True), cache_copied=False)
    host = tuple(
        np.frombuffer(x, dtype=B.dtype, count=B.size).reshape(B.shape)
        for x in _pinnedPair(cp, B.nbytes)
    )
    return host, (B, b2), sync


### Try allocating one pinned async tile pair within host and device reserves
def _tryAsyncPair(cp, np, B, extra=0):
    if not (
        hasattr(cp.cuda, "Stream")
        and hasattr(cp.cuda, "alloc_pinned_memory")
        and hasattr(cp.cuda, "get_current_stream")
    ):
        return None
    if not _hostPinnedOk(B.nbytes, _CUDA_SCOPE.get(), extra=extra):
        return None
    free, reserve = _deviceReserve(cp)
    if free < B.nbytes + extra + reserve:
        return None
    try:
        host, pair, sync = _allocAsyncPair(cp, np, B)
        return {"cp": cp, "np": np, "B_pair": pair, "H_pair": host, **sync}
    except (AttributeError, MemoryError, RuntimeError):
        _dropPinned(cp)
        return None


### Query free device memory and the reserved safety headroom
def _deviceReserve(cp):
    free, total = cp.cuda.runtime.memGetInfo()
    return free, max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)


### Release unused CUDA allocations while preserving live scoped buffers
def _releaseCuda(cp, sync=True):
    if sync:
        with suppress(Exception):
            cp.cuda.runtime.deviceSynchronize()
    with suppress(Exception):
        cp.get_default_memory_pool().free_all_blocks()
    with suppress(Exception):
        cp.get_default_pinned_memory_pool().free_all_blocks()


### Check whether one array view aliases another allocation
def _arrayAliases(a, b):
    if a is None or b is None:
        return False
    cur = getattr(a, "base", None)
    while cur is not None:
        if cur is b:
            return True
        cur = getattr(cur, "base", None)
    return False


### Release mixed-only buffers before permanent float64 refinement
def _releaseMixed(D):
    freed = False
    W = D.get("blas")
    if W is not None and "p" in W:
        s_old = W.get("s")
        for key in (
            "p",
            "q",
            "s",
            "w",
            "z",
            "t",
            "weights",
            "outer",
            "add",
            "solve_p",
            "fused",
            "fused_groups",
            "parts",
        ):
            W.pop(key, None)
        if "solve" in W and W["solve"] is None:
            for key in ("g64", "h64", "tab"):
                W.pop(key, None)
            del s_old
        else:
            tab = W.get("tab")
            if _arrayAliases(tab, s_old):
                need = min(tab.size, min(D["N"], W["g64"].shape[0]) * (D["K"] + 2) ** 2)
                W.pop("tab", None)
                del s_old, tab
                _releaseCuda(D["cp"], sync=False)
                try:
                    W["tab"] = D["cp"].empty(need, dtype=D["cp"].float64)
                except D["cp"].cuda.memory.OutOfMemoryError:
                    pass
            else:
                del s_old, tab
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
                "m32",
                "n32",
                "p32",
                "q32",
                "weights32",
                "outer32",
                "add",
                "cast_outer",
                "prod",
                "q_full",
                "fused",
                "fused_groups",
                "parts",
            ):
                W.pop(key, None)
        freed = True
    if D.get("q32") is not None:
        D["q32"] = None
        freed = True
    if isinstance(D.get("like_df"), dict):
        D["like_df"] = False
        freed = True
    elif D.get("like_df") is None:
        D["like_df"] = False
    score = D.get("score_q")
    if freed or (score is not None and score[2]):
        D.pop("score_q", None)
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
    return (128, stats * (4 if K >= 8 else 128) * 8, 128 * 8)


### Format CUDA constants and bound high-K unrolling
def _kernelSource(src, K, block, gl):
    if K > 16:
        warp_loops = ("for (int d = 16;", "for (int d = warps >> 1;")
        src = "\n".join(
            ("#pragma unroll\n" if line.lstrip().startswith(warp_loops) else "#pragma unroll 1\n")
            + line
            if line.lstrip().startswith("for (")
            else line
            for line in src.splitlines()
            if "#pragma unroll" not in line
        )

        # Keep the four packed CV slots unrolled at every K
        src = src.replace(
            "#pragma unroll 1\n        for (int pos = 0; pos < 4;",
            "#pragma unroll\n        for (int pos = 0; pos < 4;",
        )
    return src % {
        "components": K,
        "likelihood": int(gl),
        "block_size": block,
        "likelihood_trust_radius": defaults.LIKELIHOOD_TRUST_RADIUS,
    }


### Compile and cache one CuPy RawModule for the active device
def _rawModule(cp, key, build, alt=None):
    cached = _CUDA_MODULES.get(key)
    if cached is None and alt is not None:
        cached = _CUDA_MODULES.get(alt)
    mod = cached[1] if cached is not None and cached[0] is cp else None
    if mod is None:
        try:
            mod = cp.RawModule(code=build(), options=("--std=c++17",))
            if hasattr(mod, "compile"):
                mod.compile()
        except Exception as err:
            raise ValueError(
                f"CuPy could not compile the fastmixture2 CUDA kernels: {err}"
            ) from err
        _CUDA_MODULES[key] = (cp, mod)
    return mod


### Compile specialized kernels and optional fusion kernels
def _compileKernels(cp, K, block, names, gl=False, opt=False, aux=False):
    names = tuple(names)
    dev = cp.cuda.Device().id
    tiled = (not gl or opt) and (K > 16 or any(name.startswith("tile_") for name in names))
    key = (id(cp), dev, K, block, bool(gl), bool(opt), defaults.LIKELIHOOD_TRUST_RADIUS)
    ts = perf_counter()

    # Build the K-specialized kernel source for the requested module
    def build():
        src = _LIKELIHOOD_CUDA_SOURCE if gl and not opt else _CUDA_SOURCE + _LIKELIHOOD_CUDA_SOURCE
        if tiled:
            src += _TILED_CUDA_SOURCE
        return _kernelSource(src, K, block, gl)

    # Reuse each K-specialized module across CV folds and optimizer phases
    mod = _rawModule(cp, (*key, tiled), build, alt=(*key, True) if not tiled else None)
    try:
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
            "packed_xq_8",
            "packed_xq_12",
            "packed_xq_16",
            "packed_xq_20",
            "packed_xta_8",
            "packed_xta_12",
            "packed_xta_16",
            "packed_xta_20",
            "center_likelihood",
            "estimate_likelihood_freq",
            "sum_rows",
            "zal_products_1",
            "zal_products_2",
            "zal_products_3",
            "zal_products_w_1",
            "zal_products_w_2",
            "zal_products_w_3",
            "zal_correct_p",
            "zal_correct_q",
            "zal_correct_q_wide",
            "qn_products",
            "qn_products_w",
            "qn_coefficients",
            "qn_update_p",
            "blend",
            "qn_update_q",
            "qn_update_q_wide",
            "super_q",
            "split_f64_df",
            "packed_loglike_df",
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


### Check whether the active CUDA device has reduced float64 throughput
def _lowFp64(cp):
    try:
        ratio = cp.cuda.Device().attributes.get("SingleToDoublePrecisionPerfRatio", 0)
    except (AttributeError, RuntimeError):
        return False
    return isinstance(ratio, int) and ratio >= 8


### Query active CUDA multiprocessor count for occupancy-scaled grid splits
def _deviceSmCount(cp):
    try:
        sm = cp.cuda.Device().attributes.get("MultiProcessorCount", 0)
    except (AttributeError, RuntimeError):
        return 70
    return sm if isinstance(sm, int) and sm > 0 else 70


### Return the cached complete device panel for X when resident
def _cachedInput(cp, X, M):
    state = None if cp is None or X is None else _inputScope(cp, X)
    B = None if state is None else state.get("input")
    return B if B is not None and len(B) == M else None


### Load input directly into device storage
def _deviceData(cp, X):
    shape, dt, _ = plink.layout(X)
    B = _cachedInput(cp, X, shape[0])
    if B is not None:
        return B.copy()
    out = cp.empty(shape, dtype=dt)
    _setDevice(out, X)
    return out


### Reuse a complete unmasked device panel
def _residentInput(cp, G):
    X = G["data"]
    if not kernels.isFoldMasked(G):
        B = _cachedInput(cp, X, plink.layout(X)[0][0])
        if B is not None:
            return B
    return _deviceData(cp, X)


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


### Select fused packed kernel column tile width for width K
def _fusedBK(K):
    if K <= 8:
        return 8
    if K <= 12:
        return 12
    if K <= 16:
        return 16
    if K <= 20:
        return 20
    return 16


### Choose a split-reduction factor and optional scratch buffer for fused SVD kernels
def _fusedSplit(cp, extent, grid_base, min_chunk, step, out_elems, scratch, key):
    target = max(280, 4 * _deviceSmCount(cp))
    split = 1
    while (
        split * grid_base < target
        and extent // (split * 2) >= min_chunk
        and (split * 2) * out_elems * 4 <= (64 << 20)
    ):
        split *= 2
    per_split = extent if split == 1 else ((extent + split - 1) // split + step - 1) // step * step
    split = max(1, (extent + per_split - 1) // per_split)
    buf = None
    if split > 1:
        need = split * out_elems
        buf = scratch.get(key)
        if buf is None or buf.size < need:
            try:
                buf = cp.empty(need, dtype=cp.float32)
                scratch[key] = buf
            except cp.cuda.memory.OutOfMemoryError:
                split = 1
                per_split = extent
                buf = None
    return split, per_split, buf


### Launch fused A = X @ Q directly on one packed 2-bit device tile
def _launchPackedXQ(cp, np, xq, Bd, fd, N, L_bytes, Q_dev, A_out, scratch):
    m = int(Bd.shape[0])
    K = int(Q_dev.shape[1])
    BK = _fusedBK(K)
    gx, gz = (m + 255) // 256, (K + BK - 1) // BK
    split_n, n_per_split, buf = _fusedSplit(cp, N, gx * gz, 512, 128, m * K, scratch, "A_part")
    dst = A_out if split_n == 1 else buf[: split_n * m * K].reshape(split_n, m, K)
    xq[BK](
        (gx, split_n, gz),
        (128,),
        (
            Bd,
            np.int32(m),
            np.int32(N),
            np.int32(L_bytes),
            np.int32(K),
            fd,
            Q_dev,
            dst,
            np.int32(split_n),
            np.int32(n_per_split),
        ),
    )
    if split_n > 1:
        cp.sum(dst, axis=0, out=A_out)


### Launch fused H =/+= X^T @ A directly on one packed 2-bit device tile
def _launchPackedXTA(cp, np, xta, Bd, fd, N, L_bytes, A_dev, H_out, scratch, add=False):
    m = int(Bd.shape[0])
    K = int(A_dev.shape[1])
    BK = _fusedBK(K)
    gx, gz = (N + 511) // 512, (K + BK - 1) // BK
    split_m, m_per_split, buf = _fusedSplit(cp, m, gx * gz, 256, 64, N * K, scratch, "H_part")
    part = np.uint64(0) if split_m == 1 else buf[: split_m * N * K].reshape(split_m, N, K)
    xta[BK](
        (gx, split_m, gz),
        (128,),
        (
            Bd,
            np.int32(m),
            np.int32(N),
            np.int32(L_bytes),
            np.int32(K),
            fd,
            A_dev,
            H_out,
            part,
            np.int32(split_m),
            np.int32(m_per_split),
            np.int32(1 if add and split_m == 1 else 0),
        ),
    )
    if split_m > 1:
        if add:
            for s in range(split_m):
                H_out += part[s]
        else:
            cp.sum(part, axis=0, out=H_out)


### Use packed projection for skinny products
def _packedProjection(gl, N, K):
    return not gl and defaults.GPU_SVD_MIN_SAMPLES <= N and K <= _FUSED_MAX_K


### Check whether fused packed 2-bit SVD kernels apply to width W
def _fusedSvd(tiles, W):
    return (
        not tiles["gl"]
        and _FUSED_MIN_SAMPLES <= tiles["N"]
        and W <= _FUSED_MAX_K
        and tiles.get("packed_xq") is not None
        and tiles.get("packed_xta") is not None
    )


### Allocate one packed or likelihood SVD tile state
def _svdTiles(cp, np, G, f, K, max_bytes, project=False, center=True):
    gl = G.get("likelihoods", False)
    X = G["data"]
    shape, _, _ = plink.layout(X)
    M, N = shape[0], G["samples"]
    L = shape[1]
    packed_proj = project and _packedProjection(gl, N, K)
    width = (16 if center else 12) * N if gl else (L if (not center or packed_proj) else 4 * N)
    chunk = max(1, min(M, defaults.SVD_CHUNK_MARKERS, max_bytes // width))
    kern = _auxKernels(cp)
    has_fused = not gl and kern.get("packed_xq_8") is not None
    packed_svd = (
        has_fused
        and not project
        and _FUSED_MIN_SAMPLES <= N
        and defaults.svdWidth(M, N, K) <= _FUSED_MAX_K
    )
    resident = _cachedInput(cp, X, M) is not None
    skip_stage = resident and (project or not center)
    shape = (chunk, *shape[1:])
    return {
        "cp": cp,
        "np": np,
        "gl": gl,
        "G": X,
        "mapped": G.get("mapped", False),
        "M": M,
        "N": N,
        "L": L,
        "chunk": chunk,
        "block": 128,
        "center": kern["center_likelihood"] if gl else kern["decode_centered_packed"],
        "estimate": kern.get("estimate_likelihood_freq"),
        "packed_xq": {bk: kern[f"packed_xq_{bk}"] for bk in _FUSED_BKS} if has_fused else None,
        "packed_xta": {bk: kern[f"packed_xta_{bk}"] for bk in _FUSED_BKS} if has_fused else None,
        "B": None if skip_stage else cp.empty(shape, dtype=cp.float32 if gl else cp.uint8),
        "f": None if skip_stage else cp.empty(chunk, dtype=cp.float32),
        "X": None if not center or packed_proj or packed_svd else cp.empty((chunk, N), cp.float32),
        "f_host": f,
    }


### Estimate pooled likelihood frequencies on the device
def _svdFrequencies(T):
    np = T["np"]
    cp = T.get("cp")
    M = T["M"]
    f = np.empty(M, dtype=np.float32)
    G_dev = _cachedInput(cp, T.get("G"), M)
    if G_dev is not None:
        out = cp.empty(M, dtype=cp.float32)
        for b in range(0, M, 65_535):
            e = min(b + 65_535, M)
            m = e - b
            T["estimate"](
                (m,), (T["block"],), (G_dev[b:e], np.int32(m), np.int32(T["N"]), out[b:e])
            )
        out.get(out=f)
        T["f_host"] = f
        return f
    out = None
    if cp is not None:
        oom = getattr(getattr(getattr(cp, "cuda", None), "memory", None), "OutOfMemoryError", ())
        try:
            out = cp.empty(M, dtype=cp.float32)
            if not hasattr(out, "get"):
                out = None
        except (AttributeError, MemoryError, oom):
            out = None
    release = T.get("mapped", False) and plink.mappedExceedsRam(T["G"])
    async_freq = (
        _tryAsyncPair(cp, np, T["B"])
        if cp is not None
        and T.get("B") is not None
        and (M + T["chunk"] - 1) // T["chunk"] >= defaults.GPU_PREFETCH_MIN_TILES
        else None
    )

    # Estimate frequencies for one staged likelihood tile
    def step(b, e, B):
        m = e - b
        x = T["f"][:m] if out is None else out[b:e]
        T["estimate"]((m,), (T["block"],), (B, np.int32(m), np.int32(T["N"]), x))
        if out is None:
            x.get(out=f[b:e])
        if release:
            plink.mappedRelease(T["G"], b, e, np)

    with plink.mappedStream(T["G"], np):
        if async_freq is not None:
            bounds = ((b, min(b + T["chunk"], M)) for b in range(0, M, T["chunk"]))

            # Stage one likelihood marker tile into a pinned host slot
            def read(b, e, i, pool, workers):
                return _copyRows(async_freq["H_pair"][i][: e - b], T["G"], b, pool, workers)

            # Upload one staged likelihood tile asynchronously
            def upload(b, e, i, stream):
                B = async_freq["B_pair"][i][: e - b]
                B.set(async_freq["H_pair"][i][: e - b], stream=stream)
                return B

            try:
                for b, e, B in _asyncTilePump(async_freq, bounds, read, upload):
                    step(b, e, B)
            finally:
                async_freq["copy_stream"].synchronize()
                cp.cuda.get_current_stream().synchronize()
                async_freq = None
                _releaseCuda(cp, sync=False)
        else:
            for b in range(0, M, T["chunk"]):
                e = min(b + T["chunk"], M)
                B = T["B"][: e - b]
                _setDevice(B, T["G"], b)
                step(b, e, B)
    if out is not None:
        out.get(out=f)
    T["f_host"] = f
    return f


### Retry a CUDA pass once after evicting cached resident input on OOM
def _runWithInputRetry(fn, rng=None):
    cp = _loadCupy()
    try:
        if _inputBytes(_CUDA_SCOPE.get(), cp):
            state = None if rng is None else rng.bit_generator.state
            try:
                return fn(cp)
            except cp.cuda.memory.OutOfMemoryError:
                if not _dropInput(cp):
                    raise
            _releaseCuda(cp, sync=False)
            if state is not None:
                rng.bit_generator.state = state
        return fn(cp)
    finally:
        _releaseCuda(cp)


### Estimate pooled likelihood frequencies without allocating centering storage
def _estimateFrequencies(G, limit):
    import numpy as np

    # Run one frequency estimation pass and release its tiles before unwinding
    def run(cp):
        T = _svdTiles(cp, np, G, None, 1, limit, center=False)
        try:
            return _svdFrequencies(T)
        finally:
            del T

    return _runWithInputRetry(run)


### Upload one sequential or selected SVD tile
def _svdCopy(T, B, f, b, e, s, buf=None):
    np = T["np"]
    idx = slice(b, e) if s is None else s[b:e]
    if s is None:
        _setDevice(B, T["G"], b)
    elif buf is not None:
        h = buf[: e - b]
        plink.takeRows(T["G"], idx, out=h)
        B.set(h)
    else:
        B.set(np.ascontiguousarray(plink.takeRows(T["G"], idx)))
    f.set(np.ascontiguousarray(T["f_host"][idx], dtype=np.float32))


### Center one genotype or likelihood tile
def _svdCenter(T, B, f):
    np = T["np"]
    m, N = B.shape[0], T["N"]
    if T["X"] is None:
        T["X"] = T["cp"].empty((T["chunk"], N), T["cp"].float32)
    X = T["X"][:m]
    args = (B, np.int32(m), np.int32(N))
    if not T["gl"]:
        args += (np.int32(T["L"]),)
    elems = m * (N if T["gl"] else T["L"])
    T["center"]((min(2_147_483_647, (elems + 255) // 256),), (256,), (*args, f, X))
    return X


### Release failed pinned staging buffers and device memory pools
def _dropPinned(cp):
    scope = _CUDA_SCOPE.get()
    if scope is not None:
        scope.pop("pin", None)
    _releaseCuda(cp, sync=False)


### Allocate pinned tile pairs for uncached streamed SVD passes
def _prepareSvdAsync(cp, np, T):
    pair = _tryAsyncPair(cp, np, T["B"], extra=T["f"].nbytes)
    if pair is None:
        return None
    try:
        fmem = tuple(cp.cuda.alloc_pinned_memory(T["chunk"] * 4) for _ in range(2))
        fh = tuple(np.frombuffer(x, np.float32, count=T["chunk"]) for x in fmem)
        fd = (T["f"], cp.empty_like(T["f"]))
        pair.update(f_host=fh, f_dev=fd, _fmem=fmem)
        return pair
    except (AttributeError, MemoryError, RuntimeError):
        pair = None
    _dropPinned(cp)
    return None


### Yield sequential or selected raw device tiles and frequencies
def _svdPackedTiles(T, s=None, A=None, whole=False):
    if T["f_host"] is None:
        raise ValueError("Likelihood frequencies must be estimated first")
    M = T["M"] if s is None else s.shape[0]
    if isinstance(A, tuple):
        if len(A) == 3:
            G_dev, f_dev, s_dev = A
            cp = T["cp"]
            take = hasattr(cp, "take") and T.get("B") is not None and T.get("f") is not None
            for b in range(0, M, T["chunk"]):
                e = min(b + T["chunk"], M)
                idx = s_dev[b:e]
                if take:
                    B, f = T["B"][: e - b], T["f"][: e - b]
                    cp.take(G_dev, idx, axis=0, out=B)
                    cp.take(f_dev, idx, axis=0, out=f)
                else:
                    B, f = G_dev[idx], f_dev[idx]
                yield b, e, B, f
            return
        if whole:
            yield 0, M, A[0], A[1]
            return
        for b in range(0, M, T["chunk"]):
            e = min(b + T["chunk"], M)
            yield b, e, A[0][b:e], A[1][b:e]
        return
    np = T["np"]
    release = s is None and T.get("mapped", False) and plink.mappedExceedsRam(T["G"])
    random = s is not None and len(s) * 2 <= T["M"]
    D = T.get("async_svd")
    if D is not None:
        G, f_all = T["G"], T["f_host"]
        bounds = ((b, min(b + T["chunk"], M)) for b in range(0, M, T["chunk"]))

        # Stage one SVD marker tile into a pinned host slot
        def read(b, e, i, pool, workers):
            h = D["H_pair"][i][: e - b]
            if s is None:
                return _copyRows(h, G, b, pool, workers)
            return _takeBootRows(h, G, s[b:e], pool, workers)

        # Upload one staged SVD tile and its frequencies asynchronously
        def upload(b, e, i, stream):
            m = e - b
            B = D["B_pair"][i][:m]
            B.set(D["H_pair"][i][:m], stream=stream)
            idx = slice(b, e) if s is None else s[b:e]
            np.copyto(D["f_host"][i][:m], f_all[idx], casting="unsafe")
            fd = D["f_dev"][i][:m]
            fd.set(D["f_host"][i][:m], stream=stream)
            return B, fd

        with plink.mappedStream(G, np, random=random):
            for b, e, (B, f) in _asyncTilePump(D, bounds, read, upload):
                yield b, e, B, f
                if release:
                    plink.mappedRelease(G, b, e, np)
        return
    buf = None
    if s is not None and T["chunk"] < M:
        shape, dt, _ = plink.layout(T["G"])
        buf = np.empty((T["chunk"], *shape[1:]), dtype=dt)
    with plink.mappedStream(T["G"], np, random=random):
        for b in range(0, M, T["chunk"]):
            e = min(b + T["chunk"], M)
            m = e - b
            B, f = T["B"][:m], T["f"][:m]
            _svdCopy(T, B, f, b, e, s, buf=buf)
            yield b, e, B, f
            if release:
                plink.mappedRelease(T["G"], b, e, np)


### Yield sequential or selected centered SVD tiles
def _svdRows(T, s=None, A=None):
    if T["f_host"] is None:
        raise ValueError("Likelihood frequencies must be estimated first")
    M = T["M"] if s is None else s.shape[0]
    if A is not None and not isinstance(A, tuple):
        yield 0, M, A
        return
    for b, e, B, f in _svdPackedTiles(T, s, A):
        yield b, e, _svdCenter(T, B, f)


### Compute float64 Gram matrix X' X without allocating a full float64 copy of X
def _gram64GPU(cp, X):
    if X.dtype == cp.float64:
        return X.T @ X
    M, L = X.shape
    gram = cp.zeros((L, L), dtype=cp.float64)
    step = max(1, min(M, (16 << 20) // max(1, 8 * L)))
    for b in range(0, M, step):
        c64 = X[b : min(b + step, M)].astype(cp.float64)
        gram += c64.T @ c64
    return gram


### Compute a thin device SVD through its float64 Gram matrix
def _eigSVD(cp, X, K=None):
    v, V = cp.linalg.eigh(_gram64GPU(cp, X))
    n = v.shape[0] if K is None else K
    if n < 1 or n > v.shape[0]:
        raise ValueError("Initialization SVD rank exceeds its matrix dimensions")
    s = cp.arange(v.shape[0] - 1, v.shape[0] - n - 1, -1)
    S = cp.sqrt(cp.maximum(v[s], 0.0))
    tole = cp.sqrt(cp.finfo(S.dtype).eps * max(X.shape)) * S[0]
    bad = ~(S[0] > 0.0) | ~(S[-1] > tole)
    if bool(bad):
        # Retry the source SVD when the Gram matrix loses rank
        U, S, V = cp.linalg.svd(X, full_matrices=False)
        n = S.shape[0] if K is None else K
        if K is not None and (
            n > S.shape[0]
            or bool(~(S[0] > 0.0) | ~(S[n - 1] > cp.finfo(S.dtype).eps * max(X.shape) * S[0]))
        ):
            raise ValueError("Initialization matrix is rank deficient for the selected K")
        return (
            cp.ascontiguousarray(U[:, :n]),
            cp.ascontiguousarray(S[:n]),
            cp.ascontiguousarray(V[:n].T),
        )
    V = V[:, s]
    scale = (V * (1.0 / S)).astype(X.dtype, copy=False)
    U = X @ scale
    return (
        cp.ascontiguousarray(U, dtype=X.dtype),
        cp.ascontiguousarray(S, dtype=X.dtype),
        cp.ascontiguousarray(V, dtype=X.dtype),
    )


### Extract one rank from a shared randomized sketch
def _svdFactors(cp, R, V, K):
    U, S, R0 = _eigSVD(cp, R, K)
    return cp.asnumpy(U), cp.asnumpy(S), cp.asnumpy(V @ R0)


### Compute and optionally save a tiled randomized sketch
def _randomSVD(cp, np, tiles, s, K, power, rng, cache=None):
    M = tiles["M"] if s is None else s.shape[0]
    if cache is None:
        key = defaults.svdWidth(M, tiles["N"], K)
    else:
        from fastmixture2 import utils

        key, _ = utils._svdWidth(M, tiles["N"], K, cache)
    R, V = _svdSketch(cp, np, tiles, s, M, key, power, rng)
    if cache is not None:
        size = R.nbytes + V.nbytes
        if utils._cacheFits(cache, "svd", size):
            utils._recordCache(
                cache,
                "svd",
                (key, cp.asnumpy(R), cp.asnumpy(V), rng.bit_generator.state),
                "svd",
                size,
            )
    return _svdFactors(cp, R, V, K)


### Iterate the common CUDA basis before extracting a rank
def _svdSketch(cp, np, tiles, s, M, W, power, rng):
    R = cp.asarray(rng.standard_normal(size=(M, W), dtype=np.float32))
    A = cp.zeros((tiles["N"], W), dtype=cp.float32)
    T = cp.empty_like(A)
    B = None
    fused = _fusedSvd(tiles, W)
    G_dev = _cachedInput(cp, tiles.get("G"), tiles["M"])
    if G_dev is not None:
        f_dev = cp.asarray(tiles["f_host"], dtype=cp.float32)
        resident = (G_dev, f_dev) if s is None else (G_dev, f_dev, cp.asarray(s))
    else:
        resident = None
    size = 4 * M * tiles["N"]
    work = sum(tiles[x].nbytes for x in ("B", "X", "f") if tiles.get(x) is not None)
    if not fused and tiles.get("X") is None:
        work += 4 * tiles["chunk"] * tiles["N"]
    free, reserve = _deviceReserve(cp)

    # Cache GL dosages or small-N centered tiles when fused packed kernels do not apply
    if (
        not fused
        and size <= free - reserve
        and (tiles["gl"] or size + work <= defaults.GPU_SVD_WORKSPACE_BYTES)
    ):
        try:
            B = cp.empty((M, tiles["N"]), dtype=cp.float32)
        except cp.cuda.memory.OutOfMemoryError:
            pass
        if B is not None:
            for b, e, X in _svdRows(tiles, s, resident):
                B[b:e] = X

    # Reuse a complete resident panel and compact selected packed rows once when they fit
    packed_size = M * (tiles["L"] + 4)
    if B is None and resident is not None:
        if fused and len(resident) == 3 and packed_size <= free - reserve:
            try:
                B = (resident[0][resident[2]], resident[1][resident[2]])
            except cp.cuda.memory.OutOfMemoryError:
                B = resident
        else:
            B = resident

    # Cache packed rows within the available device memory
    if B is None and not tiles["gl"] and packed_size <= free - reserve:
        try:
            B = (cp.empty((M, tiles["L"]), dtype=cp.uint8), cp.empty(M, dtype=cp.float32))
        except cp.cuda.memory.OutOfMemoryError:
            B = None
        if B is not None:
            release = (
                s is None and tiles.get("mapped", False) and plink.mappedExceedsRam(tiles["G"])
            )
            random = s is not None and len(s) * 2 <= tiles["M"]
            buf = None
            if s is not None and tiles["chunk"] < M:
                shape, dt, _ = plink.layout(tiles["G"])
                buf = np.empty((tiles["chunk"], *shape[1:]), dtype=dt)
            with plink.mappedStream(tiles["G"], np, random=random):
                for b in range(0, M, tiles["chunk"]):
                    e = min(b + tiles["chunk"], M)
                    _svdCopy(tiles, B[0][b:e], B[1][b:e], b, e, s, buf=buf)
                    if release:
                        plink.mappedRelease(tiles["G"], b, e, np)

    async_svd = None
    if (
        B is None
        and tiles.get("mapped", False)
        and (M + tiles["chunk"] - 1) // tiles["chunk"] >= defaults.GPU_PREFETCH_MIN_TILES
    ):
        async_svd = _prepareSvdAsync(cp, np, tiles)
        if async_svd is not None:
            tiles["async_svd"] = async_svd

    try:
        with _cublasDefault(cp):
            if fused:
                xq, xta = tiles["packed_xq"], tiles["packed_xta"]
                N, L_bytes = tiles["N"], tiles["L"]
                scratch = {}
                first = True
                for b, e, Bd, fd in _svdPackedTiles(tiles, s, B, whole=True):
                    _launchPackedXTA(
                        cp, np, xta, Bd, fd, N, L_bytes, R[b:e], A, scratch, add=not first
                    )
                    first = False
                V, _, _ = _eigSVD(cp, A)
                shift = 0.0

                for _ in range(power):
                    first = True
                    for b, e, Bd, fd in _svdPackedTiles(tiles, s, B, whole=True):
                        C = R[b:e]
                        _launchPackedXQ(cp, np, xq, Bd, fd, N, L_bytes, V, C, scratch)
                        _launchPackedXTA(
                            cp, np, xta, Bd, fd, N, L_bytes, C, A, scratch, add=not first
                        )
                        first = False
                    if shift:
                        cp.multiply(V, shift, out=T)
                        A -= T
                    V, S, _ = _eigSVD(cp, A)
                    v = float(S[-1].get())
                    if v > shift:
                        shift = 0.5 * (v + shift)

                for b, e, Bd, fd in _svdPackedTiles(tiles, s, B, whole=True):
                    _launchPackedXQ(cp, np, xq, Bd, fd, N, L_bytes, V, R[b:e], scratch)
                scratch.clear()
            else:
                for b, e, X in _svdRows(tiles, s, B):
                    if b == 0 and e == M:
                        cp.matmul(X.T, R, out=A)
                    else:
                        cp.matmul(X.T, R[b:e], out=T)
                        A += T
                V, _, _ = _eigSVD(cp, A)
                A.fill(0.0)
                shift = 0.0

                for _ in range(power):
                    for b, e, X in _svdRows(tiles, s, B):
                        if b == 0 and e == M:
                            cp.matmul(X, V, out=R)
                            cp.matmul(X.T, R, out=A)
                        else:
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

                for b, e, X in _svdRows(tiles, s, B):
                    cp.matmul(X, V, out=R[b:e])
    finally:
        if async_svd is not None:
            async_svd["copy_stream"].synchronize()
            cp.cuda.get_current_stream().synchronize()
            tiles.pop("async_svd", None)
    return R, V


### Prepare a projection product shared by direct and buffered tiles
def _projectProduct(cp, np, T, A):
    if T["f_host"] is None:
        raise ValueError("Likelihood frequencies must be estimated first")
    N, K = A.shape
    if not _packedProjection(T["gl"], N, K):
        a = cp.asarray(A, dtype=cp.float32, order="C")

        # Center one tile and multiply on the right by the projection factor
        def product(B, f, Y):
            cp.matmul(_svdCenter(T, B, f), a, out=Y)

        return product

    T["X"] = None
    L = T["L"]
    a = cp.asarray(A, dtype=cp.float32, order="C")
    xq = T.get("packed_xq")
    if xq is None:
        kern = _auxKernels(cp)
        xq = {bk: kern[f"packed_xq_{bk}"] for bk in _FUSED_BKS}
    scratch = {}

    # Project one packed tile directly without materializing a dense buffer
    def product(B, f, Y):
        _launchPackedXQ(cp, np, xq, B, f, N, L, a, Y, scratch)

    return product


### Yield projection tiles from sequential or resident input
def _projectRows(cp, T, K, product):
    np = T.get("np")
    G = T.get("G")
    Y = cp.empty((T["chunk"], K), dtype=cp.float32)
    G_dev = _cachedInput(cp, G, T["M"])
    if G_dev is not None:
        f_dev = cp.asarray(T["f_host"], dtype=cp.float32)
        for b in range(0, T["M"], T["chunk"]):
            e = min(b + T["chunk"], T["M"])
            y = Y[: e - b]
            product(G_dev[b:e], f_dev[b:e], y)
            yield b, e, y
        return
    release = G is not None and T.get("mapped", False) and plink.mappedExceedsRam(G)
    with plink.mappedStream(G, np):
        for b in range(0, T["M"], T["chunk"]):
            e = min(b + T["chunk"], T["M"])
            B, f = T["B"][: e - b], T["f"][: e - b]
            _svdCopy(T, B, f, b, e, None)
            y = Y[: e - b]
            product(B, f, y)
            yield b, e, y
            if release:
                plink.mappedRelease(G, b, e, np)


### Project all marker tiles onto the sample basis
def _projectSVD(cp, np, T, S, V):
    K = V.shape[1]
    product = _projectProduct(cp, np, T, V * (1.0 / S))
    U = np.empty((T["M"], K), dtype=np.float32)
    with _cublasDefault(cp):
        for b, e, Y in _projectRows(cp, T, K, product):
            Y.get(out=U[b:e])
    return U


### Restore the mean and allele-frequency scale in float64
def _projectFreq(np, X, f, P):
    np.multiply(X, 0.5, out=P, dtype=np.float64)
    P += f[:, None]
    np.clip(P, 1e-5, 1.0 - 1e-5, out=P)


### Fit full-marker frequencies at fixed ancestry proportions
def _projectP(cp, np, utils, T, Q):
    K = Q.shape[1]
    product = _projectProduct(cp, np, T, utils._projectCoef(Q).T)
    resident = _cachedInput(cp, T.get("G"), T["M"]) is not None
    if (
        not resident
        and T.get("mapped", False)
        and (
            T["chunk"] < min(T["M"], defaults.SVD_CHUNK_MARKERS)
            or T["B"].nbytes >= (16 << 20)
            or T["M"] * T["L"] >= (64 << 20)
        )
        and (T["M"] + T["chunk"] - 1) // T["chunk"] >= defaults.GPU_PREFETCH_MIN_TILES
    ):
        P = _projectBuffered(cp, np, T, K, product)
        if P is not None:
            return P
    P = np.empty((T["M"], K), dtype=np.float64)
    H = np.empty((T["chunk"], K), dtype=np.float32)
    f = T["f_host"]
    with _cublasDefault(cp):
        for b, e, Y in _projectRows(cp, T, K, product):
            h = H[: e - b]
            Y.get(out=h)
            _projectFreq(np, h, f[b:e], P[b:e])
    return P


### Overlap projection input and output with bounded tile pairs
def _projectBuffered(cp, np, T, K, product):
    r, N = T["chunk"], T["N"]
    if not hasattr(cp.cuda, "get_current_stream") or not _hostPinnedOk(
        T["B"].nbytes, _CUDA_SCOPE.get(), extra=r * (K + 1) * 4
    ):
        return None
    Y = mem = host = fmem = fh = fd = done = ready = stream = None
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
    except (AttributeError, MemoryError, RuntimeError):
        Y = mem = host = fmem = fh = fd = done = ready = stream = None
        _releaseCuda(cp, sync=False)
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
        del Y, mem, host, fmem, fh, fd, done, ready, stream
        _releaseCuda(cp, sync=False)
        return None
    P = np.empty((T["M"], K))
    pending = [None, None]
    f = T["f_host"]

    # Copy marker frequencies into the active transfer stream
    def stage(b, e, i, stream):
        np.copyto(fh[i][: e - b], f[b:e], casting="unsafe")
        fd[i][: e - b].set(fh[i][: e - b], stream=stream)

    # Wait for one projected host tile and rescale frequencies
    def finish(i):
        if pending[i] is None:
            return
        b, e = pending[i]
        done[i].synchronize()
        _projectFreq(np, host[i][: e - b], f[b:e], P[b:e])

    cur = cp.cuda.get_current_stream()
    nonblock = True
    try:
        with plink.mappedStream(T["G"], np), _cublasDefault(cp):
            with _closeTiles(_asyncDeviceTiles(D, stage=stage)) as tiles:
                for t, (b, e, m, B) in enumerate(tiles):
                    i = t & 1

                    # Finish the previous output before reusing its tile
                    finish(i)
                    product(B, fd[i][:m], Y[i][:m])
                    ready[i].record(cur)
                    with stream:
                        stream.wait_event(ready[i])
                        if nonblock:
                            try:
                                Y[i][:m].get(out=host[i][:m], stream=stream, blocking=False)
                            except TypeError:
                                nonblock = False
                                Y[i][:m].get(out=host[i][:m], stream=stream)
                        else:
                            Y[i][:m].get(out=host[i][:m], stream=stream)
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

    if kernels.isFoldMasked(G):
        raise ValueError("Full-marker frequency projection does not support fold masks")
    if Q.shape[0] < defaults.GPU_SVD_MIN_SAMPLES:
        return utils._projectP(G, f, Q)

    # Run one full-marker projection pass and release its tiles before unwinding
    def run(cp):
        T = _svdTiles(cp, np, G, f, Q.shape[1], defaults.GPU_SVD_WORKSPACE_BYTES, project=True)
        try:
            return _projectP(cp, np, utils, T, Q)
        finally:
            del T

    return _runWithInputRetry(run)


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
    cache = None if run is None else run.get("init_cache")
    f = G.get("freq")
    if f is None and cache is not None:
        f = cache.get("freq")
    if f is not None:
        f = np.array(f, dtype=np.float32, order="C", copy=True)
        if f.shape != (M,):
            raise ValueError("Initialization frequencies do not match the markers")
    return _runWithInputRetry(
        lambda cp: _initializeUnsupervised(cp, np, utils, G, K, rng, strict, f, run), rng
    )


### Initialize from pooled frequencies or SVD/ALS after validation
def _initializeUnsupervised(cp, np, utils, G, K, rng, strict, f, run=None):
    M, N = kernels.genotypeShape(G)
    gl = kernels.isLikelihood(G)
    limit = defaults.GPU_SVD_WORKSPACE_BYTES
    fit = partial(likelihoodRun if gl else sqpRun, subset=True)
    if N < defaults.GPU_SVD_MIN_SAMPLES:
        if f is not None:
            G = {**G, "freq": np.ascontiguousarray(f, dtype=np.float32)}
        return utils.initializeUnsupervised(G, K, rng, strict=strict, run=run, fit=fit, limit=limit)

    cache = None if run is None else run.get("init_cache")
    T = None
    if gl and f is None:
        T = _svdTiles(cp, np, G, None, K, limit, center=K > 1)
        f = _svdFrequencies(T)
        utils._retainFrequencies(G, f)
        if cache is not None and cache.get("store", True) and "freq" not in cache:
            cache["freq"] = f.copy()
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
    _, saved = utils._svdWidth(m, N, K - 1, cache)
    if saved is not None:
        _, R, V, state = saved
        rng.bit_generator.state = state
        U, S, V = _svdFactors(cp, cp.asarray(R), cp.asarray(V), K - 1)
    else:
        if T is None:
            k_svd = K - 1 if cache is None else max(K - 1, cache.get("svd_rank", K - 1))
            T = _svdTiles(cp, np, G, f, k_svd, limit)
        opt = {} if cache is None else {"cache": cache}
        U, S, V = _randomSVD(cp, np, T, s, K - 1, defaults.SVD_POWER_ITERATIONS, rng, **opt)
    U1 = None
    if s is not None and not refine:
        if T is None:
            T = _svdTiles(cp, np, G, f, K - 1, limit, project=True)
        U1 = _projectSVD(cp, np, T, S, V)
    del T
    _releaseCuda(cp, sync=False)
    if U1 is not None:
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
        )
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
    )
    del U, S, V
    if refine:
        utils._refineSubset(G, P, Q, s, run, fit, limit, rng=rng)
        T = _svdTiles(cp, np, G, f, K, limit, project=True)
        P0 = P
        P = _projectP(cp, np, utils, T, Q)
        P[s] = P0
    return P, Q


### Size bounded statistics and cooperative solver tiles
def _tiledRows(M, N, K, fp32=True, limit=None, rows=1024, shared=False, chunk=None):
    limit = defaults.SQP_BLAS_WORKSPACE_BYTES if limit is None else limit
    kp = K * (K + 1) // 2
    tab = 0 if shared or K <= 74 else (K + 2) ** 2
    m_cap = M if chunk is None else min(M, chunk)
    r = min(rows, max(M, N))
    while r > 1:
        mn = min(r, m_cap) * min(r, N)
        size = 8 + 8 * r * (tab + K + 3 * kp) + 16 * mn
        if fp32:
            size += 4 * r * (4 * K + 3 * kp) + 8 * mn
        if size <= limit:
            break
        r //= 2
    return r


_FUSED_STATS = ("fused_q_stats32", "fused_p_stats32", "fused_reduce32")
_FUSED_TILE = 2048


### Use fusion on the validated called-genotype shape
def _useFused(M, N, K):
    return 2 <= K <= 12 and M >= _FUSED_TILE and N >= 1024


### Store only Q-side grouped partials for the fused maps
def _fusedWorkspace(W, cp, kern, m, n, stats):
    groups = max(1, min(64, (m + 127) // 128, (24 << 20) // max(1, 4 * n * stats)))
    W["parts"] = cp.empty(groups * n * stats, dtype=cp.float32)
    W["fused_groups"] = groups
    W["fused"] = tuple(kern[name] for name in _FUSED_STATS)


### Accumulate one fused tile into packed float64 statistics
def _fusedStats(D, W, B, p, q, m0, n0, g, h, q_side, first=False, q_idx=None):
    np = D["np"]
    m, n = p.shape[0], q.shape[0]
    fq, fp, reduce = W["fused"]
    args = (B, np.int32(m), np.int32(n), np.int32(D["L"]), np.int32(m0), np.int32(n0))
    if not q_side:
        fp(((m + 3) // 4,), (128,), args + (p, q, g, h, np.int32(first)))
        return
    nb_n = (n + 31) // 32
    target = max((2048 + nb_n - 1) // nb_n, (m + 8191) // 8192)
    groups = max(1, min(W["fused_groups"], (m + 127) // 128, target))
    x = W["parts"]
    idx = np.uint64(0) if q_idx is None else q_idx
    fq((nb_n, groups), (128,), args + (idx, p, q, x))
    reduce(
        ((g.size + h.size + 127) // 128,),
        (128,),
        (x, np.int32(groups), np.int32(n), g, h, np.int32(first)),
    )


### Allocate bounded tile statistics and active-set storage
def _tiledWorkspace(D, kern, mixed=True, rows=None, fp64=True):
    cp, K = D["cp"], D["K"]
    streamed = D.get("mode") == "streamed"
    limit = defaults.SQP_BLAS_WORKSPACE_BYTES
    fp32 = mixed or not D.get("gl", False)
    auto = rows is None
    widen = auto and streamed and mixed and fp64 and 24 <= K <= 56
    if streamed:
        # Reserve optimizer state before growing streamed workspaces
        free, reserve = _deviceReserve(cp)
        if not D.get("boot", False):
            reserve += _optimizerBytes(D["M"], D["N"], K, D["fixed"]) + D.get(
                "supervision_bytes", 0
            )
        credit = _inputBytes(_inputScope(cp, D.get("G_host")))
        space = free + credit - reserve
        limit = min(defaults.GPU_SQP_WORKSPACE_BYTES, max(limit, space))
        if not mixed and space >= defaults.GPU_SQP_WORKSPACE_BYTES + defaults.GPU_SQP_STAT_BYTES:
            fp32 = False
    solve = kern["tile_solve"]
    shared = 0
    if K > 74:
        size = 8 * (K + 2) ** 2
        with suppress(AttributeError, RuntimeError):
            cap = cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlockOptin", 0)
            # Keep the existing cutoff on devices with at most 100 KiB
            if (
                cap >= size
                and (K <= 96 or cap > (100 << 10))
                and isinstance(solve.shared_size_bytes, int)
                and size + solve.shared_size_bytes <= cap
            ):
                solve.max_dynamic_shared_size_bytes = size
                shared = size
    fused = _FUSED_STATS[0] in kern
    if rows is None:
        rows = 8192 if streamed else 1024
        rows = _tiledRows(
            D["M"], D["N"], K, fp32, limit, rows, shared=bool(shared), chunk=D.get("chunk")
        )
    r = rows
    kp = K * (K + 1) // 2
    m, N = min(r, D.get("chunk", D["M"])), D["N"]
    m32, n32 = m, r
    if widen and N >= 8192 and r < 4096:
        # Keep the FP64 shape and use spare tile memory for wider FP32 sample spans
        row = 8 * m + 4 * (3 * K + 2 * kp)
        space = limit - 8 - 16 * r * (m + kp)
        prod = 4 * N * (K + kp)
        if not D["fixed"] and D["M"] > m and prod <= space - r * row:
            space -= prod
        n = min(4096, space // row)
        if n > r:
            n32 = 1 << (n.bit_length() - 1)
    elif auto and not streamed and mixed and fp64 and 17 <= K <= 128 and r >= 128:
        # Keep exact polish tiles compact so mixed updates use wider FP32 tiles within the cap
        rf = min(r, 512 if K <= 56 else (128 if K <= 96 else 64))
        mf = min(rf, D["M"])
        tab = 0 if shared or K <= 74 else 8 * rf * (K + 2) ** 2
        base = 8 + tab + 16 * mf * min(rf, N) + 16 * rf * kp
        for cm, cn in ((2048, 2048), (2048, 1024), (1024, 1024), (512, 512), (256, 256)):
            tm, tn = min(cm, D["M"]), min(cn, N)
            tr = max(tm, tn)
            if tr < 2 * r:
                continue
            need = base + 8 * tm * tn + 4 * tr * (4 * K + 3 * kp) + 8 * tr * (K + kp)
            if need <= limit:
                r, m, m32, n32 = rf, mf, tm, tn
                break
    r32 = max(m32, n32)
    shape = (1,) if K <= 74 else (r, K + 2, K + 2)
    W = {
        "m": m,
        "n": r,
        "tab": D["np"].uint64(0) if shared else cp.empty(shape, dtype=cp.float64),
        "solve": solve,
    }
    if shared:
        W["shared"] = shared
    if m32 != m:
        W["m32"] = m32
    if n32 != r:
        W["n32"] = n32
    for sfx, dtype in (("", cp.float64), ("32", cp.float32)):
        if (sfx and not mixed) or (not sfx and not fp64):
            continue
        n = r32 if sfx else r
        if sfx:
            for key in ("p32", "q32"):
                W[key] = cp.empty((n, K), dtype=dtype)
            if fused:
                _fusedWorkspace(W, cp, kern, m32, min(n32, N), K + kp)
                continue
            W["add"] = kern["add_stats32"]
            W["cast_outer"] = kern["tile_cast_outer32"]
        mn = (m32 * min(n32, N)) if sfx else (m * min(r, N))
        for key, shape in (
            ("s", mn),
            ("w", mn),
            ("z", (n, kp)),
            ("t", n * (K + kp if sfx else kp)),
        ):
            W[key + sfx] = cp.empty(shape, dtype=dtype)
        W["weights" + sfx], W["outer" + sfx] = (
            kern["likelihood_weights32" if sfx and D.get("gl", False) else "tile_weights" + sfx],
            kern["tile_outer" + sfx],
        )
    if "H_q" in D:
        W.update(qn=D["N"], g=D["g_q"], h=D["H_q"])
    else:
        qn = max(r, n32) if not streamed and (m32 != m or n32 != r) else r
        if streamed:
            free, _ = cp.cuda.runtime.memGetInfo()
            free_now = free
            free += credit
            avail = max(0, free - reserve)
            if D.get("boot", False):
                cap = min(defaults.GPU_BOOT_STAT_BYTES, avail // 2)
                qn = min(D["N"], cap // (8 * (K + kp)))
                if qn < D["N"]:
                    qn = max(r, qn // r * r)
            else:
                size = min(defaults.GPU_SQP_STAT_BYTES, avail)
                qn = min(D["N"], max(r, size // (8 * (K + kp)) // r * r))
                if qn < D["N"] and "B" in D and defaults.GPU_SQP_FULL_STAT_BYTES > 0:
                    # Prioritize Q-statistics over input caching while reserving both tile buffers
                    room = max(0, avail - D["B"].nbytes)
                    cap = min(defaults.GPU_SQP_FULL_STAT_BYTES, max(1 << 30, free // 2))
                    budget = min(cap, room)
                    need = 8 * D["N"] * (K + kp)
                    if need <= budget:
                        qn = D["N"]
                    elif budget > size:
                        qn = min(D["N"], max(qn, budget // (8 * (K + kp)) // r * r))
            if qn > r and credit > 0 and 8 * qn * (K + kp) > max(0, free_now - reserve):
                _dropInput(cp)
        oom = getattr(getattr(getattr(cp, "cuda", None), "memory", None), "OutOfMemoryError", ())
        gh_min = max(r, m32) if not streamed else r
        while True:
            try:
                W["g"] = cp.empty((max(gh_min, qn), K), dtype=cp.float64)
                W["h"] = cp.empty((max(gh_min, qn), kp), dtype=cp.float64)
                break
            except oom:
                W.pop("g", None)
                if hasattr(cp, "get_default_memory_pool"):
                    cp.get_default_memory_pool().free_all_blocks()
                if qn <= gh_min:
                    raise
                qn = max(gh_min, (qn // 2) // r * r)
        W["qn"] = qn
    if mixed and D["M"] > W.get("m32", W["m"]):
        used = sum(
            x.nbytes
            for key, x in W.items()
            if hasattr(x, "nbytes") and (key not in ("g", "h") or not streamed)
        )
        if not D.get("fixed", False):
            # Keep fixed-Q casts and products within the tile workspace
            size = D["N"] * (K if fused else K + kp)
            if used + 4 * size <= limit:
                try:
                    W["prod"] = cp.empty(size, dtype=cp.float32)
                except cp.cuda.memory.OutOfMemoryError:
                    pass
        if (
            "prod" not in W
            and (D.get("fixed", False) or not fused)
            and D["N"] > W.get("n32", W["n"])
        ):
            # Cache fixed-Q FP32 casts when full outer products exceed spare workspace
            size = D["N"] * K
            if used + 4 * size <= limit:
                try:
                    W["q_full"] = cp.empty((D["N"], K), dtype=cp.float32)
                except cp.cuda.memory.OutOfMemoryError:
                    pass
    return W


### Return optional CV kernel names for the genotype representation
def _foldNames(G, gl):
    if "fold" not in G:
        return ()
    if gl:
        return ("mask_likelihood_fold", "deviance_fold_likelihood")
    return ("mask_packed_fold", "count_packed_samples", "deviance_fold_packed")


### Return EM kernel names for one resident or streamed backend
def _emKernelNames(resident, gl, fixed):
    sfx = "likelihood" if gl else "packed_em"
    names = [("update_q_" if resident else "accumulate_q_") + sfx]
    if not resident:
        names.append("solve_q_em")
    if not fixed:
        names.append("update_p_" + sfx)
    return names


### Attach GL or packed SQP map dispatch entries to a resident or streamed backend
def _bindMapPaths(D, gl, fixed, p_key, p_name, q_fn, map_fn, kern):
    if gl:
        D.update(sqp_q=q_fn)
        if not fixed:
            D.update({p_key: kern[p_name], p_key + "32": kern.get(p_name + "_fp32"), "sqp": map_fn})
        D.update(_emBackend(D, fixed, kern))
    else:
        D.update(
            {
                p_key: kern.get(p_name),
                p_key + "32": kern.get(p_name + "_fp32"),
                "map": None if fixed else map_fn,
                "map_q": q_fn,
            }
        )


### Build the shared metadata and device arrays for one CUDA backend
def _backendBase(cp, np, M, N, K, L, gl, fixed, mixed, block, like_mem, kern, P, Q, t_comp):
    return {
        "cp": cp,
        "np": np,
        "M": M,
        "N": N,
        "K": K,
        "L": L,
        "gl": gl,
        "fixed": fixed,
        "mixed": bool(mixed),
        "block": block,
        "like_mem": like_mem,
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "like": kern["likelihood_loglike" if gl else "packed_loglike"],
        "t_compile": t_comp,
    }


### Attach CV masks or async tiles, synchronize, and record transfer time
def _finishBackend(D, G, kern, ts, prefetch=None):
    _prepareFold(D, G, kern)
    if D["mode"] == "resident":
        _maskFoldTile(D, 0, D["M"], D["G"])
    else:
        if prefetch is None:
            prefetch = (D["M"] + D["chunk"] - 1) // D["chunk"] >= defaults.GPU_PREFETCH_MIN_TILES
        if prefetch:
            _prepareAsyncTiles(D)
    D["cp"].cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Close generator-backed tile iterators on exit
@contextmanager
def _closeTiles(tiles):
    try:
        yield tiles
    finally:
        close = getattr(tiles, "close", None)
        if close is not None:
            close()


### Return resident or streamed tile ranges for one backend
def _tiles(D):
    if D["mode"] == "resident":
        return ((0, D["M"], D["M"], D["G"]),)
    return _backendTiles(D)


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
    names = [
        "tile_weights",
        "tile_outer",
        "tile_solve",
        "likelihood_loglike" if gl else "packed_loglike",
    ]
    if gl:
        names.append("count_likelihood_samples")
        if not (K > 16 and M * N >= 1 << 20):
            names.extend(_emKernelNames(resident, True, fixed))
    if mixed:
        names.extend(
            (
                "add_stats32",
                "likelihood_weights32" if gl else "tile_weights32",
                "tile_outer32",
                "tile_cast_outer32",
            )
        )
    names.extend(_foldNames(G, gl))
    kern, t_comp = _compileKernels(cp, K, block, names, gl=gl, opt=gl, aux=True)
    ts = perf_counter()
    L = N if gl else shape[1]
    D = _backendBase(cp, np, M, N, K, L, gl, fixed, mixed, block, like_mem, kern, P, Q, t_comp)
    D.update(supervision_bytes=supervision, map=None if fixed else _tiledMap, map_q=_tiledQMap)
    if resident:
        D.update(
            mode="resident",
            G=_residentInput(cp, G),
            L_row=cp.empty(M, dtype=cp.float64),
            likelihood=_residentLikelihood,
            dims=(np.int32(M), np.int32(N)) if gl else (np.int32(M), np.int32(N), np.int32(L)),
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
            dims=(np.int32(N),) if gl else (np.int32(N), np.int32(L)),
        )
    if gl:
        D.update(_emBackend(D, fixed, kern), sqp_q=_tiledQMap)
        if not fixed:
            D["sqp"] = _tiledMap
    D["tiled"] = _tiledWorkspace(D, kern, mixed=mixed)
    return _finishBackend(D, G, kern, ts, prefetch)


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
    first=False,
    q_idx=None,
):
    cp, np, W = D["cp"], D["np"], D["tiled"]
    sfx = "32" if mixed else ""
    m, n = p.shape[0], q.shape[0]
    fused = mixed and "fused" in W
    p0, q0 = p, q
    cast = False
    if not fused:
        x = p if q_side else q
        z = W["z" + sfx][: x.shape[0]] if prod is None or q_side else prod[1][n0 : n0 + n]
        outer = outer and (prod is None or q_side)
        cast = mixed and outer and (copy_p if q_side else copy_q)
    if mixed:
        pt = W["p32"][:m]
        qt = W["q32"][:n] if prod is None else prod[0][n0 : n0 + n]
        if cast:
            W["cast_outer"](
                (x.shape[0],), (128,), (np.int32(x.shape[0]), x, pt if q_side else qt, z)
            )
        if copy_p and not (cast and q_side):
            cp.copyto(pt, p, casting="unsafe")
        if copy_q and prod is None and not (cast and not q_side):
            cp.copyto(qt, q, casting="unsafe")
        if fused:
            _fusedStats(D, W, B, pt, qt, m0, n0, g, h, q_side, first=first, q_idx=q_idx)
            return
        p, q = pt, qt
    s, w = W["s" + sfx][: m * n].reshape(m, n), W["w" + sfx][: m * n].reshape(m, n)
    cp.matmul(p, q.T, out=s)
    if q_idx is not None:
        fn = _qIdxKernel(D, "weights32_idx" if mixed else "tile_weights_idx")
        args = (B, np.int32(m), np.int32(n), np.int32(D["L"]), np.int32(m0), q_idx, s, w)
        fn(((m * n + 255) // 256,), (256,), args)
    else:
        args = (B, np.int32(m), np.int32(n), np.int32(D["L"]), np.int32(m0), np.int32(n0), s, w)
        if mixed and D.get("gl", False):
            args += (p0, q0)
        if u is not None:
            args += (u, wts, np.int32(q_side))
        W["weights" + sfx](((m * n + 255) // 256,), (256,), args)
    x = p if q_side else q
    ng, nh = g.size, h.size
    if not mixed:
        if first:
            cp.matmul(s.T if q_side else s, x, out=g)
        else:
            t = W["t"][:ng].reshape(g.shape)
            cp.matmul(s.T if q_side else s, x, out=t)
            g += t
        if outer:
            W["outer"]((x.shape[0],), (128,), (np.int32(x.shape[0]), x, z))
        if first:
            cp.matmul(w.T if q_side else w, z, out=h)
        else:
            t = W["t"][:nh].reshape(h.shape)
            cp.matmul(w.T if q_side else w, z, out=t)
            h += t
        return
    t = W["t32"][:ng].reshape(g.shape)
    cp.matmul(s.T if q_side else s, x, out=t)
    if outer and not cast:
        W["outer32"]((x.shape[0],), (128,), (np.int32(x.shape[0]), x, z))
    t = W["t32"][ng : ng + nh].reshape(h.shape)
    cp.matmul(w.T if q_side else w, z, out=t)
    W["add"](
        ((ng + nh + 255) // 256,),
        (256,),
        (W["t32"], np.int32(ng), np.int32(nh), g, h, np.int32(first)),
    )


### Solve one tile using float64 active sets
def _tiledSolve(D, x, out, q_side, g, h):
    if x.shape[0] == 0:
        return
    W, np, K = D["tiled"], D["np"], D["K"]
    nt = 256 if K >= 32 else 128
    cap = getattr(W["solve"], "max_threads_per_block", 0)
    if isinstance(cap, int) and 0 < cap < nt:
        nt = 1 << (cap.bit_length() - 1)
    shared = W.get("shared", 0)
    step = x.shape[0]
    if K > 74 and not shared and hasattr(W["tab"], "shape") and W["tab"].shape[0] < step:
        step = max(1, W["tab"].shape[0])
    for b in range(0, x.shape[0], step):
        e = min(b + step, x.shape[0])
        W["solve"](
            (e - b,),
            (nt,),
            (
                np.int32(e - b),
                np.int32(q_side),
                x[b:e],
                None if g is None else g[b:e],
                None if h is None else h[b:e],
                W["tab"],
                out[b:e],
            ),
            shared_mem=shared,
        )


### Solve partitioned Q tiles into contiguous or indexed output rows
def _tiledSolveParts(D, parts, out):
    cp = D["cp"]
    for i, qx, gx, hx, ix in parts:
        if ix is None:
            _tiledSolve(D, qx, out[i : i + qx.shape[0]], True, gx, hx)
        else:
            qo = cp.empty_like(qx)
            _tiledSolve(D, qx, qo, True, gx, hx)
            out[ix] = qo


### Yield marker spans, device tiles, and optional bootstrap weights
@contextmanager
def _tiledSource(D, boot=False):
    with _closeTiles(_bootTiles(D) if boot else _tiles(D)) as tiles:
        if boot:
            yield ((m0, m1, B, u, D["w"][m0:m1]) for m0, m1, B, u in tiles)
        else:
            yield ((m0, m1, B, None, None) for m0, m1, _, B in tiles)


### Accumulate Q statistics and solve each sample tile
def _tiledQMap(D, p, q, out, mixed=False, boot=False):
    cp, W = D["cp"], D["tiled"]
    m = W.get("m32", W["m"]) if mixed else W["m"]
    n = W.get("n32", W["n"]) if mixed else W["n"]
    score = out is None
    q_free = None if boot else D.get("q_free")
    start, stop = _qRange(D)
    if q_free is None and stop <= start:
        if score:
            return _bootScan(D, p, q) if boot else D["likelihood"](D, p, q)
        cp.copyto(out, q)
        _superQ(D, out)
        return
    b_beg, b_end = (0, int(q_free.shape[0])) if q_free is not None else (start, stop)
    L = cp.zeros((), dtype=cp.float64) if score and not boot else None
    q_df = _prepareScoreDf(D, q) if score and not boot else None
    reuse = not score and _reuseScoreQ(D, p, q, mixed)
    prod = None
    if not reuse and mixed and ("prod" in W or "q_full" in W):
        # Reuse cached FP32 Q storage for this fixed Q pass
        if q_free is None:
            qt = W["prod"][: q.size].reshape(q.shape) if "prod" in W else W["q_full"]
            cp.copyto(qt, q, casting="unsafe")
        else:
            qt = (
                W["prod"][: b_end * q.shape[1]].reshape(b_end, q.shape[1])
                if "prod" in W
                else W["q_full"][:b_end]
            )
            cp.copyto(qt, q[q_free], casting="unsafe")
        prod = (qt, None)
    with _cublasDefault(cp, not (mixed and "fused" in W)):
        for b in range(b_beg, b_end, W["qn"]):
            e = min(b + W["qn"], b_end)
            g, h = W["g"][: e - b], W["h"][: e - b]
            idx_b = None if q_free is None else q_free[b:e]
            qt = q[idx_b] if idx_b is not None else q[b:e]
            parts = []
            for c in range(0, e - b, n):
                d = min(c + n, e - b)
                ix = None if idx_b is None else idx_b[c:d]
                parts.append((b + c, qt[c:d], g[c:d], h[c:d], ix))
            if not reuse:
                if p.shape[0] == 0:
                    g.fill(0)
                    h.fill(0)
                split = mixed and e - b > n
                if mixed and not split and prod is None:
                    cp.copyto(W["q32"][: e - b], qt, casting="unsafe")
                with _tiledSource(D, boot) as tiles:
                    for m0, m1, B, u, w in tiles:
                        if score and b == b_beg:
                            if boot:
                                _bootScoreTile(D, p, q, m0, m1, B, u)
                            else:
                                L += _scoreRows(D, B, p[m0:m1], q, q_df=q_df)
                        for i in range(m0, m1, m):
                            j = min(i + m, m1)
                            pt = p[i:j]
                            for k, (n0, qx, gx, hx, ix) in enumerate(parts):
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
                                    u,
                                    w,
                                    copy_p=k == 0,
                                    copy_q=split,
                                    outer=k == 0,
                                    prod=prod,
                                    first=i == 0,
                                    q_idx=ix,
                                )
            if score:
                continue
            _tiledSolveParts(D, parts, out)
    if score:
        return cp.sum(D["L_row"][: len(D["u"])]).item() if boot else float(L.get())
    _superQ(D, out)


### Refresh Q casts and outer products once per P pass
def _pProducts(D, q):
    W = D["tiled"]
    x = W.get("prod")
    if x is None:
        return None
    n, k = q.shape
    qt = x[: n * k].reshape(n, k)
    if "fused" in W:
        D["cp"].copyto(qt, q, casting="unsafe")
        return qt, None
    z = x[n * k :].reshape(n, k * (k + 1) // 2)
    W["cast_outer"]((n,), (128,), (D["np"].int32(n), q, qt, z))
    return qt, z


### Accumulate and solve one marker block for tiled P updates
def _tiledPBlock(
    D,
    B,
    p,
    q,
    out,
    m0,
    b,
    e,
    n,
    mixed,
    prod,
    g=None,
    h=None,
    u=None,
    w=None,
    copy_q=True,
    outer=True,
):
    cp, W = D["cp"], D["tiled"]
    g = W["g"][: e - b] if g is None else g[: e - b]
    h = W["h"][: e - b] if h is None else h[: e - b]
    pt = p[b:e]
    if mixed:
        cp.copyto(W["p32"][: e - b], pt, casting="unsafe")
    for i in range(0, D["N"], n):
        j = min(i + n, D["N"])
        _tiledStats(
            D,
            B,
            pt,
            q[i:j],
            b - m0,
            i,
            g,
            h,
            False,
            mixed,
            u,
            w,
            copy_p=False,
            copy_q=copy_q,
            outer=outer,
            prod=prod,
            first=i == 0,
        )
    _tiledSolve(D, pt, out[b:e], False, g, h)


### Apply one tiled P SQP map
def _tiledPMap(D, p, q, out, mixed=False, boot=False):
    cp, W = D["cp"], D["tiled"]
    m = W.get("m32", W["m"]) if mixed else W["m"]
    n = W.get("n32", W["n"]) if mixed else W["n"]
    prod = _pProducts(D, q) if mixed else None
    copy_q = outer = True
    K = D["K"]
    kp = K * (K + 1) // 2
    g_cap = W["g"].shape[0]
    reuse_q = (
        prod is None
        and D["N"] >= 1024
        and D["N"] > n
        and m >= 128
        and g_cap >= 2 * m
        and not (mixed and "fused" in W)
    )
    with _cublasDefault(cp, not (mixed and "fused" in W)):
        if prod is None and D["N"] <= n and D["M"] > 0:
            if mixed:
                if "fused" in W:
                    cp.copyto(W["q32"][: D["N"]], q, casting="unsafe")
                else:
                    W["cast_outer"](
                        (D["N"],),
                        (128,),
                        (D["np"].int32(D["N"]), q, W["q32"][: D["N"]], W["z32"][: D["N"]]),
                    )
                copy_q = outer = False
            else:
                W["outer"]((D["N"],), (128,), (D["np"].int32(D["N"]), q, W["z"][: D["N"]]))
                outer = False
        with _tiledSource(D, boot) as tiles:
            for m0, m1, B, u, w in tiles:
                if reuse_q and m1 - m0 > m:
                    nb_n = (D["N"] + n - 1) // n
                    for mb in range(m0, m1, g_cap):
                        me = min(mb + g_cap, m1)
                        nb_m = (me - mb + m - 1) // m
                        flip = nb_m > 1 and (
                            not mixed or (nb_m - 1) * D["N"] * (K + kp) > (nb_n - 1) * (me - mb) * K
                        )
                        if not flip:
                            for b in range(mb, me, m):
                                _tiledPBlock(
                                    D,
                                    B,
                                    p,
                                    q,
                                    out,
                                    m0,
                                    b,
                                    min(b + m, me),
                                    n,
                                    mixed,
                                    None,
                                    u=u,
                                    w=w,
                                    copy_q=copy_q,
                                    outer=outer,
                                )
                            continue
                        for i in range(0, D["N"], n):
                            j = min(i + n, D["N"])
                            qi = q[i:j]
                            for b in range(mb, me, m):
                                e = min(b + m, me)
                                _tiledStats(
                                    D,
                                    B,
                                    p[b:e],
                                    qi,
                                    b - m0,
                                    i,
                                    W["g"][b - mb : e - mb],
                                    W["h"][b - mb : e - mb],
                                    False,
                                    mixed,
                                    u,
                                    w,
                                    copy_p=True,
                                    copy_q=b == mb,
                                    outer=b == mb,
                                    prod=None,
                                    first=i == 0,
                                )
                        _tiledSolve(
                            D, p[mb:me], out[mb:me], False, W["g"][: me - mb], W["h"][: me - mb]
                        )
                else:
                    for b in range(m0, m1, m):
                        _tiledPBlock(
                            D,
                            B,
                            p,
                            q,
                            out,
                            m0,
                            b,
                            min(b + m, m1),
                            n,
                            mixed,
                            prod,
                            u=u,
                            w=w,
                            copy_q=copy_q,
                            outer=outer,
                        )
                if boot:
                    _bootScoreTile(D, out, q, m0, m1, B, u)


### Apply one tiled Q/P SQP map
def _tiledMap(D, p, q, p_out, q_out, mixed=False):
    _tiledQMap(D, p, q, q_out, mixed)
    _tiledPMap(D, p, q_out, p_out, mixed)


### Select mixed cuBLAS by component count
def _useBlas(K):
    return 4 <= K <= 16


### Allocate one resident packed-genotype or likelihood backend
def _makeResidentBackend(cp, np, G, P, Q, gl=False, mixed=False, fixed=False, supervision=0):
    if Q.shape[1] > 16:
        opt = {"gl": True} if gl else {}
        if supervision:
            opt["supervision"] = supervision
        return _tiledBackend(cp, np, G, P, Q, **opt, fixed=fixed, mixed=mixed)
    M, K = P.shape
    N = Q.shape[0]
    L = N if gl else plink.layout(G["data"])[0][1]
    block, sqp_mem, like_mem = _kernelConfiguration(K)
    fused = not gl and mixed and _useFused(M, N, K)
    blas = fused or (mixed and _useBlas(K))

    # Keep exact GL P updates within one sample tile and the shared scratch cap
    tile = gl and not fixed and K >= 8 and N <= 1024
    q_name, p_name, acc_name, like_name = (
        (
            "sqp_q_likelihood",
            "sqp_p_likelihood",
            "accumulate_q_sqp_likelihood",
            "likelihood_loglike",
        )
        if gl
        else ("update_q_packed", "update_p_packed", "accumulate_q_packed", "packed_loglike")
    )
    names = [q_name, like_name]
    if gl:
        names.append("count_likelihood_samples")
        names.extend(_emKernelNames(True, True, fixed))
    if not fixed:
        names.append(p_name)
    if mixed and not blas:
        names.extend((q_name + "_fp32", "coalesced_q_fp32", "fused_reduce32", "solve_q_statistics"))
        if not fixed:
            names.append(p_name + "_fp32")
    if blas:
        names.append("solve_q_statistics")
        if fused:
            names.extend(_FUSED_STATS)
        else:
            names.extend(
                ("add_stats32", "likelihood_weights32" if gl else "tile_weights32", "outer32")
            )
        if not fixed:
            names.append("solve_p_statistics")
    if tile:
        names.extend(("tile_weights", "tile_outer"))
    if tile or (blas and K >= 8):
        names.append("tile_solve")
        if blas:
            names.append(acc_name)
    names.extend(_foldNames(G, gl))
    kern, t_comp = _compileKernels(cp, K, block, names, gl=gl, opt=gl, aux=True)
    ts = perf_counter()
    D = _backendBase(cp, np, M, N, K, L, gl, fixed, mixed, block, like_mem, kern, P, Q, t_comp)
    D.update(
        mode="resident",
        sqp_mem=sqp_mem,
        q_sqp=kern[q_name],
        q_sqp32=kern.get(q_name + "_fp32"),
        G=_residentInput(cp, G),
        L_row=cp.empty(M, dtype=cp.float64),
        dims=(np.int32(M), np.int32(N)) if gl else (np.int32(M), np.int32(N), np.int32(L)),
        supervision_bytes=supervision,
        likelihood=_residentLikelihood,
    )
    _bindMapPaths(D, gl, fixed, "p_sqp", p_name, _residentQMap, _residentMap, kern)
    D["blas"] = _blasWorkspace(D, kern) if blas else None
    D["q32"] = _makeCoalescedQ32(D, kern, M, resident=True) if mixed and not blas else None
    if tile:
        D["tiled"] = _tiledWorkspace(D, kern, mixed=False)
    return _finishBackend(D, G, kern, ts)


### Allocate one resident packed-genotype backend
def _residentBackend(cp, np, G, P, Q, mixed=False, fixed=False, supervision=0):
    return _makeResidentBackend(
        cp, np, G, P, Q, gl=False, mixed=mixed, fixed=fixed, supervision=supervision
    )


### Allocate bounded coalesced float32 Q-accumulation buffers
def _makeCoalescedQ32(D, kern, rows, resident=False):
    if (
        rows < 256
        or "coalesced_q_fp32" not in kern
        or "fused_reduce32" not in kern
        or (resident and "solve_q_statistics" not in kern)
    ):
        return None
    cp, N, K = D["cp"], D["N"], D["K"]
    H = K * (K + 1) // 2
    S = K + H
    if N <= 0 or 4 * N * S > (32 << 20):
        return None
    nb_n = (N + 31) // 32
    cap_g = max(1, (4 << 20) // max(1, 4 * N * S))
    groups = max(1, min(64, (rows + 255) // 256, (560 + nb_n - 1) // nb_n, cap_g))
    need = 4 * groups * N * S + (8 * N * S if resident else 0)
    opt = _optimizerBytes(D["M"], N, K, D.get("fixed", False)) + D.get("supervision_bytes", 0)
    free, reserve = _deviceReserve(cp)
    if free < need + opt + reserve:
        return None
    oom = getattr(getattr(getattr(cp, "cuda", None), "memory", None), "OutOfMemoryError", ())
    W = None
    try:
        W = {
            "acc": kern["coalesced_q_fp32"],
            "red": kern["fused_reduce32"],
            "parts": cp.empty(groups * N * S, dtype=cp.float32),
            "groups": groups,
        }
        if resident:
            W["solve"] = kern["solve_q_statistics"]
            W["g"] = cp.empty((N, K), dtype=cp.float64)
            W["h"] = cp.empty((N, H), dtype=cp.float64)
        return W
    except (MemoryError, oom):
        W = None
        with suppress(Exception):
            cp.get_default_memory_pool().free_all_blocks()
        return None


### Accumulate float32 Q statistics using 2D coalesced marker tiles
def _coalescedQ32(D, B, m, p, q, g, h, first=False):
    np = D["np"]
    q_free = D.get("q_free")
    if q_free is not None:
        rows, b0, idx = int(q_free.shape[0]), 0, q_free
    else:
        b0, stop = _qAlignedRange(D)
        rows, idx = stop - b0, np.uint64(0)
    if rows <= 0:
        return
    q32 = D["q32"]
    nb_n = (rows + 31) // 32
    groups = max(1, min(q32["groups"], (m + 255) // 256, (560 + nb_n - 1) // nb_n))
    q32["acc"](
        (nb_n, groups),
        (128,),
        (
            B,
            np.int32(m),
            np.int32(D["N"]),
            np.int32(D["L"]),
            np.int32(rows),
            np.int32(b0),
            idx,
            p,
            q,
            q32["parts"],
        ),
    )
    stats = D["K"] + D["K"] * (D["K"] + 1) // 2
    q32["red"](
        ((rows * stats + 127) // 128,),
        (128,),
        (q32["parts"], np.int32(groups), np.int32(rows), g, h, np.int32(first)),
    )


### Apply one resident Q SQP map
def _residentQMap(D, p, q, q_out, mixed=False):
    if _qCount(D) == 0:
        D["cp"].copyto(q_out, q)
        _superQ(D, q_out)
        return
    W = D.get("blas")
    q_free = D.get("q_free")
    if mixed and W is not None:
        _blasMap(D, p, q, q_out, True)
    elif mixed and D.get("q32") is not None and D["M"] >= 256:
        q32 = D["q32"]
        _coalescedQ32(D, D["G"], D["M"], p, q, q32["g"], q32["h"], first=True)
        if q_free is not None:
            rows = int(q_free.shape[0])
            qx = q[q_free]
            qo = D["cp"].empty_like(qx)
            args = (D["np"].int32(rows), qx, q32["g"], q32["h"], qo)
            q32["solve"](((rows + 63) // 64,), (64,), args)
            q_out[q_free] = qo
        else:
            b0, stop = _qAlignedRange(D)
            rows = stop - b0
            qx, qo = (q, q_out) if b0 == 0 else (q[b0:stop], q_out[b0:stop])
            args = (D["np"].int32(rows), qx, q32["g"], q32["h"], qo)
            q32["solve"](((rows + 63) // 64,), (64,), args)
    elif W is not None and W["solve"] is not None:
        _residentExactQMap(D, p, q, q_out)
    elif q_free is not None:
        fn = _qIdxKernel(D, "update_q_packed_fp32_idx" if mixed else "update_q_packed_idx")
        shared = D["sqp_mem"] // 2 if mixed else D["sqp_mem"]
        n = int(q_free.shape[0])
        qx = q[q_free]
        qo = D["cp"].empty_like(qx)
        np = D["np"]
        args = (D["G"], np.int32(D["M"]), np.int32(n), np.int32(D["L"]), q_free, p, qx, qo)
        fn((n,), (D["block"],), args, shared_mem=shared)
        q_out[q_free] = qo
    else:
        start, stop = _qRange(D)
        b0, B = _qSliceG(D, D["G"], start)
        fn = D["q_sqp32"] if mixed else D["q_sqp"]
        shared = D["sqp_mem"] // 2 if mixed else D["sqp_mem"]
        qx, qo = (q, q_out) if b0 == 0 else (q[b0:stop], q_out[b0:stop])
        fn((stop - b0,), (D["block"],), (B, *D["dims"], p, qx, qo), shared_mem=shared)
    _superQ(D, q_out)


### Solve accumulated resident statistics with tile_solve or scalar fallback
def _blasSolve(D, W, x, out, q_side, g, h):
    np, n = D["np"], x.shape[0]
    fn, tab = W["solve"], W.get("tab")
    if fn is not None and tab is not None and (D["K"] <= 74 or n * (D["K"] + 2) ** 2 <= tab.size):
        fn((n,), (64,), (np.int32(n), np.int32(q_side), x, g, h, tab, out))
        return
    W["solve_q" if q_side else "solve_p"](((n + 63) // 64,), (64,), (np.int32(n), x, g, h, out))


### Accumulate exact Q statistics before the shared packed solve
def _residentExactQMap(D, p, q, out):
    W, cp, np = D["blas"], D["cp"], D["np"]
    step = max(4, W["g64"].shape[0] // 4 * 4)
    q_free = D.get("q_free")
    if q_free is not None:
        fn = _qIdxKernel(D, "accumulate_q_packed_idx")
        n_free = int(q_free.shape[0])
        for b in range(0, n_free, step):
            e = min(b + step, n_free)
            n, idx = e - b, q_free[b:e]
            x = q[idx]
            qo = cp.empty_like(x)
            g, h = W["g64"][:n], W["h64"][:n]
            g.fill(0)
            h.fill(0)
            fn(
                (n,),
                (D["block"],),
                (D["G"], np.int32(D["M"]), np.int32(n), np.int32(D["L"]), idx, p, x, g, h),
                shared_mem=D["sqp_mem"],
            )
            _blasSolve(D, W, x, qo, True, g, h)
            out[idx] = qo
        return
    gl = D.get("gl", False)
    b0, stop = _qAlignedRange(D)
    G = D["G"].reshape(-1)
    for b in range(b0, stop, step):
        e = min(b + step, stop)
        n, x = e - b, q[b:e]
        g, h = W["g64"][:n], W["h64"][:n]
        g.fill(0)
        h.fill(0)
        B = G[3 * b :] if gl else G[b // 4 :]
        W["q_acc"]((n,), (D["block"],), (B, *D["dims"], p, x, g, h), shared_mem=D["sqp_mem"])
        _blasSolve(D, W, x, out[b:e], True, g, h)


### Apply one resident Q/P SQP map
def _residentMap(D, p, q, p_out, q_out, mixed=False):
    _residentQMap(D, p, q, q_out, mixed)
    if mixed and D.get("blas") is not None:
        _blasMap(D, p, q_out, p_out, False, copy_p=_qCount(D) == 0)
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
    fused = _FUSED_STATS[0] in kern
    if fused:
        m, n = min(M, 16384), min(N, 16384)
    else:
        # Grow marker tiles on narrow panels within the workspace budget
        n = min(N, 4096)
        m = min(M, 8192, max(2048, 2048 * 1024 // n))
        size = defaults.SQP_BLAS_WORKSPACE_BYTES - 20 * max(m, n) * (K + kp)
        m = min(m, max(1, size // (8 * n)))
        m = m // 128 * 128 if m >= 128 else m
    r = max(m, n)
    W = {
        "m": m,
        "n": n,
        "p": cp.empty_like(D["P"], dtype=cp.float32),
        "q": cp.empty_like(D["Q"], dtype=cp.float32),
        "g64": cp.empty((r, K), dtype=cp.float64),
        "h64": cp.empty((r, kp), dtype=cp.float64),
        "q_acc": kern.get(
            "accumulate_q_sqp_likelihood" if D.get("gl", False) else "accumulate_q_packed"
        ),
        "solve_q": kern["solve_q_statistics"],
        "solve_p": kern.get("solve_p_statistics"),
        "solve": kern.get("tile_solve"),
    }
    if fused:
        _fusedWorkspace(W, cp, kern, m, n, K + kp)
    else:
        W.update(
            s=cp.empty(m * n, dtype=cp.float32),
            w=cp.empty(m * n, dtype=cp.float32),
            z=cp.empty((r, kp), dtype=cp.float32),
            t=cp.empty(r * (K + kp), dtype=cp.float32),
            weights=kern["likelihood_weights32" if D.get("gl", False) else "tile_weights32"],
            outer=kern["outer32"],
            add=kern["add_stats32"],
        )
    if W["solve"] is not None:
        W["tab"] = cp.empty((1,), dtype=cp.float64)
    return W


### Accumulate tiled mixed statistics for float64 solves
def _blasMap(D, p, q, out, q_side, copy_p=True):
    cp, np, W = D["cp"], D["np"], D["blas"]
    if copy_p:
        cp.copyto(W["p"], p, casting="unsafe")
    q_free = D.get("q_free") if q_side else None
    if q_free is None:
        cp.copyto(W["q"], q, casting="unsafe")
    fused = "fused" in W
    if q_side:
        beg, end = (0, int(q_free.shape[0])) if q_free is not None else _qRange(D)
        source = D["M"]
    else:
        beg, end, source = 0, D["M"], D["N"]
    step, tile = (W["n"], 131072 if fused else W["m"]) if q_side else (W["m"], W["n"])
    once = not fused and ((not q_side and D["N"] <= W["n"]) or (q_side and D["M"] <= W["m"]))
    with _cublasDefault(cp, not fused, host_ptr=True):
        if once:
            src = W["p"][: D["M"]] if q_side else W["q"][: D["N"]]
            W["outer"](
                ((src.shape[0] + 7) // 8,),
                (128,),
                (np.int32(src.shape[0]), src, W["z"][: src.shape[0]]),
            )
        for b in range(beg, end, step):
            e = min(b + step, end)
            g64, h64 = W["g64"][: e - b], W["h64"][: e - b]
            idx = q_free[b:e] if q_free is not None else None
            q_sub = None
            if idx is not None:
                q_sub = q[idx]
                cp.copyto(W["q"][: e - b], q_sub, casting="unsafe")
            if not fused:
                ng, nh = g64.size, h64.size
                g = W["t"][:ng].reshape(g64.shape)
                h = W["t"][ng : ng + nh].reshape(h64.shape)
            for i in range(0, source, tile):
                j = min(i + tile, source)
                m0, n0 = (i, b) if q_side else (b, i)
                pm, qn = (j - i, e - b) if q_side else (e - b, j - i)
                pt = W["p"][m0 : m0 + pm]
                qt = W["q"][:qn] if idx is not None else W["q"][n0 : n0 + qn]
                if fused:
                    _fusedStats(
                        D, W, D["G"], pt, qt, m0, n0, g64, h64, q_side, first=i == 0, q_idx=idx
                    )
                    continue
                s, w = W["s"][: pm * qn].reshape(pm, qn), W["w"][: pm * qn].reshape(pm, qn)
                cp.matmul(pt, qt.T, out=s)
                if idx is not None:
                    fn = _qIdxKernel(D, "weights32_idx")
                    args = (
                        D["G"],
                        np.int32(pm),
                        np.int32(qn),
                        np.int32(D["L"]),
                        np.int32(m0),
                        idx,
                        s,
                        w,
                    )
                    fn(((pm * qn + 255) // 256,), (256,), args)
                else:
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
                    W["outer"](((x.shape[0] + 7) // 8,), (128,), (np.int32(x.shape[0]), x, z))
                cp.matmul(w.T if q_side else w, z, out=h)
                W["add"](
                    ((ng + nh + 255) // 256,),
                    (256,),
                    (W["t"], np.int32(ng), np.int32(nh), g64, h64, np.int32(i == 0)),
                )
            if idx is not None:
                qo = cp.empty_like(q_sub)
                _blasSolve(D, W, q_sub, qo, True, g64, h64)
                out[idx] = qo
            else:
                _blasSolve(D, W, q[b:e] if q_side else p[b:e], out[b:e], q_side, g64, h64)


### Prepare cached double-float Q pairs on low-FP64 GPUs for packed log-likelihood
def _prepareScoreDf(D, q):
    if (
        D.get("gl", False)
        or D["K"] > 512
        or D.get("M", 0) * D["N"] < (1 << 18)
        or q.nbytes > (64 << 20)
        or D.get("like_df") is False
    ):
        return None
    cp, np = D["cp"], D["np"]
    df = D.get("like_df")
    if df is None:
        if not _lowFp64(cp):
            D["like_df"] = False
            return None
        try:
            aux = _auxKernels(cp)
            df = {
                "split": aux["split_f64_df"],
                "like": aux["packed_loglike_df"],
                "bad": cp.empty(1, dtype=cp.int32),
                "q": cp.empty((D["N"], D["K"], 2), dtype=cp.float32),
            }
        except Exception:
            D["like_df"] = False
            return None
        D["like_df"] = df
    df["bad"].fill(0)
    n = q.size
    df["split"]((min(65_535, (n + 255) // 256),), (256,), (q, df["q"], np.int64(n), df["bad"]))
    return df


### Score one data tile with the matching marker batch
def _scoreTile(D, B, p, q, out, q_df=None):
    gl = D.get("gl", False)
    np, m = D["np"], out.size
    if m == 0:
        return
    if not gl:
        df = _prepareScoreDf(D, q) if q_df is None else q_df
        if df is not None:
            df["like"](
                ((m + 3) // 4,),
                (512,),
                (
                    B,
                    np.int32(m),
                    np.int32(D["N"]),
                    np.int32(D["L"]),
                    np.int32(D["K"]),
                    p,
                    q,
                    df["q"],
                    df["bad"],
                    out,
                ),
                shared_mem=4 * D["K"] * 8,
            )
            return
    fn, rows = D["like"], 1
    if D["K"] >= 16 and D["N"] >= 1024:
        if "like_shared" not in D:
            name = "likelihood_loglike_shared" if gl else "packed_loglike_shared"
            kern, _ = _compileKernels(D["cp"], D["K"], D["block"], (name,), gl=gl, opt=gl)
            D["like_shared"] = kern[name]
        fn, rows = D["like_shared"], 4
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
    release = plink.mappedExceedsRam(G)
    for b in range(0, M, chunk):
        e = min(b + chunk, M)
        m = e - b
        X = B[:m]
        _setDevice(X, G, b)
        yield b, e, m, X
        if release:
            plink.mappedRelease(G, b, e)


### Check live host memory headroom before locking optional pinned buffers
def _hostPinnedOk(size, scope, extra=0):
    pin = None if scope is None else scope.get("pin")
    reuse = pin is not None and size <= defaults.GPU_TILE_BYTES and pin[0] >= size
    if reuse and extra == 0:
        return True
    avail = plink.availableHostRamBytes()
    if avail is None:
        return True
    reclaim = 2 * pin[0] if not reuse and pin is not None and size <= defaults.GPU_TILE_BYTES else 0
    free = avail + reclaim
    need = 2 * extra if reuse else 2 * (size + extra)
    return need <= min(free // 2, max(0, free - defaults.GPU_MEMORY_RESERVE_BYTES))


### Allocate pinned host and device tile pairs
def _prepareAsyncTiles(D, cache=True):
    cp, np = D["cp"], D["np"]
    B = D["B"]
    state = None if not cache or "fold" in D else _inputScope(cp, D.get("G_host"))
    scope = _CUDA_SCOPE.get()
    if not _hostPinnedOk(B.nbytes, scope):
        # Fall back to the direct buffer when host headroom is tight
        return
    k_res = max(D["K"], 0 if scope is None else scope.get("max_k", 0))
    free, reserve = _deviceReserve(cp)
    work = _optimizerBytes(D["M"], D["N"], k_res, D["fixed"]) if cache else 0
    if cache and k_res > D["K"]:
        work += 8 * (D["M"] + D["N"]) * (k_res - D["K"])
    reserve += work + D.get("supervision_bytes", 0)
    need = B.nbytes + reserve
    if free < need and _inputBytes(state):
        _dropInput(cp)
        free, _ = cp.cuda.runtime.memGetInfo()
    if free < need:
        # Fall back to the direct buffer when prefetch is unavailable
        return
    host = pair = sync = None
    failed = False
    try:
        host, pair, sync = _allocAsyncPair(cp, np, B, cache=cache)
        D.update({"async_tiles": True, "B": pair, "B_host": host, **sync})
        if not cache:
            return

        # Cache the largest prefix within the device budget
        free, _ = cp.cuda.runtime.memGetInfo()
        credit = _inputBytes(state)
        if credit and free >= reserve:
            prefix = state["input"]
            D.update(G_cache=prefix, cache_rows=len(prefix), cache_ready=True)
            return
        if credit:
            _dropInput(cp)
            free, _ = cp.cuda.runtime.memGetInfo()
        space = max(0, free - reserve)
        rows = min(D["M"], space // (B.nbytes // B.shape[0]))
        while rows:
            try:
                D["G_cache"] = cp.empty((rows, *B.shape[1:]), dtype=B.dtype)
                D["cache_rows"] = rows
                D["cache_ready"] = False
                break
            except cp.cuda.memory.OutOfMemoryError:
                rows //= 2
    except (MemoryError, RuntimeError):
        # Restore synchronous tiles after stream or event setup fails
        host = pair = sync = None
        for key in (
            "async_tiles",
            "copy_stream",
            "copy_done",
            "compute_done",
            "cache_done",
            "cache_copied",
            "tile_copied",
            "tile_used",
            "G_cache",
            "cache_rows",
            "cache_ready",
        ):
            D.pop(key, None)
        D["B"] = B
        D["B_host"] = None
        failed = True
    if failed:
        if _inputBytes(state):
            _dropInput(cp)
        _dropPinned(cp)


### Stage disjoint rows in pinned buffers
def _copyRows(H, X, b, pool, n):
    if pool is None:
        plink.copyRows(X, H, b)
        return ()
    m = H.shape[0]
    r = max(1, (m + n - 1) // n)
    return [pool.submit(plink.copyRows, X, H[i : i + r], b + i) for i in range(0, m, r)]


### Overlap host staging, H2D transfer, and device compute across two tile slots
def _asyncTilePump(D, bounds, read, upload):
    cp = D["cp"]
    cur, stream = cp.cuda.get_current_stream(), D["copy_stream"]
    n, ctx = _copyPool(D)

    # Wait for the target slot before refilling its pinned host buffer
    def stage(b, e, i, pool):
        if D["tile_copied"][i]:
            D["copy_done"][i].synchronize()
        return read(b, e, i, pool, n - 1)

    with ctx as pool:
        first = next(bounds, None)
        if first is None:
            return
        b, e = first
        i = 0
        jobs = ()
        done = False
        try:
            jobs = stage(b, e, i, pool)
            while True:
                for job in jobs:
                    job.result()
                with stream:
                    if D["tile_used"][i]:
                        stream.wait_event(D["compute_done"][i])
                    try:
                        B = upload(b, e, i, stream)
                    finally:
                        D["copy_done"][i].record(stream)
                        D["tile_copied"][i] = True

                nxt = next(bounds, None)
                if nxt is not None and pool is not None:
                    jobs = stage(*nxt, 1 - i, pool)
                cur.wait_event(D["copy_done"][i])
                try:
                    yield b, e, B
                finally:
                    D["compute_done"][i].record(cur)
                    D["tile_used"][i] = True
                if nxt is None:
                    done = True
                    break
                if pool is None:
                    jobs = stage(*nxt, 1 - i, pool)
                b, e = nxt
                i = 1 - i
        finally:
            wait(jobs)
            if not done:
                with suppress(Exception):
                    stream.synchronize()
                with suppress(Exception):
                    cur.synchronize()


### Overlap copies and kernels within the requested CPU budget
def _asyncDeviceTiles(D, start=0, fill_cache=False, stage=None, prefix=0):
    cp = D["cp"]
    G, M, chunk = D["G_host"], D["M"], D["chunk"]
    if start >= M:
        return
    rows = D["cache_rows"] if fill_cache else 0
    bounds = ((b, min(b + chunk, M)) for b in range(start, M, chunk))

    # Stage one contiguous host marker span into a pinned slot
    def read(b, e, i, pool, workers):
        j = b + prefix if b == start else b
        return _copyRows(D["B_host"][i][: e - j], G, j, pool, workers)

    # Upload one staged marker tile into device or cache storage
    def upload(b, e, i, stream):
        B = D["G_cache"][b:e] if e <= rows else D["B"][i][: e - b]
        a = prefix if b == start else 0
        if a:
            if D.get("cache_copied"):
                stream.wait_event(D["cache_done"])
                D["cache_copied"] = False
            cp.copyto(B[:a], D["G_cache"][b : b + a])
        B[a:].set(D["B_host"][i][: e - b - a], stream=stream)
        if stage is not None:
            stage(b, e, i, stream)
        return B

    release = plink.mappedExceedsRam(G)
    for b, e, B in _asyncTilePump(D, bounds, read, upload):
        yield b, e, e - b, B
        if b < rows < e:
            cp.copyto(D["G_cache"][b:rows], B[: rows - b])
            if "cache_done" in D:
                D["cache_done"].record(cp.cuda.get_current_stream())
                D["cache_copied"] = True
        if release:
            plink.mappedRelease(G, b, e, D["np"], checked=True)


### Allocate one streamed packed-genotype or likelihood backend
def _makeStreamedBackend(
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
    gl=False,
):
    if Q.shape[1] > 16:
        opt = {"gl": True} if gl else {}
        return _tiledBackend(
            cp,
            np,
            G,
            P,
            Q,
            **opt,
            fixed=fixed,
            max_bytes=max_bytes,
            prefetch=prefetch,
            supervision=supervision,
            exact=exact,
            mixed=mixed,
        )
    X = G["data"]
    shape, dt, size = plink.layout(X)
    M, K = P.shape
    N = Q.shape[0]
    L = N if gl else shape[1]
    max_bytes = max(1, int(max_bytes)) if exact else defaults.gpuTileBytes(size, max_bytes)
    chunk = max(1, min(M, max_bytes // (12 * N if gl else L)))
    H = K * (K + 1) // 2
    block, stats_mem, like_mem = _kernelConfiguration(K)
    fused = not gl and mixed and _useFused(M, N, K)
    blas = fused or (mixed and _useBlas(K))
    acc_name, p_name, like_name = (
        ("accumulate_q_sqp_likelihood", "sqp_p_likelihood", "likelihood_loglike")
        if gl
        else ("accumulate_q_packed", "update_p_packed", "packed_loglike")
    )
    names = [acc_name, "solve_q_statistics", like_name]
    if gl:
        names.append("count_likelihood_samples")
        names.extend(_emKernelNames(False, True, fixed))
    if not fixed:
        names.append(p_name)
    if blas:
        names.append("tile_solve")
        names.extend(
            _FUSED_STATS
            if fused
            else (
                "add_stats32",
                "likelihood_weights32" if gl else "tile_weights32",
                "tile_outer32",
                "tile_cast_outer32",
            )
        )
    elif mixed:
        names.extend((acc_name + "_fp32", "coalesced_q_fp32", "fused_reduce32"))
        if not fixed:
            names.append(p_name + "_fp32")
    names.extend(_foldNames(G, gl))
    kern, t_comp = _compileKernels(cp, K, block, names, gl=gl, opt=gl, aux=True)
    ts = perf_counter()
    n = N
    rows = _FUSED_TILE if fused else None
    if blas:
        r = rows or _tiledRows(M, N, K, True, defaults.GPU_SQP_WORKSPACE_BYTES, 8192, chunk=chunk)
        n = max(n, r)
    D = _backendBase(cp, np, M, N, K, L, gl, fixed, mixed, block, like_mem, kern, P, Q, t_comp)
    D.update(
        mode="streamed",
        dims=(np.int32(N),) if gl else (np.int32(N), np.int32(L)),
        chunk=chunk,
        stats_mem=stats_mem,
        q_acc=kern[acc_name],
        q_acc32=kern.get(acc_name + "_fp32"),
        q_solve=kern["solve_q_statistics"],
        G_host=X,
        B=cp.empty((chunk, *shape[1:]), dtype=dt),
        g_q=cp.empty((n, K), dtype=cp.float64),
        H_q=cp.empty((n, H), dtype=cp.float64),
        L_row=cp.empty(chunk, dtype=cp.float64),
        supervision_bytes=supervision,
        likelihood=_streamedLikelihood,
    )
    _bindMapPaths(D, gl, fixed, "p_map", p_name, _streamedQMap, _streamedMap, kern)
    if blas:
        D["tiled"] = _tiledWorkspace(D, kern, rows=rows, fp64=False)
    elif mixed:
        D["q32"] = _makeCoalescedQ32(D, kern, chunk, resident=False)
    return _finishBackend(D, G, kern, ts, prefetch)


### Allocate one streamed packed-genotype backend
def _streamedBackend(cp, np, G, P, Q, *args, **kw):
    return _makeStreamedBackend(cp, np, G, P, Q, *args, gl=False, **kw)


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


### Count training entries and optionally score the same tiles
def _foldCounts(D, L=None):
    np = D["np"]
    gl = D.get("gl", False)
    out, count = D["train_nrm"], D["fold_count"]
    out.fill(0.0)
    q_df = _prepareScoreDf(D, D["Q"]) if L is not None else None
    with _closeTiles(_tiles(D)) as tiles:
        for b, e, m, B in tiles:
            args = (
                (B, np.int32(m), np.int32(D["N"]), out)
                if gl
                else (B, np.int32(m), np.int32(D["N"]), np.int32(D["L"]), out)
            )
            count(((D["N"] + 31) // 32,), (D["block"],), args, shared_mem=D["like_mem"])
            if L is not None:
                L += _scoreRows(D, B, D["P"][b:e], D["Q"], q_df=q_df)
    return out


### Get the stopping count and initial likelihood in one streamed pass
def _fitStart(D, q_nrm, run, L0, G=None):
    cp, np = D["cp"], D["np"]
    gl = D.get("gl", False)
    score = L0 is None or "y_idx" in D
    if run.get("host_fold_nrm", False) or "fold_count" not in D:
        n = float(np.sum(q_nrm) / 2.0)
    elif (
        G is not None
        and gl
        and "fold" not in D
        and "informative" in G
        and not getattr(getattr(G["data"], "flags", None), "writeable", True)
    ):
        n = float(G["informative"])
    else:
        L = cp.zeros((), dtype=cp.float64) if score and D["mode"] == "streamed" else None
        nrm = _foldCounts(D, L)
        if (not gl or "fold" in D) and bool(cp.any(nrm == 0.0).get()):
            kind = "informative training entries" if gl else "observed genotypes"
            raise ValueError(f"A CV fold leaves a sample without {kind}. Reduce --cv")
        n = float(cp.sum(nrm).get() / 2.0)
        flags = None if G is None else getattr(G["data"], "flags", None)
        if G is not None and gl and "fold" not in D and flags is not None and not flags.writeable:
            G["informative"] = int(n)
        if L is not None:
            return n, float(L.get())
    L = D["likelihood"](D, D["P"], D["Q"]) if score else float(L0)
    return n, L


### Evaluate exact held-out deviance on original device tiles
def _foldDeviance(D, p, q):
    cp, np = D["cp"], D["np"]
    gl = D.get("gl", False)
    val = cp.zeros(2, dtype=cp.float64)
    if D["mode"] == "resident":
        G_dev = D["G"]
        if not gl:
            cached = _cachedInput(cp, D.get("G_raw"), D["M"])
            if cached is not None and cached is not G_dev:
                G_dev = cached
            else:
                _setDevice(G_dev, D["G_raw"])
        tiles = ((0, D["M"], D["M"], G_dev),)
    else:
        tiles = _backendTiles(D, raw=not gl)
    n = np.int32(D["N"])
    if not gl:
        ld = np.int32(D["L"])
        fold = np.int32(D["fold"]), np.int32(D["folds"]), np.uint64(D["fold_seed"])
    with _closeTiles(tiles):
        for b, e, m, B in tiles:
            rows = D["cv_rows"][:m]
            args = (
                (B, np.int32(m), n, p[b:e], q, rows)
                if gl
                else (B, np.int32(m), n, ld, np.int64(b), p[b:e], q, *fold, rows)
            )
            D["fold_deviance"]((m,), (D["block"],), args, shared_mem=D["like_mem"])
            val += cp.sum(rows, axis=0)
    dev, count = val.get()
    return float(dev), int(count)


### Yield device tiles for one streamed backend
def _backendTiles(D, raw=False):
    plink.mappedAdvice(D.get("G_host"), D.get("np"), "MADV_SEQUENTIAL")
    try:
        if D.get("async_tiles", False):
            if raw:
                yield from _asyncDeviceTiles(D)
                return
            rows = D.get("cache_rows", 0)
            if rows and D.get("cache_ready", False):
                chunk = D["chunk"]

                # Keep the same marker boundaries when a tile straddles the cache
                z = rows if rows == D["M"] else rows // chunk * chunk
                for b in range(0, z, chunk):
                    e = min(b + chunk, z)
                    yield b, e, e - b, D["G_cache"][b:e]
                yield from _foldTiles(D, _asyncDeviceTiles(D, z, prefix=rows - z))
            else:
                yield from _foldTiles(D, _asyncDeviceTiles(D, fill_cache=bool(rows)))
                if rows:
                    D["cache_ready"] = True
            return
        tiles = _deviceTiles(D["B"], D["G_host"], D["chunk"])
        yield from (tiles if raw else _foldTiles(D, tiles))
    finally:
        plink.mappedAdvice(D.get("G_host"), D.get("np"), "MADV_NORMAL")


### Check whether two host or device views alias the same storage slice
def _sameBuffer(a, b):
    if a is b:
        return True
    if getattr(a, "shape", None) != getattr(b, "shape", None):
        return False
    ap = getattr(getattr(a, "data", None), "ptr", None)
    bp = getattr(getattr(b, "data", None), "ptr", None)
    if ap is not None and bp is not None:
        return ap == bp
    if hasattr(a, "__array_interface__") and hasattr(b, "__array_interface__"):
        return a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
    return False


### Consume statistics only for the scored P/Q buffers
def _reuseScoreQ(D, p, q, mixed):
    src = D.pop("score_q", None)
    return src is not None and src[2] == mixed and _sameBuffer(src[0], p) and _sameBuffer(src[1], q)


### Score a streamed proposal and retain its next Q statistics
def _streamedScoreQ(D, p, q, mixed=True):
    D.pop("score_q", None)
    tiled = "tiled" in D and (mixed or "q_acc" not in D)
    q_n = _qCount(D)
    if q_n == 0 or (tiled and q_n > D["tiled"]["qn"]):
        return D["likelihood"](D, p, q)
    fn = _tiledQMap if tiled else _streamedQMap
    L = fn(D, p, q, None, mixed)
    D["score_q"] = p, q, mixed
    return L


### Accumulate Q statistics for one streamed marker tile
def _streamedQTile(D, B, m, p, q, mixed, first, fn, shared, q_sub=None):
    if mixed and D.get("q32") is not None and m >= 256:
        _coalescedQ32(D, B, m, p, q, D["g_q"], D["H_q"], first=first)
        return
    q_free = D.get("q_free")
    if q_free is not None:
        n = int(q_free.shape[0])
        ifn = _qIdxKernel(D, "accumulate_q_packed_fp32_idx" if mixed else "accumulate_q_packed_idx")
        qx = q[q_free] if q_sub is None else q_sub
        np = D["np"]
        args = (B, np.int32(m), np.int32(n), np.int32(D["L"]), q_free, p, qx, D["g_q"], D["H_q"])
        ifn((n,), (D["block"],), args, shared_mem=shared)
        return
    start, stop = _qRange(D)
    b0, B_sub = _qSliceG(D, B, start)
    qx = q if b0 == 0 else q[b0:stop]
    fn(
        (stop - b0,),
        (D["block"],),
        (B_sub, D["np"].int32(m), *D["dims"], p, qx, D["g_q"], D["H_q"]),
        shared_mem=shared,
    )


### Solve accumulated streamed Q statistics and enforce supervision
def _streamedQSolve(D, q, q_out, q_sub=None):
    q_free = D.get("q_free")
    if q_free is not None:
        n = int(q_free.shape[0])
        qx = q[q_free] if q_sub is None else q_sub
        qo = D["cp"].empty_like(qx)
        D["q_solve"](((n + 63) // 64,), (64,), (D["np"].int32(n), qx, D["g_q"], D["H_q"], qo))
        q_out[q_free] = qo
    else:
        b0, stop = _qAlignedRange(D)
        n = stop - b0
        qx, qo = (q, q_out) if b0 == 0 else (q[b0:stop], q_out[b0:stop])
        D["q_solve"](((n + 63) // 64,), (64,), (D["np"].int32(n), qx, D["g_q"], D["H_q"], qo))
    _superQ(D, q_out)


### Apply one streamed Q SQP map
def _streamedQMap(D, p, q, q_out, mixed=False):
    if mixed and "tiled" in D:
        return _tiledQMap(D, p, q, q_out, True)
    score = q_out is None
    if _qCount(D) == 0:
        if score:
            return D["likelihood"](D, p, q)
        D["cp"].copyto(q_out, q)
        _superQ(D, q_out)
        return
    fn = D["q_acc32"] if mixed else D["q_acc"]
    shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
    q_free = D.get("q_free")
    q_sub = q[q_free] if q_free is not None else None
    L = D["cp"].zeros((), dtype=D["cp"].float64) if score else None
    q_df = _prepareScoreDf(D, q) if score else None
    if score or not _reuseScoreQ(D, p, q, mixed):
        D["g_q"].fill(0.0)
        D["H_q"].fill(0.0)
        with _closeTiles(_backendTiles(D)) as tiles:
            for b, e, m, B in tiles:
                if score:
                    L += _scoreRows(D, B, p[b:e], q, q_df=q_df)
                _streamedQTile(D, B, m, p[b:e], q, mixed, b == 0, fn, shared, q_sub)
    if score:
        return float(L.get())
    _streamedQSolve(D, q, q_out, q_sub)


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
    with _closeTiles(_backendTiles(D)) as tiles:
        for b, e, m, B in tiles:
            fn(
                (m,),
                (D["block"],),
                (B, D["np"].int32(m), *D["dims"], p[b:e], q, out[b:e]),
                shared_mem=shared,
            )


### Score one marker tile before its reusable buffers are overwritten
def _scoreRows(D, B, p, q, q_df=None):
    rows = D["L_row"][: p.shape[0]]
    _scoreTile(D, B, p, q, rows, q_df=q_df)
    return D["cp"].sum(rows)


### Evaluate one streamed data likelihood
def _streamedLikelihood(D, p, q):
    L = D["cp"].zeros((), dtype=D["cp"].float64)
    q_df = _prepareScoreDf(D, q)
    with _closeTiles(_backendTiles(D)) as tiles:
        for b, e, _, B in tiles:
            L += _scoreRows(D, B, p[b:e], q, q_df=q_df)
    return float(L.get())


### Allocate one resident likelihood backend
def _likelihoodResidentBackend(cp, np, G, P, Q, fixed=False, mixed=False, supervision=0):
    return _makeResidentBackend(
        cp, np, G, P, Q, gl=True, mixed=mixed, fixed=fixed, supervision=supervision
    )


### Launch the resident EM Q kernel on contiguous or indexed free samples
def _residentEmQ(D, E, p, q, q_out, q_fn=None):
    q_free = D.get("q_free")
    if q_free is not None:
        n = int(q_free.shape[0])
        qx = q[q_free]
        qo = D["cp"].empty_like(qx)
        np = D["np"]
        fn = _qIdxKernel(D, "update_q_packed_em_idx") if q_fn is None else q_fn
        args = (D["G"], np.int32(D["M"]), np.int32(n), np.int32(D["L"]), q_free, p, qx, qo)
        fn((n,), (D["block"],), args, shared_mem=E["q_mem"])
        q_out[q_free] = qo
        return
    start, stop = _qRange(D)
    b0, B = _qSliceG(D, D["G"], start)
    qx, qo = (q, q_out) if b0 == 0 else (q[b0:stop], q_out[b0:stop])
    E["q_map"]((stop - b0,), (D["block"],), (B, *D["dims"], p, qx, qo), shared_mem=E["q_mem"])


### Apply resident EM updates on independent streams
def _residentEmMap(D, p, q, p_out, q_out):
    E = D.get("em", D)
    args = (D["G"], *D["dims"], p, q)
    if _qCount(D) == 0:
        D["cp"].copyto(q_out, q)
        E["p_map"]((D["M"],), (D["block"],), (*args, p_out), shared_mem=E["p_mem"])
        return
    q_free = D.get("q_free")
    q_fn = _qIdxKernel(D, "update_q_packed_em_idx") if q_free is not None else None
    cur = D["cp"].cuda.get_current_stream()
    E["map_ready"].record(cur)
    E["q_stream"].wait_event(E["map_ready"])
    try:
        with E["q_stream"]:
            try:
                _residentEmQ(D, E, p, q, q_out, q_fn)
            finally:
                E["q_done"].record(E["q_stream"])
        E["p_map"]((D["M"],), (D["block"],), (*args, p_out), shared_mem=E["p_mem"])
    finally:
        cur.wait_event(E["q_done"])


### Apply one resident fixed-P EM update
def _residentEmQMap(D, p, q, q_out):
    if _qCount(D) == 0:
        D["cp"].copyto(q_out, q)
        return
    _residentEmQ(D, D.get("em", D), p, q, q_out)


### Allocate one streamed likelihood backend
def _likelihoodStreamedBackend(cp, np, G, P, Q, *args, **kw):
    return _makeStreamedBackend(cp, np, G, P, Q, *args, gl=True, **kw)


### Accumulate and solve one exact streamed EM map
def _streamedEmMap(D, p, q, p_out, q_out):
    E = D.get("em", D)
    q_n = _qCount(D)
    if q_n == 0:
        D["cp"].copyto(q_out, q)
        if p_out is not None:
            with _closeTiles(_backendTiles(D)) as tiles:
                for b, e, m, B in tiles:
                    E["p_em"](
                        (m,),
                        (D["block"],),
                        (B, D["np"].int32(m), *D["dims"], p[b:e], q, p_out[b:e]),
                        shared_mem=E["p_mem"],
                    )
        return
    block = 128
    q_free = D.get("q_free")
    if q_free is not None:
        q_fn = _qIdxKernel(D, "accumulate_q_packed_em_idx")
        qx = q[q_free]
        q_stat = D["cp"].zeros_like(qx)
        np = D["np"]
        with _closeTiles(_backendTiles(D)) as tiles:
            for b, e, m, B in tiles:
                q_args = (
                    B,
                    np.int32(m),
                    np.int32(q_n),
                    np.int32(D["L"]),
                    q_free,
                    p[b:e],
                    qx,
                    q_stat,
                )
                q_fn((q_n,), (D["block"],), q_args, shared_mem=E["q_mem"])
                if p_out is not None:
                    E["p_em"](
                        (m,),
                        (D["block"],),
                        (B, D["np"].int32(m), *D["dims"], p[b:e], q, p_out[b:e]),
                        shared_mem=E["p_mem"],
                    )
        E["q_em_solve"](
            ((q_n + block - 1) // block,), (block,), (D["np"].int32(q_n), qx, q_stat, q_stat)
        )
        q_out[q_free] = q_stat
        return
    b0, stop = _qAlignedRange(D)
    n = stop - b0
    qx, qo = (q, q_out) if b0 == 0 else (q[b0:stop], q_out[b0:stop])
    qo.fill(0.0)
    with _closeTiles(_backendTiles(D)) as tiles:
        for b, e, m, B in tiles:
            _, B_sub = _qSliceG(D, B, b0)
            E["q_em"](
                (n,),
                (D["block"],),
                (B_sub, D["np"].int32(m), *D["dims"], p[b:e], qx, qo),
                shared_mem=E["q_mem"],
            )
            if p_out is not None:
                E["p_em"](
                    (m,),
                    (D["block"],),
                    (B, D["np"].int32(m), *D["dims"], p[b:e], q, p_out[b:e]),
                    shared_mem=E["p_mem"],
                )
    E["q_em_solve"](((n + block - 1) // block,), (block,), (D["np"].int32(n), qx, qo, qo))


### Apply one streamed fixed-P EM update
def _streamedEmQMap(D, p, q, q_out):
    _streamedEmMap(D, p, q, None, q_out)


### Extrapolate Q and optional P with separate device coefficients
def _qn(cp, q, q1, q2, qo, p=None, p1=None, p2=None, po=None, w=None, red=None):
    nt = 256
    n_p = 0 if p is None else min(256, (p.size + nt - 1) // nt)
    n_q = min(256, (q.size + nt - 1) // nt)
    if red is None:
        red = cp.empty((n_p + n_q + 1, 2), dtype=cp.float64)
    c = red[-1]
    kern = _auxKernels(cp)
    if n_p:
        if w is None:
            kern["qn_products"]((n_p,), (nt,), (p, p1, p2, cp.int64(p.size), red))
        else:
            kern["qn_products_w"](
                (n_p,), (nt,), (p, p1, p2, w, cp.int32(p.shape[1]), cp.int64(p.size), red)
            )
    kern["qn_products"]((n_q,), (nt,), (q, q1, q2, cp.int64(q.size), red[n_p:]))
    kern["qn_coefficients"]((1,), (32,), (red, cp.int32(n_p), cp.int32(n_q), c))
    if n_p:
        nb = min(65_535, (po.size + nt - 1) // nt)
        kern["qn_update_p"]((nb,), (nt,), (po, p1, p2, cp.int64(po.size), c))
    kern["qn_update_q_wide" if qo.shape[1] > 32 else "qn_update_q"](
        ((qo.shape[0] + 3) // 4,),
        (128,),
        (qo, q1, q2, cp.int32(qo.shape[0]), cp.int32(qo.shape[1]), c[1:]),
    )


### Return the active free-sample span for one backend
def _qRange(D):
    return D.get("q_start", 0), D["q_stop"] if "q_stop" in D else D["N"]


### Return the active free-sample count for one backend
def _qCount(D):
    idx = D.get("q_free")
    if idx is not None:
        return int(idx.shape[0])
    start, stop = _qRange(D)
    return max(0, stop - start)


### Lazily fetch one indexed called-genotype Q kernel from the compiled module
def _qIdxKernel(D, name):
    cache = D.setdefault("q_idx_kern", {})
    fn = cache.get(name)
    if fn is None:
        fn = _compileKernels(D["cp"], D["K"], D["block"], (name,), gl=False, opt=False)[0][name]
        cache[name] = fn
    return fn


### Return the byte-aligned active sample span for packed or likelihood kernels
def _qAlignedRange(D):
    start, stop = _qRange(D)
    return (start if D.get("gl", False) else (start & ~3)), stop


### Offset a resident or tile genotype buffer to a byte-aligned sample start
def _qSliceG(D, B, start):
    gl = D.get("gl", False)
    b0 = start if gl else (start & ~3)
    if b0 == 0:
        return 0, B
    flat = B.reshape(-1)
    return b0, flat[3 * b0 :] if gl else flat[b0 // 4 :]


### Store ancestry labels or a frozen tail of fitted Q rows
def _prepareSupervision(D, y):
    if y is None:
        return
    np, cp = D["np"], D["cp"]
    if y.ndim == 2:
        D["q_start"] = 0
        D["q_stop"] = D["N"] - y.shape[0]
        D["y_idx"] = D["q_stop"]
        D["y_val"] = cp.asarray(y)
        return
    idx = np.flatnonzero(y)
    if idx.size:
        D["y_idx"] = cp.asarray(idx.astype(np.int64, copy=False))
        D["y_val"] = cp.asarray(np.ascontiguousarray(y[idx], dtype=np.uint8))
        free = np.flatnonzero(y == 0)
        if free.size == 0:
            D["q_start"] = 0
            D["q_stop"] = 0
        else:
            start, stop = int(free[0]), int(free[-1]) + 1
            D["q_start"] = start
            D["q_stop"] = stop
            if (
                not D.get("gl", False)
                and not D.get("boot", False)
                and free.size * 4 < 3 * (stop - start)
            ):
                D["q_free"] = cp.asarray(free.astype(np.int32, copy=False))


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
    shape, _, total = plink.layout(G["data"])
    row = total // shape[0]
    init = min(total, defaults.gpuTileBytes(total))
    size = init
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
        if _dropInput(cp):
            continue
        _releaseCuda(cp)
        if size <= row:
            if mixed:
                mixed = False
                size = init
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
    masked = kernels.isFoldMasked(G)
    state = None if masked else _inputScope(cp, G["data"])
    credit = _inputBytes(state)
    cp.get_default_memory_pool().free_all_blocks()
    free, reserve = _deviceReserve(cp)
    y_bytes = _supervisionBytes(np, y)
    M, K = P.shape
    N = Q.shape[0]
    params = 8 * (P.size + Q.size) + _optimizerBytes(M, N, K, fixed)
    n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
    mixed = not run.get("off", 0) and run.get("iter", 0) > n_tail
    if mixed and (_useBlas(K) or (not gl and _useFused(M, N, K))):
        params += 4 * (P.size + Q.size)
    fold = 0
    if "fold" in G:
        fold = (0 if gl else 8 * N) + 16 * M
    nrm_bytes = 8 * N if gl else 0
    size = plink.layout(G["data"])[2]
    need = size + params + y_bytes + fold + nrm_bytes + 8 * M + (64 << 20)
    res = _likelihoodResidentBackend if gl else _residentBackend
    stream = _likelihoodStreamedBackend if gl else _streamedBackend
    if (
        state is None
        and not run.get("subset", False)
        and free < need + reserve <= free + _inputBytes(_CUDA_SCOPE.get(), cp)
    ):
        # Preserve a resident fit for another panel when the cache would displace it
        _dropInput(cp)
        free, _ = cp.cuda.runtime.memGetInfo()
    if need + reserve <= free + credit:
        if credit and credit < size:
            _dropInput(cp)
        try:
            D = res(cp, np, G, P, Q, mixed=mixed, fixed=fixed, supervision=y_bytes)
            D = _prepareOptimizer(D, y, fixed)
            if state is not None:
                D["input_scope"] = state
            return D
        except cp.cuda.memory.OutOfMemoryError:
            D = None

        # Release partial resident allocations before streaming
        _dropInput(cp)
        _releaseCuda(cp)
        logInfo(run, "CUDA resident allocation exhausted. Using streamed storage")
    if masked:
        _dropInput(cp)
    D = _streamedRetry(cp, np, stream, G, P, Q, run, fixed, y_bytes, y, mixed=mixed)
    if state is not None:
        D["input_scope"] = state
    return D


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


### Fuse streamed maps within shared statistics buffers
def _streamedPair(D, p, q, p1, p2, q1, q2, mixed=True):
    if D.get("mode") != "streamed":
        return False
    W = D.get("tiled")
    q_n = _qCount(D)
    if W is None or (not mixed and "q_acc" in D):
        p_fn = D.get("p_map32" if mixed else "p_map")
        q_fn = D.get("q_acc32" if mixed else "q_acc")
        if "H_q" not in D or p_fn is None or q_fn is None:
            return False
        if q_n == 0:
            D["cp"].copyto(q1, q)
            _superQ(D, q1)
            D["cp"].copyto(q2, q1)
            _streamedPMap(D, p, q1, p1, mixed)
            _streamedPMap(D, p1, q2, p2, mixed)
            return True
        _streamedQMap(D, p, q, q1, mixed)
        D["g_q"].fill(0)
        D["H_q"].fill(0)
        shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
        q_free = D.get("q_free")
        q_sub = q1[q_free] if q_free is not None else None
        with _closeTiles(_backendTiles(D)) as tiles:
            for b, e, m, B in tiles:
                p_fn(
                    (m,),
                    (D["block"],),
                    (B, D["np"].int32(m), *D["dims"], p[b:e], q1, p1[b:e]),
                    shared_mem=shared,
                )
                _streamedQTile(D, B, m, p1[b:e], q1, mixed, b == 0, q_fn, shared, q_sub)
        _streamedQSolve(D, q1, q2, q_sub)
        _streamedPMap(D, p1, q2, p2, mixed)
        return True
    if not mixed and "s" not in W:
        return False
    if q_n == 0:
        D["cp"].copyto(q1, q)
        _superQ(D, q1)
        D["cp"].copyto(q2, q1)
        _tiledPMap(D, p, q1, p1, mixed)
        _tiledPMap(D, p1, q2, p2, mixed)
        return True
    K, r = D["K"], W["m"]
    kp = K * (K + 1) // 2
    if W["qn"] < q_n or p2.size < r * (K + kp):
        return False
    cp = D["cp"]
    n = W.get("n32", W["n"]) if mixed else W["n"]
    split = mixed and D["N"] > n
    q_free = D.get("q_free")
    start, stop = _qRange(D)
    b_beg, b_end = (0, q_n) if q_free is not None else (start, stop)

    # P2 is unused until the second P pass
    work = p2.reshape(-1)
    pg = work[: r * K].reshape(r, K)
    ph = work[r * K : r * (K + kp)].reshape(r, kp)
    g2, h2 = W["g"], W["h"]
    _tiledQMap(D, p, q, q1, mixed)
    prod = _pProducts(D, q1) if mixed else None
    q_prod = prod if q_free is None else None
    copy_p_q = True
    if prod is None and mixed and q_free is None:
        if not split and D["N"] > 0:
            cp.copyto(W["q32"][: D["N"]], q1, casting="unsafe")
            copy_p_q = False
            q_prod = (W["q32"][: D["N"]], None)
        elif "q_full" in W:
            cp.copyto(W["q_full"], q1, casting="unsafe")
            q_prod = (W["q_full"], None)
    q1_free = q1[q_free] if q_free is not None else None
    parts = []
    for i in range(b_beg, b_end, n):
        j = min(i + n, b_end)
        off = i - b_beg
        qx = q1_free[i:j] if q1_free is not None else q1[i:j]
        ix = q_free[i:j] if q_free is not None else None
        parts.append((i, qx, g2[off : off + j - i], h2[off : off + j - i], ix))
    with _cublasDefault(cp, not (mixed and "fused" in W)):
        with _closeTiles(_backendTiles(D)) as tiles:
            for m0, m1, _, B in tiles:
                for b in range(m0, m1, W["m"]):
                    e = min(b + W["m"], m1)
                    _tiledPBlock(
                        D, B, p, q1, p1, m0, b, e, n, mixed, prod, g=pg, h=ph, copy_q=copy_p_q
                    )
                    po = p1[b:e]
                    for k, (i, qx, gx, hx, ix) in enumerate(parts):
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
                            mixed,
                            copy_p=k == 0,
                            copy_q=q_prod is None and (split or q_free is not None),
                            outer=k == 0,
                            prod=q_prod,
                            first=b == 0,
                            q_idx=ix,
                        )
        _tiledSolveParts(D, parts, q2)
    _superQ(D, q2)
    _tiledPMap(D, p1, q2, p2, mixed)
    return True


### Form and exactly score one device proposal
def _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed=False, tol=0.0):
    gl = D.get("gl", False)
    if gl and not mixed and "base" not in D:
        # Retain the first map only for exact GL backtracking
        D["base"] = None
        size = q.nbytes + (0 if fixed else p.nbytes)
        free, reserve = _deviceReserve(cp)
        if size <= defaults.SQP_BLAS_WORKSPACE_BYTES and size + reserve <= free:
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
        if not _streamedPair(D, p, q, p1, p2, q1, q2, mixed):
            fn(D, p, q, p1, q1, mixed)
            fn(D, p1, q1, p2, q2, mixed)
        ok = _zalExtrapolate(cp, p, q, p1, p2, q1, q2, Z, base=base, mixed=mixed)

    # ZAL extrapolation with exact scoring
    _superQ(D, q1)
    like = D["likelihood"]
    if (
        D.get("score_next", False)
        and D.get("mode") == "streamed"
        and D.get("cache_rows", 0) < D["M"]
    ):
        # Scoring spans all samples, so Q accumulation must use one slab
        n = _qCount(D)
        W = D.get("tiled")
        if n > 0 and (W is None or W["qn"] >= n):
            like = _streamedScoreQ if mixed else partial(_streamedScoreQ, mixed=False)
    L1, first = _zalScore(D, p, p1, p2, q1, q2, Z, like, L, ok, tol)
    if gl and not mixed and not kernels.scoreImproves(L1, L):
        return _likelihoodBacktrackProposal(
            D, p, q, p1, p2, q1, q2, L, fixed, base=base if ok else (p1, q1)
        )
    return L1, first


### Allocate bounded float64 EM contractions
def _emWorkspace(D):
    cp, K = D["cp"], D["K"]
    fixed = D["fixed"]
    n = min(D["N"], 4096)
    size = defaults.SQP_BLAS_WORKSPACE_BYTES - 8 * n * (K + 1)
    m = min(D["M"], 2048, max(1, size // (16 * n + 32 * K)))
    m = m // 32 * 32 if m >= 32 else m
    names = ("em_tile_weights", "solve_q_em")
    if not fixed:
        names += ("em_tile_p",)
    gl = D.get("gl", False)
    kern, _ = _compileKernels(cp, K, D["block"], names, gl=gl, opt=gl)
    W = {
        "m": m,
        "n": n,
        "a": cp.empty(m * n, dtype=cp.float64),
        "b": cp.empty(m * n, dtype=cp.float64),
        "tq": cp.empty((n, K), dtype=cp.float64),
        "sum": cp.empty(n, dtype=cp.float64),
        **kern,
    }
    if not fixed:
        for key in ("pa", "pb", "ta", "tb"):
            W[key] = cp.empty((m, K), dtype=cp.float64)
    return W


### Share probability tiles between exact P and Q EM updates
def _blasEmMap(D, p, q, p_out, q_out):
    cp, np = D["cp"], D["np"]
    start, stop = _qRange(D)
    if stop <= start:
        cp.copyto(q_out, q)
        if p_out is None:
            return
    E = D.get("em", D)
    if "em_blas" not in E:
        E["em_blas"] = _emWorkspace(D)
    W = E["em_blas"]
    n_beg = 0 if p_out is not None else start
    n_end = D["N"] if p_out is not None else stop
    if stop > start:
        q_out[start:stop].fill(0.0)
    with _closeTiles(_tiles(D)) as tiles:
        for b, e, _, B in tiles:
            for i in range(b, e, W["m"]):
                j = min(e, i + W["m"])
                pt = p[i:j]
                if p_out is not None:
                    pa, pb = W["pa"][: j - i], W["pb"][: j - i]
                for n0 in range(n_beg, n_end, W["n"]):
                    n1 = min(n_end, n0 + W["n"])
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
                        if n0 == 0:
                            cp.matmul(a, qt, out=pa)
                            cp.matmul(c, qt, out=pb)
                        else:
                            ta, tb = W["ta"][: j - i], W["tb"][: j - i]
                            cp.matmul(a, qt, out=ta)
                            cp.matmul(c, qt, out=tb)
                            pa += ta
                            pb += tb
                    q_beg, q_end = max(n0, start), min(n1, stop)
                    if q_beg < q_end:
                        q_off, q_len = q_beg - n0, q_end - q_beg
                        aq = a if q_len == n1 - n0 else a[:, q_off : q_off + q_len]
                        cq = c if q_len == n1 - n0 else c[:, q_off : q_off + q_len]
                        s, t = W["sum"][:q_len], W["tq"][:q_len]
                        cp.sum(cq, axis=0, out=s)
                        aq -= cq
                        cp.matmul(aq.T, pt, out=t)
                        t += s[:, None]
                        q_out[q_beg:q_end] += t
                if p_out is not None:
                    W["em_tile_p"](
                        ((pa.size + 255) // 256,), (256,), (np.int32(j - i), pt, pa, pb, p_out[i:j])
                    )
    if stop > start:
        n = stop - start
        W["solve_q_em"](
            ((n + 63) // 64,),
            (64,),
            (np.int32(n), q[start:stop], q_out[start:stop], q_out[start:stop]),
        )
    if start > 0:
        cp.copyto(q_out[:start], q[:start])
    if stop < D["N"]:
        cp.copyto(q_out[stop:], q[stop:])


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
    names = _emKernelNames(resident, gl, fixed)
    q_name = names[0]
    p_name = None if fixed else names[-1]
    if kern is None:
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
    D.pop("score_q", None)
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
    cp = D["cp"]
    E = D.get("em", D)
    n_p = 0 if fixed else min(256, (p.size + 255) // 256)
    n_q = min(256, (q.size + 255) // 256)
    need = n_p + n_q + 1
    red = D.get("qn_red")
    if red is None or red.shape[0] < need:
        red = cp.empty((need, 2), dtype=cp.float64)
        D["qn_red"] = red
    red = red[:need]
    if fixed:
        E["map_q"](D, p, q, q1)
        _superQ(D, q1)
        E["map_q"](D, p, q1, q2)
        _superQ(D, q2)
        _qn(cp, q, q1, q2, q1, red=red)
    else:
        E["map"](D, p, q, p1, q1)
        _superQ(D, q1)
        E["map"](D, p1, q1, p2, q2)
        _superQ(D, q2)
        _qn(cp, q, q1, q2, q1, p, p1, p2, p1, red=red)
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
    D.pop("score_q", None)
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
        _, ctx = _copyPool()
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
    if save is not None and n != last and isfinite(L):
        save(P, Q, L, n)
    if (state := D.get("input_scope")) is not None:
        B = D.get("G")
        if B is None and D.get("cache_ready"):
            B = D["G_cache"]
        if B is not None:
            state.update(input=B, device=D["cp"].cuda.Device().id)
    sec = perf_counter() - ts
    res = finishRun(run, L, n, conv, status, sec)
    if cv is not None:
        res.update(cv_dev=cv[0], cv_count=cv[1])
    return res


### Run validated packed-genotype or likelihood SQP/ZAL on one CUDA device
def _optimizeRun(cp, np, G, P, Q, q_nrm, y, run, L0, fixed, gl=False):
    D = _selectBackend(cp, np, G, P, Q, run, gl=gl, fixed=fixed, y=y)
    D["copy_pool"] = run.get("_copy_pool")
    _superQ(D, D["Q"])
    _cudaInfo(cp, D, run)

    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
    mixed = D.get("mixed", D["mode"] == "resident")
    n_mixed = max(0, n_it - n_tail) if mixed and not off else 0
    if not n_mixed:
        D["like_df"] = False
    n_exact = n_tail if n_mixed else 1
    sub = bool(run.get("subset", False))
    nrm, L = _fitStart(D, q_nrm, run, L0, G=G)
    tol = tole * nrm
    p, q = D["P"], D["Q"]
    p1, p2, q1, q2 = D["p1"], D["p2"], D["q1"], D["q2"]
    Z = D["Z"]
    save = run.get("save")
    last = -1
    if not np.isfinite(L):
        if run.get("resumed", False):
            raise ValueError("Checkpoint estimates have a non-finite data likelihood")
        return _finishCuda(
            D,
            P,
            Q,
            p,
            q,
            L,
            off,
            False,
            "numerical failure",
            perf_counter(),
            None,
            last,
            fixed,
            run,
        )
    if save is not None:
        if "y_idx" in D:
            q.get(out=Q)
        save(P, Q, L, off)
        last = off

    quiet = run.get("quiet", False)
    if gl:
        ts = perf_counter()
    startRun(run, L, fixed, bool(n_mixed), cuda=True)
    lap = perf_counter()
    last_save = lap
    if not gl:
        ts = lap
    conv = False
    status = "iteration limit"
    it = 0
    was_mixed = False
    if gl:
        win = 1 if Q.shape[1] == 1 else defaults.LIKELIHOOD_CONVERGENCE_WINDOW
        win_tol = win * tole * nrm
        win_n, win_L = 0, L
    else:
        exact = 0
    for it in range(1, n_it + 1):
        mixed = it <= n_mixed
        if not mixed:
            if was_mixed:
                zalRestart(Z)
                logInfo(run, f"Iteration {off + it}: switching to float64 SQP statistics")
                was_mixed = False
            was_df = isinstance(D.get("like_df"), dict)
            _releaseMixed(D)
            if was_df:
                L = D["likelihood"](D, p, q)
        rescued = False
        fixed_point = False
        D["score_next"] = it < n_mixed if mixed else it < n_it
        L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed, tol)
        if not kernels.scoreImproves(L1, L):
            if sub:
                status = "subset handoff"
                break

            # Retry weak mixed proposals with float64 statistics before EM/QN rescue
            if mixed:
                zalRestart(Z)
                mixed = False
                was_mixed = False
                n_mixed = it - 1
                was_df = isinstance(D.get("like_df"), dict)
                _releaseMixed(D)
                if was_df:
                    L = D["likelihood"](D, p, q)
                D["score_next"] = it < n_it
                L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, False, fixed, tol)
                logInfo(run, f"Iteration {off + it}: switching to float64 SQP statistics (no gain)")

            if not kernels.scoreImproves(L1, L):
                sqp_ok = np.isfinite(L1) and not kernels.scoreImproves(L, L1)
                rescued = True
                L1, first = _emProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tol)
                zalRestart(Z)
                if np.isfinite(L1) and kernels.scoreImproves(L1, L):
                    logInfo(run, f"Iteration {off + it}: accepted EM/QN rescue")
                elif sqp_ok and np.isfinite(L1):
                    L1 = L
                    fixed_point = True
        if not np.isfinite(L1) or (L1 < L and kernels.scoreImproves(L, L1)):
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = max(0.0, L1 - L)

        # Keep accepted buffers on scoring roundoff
        if L1 >= L and not fixed_point:
            p, p1, p2, q, q1, q2 = _swapAccepted(p, p1, p2, q, q1, q2, first, fixed)
            L = L1
        if not gl:
            exact = 0 if mixed else exact + 1

        if sub and (dL <= tol or (mixed and it == n_mixed)):
            status = "subset handoff"
            break

        if mixed:
            if gl:
                win_n = 0
        elif gl:
            # Confirm a quiet window with an independent float64 EM map
            if win_n == 0:
                win_L = L - dL
            win_n += 1
            if win_n == win:
                if L - win_L <= win_tol:
                    D.pop("score_q", None)
                    ok = True
                    try:
                        if fixed:
                            D["map_q"](D, p, q, q1)
                        else:
                            D["map"](D, p, q, p1, q1)
                        _superQ(D, q1)
                    except (cp.cuda.memory.OutOfMemoryError, MemoryError):
                        D.pop("em_blas", None)
                        _releaseCuda(cp)
                        try:
                            P0, Q0 = P if fixed else cp.asnumpy(p), cp.asnumpy(q)
                            Q1, T = np.empty_like(Q0), np.zeros_like(Q0)
                            P1 = None if fixed else np.empty_like(P0)
                            _emMap(G, P0, P1, Q0, Q1, T, y)
                            if not fixed:
                                p1.set(P1)
                            q1.set(Q1)
                        except MemoryError:
                            ok = False
                    L1 = D["likelihood"](D, p if fixed else p1, q1) if ok else float("-inf")
                    if kernels.scoreImproves(L1, L) and L1 - L > tol:
                        p, p1, p2, q, q1, q2 = _swapAccepted(p, p1, p2, q, q1, q2, True, fixed)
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
        elif not rescued and exact >= n_exact and dL <= tol:
            # Check convergence against the exact EM/QN map
            L1, first = _emProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tol)
            if kernels.scoreImproves(L1, L):
                p, p1, p2, q, q1, q2 = _swapAccepted(p, p1, p2, q, q1, q2, first, fixed)
                dL += L1 - L
                L = L1
                zalRestart(Z)
                logInfo(run, f"Iteration {off + it}: accepted final EM/QN improvement")
            elif not np.isfinite(L1):
                status = "numerical failure"
                break

        n = off + it
        if save is not None and (
            n % defaults.CHECKPOINT_INTERVAL == 0
            or (
                defaults.CHECKPOINT_SECONDS > 0
                and perf_counter() - last_save >= defaults.CHECKPOINT_SECONDS
            )
        ):
            if not fixed:
                p.get(out=P)
            q.get(out=Q)
            save(P, Q, L, n)
            last = n
            last_save = perf_counter()
        if not quiet and (it == 1 or it % check == 0):
            now = perf_counter()
            printProgress(n, L, now - lap)
            lap = now
        if mixed:
            # Confirm small gains with float64 statistics before convergence
            if dL <= tol:
                n_mixed = it
                zalRestart(Z)
                was_mixed = False
                logInfo(run, f"Iteration {n}: switching to float64 SQP statistics (small gain)")
            else:
                was_mixed = True
            continue
        if (gl and conv) or (not gl and dL <= tol and (exact >= n_exact or fixed_point)):
            conv = True
            status = "converged"
            break

    n = off + it
    return _finishCuda(D, P, Q, p, q, L, n, conv, status, ts, save, last, fixed, run)


### Run likelihood SQP/ZAL with automatic CUDA storage
def likelihoodRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    if subset:
        run = {**run, "subset": True}
    return _cudaRun(_likelihoodRun, G, P, Q, q_nrm, y, run, L0, fixed, gl=True)


### Run validated likelihood SQP/ZAL on one CUDA device
def _likelihoodRun(cp, np, G, P, Q, q_nrm, y, run, L0, fixed):
    return _optimizeRun(cp, np, G, P, Q, q_nrm, y, run, L0, fixed, gl=True)


### Run SQP/ZAL with automatic CUDA storage
def sqpRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    if subset:
        run = {**run, "subset": True}
    return _cudaRun(_sqpRun, G, P, Q, q_nrm, y, run, L0, fixed)


### Run validated SQP/ZAL on one CUDA device
def _sqpRun(cp, np, G, P, Q, q_nrm, y, run, L0, fixed):
    return _optimizeRun(cp, np, G, P, Q, q_nrm, y, run, L0, fixed, gl=False)


_BOOT_CUDA_SOURCE = r"""
#define GL %(likelihood)d
#if GL
#define DATA float
#else
#define DATA unsigned char
#endif

// Decode selected rows and weight only the shared Q statistics
extern "C" __global__ void boot_weights(
        const void *G, int M, int N, int L, int m0, int n0,
        double *score, double *weight, const unsigned int *rows,
        const unsigned int *counts, int q_side) {
    tile_weights_impl<double, true>(
        G, M, N, L, m0, n0, score, weight, nullptr, nullptr, rows, counts, q_side != 0
    );
}
#if !GL
extern "C" __global__ void boot_weights32(
        const void *G, int M, int N, int L, int m0, int n0,
        float *score, float *weight, const unsigned int *rows,
        const unsigned int *counts, int q_side) {
    tile_weights_impl<float, true>(
        G, M, N, L, m0, n0, score, weight, nullptr, nullptr, rows, counts, q_side != 0
    );
}
#else
// Match likelihood_weights32 on selected bootstrap rows
extern "C" __global__ void boot_likelihood_weights32(
        const void *G, int M, int N, int L, int m0, int n0,
        float *s, float *w, const double *P, const double *Q,
        const unsigned int *rows, const unsigned int *counts, int q_side) {
    tile_weights_impl<float, true>(
        G, M, N, L, m0, n0, s, w, P, Q, rows, counts, q_side != 0
    );
}
#endif

// Form posterior EM weights for one informative bootstrap entry
__device__ __forceinline__ bool boot_em_weights(
        const DATA *G, unsigned int row, int i, int N, int stride,
        const double *pj, const double *qi, double &x, double &y) {
#if GL
    const float *g = G + ((long long)row * N + i) * 3;
    if (signbit(g[0]) || gl_flat(g)) return false;
#else
    const int d = decode_geno(G + (long long)row * stride, i);
    if (d == 9) return false;
#endif
    double h = 0.0;
    for (int k = 0; k < FM_K; ++k) h += pj[k] * qi[k];
    h = gl_clamp(h);
#if GL
    gl_ratios(g, h, x, y);
#else
    const double u = 1.0 - h, inv = 1.0 / (h * u);
    x = (double)d * u * inv;
    y = (double)(2 - d) * h * inv;
#endif
    return true;
}

// Form compact P maps or weighted row likelihoods
template <bool score>
__device__ void boot_p_impl(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    const int t = threadIdx.x;
    __shared__ double ps[FM_K];
    for (long long j = blockIdx.x; j < M; j += gridDim.x) {
        const double *pj = p + j * FM_K;
        const unsigned int wj = w[j];
        if (wj == 0) {
            if constexpr (score) {
                if (t == 0) out[j] = 0.0;
            } else {
                for (int k = t; k < FM_K; k += 128)
                    out[j * FM_K + k] = pj[k];
            }
            continue;
        }
        for (int k = t; k < FM_K; k += 128) ps[k] = pj[k];
        __syncthreads();
        const long long row = s[j];
        if constexpr (score) {
            double L = 0.0, prod = 1.0;
            int count = 0;
            for (int i = t; i < N; i += 128) {
#if GL
                const float *g = G + (row * N + i) * 3;
                if (signbit(g[0])) continue;
                gl_score_group(
                    gl_value(g[0], g[1], g[2], ps, q + (long long)i * FM_K), L, prod, count
                );
#else
                const int g = decode_geno(G + row * stride, i);
                if (g == 9) continue;
                const double h = dot4<1>(ps, q + (long long)i * FM_K);
                if (!isfinite(h)) L = fm_qnan();
                else packed_score_group(g, gl_clamp(h), L, prod, count);
#endif
            }
            if (count) L += log(prod);
            __shared__ double sh[4];
            L = block_sum(L, sh);
            if (t == 0) out[j] = (double)wj * L;
            __syncthreads();
        } else {
            __shared__ double sh[4][2 * FM_K];
            const int lane = t & 31, warp = t >> 5;
            double a[FM_K] = {}, b[FM_K] = {};
            for (int i = t; i < N; i += 128) {
                const double *qi = q + (long long)i * FM_K;
                double x, y;
                if (!boot_em_weights(G, row, i, N, stride, ps, qi, x, y)) continue;
                for (int k = 0; k < FM_K; ++k) {
                    a[k] += qi[k] * x;
                    b[k] += qi[k] * y;
                }
            }
            for (int k = 0; k < FM_K; ++k) {
                double va = a[k], vb = b[k];
                for (int d = 16; d > 0; d >>= 1) {
                    va += __shfl_down_sync(0xffffffff, va, d);
                    vb += __shfl_down_sync(0xffffffff, vb, d);
                }
                if (lane == 0) {
                    sh[warp][k] = va;
                    sh[warp][FM_K + k] = vb;
                }
            }
            __syncthreads();
            for (int k = t; k < FM_K; k += 128) {
                const double x = sh[0][k] + sh[1][k] + sh[2][k] + sh[3][k];
                const double y = sh[0][FM_K + k] + sh[1][FM_K + k]
                    + sh[2][FM_K + k] + sh[3][FM_K + k];
                const double den = ps[k] * (x - y) + y;
                out[(long long)j * FM_K + k] = den > 0.0 ? gl_clamp(ps[k] * x / den) : ps[k];
            }
            __syncthreads();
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

#if FM_K >= 16
// Share Q slabs across four weighted bootstrap row reductions
extern "C" __global__ void boot_score_shared(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    loglike_shared_impl<GL != 0, true>(G, M, N, stride, p, q, out, s, w);
}
#endif

// Accumulate weighted Q statistics across streamed marker tiles
extern "C" __global__ void boot_q(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    __shared__ double sh[4][FM_K];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (long long i = blockIdx.x; i < N; i += gridDim.x) {
        const double *qi = q + i * FM_K;
        double a[FM_K] = {};
        for (int j = t; j < M; j += 128) {
            if (w[j] == 0) continue;
            const double *pj = p + (long long)j * FM_K;
            double x, y;
            if (!boot_em_weights(G, s[j], (int)i, N, stride, pj, qi, x, y)) continue;
            const double c = x - y, wj = (double)w[j];
            for (int k = 0; k < FM_K; ++k) a[k] += wj * (pj[k] * c + y);
        }
        for (int k = 0; k < FM_K; ++k) {
            double v = a[k];
            for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0) sh[warp][k] = v;
        }
        __syncthreads();
        for (int k = t; k < FM_K; k += 128) {
            out[i * FM_K + k] += sh[0][k] + sh[1][k] + sh[2][k] + sh[3][k];
        }
        __syncthreads();
    }
}

// Normalize one Q map by its weighted informative statistics
extern "C" __global__ void boot_solve(const double *q, const double *t,
        double *out, int N) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < N;
            i += (long long)blockDim.x * gridDim.x) {
        const long long z = i * FM_K;
        em_normalize(q + z, t + z, 1, out + z);
    }
}
"""


### Allocate reusable weighted-bootstrap buffers
def _bootBackend(cp, np, G, P, Q, y, run):
    M, N = kernels.genotypeShape(G)
    K, fixed = Q.shape[1], run.get("fixed", False)
    gl = kernels.isLikelihood(G)
    key = ("bootstrap", id(cp), cp.cuda.Device().id, K, gl, defaults.LIKELIHOOD_TRUST_RADIUS)

    # Build the bootstrap kernel module source for this K and input format
    def build():
        code = _CUDA_SOURCE + (_LIKELIHOOD_CUDA_SOURCE if gl else "")
        code += _TILED_CUDA_SOURCE + _BOOT_CUDA_SOURCE
        return _kernelSource(code, K, _kernelConfiguration(K)[0], gl)

    mod = _rawModule(cp, key, build)
    src = G["data"]
    shape, dt, size = plink.layout(src)
    credit = _inputBytes(_inputScope(cp, src))
    if credit and (credit < size or "boot_bytes" in run):
        _dropInput(cp)
        credit = 0
    D = {"cp": cp, "np": np, "M": M, "N": N, "K": K, "gl": gl, "fixed": fixed, "boot": True}
    mixed = bool(run.get("boot_mixed", M * N >= 1 << 20))
    try:
        D["kern"] = {
            n: mod.get_function(n) for n in ("boot_p", "boot_score", "boot_q", "boot_solve")
        }
        if K >= 16:
            D["kern"]["boot_score_shared"] = mod.get_function("boot_score_shared")
        kern = {n: mod.get_function(n) for n in ("tile_outer", "tile_solve")}
        kern["tile_weights"] = mod.get_function("boot_weights")
        if mixed:
            for n in ("add_stats32", "tile_outer32", "tile_cast_outer32"):
                kern[n] = mod.get_function(n)
            kern["likelihood_weights32" if gl else "tile_weights32"] = mod.get_function(
                "boot_likelihood_weights32" if gl else "boot_weights32"
            )
    except Exception as err:
        raise ValueError(f"CuPy could not compile the fastmixture2 CUDA kernels: {err}") from err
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
    D["L"] = shape[1]
    D["red"] = cp.empty((513, 2), cp.float64)
    D["stride"] = np.int32(0 if gl else D["L"])
    D["Z0"] = zalState(P[:0] if fixed else P, Q, lib=cp)
    D["Z"] = D["Z0"].copy()
    _prepareSupervision(D, y)
    _superQ(D, D["Q0"])
    D["mixed"] = mixed

    # Keep resident input when it fits, then size the tile workspace
    free, reserve = _deviceReserve(cp)
    boot_need = size + defaults.SQP_BLAS_WORKSPACE_BYTES + 4 * M
    if boot_need + reserve <= free + credit and "boot_bytes" not in run:
        try:
            D["G"] = _residentInput(cp, G)
            D["s"] = cp.empty(M, cp.uint32)
        except cp.cuda.memory.OutOfMemoryError:
            D.pop("G", None)
            D.pop("s", None)
            cp.get_default_memory_pool().free_all_blocks()
            free, reserve = _deviceReserve(cp)
    D["mode"] = "resident" if "G" in D else "streamed"
    if "G" not in D:
        if _dropInput(cp):
            free = cp.cuda.runtime.memGetInfo()[0]
        cap = run.get("boot_bytes", min(256 << 20, int(free * 0.25)))
        row = size // shape[0]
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
                    raise
            chunk = max(1, chunk // 2)
            cp.get_default_memory_pool().free_all_blocks()
        D["src"], D["chunk"] = src, chunk
        if chunk < M:
            _prepareBootAsync(D)
        if "B_pair" not in D:
            D["H"] = np.empty(D["B"].shape, dt)

    r = None if D["mode"] == "streamed" else _tiledRows(M, N, K, mixed or not gl)
    while True:
        try:
            D["tiled"] = _tiledWorkspace(D, kern, mixed=mixed, rows=r)
            break
        except cp.cuda.memory.OutOfMemoryError:
            if r is not None and r <= 1:
                raise
        cp.get_default_memory_pool().free_all_blocks()
        r = (
            max(1, _tiledRows(M, N, K, mixed or not gl, chunk=D.get("chunk")) // 2)
            if r is None
            else max(1, r // 2)
        )

    # Group resident Q tiles dynamically within free VRAM (streamed mode already sized qn)
    if "G" in D:
        W = D["tiled"]
        kp = K * (K + 1) // 2
        r = W["n"]
        free, reserve = _deviceReserve(cp)
        avail = max(0, free + W["g"].nbytes + W["h"].nbytes - reserve)
        cap = min(defaults.GPU_BOOT_STAT_BYTES, defaults.GPU_SQP_STAT_BYTES, avail)
        n = min(N, cap // (8 * (K + kp)))
        if n < N:
            n = max(r, n // r * r)
        if W["qn"] < N and n > W["qn"]:
            del W["g"], W["h"]
            cp.get_default_memory_pool().free_all_blocks()
            try:
                rows = max(r, n)
                W.update(
                    qn=n, g=cp.empty((rows, K), cp.float64), h=cp.empty((rows, kp), cp.float64)
                )
            except cp.cuda.memory.OutOfMemoryError:
                cp.get_default_memory_pool().free_all_blocks()
                rows = max(r, W["qn"])
                W.update(g=cp.empty((rows, K), cp.float64), h=cp.empty((rows, kp), cp.float64))
    free, reserve = _deviceReserve(cp)
    need_s = 0 if "s" in D else 4 * M
    if P.nbytes + need_s + reserve <= free:
        try:
            D["P0"] = cp.asarray(P)
        except cp.cuda.memory.OutOfMemoryError:
            cp.get_default_memory_pool().free_all_blocks()
    return D


### Allocate pinned host and device tile pairs for streamed bootstrap
def _prepareBootAsync(D):
    pair = _tryAsyncPair(D["cp"], D["np"], D["B"])
    if pair is not None:
        D.update(pair)


### Gather disjoint sampled rows into a pinned buffer
def _takeBootRows(H, src, idx, pool, n):
    if pool is None:
        plink.takeRows(src, idx, out=H)
        return ()
    m = len(idx)
    r = max(1, (m + n - 1) // n)
    return [
        pool.submit(plink.takeRows, src, idx[i : i + r], out=H[i : i + r], parallel=False)
        for i in range(0, m, r)
    ]


### Traverse unique sampled markers using bounded transfer buffers
def _bootTiles(D):
    U = len(D["u"])
    if U == 0:
        return
    if "G" in D:
        yield 0, U, D["G"], D["s"][:U]
        return
    chunk = D["chunk"]
    src, idx, np = D["src"], D["u"], D["np"]
    release = plink.mappedExceedsRam(src)
    prev = 0
    if "B_pair" not in D:
        with plink.mappedStream(src, np):
            for b in range(0, U, chunk):
                e = min(U, b + chunk)
                H, B = D["H"][: e - b], D["B"][: e - b]
                plink.takeRows(src, idx[b:e], out=H)
                B.set(H)
                yield b, e, B, D["idx"][: e - b]
                if release:
                    end = int(idx[e - 1]) + 1
                    plink.mappedRelease(src, prev, end, np)
                    prev = end
        return
    bounds = ((b, min(U, b + chunk)) for b in range(0, U, chunk))

    # Gather one sampled marker tile into a pinned host slot
    def read(b, e, i, pool, workers):
        return _takeBootRows(D["H_pair"][i][: e - b], src, idx[b:e], pool, workers)

    # Upload one gathered bootstrap tile into its device slot
    def upload(b, e, i, stream):
        B = D["B_pair"][i][: e - b]
        B.set(D["H_pair"][i][: e - b], stream=stream)
        return B

    with plink.mappedStream(src, np):
        for b, e, B in _asyncTilePump(D, bounds, read, upload):
            yield b, e, B, D["idx"][: e - b]
            if release:
                end = int(idx[e - 1]) + 1
                plink.mappedRelease(src, prev, end, np)
                prev = end


### Score sampled rows while their data is resident
def _bootScoreTile(D, p, q, b, e, G, s):
    np = D["np"]
    m = e - b
    args = (
        G,
        s,
        D["w"][b:e],
        p[b:e],
        q,
        D["L_row"][b:e],
        np.int32(m),
        np.int32(D["N"]),
        D["stride"],
    )
    if D["K"] >= 16 and D["N"] >= 1024 and "boot_score_shared" in D["kern"]:
        D["kern"]["boot_score_shared"](((m + 3) // 4,), (512,), args, shared_mem=128 * 8)
        return
    D["kern"]["boot_score"]((min(65535, m),), (128,), args)


### Score or map one weighted bootstrap state
def _bootScan(D, p, q, p1=None, q1=None):
    cp, np = D["cp"], D["np"]
    score = q1 is None
    N, kern = D["N"], D["kern"]
    q_active = not score and _qCount(D) > 0
    if q_active:
        D["T"].fill(0)
    if score or p1 is not None or q_active:
        with _closeTiles(_bootTiles(D)) as tiles:
            for b, e, G, s in tiles:
                if score:
                    _bootScoreTile(D, p, q, b, e, G, s)
                    continue
                args = (G, s, D["w"][b:e], p[b:e], q)
                dims = (np.int32(e - b), np.int32(N), D["stride"])
                if p1 is not None:
                    kern["boot_p"]((min(65535, e - b),), (128,), (*args, p1[b:e], *dims))
                if q_active:
                    kern["boot_q"]((min(65535, N),), (128,), (*args, D["T"], *dims))
    if score:
        return cp.sum(D["L_row"][: len(D["u"])]).item()
    if q_active:
        kern["boot_solve"]((min(65535, (N + 127) // 128),), (128,), (q, D["T"], q1, np.int32(N)))
    else:
        cp.copyto(q1, q)
    _superQ(D, q1)


### Score a streamed bootstrap state while accumulating its next Q statistics
def _bootScoreQ(D, p, q, mixed):
    if D.get("mode") != "streamed" or "tiled" not in D or not 0 < _qCount(D) <= D["tiled"]["qn"]:
        return _bootScan(D, p, q)
    L = _tiledQMap(D, p, q, None, mixed, boot=True)
    D["score_q"] = p, q, mixed
    return L


### Apply and score one weighted SQP map
def _bootSqpMap(D, p, q, p1, q1, mixed=False):
    score_next = D.pop("boot_map1", False)
    _tiledQMap(D, p, q, q1, mixed, boot=True)
    if p1 is None:
        return _bootScoreQ(D, p, q1, mixed) if score_next else _bootScan(D, p, q1)
    _tiledPMap(D, p, q1, p1, mixed, boot=True)
    return D["cp"].sum(D["L_row"][: len(D["u"])]).item()


### Reuse contiguous compact P history for each bootstrap draw
def _bootHistory(D):
    Z = D.get("Z")
    if Z is None:
        Z = D["Z0"].copy()
        D["Z"] = Z
    else:
        zalRestart(Z)
    if not D["fixed"]:
        n, k = len(D["u"]), D["K"]
        for key in ("up", "vp"):
            Z[key] = D["Z0"][key].reshape(-1)[: Z["d"] * n * k].reshape(Z["d"], n, k)


### Extrapolate compact P and Q with reusable device reductions
def _bootQN(D, p, p1, p2, q, q1, q2):
    p_args = () if D["fixed"] else (p, p1, p2, p1)
    _qn(D["cp"], q, q1, q2, q1, *p_args, w=D["w"], red=D["red"])
    _superQ(D, q1)


### Safeguard weighted EM/QN escape maps
def _bootEmStep(D, L):
    sqp_ok = bool(D.pop("_sqp_ok", False))
    D.pop("score_q", None)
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
    if sqp_ok and isfinite(L1):
        D["status"] = "fixed_point"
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
    mixed = bool(D.get("mixed", False))
    sqp_ok = False
    for exact in (False, True) if mixed else (True,):
        use = not exact
        D["boot_map1"] = fixed
        L1 = _bootSqpMap(D, p, q, p1, q1, True) if use else _bootSqpMap(D, p, q, p1, q1)
        D.pop("boot_map1", None)
        if not isfinite(L1) or L1 < L:
            sqp_ok = exact and isfinite(L1) and not kernels.scoreImproves(L, L1)
            D.pop("score_q", None)
            zalRestart(Z)
            if use:
                D["mixed"] = False
                continue
            D["_sqp_ok"] = sqp_ok
            try:
                return _bootEmStep(D, L)
            finally:
                D.pop("_sqp_ok", None)
        L2 = (
            _bootSqpMap(D, p if fixed else p1, q1, p2, q2, True)
            if use
            else _bootSqpMap(D, p if fixed else p1, q1, p2, q2)
        )
        first = True
        if isfinite(L2) and L2 >= L1:
            E = Z["up"][0] if fixed else p
            opt = {"mixed": True} if use else {}
            ok = _zalExtrapolate(
                cp, E, q, E if fixed else p1, E if fixed else p2, q1, q2, Z, D["w"][:U], **opt
            )
            _superQ(D, q1)
            if ok:
                L3 = (
                    _bootScoreQ(D, p if fixed else p1, q1, use)
                    if D.get("score_next", False)
                    else _bootScan(D, p if fixed else p1, q1)
                )
            else:
                L3 = float("-inf")
            first = kernels.scoreImproves(L3, max(L, L2))
            L1 = L3 if first else L2
            if not first:
                D.pop("score_q", None)
                zalRestart(Z)
        else:
            D.pop("score_q", None)
            zalRestart(Z)
        if kernels.scoreImproves(L1, L):
            if not fixed:
                cp.copyto(p, p1 if first else p2)
            cp.copyto(q, q1 if first else q2)
            if first and "score_q" in D:
                D["score_q"] = p, q, use
            else:
                D.pop("score_q", None)
            D["status"] = "accepted"
            return L1
        sqp_ok = exact and isfinite(L1) and not kernels.scoreImproves(L, L1)
        D.pop("score_q", None)
        zalRestart(Z)
        if use:
            D["mixed"] = False
    D["_sqp_ok"] = sqp_ok
    try:
        return _bootEmStep(D, L)
    finally:
        D.pop("_sqp_ok", None)


### Run moving-block bootstrap on CUDA and release its device buffers
def bootRun(G, P, Q, y, rng, run):
    import numpy as np

    _validateBoot(G, P, Q, y, run, label="CUDA")
    cp = _loadCupy()
    try:
        _, ctx = _copyPool()
        with ctx as pool:
            run = {**run, "_copy_pool": pool}
            return _bootRun(cp, np, G, P, Q, y, rng, run)
    finally:
        _releaseCuda(cp)


### Accumulate Q uncertainty online without copying replicates to the host
def _bootRun(cp, np, G, P, Q, y, rng, run):
    from fastmixture2.functions import _bootCounter, _bootSettings, bootLoop

    try:
        D = _bootBackend(cp, np, G, P, Q, y, run)
    except cp.cuda.memory.OutOfMemoryError:
        if not _dropInput(cp):
            raise
        D = None
    if D is None:
        _releaseCuda(cp)
        D = _bootBackend(cp, np, G, P, Q, y, run)
    D["copy_pool"] = run.get("_copy_pool")
    mixed0 = D["mixed"]
    run = dict(run)
    run["boot_status"] = lambda: D.get("status", "accepted")
    if run.get("boot_tole") is not None:
        run["boot_count"] = _bootCounter(G)
    S = tuple(D[n] for n in ("Q", "Q1", "Q2", "avg", "var"))
    mode = D["mode"]
    use_p0 = "P0" in D and hasattr(cp, "take")
    if use_p0 and "s" not in D:
        try:
            D["s"] = cp.empty(D["M"], dtype=cp.uint32)
        except cp.cuda.memory.OutOfMemoryError:
            D.pop("P0", None)
            cp.get_default_memory_pool().free_all_blocks()
            use_p0 = False
    rows = min(P.shape[0], max(1, (64 << 20) // max(1, 8 * P.shape[1])))
    p_buf = None if use_p0 else np.empty((rows, P.shape[1]), dtype=P.dtype)
    n_it, _ = _bootSettings(run)
    step_i = 0

    # Upload compact sampled rows and restore the accepted Q
    def reset(u, w):
        nonlocal step_i
        step_i = 0
        D.pop("score_q", None)
        D["u"] = u
        D["mixed"] = mixed0
        if "s" in D:
            D["s"][: len(u)].set(u)
        D["w"][: len(u)].set(w)
        p = D["P"][: len(u)]
        if use_p0:
            cp.take(D["P0"], D["s"][: len(u)], axis=0, out=p)
        else:
            for b in range(0, len(u), rows):
                e = min(b + rows, len(u))
                buf = p_buf[: e - b]
                np.take(P, u[b:e], axis=0, out=buf)
                p[b:e].set(buf)
        cp.copyto(D["Q"], D["Q0"])
        _bootHistory(D)
        D["status"] = "accepted"
        return _bootScoreQ(D, p, D["Q"], mixed0)

    # Apply one safeguarded device refit
    def step(L, _u, _w):
        nonlocal step_i
        step_i += 1
        D["score_next"] = step_i < n_it
        return _bootStep(D, L)

    return bootLoop(D["M"], S, rng, run, reset, step, cp, f"CUDA ({mode})")
