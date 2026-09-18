"""Packed maximum-likelihood ancestry estimation on NVIDIA GPUs."""

__author__ = "Jonas Meisner"

from math import isfinite
from time import perf_counter

from fastmixture2 import defaults, kernels
from fastmixture2.functions import (
    _zalSolve,
    finishRun,
    logInfo,
    printProgress,
    printTiming,
    simplexBasis,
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
#define FM_GL_FLAT (1.0f / 3.0f)
__device__ __forceinline__ bool gl_flat_triplet(float l0, float l1, float l2) {
    return l0 == l1 && l1 == l2;
}
__device__ __forceinline__ bool gl_flat(const float *gl) {
    return gl_flat_triplet(gl[0], gl[1], gl[2]);
}
#endif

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

// Solve one bounded P update from sufficient statistics.
__device__ __forceinline__ void solve_p(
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

// Solve one simplex-constrained Q update.
__device__ __forceinline__ void solve_q(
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

// Accumulate exact Q gradient and Hessian statistics.
__device__ __forceinline__ void q_statistics(
        const double *q, const double *p, double geno,
        double *grad, double *hess) {
    double prob = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) prob += q[k] * p[k];
    prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);
    double s1 = 0.0;
    double s0 = 0.0;
    double w1 = 0.0;
    double w0 = 0.0;
    if (geno >= 1.0) {
        const double inv = 1.0 / prob;
        s1 = geno * inv;
        w1 = s1 * inv;
    }
    if (geno <= 1.0) {
        const double inv = 1.0 / (1.0 - prob);
        s0 = (2.0 - geno) * inv;
        w0 = s0 * inv;
    }
    const double score = s1 - s0;
    const double weight = w1 + w0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        grad[k] += score * p[k];
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] += weight * p[k] * p[l];
        }
    }
}

// Accumulate exact P gradient and Hessian statistics.
__device__ __forceinline__ void p_statistics(
        const double *q, const double *p, double geno,
        double *grad, double *hess) {
    double prob = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) prob += q[k] * p[k];
    prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);
    double s1 = 0.0;
    double s0 = 0.0;
    double w1 = 0.0;
    double w0 = 0.0;
    if (geno >= 1.0) {
        const double inv = 1.0 / prob;
        s1 = geno * inv;
        w1 = s1 * inv;
    }
    if (geno <= 1.0) {
        const double inv = 1.0 / (1.0 - prob);
        s0 = (2.0 - geno) * inv;
        w0 = s0 * inv;
    }
    const double score = s1 - s0;
    const double weight = w1 + w0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        grad[k] += score * q[k];
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] += weight * q[k] * q[l];
        }
    }
}

// Accumulate approximate Q statistics in float32.
__device__ __forceinline__ void q_statistics_fp32(
        const double *q, const double *p, float geno,
        float *grad, float *hess) {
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
        const float pk = (float)p[k];
        grad[k] += score * pk;
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            const float pl = (float)p[l];
            hess[hess_idx(k, l)] += weight * pk * pl;
        }
    }
}

// Accumulate approximate P statistics in float32.
__device__ __forceinline__ void p_statistics_fp32(
        const double *q, const double *p, float geno,
        float *grad, float *hess) {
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
        const float qk = (float)q[k];
        grad[k] += score * qk;
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] +=
                weight * qk * (float)q[l];
        }
    }
}

// Reduce exact sufficient statistics across one block.
__device__ __forceinline__ void reduce_stats(
        double *shared, const double *grad, const double *hess) {
    const int thread = threadIdx.x;
#if FM_K == 8 || FM_K >= 10
    const int lane = thread & 31;
    const int warp = thread >> 5;
    const int warps = FM_BLOCK / 32;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        double val = grad[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, d);
        }
        if (lane == 0) shared[k * warps + warp] = val;
    }
    #pragma unroll
    for (int k = 0; k < FM_HESSIAN; ++k) {
        double val = hess[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, d);
        }
        if (lane == 0) shared[(FM_K + k) * warps + warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int statistic = 0; statistic < FM_STATS; ++statistic) {
            double val = lane < warps ? shared[statistic * warps + lane] : 0.0;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                val += __shfl_down_sync(0xffffffffu, val, d);
            }
            if (lane == 0) shared[statistic] = val;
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
            for (int statistic = 0; statistic < FM_STATS; ++statistic) {
                shared[statistic * FM_BLOCK + thread] +=
                    shared[statistic * FM_BLOCK + thread + d];
            }
        }
        __syncthreads();
    }
#endif
}

// Reduce float32 sufficient statistics across one block.
__device__ __forceinline__ void reduce_stats32(
        float *shared, const float *grad, const float *hess) {
    const int thread = threadIdx.x;
#if FM_K == 8 || FM_K >= 10
    const int lane = thread & 31;
    const int warp = thread >> 5;
    const int warps = FM_BLOCK / 32;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        float val = grad[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, d);
        }
        if (lane == 0) shared[k * warps + warp] = val;
    }
    #pragma unroll
    for (int k = 0; k < FM_HESSIAN; ++k) {
        float val = hess[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, d);
        }
        if (lane == 0) shared[(FM_K + k) * warps + warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int statistic = 0; statistic < FM_STATS; ++statistic) {
            float val = lane < warps ? shared[statistic * warps + lane] : 0.0f;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                val += __shfl_down_sync(0xffffffffu, val, d);
            }
            if (lane == 0) shared[statistic] = val;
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
            for (int statistic = 0; statistic < FM_STATS; ++statistic) {
                shared[statistic * FM_BLOCK + thread] +=
                    shared[statistic * FM_BLOCK + thread + d];
            }
        }
        __syncthreads();
    }
#endif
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
        const int geno = decode_geno(
            B + (long long)m * L, n
        );
        X[index] = geno == 9
            ? 0.0f
            : (float)geno - 2.0f * freq[m];
    }
}

// Update Q from resident packed genotypes.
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
            q_statistics(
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
            q_statistics_fp32(
                q, P + (long long)m * FM_K, (float)geno, grad, hess
            );
        }
    }
    extern __shared__ float sh32[];
    reduce_stats32(sh32, grad, hess);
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

// Accumulate streamed packed-genotype Q statistics.
extern "C" __global__ void accumulate_q_packed(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q,
        double *grad_out, double *hess_out) {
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
            q_statistics(
                q, P + (long long)m * FM_K, (double)geno, grad, hess
            );
        }
    }
    extern __shared__ double shared[];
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

// Solve accumulated streamed Q statistics.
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
            p_statistics(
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
            p_statistics_fp32(
                Q + (long long)n * FM_K, p, (float)geno, grad, hess
            );
        }
    }
    extern __shared__ float sh32[];
    reduce_stats32(sh32, grad, hess);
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

// Accumulate observed-information likelihood statistics.
__device__ __forceinline__ void like_stats(
        const float *gl, const double *p, const double *q,
        const double *feature, double *grad, double *hess) {
    const float g0 = gl[0];
    const float g1 = gl[1];
    if (signbit(g0)) return;
    if (gl_flat_triplet(g0, g1, gl[2])) return;
    double h = 0.0;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
    h = fmin(fmax(h, 1e-5), 1.0 - 1e-5);
    const double u = 1.0 - h;
    const double l0 = (double)g0;
    const double l1 = (double)g1;
    const double l2 = (double)gl[2];
    const double a = l0 - 2.0 * l1 + l2;
    const double den = fmax(
        l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300
    );
    const double score = (2.0 * (l1 - l0) + 2.0 * a * h) / den;
    const double weight = score * score - 2.0 * a / den;
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        grad[k] += score * feature[k];
        #pragma unroll
        for (int l = k; l < FM_K; ++l) {
            hess[hess_idx(k, l)] += weight * feature[k] * feature[l];
        }
    }
}

// Bound one observed-information trust proposal.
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

// Apply one observed-information P likelihood step.
extern "C" __global__ void observed_p_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *P_out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    double grad[FM_K] = {0.0};
    double hess[FM_HESSIAN] = {0.0};
    const double *p = P + (long long)m * FM_K;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const double *q = Q + (long long)n * FM_K;
        like_stats(
            gl + ((long long)m * N + n) * 3, p, q, q, grad, hess
        );
    }
    extern __shared__ double sh_obs[];
    reduce_stats(sh_obs, grad, hess);
    if (threadIdx.x == 0) {
        double g[FM_K];
        double H[FM_K * FM_K];
        double *out = P_out + (long long)m * FM_K;
        for (int k = 0; k < FM_K; ++k) {
            g[k] = sh_obs[FM_STAT_INDEX(k)];
            for (int l = k; l < FM_K; ++l) {
                const double val = sh_obs[FM_STAT_INDEX(FM_K + hess_idx(k, l))];
                H[k * FM_K + l] = val;
                H[l * FM_K + k] = val;
            }
        }
        solve_p(H, g, p, out);
        trust_proposal(p, out);
        for (int k = 0; k < FM_K; ++k) {
            out[k] = fmin(fmax(out[k], 1e-5), 1.0 - 1e-5);
        }
    }
}

// Apply one observed-information Q likelihood step.
extern "C" __global__ void observed_q_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, const double *basis, double *Q_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double grad[FM_K] = {0.0};
    double hess[FM_HESSIAN] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        like_stats(
            gl + ((long long)m * N + n) * 3, p, q, p, grad, hess
        );
    }
    extern __shared__ double sh_obs[];
    reduce_stats(sh_obs, grad, hess);
    if (threadIdx.x == 0) {
        double g[FM_K];
        double H[FM_K * FM_K];
        double *out = Q_out + (long long)n * FM_K;
        for (int k = 0; k < FM_K; ++k) {
            g[k] = sh_obs[FM_STAT_INDEX(k)];
            for (int l = k; l < FM_K; ++l) {
                const double val = sh_obs[FM_STAT_INDEX(FM_K + hess_idx(k, l))];
                H[k * FM_K + l] = val;
                H[l * FM_K + k] = val;
            }
        }
        solve_q(H, g, q, basis, out);
        trust_proposal(q, out);
        project_q(out);
    }
}

// Accumulate one tile of observed-information Q statistics.
extern "C" __global__ void accumulate_q_observed_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *grad_out, double *hess_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double grad[FM_K] = {0.0};
    double hess[FM_HESSIAN] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        like_stats(gl + ((long long)m * N + n) * 3, p, q, p, grad, hess);
    }
    extern __shared__ double sh_obs[];
    reduce_stats(sh_obs, grad, hess);
    if (threadIdx.x == 0) {
        for (int k = 0; k < FM_K; ++k) {
            grad_out[(long long)n * FM_K + k] += sh_obs[FM_STAT_INDEX(k)];
        }
        for (int k = 0; k < FM_HESSIAN; ++k) {
            hess_out[(long long)n * FM_HESSIAN + k] += sh_obs[FM_STAT_INDEX(FM_K + k)];
        }
    }
}

// Bound and project streamed Q proposals.
extern "C" __global__ void trust_q_likelihood(int N, const double *Q, double *out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    double *q = out + (long long)n * FM_K;
    trust_proposal(Q + (long long)n * FM_K, q);
    project_q(q);
}

// Evaluate exact packed-genotype log-likelihood rows.
extern "C" __global__ void packed_loglike(
        const unsigned char *B, int M, int N, int L,
        const double *P, const double *Q, double *L_row) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const unsigned char *row = B + (long long)m * L;
    const double *p = P + (long long)m * FM_K;
    double val = 0.0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const int geno = decode_geno(row, n);
        if (geno != 9) {
            const double *q = Q + (long long)n * FM_K;
            double prob = 0.0;
            #pragma unroll
            for (int k = 0; k < FM_K; ++k) prob += p[k] * q[k];
            prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);

            // Use one logarithm per genotype
            const double v = geno == 0 ? 1.0 - prob : geno == 2 ? prob : prob * (1.0 - prob);
            val += (geno == 1 ? 1.0 : 2.0) * log(v);
        }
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
        if (lane == 0) L_row[m] = val;
    }
}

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

"""

_AUX_CUDA_SOURCE = r"""
// Insert both P/Q secants in one pass through the accepted maps.
extern "C" __global__ void zal_insert(
        const double *p, const double *p1, const double *p2, long long jp,
        const double *q, const double *q1, const double *q2, long long jq,
        float *up, float *vp, float *uq, float *vq) {
    for (long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            col < jp + jq; col += (long long)blockDim.x * gridDim.x) {
        if (col < jp) {
            const double x = p1[col];
            up[col] = (float)(x - p[col]);
            vp[col] = (float)(p2[col] - x);
        } else {
            const long long j = col - jp;
            const double x = q1[j];
            uq[j] = (float)(x - q[j]);
            vq[j] = (float)(q2[j] - x);
        }
    }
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

// Accumulate one depth-three ZAL Gram system per block.
extern "C" __global__ void zal_products(
        const float *up, const float *vp, long long jp,
        const float *uq, const float *vq, long long jq,
        int depth, int sel, double *out) {
    __shared__ double partial[12 * 256];
    double acc[12] = {0.0};
    const long long total = jp + jq;
    for (long long col = blockIdx.x * blockDim.x + threadIdx.x;
            col < total; col += (long long)blockDim.x * gridDim.x) {
        const bool p_side = col < jp;
        const float *u = p_side ? up : uq;
        const float *v = p_side ? vp : vq;
        const long long width = p_side ? jp : jq;
        const long long j = p_side ? col : col - jp;
        const double ref = u[(long long)sel * width + j];
        for (int row = 0; row < depth; ++row) {
            const double x = u[(long long)row * width + j];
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


_LIKELIHOOD_CUDA_SOURCE = r"""
#define FM_K %(components)d
#define FM_BLOCK %(block_size)d

#ifndef FM_GL_FLAT_HELPER
#define FM_GL_FLAT_HELPER
#define FM_GL_FLAT (1.0f / 3.0f)
__device__ __forceinline__ bool gl_flat_triplet(float l0, float l1, float l2) {
    return l0 == l1 && l1 == l2;
}
__device__ __forceinline__ bool gl_flat(const float *gl) {
    return gl_flat_triplet(gl[0], gl[1], gl[2]);
}
#endif

// Clamp one float32 likelihood probability.
__device__ __forceinline__ float gl_clampf(float x) {
    return fminf(fmaxf(x, 1e-5f), 1.0f - 1e-5f);
}

// Clamp one float64 likelihood probability.
__device__ __forceinline__ double gl_clamp(double x) {
    return fmin(fmax(x, 1e-5), 1.0 - 1e-5);
}

// Return float32 posterior dosage for one likelihood triplet.
__device__ __forceinline__ float gl_dosagef(
        const float *gl, float h) {
    h = gl_clampf(h);
    const float u = 1.0f - h;
    const float l0 = gl[0];
    const float l1 = gl[1];
    const float l2 = gl[2];
    const float w0 = l0 * u * u;
    const float w1 = 2.0f * l1 * h * u;
    const float w2 = l2 * h * h;
    return (w1 + 2.0f * w2) / fmaxf(w0 + w1 + w2, 1e-30f);
}

// Return float64 posterior dosage for one likelihood triplet.
__device__ __forceinline__ double gl_dosage(
        const float *gl, double h) {
    h = gl_clamp(h);
    const double u = 1.0 - h;
    const double l0 = (double)gl[0];
    const double l1 = (double)gl[1];
    const double l2 = (double)gl[2];
    const double w0 = l0 * u * u;
    const double w1 = 2.0 * l1 * h * u;
    const double w2 = l2 * h * h;
    return (w1 + 2.0 * w2) / fmax(w0 + w1 + w2, 1e-300);
}

// Reduce float32 likelihood statistics across one block.
__device__ __forceinline__ void gl_reduce_float(
        float *shared, const float *val, int count) {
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
}

// Reduce float64 likelihood statistics across one block.
__device__ __forceinline__ void gl_reduce_double(
        double *shared, const double *val, int count) {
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
}

// Update P with resident float32 likelihood statistics.
extern "C" __global__ void update_p_likelihood_fp32(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *P_out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    float stat[2 * FM_K] = {0.0f};
    const double *p = P + (long long)m * FM_K;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const double *q = Q + (long long)n * FM_K;
        const float *x_gl = gl + ((long long)m * N + n) * 3;
        if (signbit(x_gl[0])) continue;
        const bool flat = gl_flat(x_gl);
        float h = 0.0f;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            h += (float)p[k] * (float)q[k];
        }
        const float d = gl_dosagef(
            x_gl, h
        );
        h = gl_clampf(h);
        const float a = flat ? 2.0f : d / h;
        const float b = flat ? 2.0f : (2.0f - d) / (1.0f - h);
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            stat[k] += (float)q[k] * a;
            stat[FM_K + k] += (float)q[k] * b;
        }
    }
    extern __shared__ float sh_gl[];
    gl_reduce_float(sh_gl, stat, 2 * FM_K);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            const double x = p[k];
            const double a = (double)sh_gl[k * FM_BLOCK];
            const double b = (double)sh_gl[(FM_K + k) * FM_BLOCK];
            const double den = x * (a - b) + b;
            P_out[(long long)m * FM_K + k] =
                den > 0.0 ? gl_clamp(x * a / den) : x;
        }
    }
}

// Update P with exact likelihood statistics.
extern "C" __global__ void update_p_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *P_out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    double stat[2 * FM_K] = {0.0};
    const double *p = P + (long long)m * FM_K;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const double *q = Q + (long long)n * FM_K;
        const float *x_gl = gl + ((long long)m * N + n) * 3;
        if (signbit(x_gl[0])) continue;
        const bool flat = gl_flat(x_gl);
        double h = 0.0;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
        const double d = gl_dosage(
            x_gl, h
        );
        h = gl_clamp(h);
        const double a = flat ? 2.0 : d / h;
        const double b = flat ? 2.0 : (2.0 - d) / (1.0 - h);
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            stat[k] += q[k] * a;
            stat[FM_K + k] += q[k] * b;
        }
    }
    extern __shared__ double sh_gl64[];
    gl_reduce_double(sh_gl64, stat, 2 * FM_K);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            const double x = p[k];
            const double a = sh_gl64[k * FM_BLOCK];
            const double b = sh_gl64[(FM_K + k) * FM_BLOCK];
            const double den = x * (a - b) + b;
            P_out[(long long)m * FM_K + k] =
                den > 0.0 ? gl_clamp(x * a / den) : x;
        }
    }
}

// Update Q with resident float32 likelihood statistics.
extern "C" __global__ void update_q_likelihood_fp32(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *Q_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    float stat[FM_K] = {0.0f};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        const float *x_gl = gl + ((long long)m * N + n) * 3;
        if (signbit(x_gl[0])) continue;
        const bool flat = gl_flat(x_gl);
        float h = 0.0f;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            h += (float)p[k] * (float)q[k];
        }
        const float d = gl_dosagef(
            x_gl, h
        );
        h = gl_clampf(h);
        const float a = flat ? 2.0f : d / h;
        const float b = flat ? 2.0f : (2.0f - d) / (1.0f - h);
        const float c = a - b;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            stat[k] += (float)p[k] * c + b;
        }
    }
    extern __shared__ float sh_gl[];
    gl_reduce_float(sh_gl, stat, FM_K);
    if (threadIdx.x == 0) {
        double sum = 0.0;
        double raw = 0.0;
        double x[FM_K];
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            raw += (double)sh_gl[k * FM_BLOCK];
            x[k] = gl_clamp(
                q[k] * (double)sh_gl[k * FM_BLOCK] / (2.0 * M)
            );
            sum += x[k];
        }
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            Q_out[(long long)n * FM_K + k] = raw > 0.0 ? x[k] / sum : q[k];
        }
    }
}

// Update Q with exact likelihood statistics.
extern "C" __global__ void update_q_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *Q_out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double stat[FM_K] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        const float *x_gl = gl + ((long long)m * N + n) * 3;
        if (signbit(x_gl[0])) continue;
        const bool flat = gl_flat(x_gl);
        double h = 0.0;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
        const double d = gl_dosage(
            x_gl, h
        );
        h = gl_clamp(h);
        const double a = flat ? 2.0 : d / h;
        const double b = flat ? 2.0 : (2.0 - d) / (1.0 - h);
        const double c = a - b;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) stat[k] += p[k] * c + b;
    }
    extern __shared__ double sh_gl64[];
    gl_reduce_double(sh_gl64, stat, FM_K);
    if (threadIdx.x == 0) {
        double sum = 0.0;
        double raw = 0.0;
        double x[FM_K];
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            raw += sh_gl64[k * FM_BLOCK];
            x[k] = gl_clamp(q[k] * sh_gl64[k * FM_BLOCK] / (2.0 * M));
            sum += x[k];
        }
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            Q_out[(long long)n * FM_K + k] = raw > 0.0 ? x[k] / sum : q[k];
        }
    }
}

// Accumulate streamed likelihood Q statistics.
extern "C" __global__ void accumulate_q_likelihood(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double stat[FM_K] = {0.0};
    const double *q = Q + (long long)n * FM_K;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const double *p = P + (long long)m * FM_K;
        const float *x_gl = gl + ((long long)m * N + n) * 3;
        if (signbit(x_gl[0])) continue;
        const bool flat = gl_flat(x_gl);
        double h = 0.0;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
        const double d = gl_dosage(x_gl, h);
        h = gl_clamp(h);
        const double a = flat ? 2.0 : d / h;
        const double b = flat ? 2.0 : (2.0 - d) / (1.0 - h);
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) stat[k] += p[k] * (a - b) + b;
    }
    extern __shared__ double sh_gl64[];
    gl_reduce_double(sh_gl64, stat, FM_K);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) {
            out[(long long)n * FM_K + k] += sh_gl64[k * FM_BLOCK];
        }
    }
}

// Solve accumulated streamed likelihood Q statistics.
extern "C" __global__ void solve_q_likelihood(
        int M, int N, const double *Q, const double *stat,
        double *Q_out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    double sum = 0.0;
    double raw = 0.0;
    double x[FM_K];
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const long long z = (long long)n * FM_K + k;
        raw += stat[z];
        x[k] = gl_clamp(Q[z] * stat[z] / (2.0 * M));
        sum += x[k];
    }
    #pragma unroll
    for (int k = 0; k < FM_K; ++k) {
        const long long z = (long long)n * FM_K + k;
        Q_out[z] = raw > 0.0 ? x[k] / sum : Q[z];
    }
}

// Evaluate exact genotype-likelihood log-likelihood rows.
extern "C" __global__ void likelihood_loglike(
        const float *gl, int M, int N, const double *P,
        const double *Q, double *out) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const double *p = P + (long long)m * FM_K;
    double val = 0.0;
    for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
        const double *q = Q + (long long)n * FM_K;
        const float *x = gl + ((long long)m * N + n) * 3;
        if (signbit(x[0])) continue;
        const bool flat = gl_flat(x);
        double h = 0.0;
        #pragma unroll
        for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
        h = gl_clamp(h);
        const double u = 1.0 - h;
        const double l0 = (double)x[0];
        const double l1 = (double)x[1];
        const double l2 = (double)x[2];
        const double den = l0 * u * u + 2.0 * l1 * h * u + l2 * h * h;
        val += flat ? log((double)x[0]) : log(fmax(den, 1e-300));
    }
    extern __shared__ double sh_like[];
    sh_like[threadIdx.x] = val;
    __syncthreads();
    for (int d = FM_BLOCK / 2; d > 0; d >>= 1) {
        if (threadIdx.x < d) {
            sh_like[threadIdx.x] += sh_like[threadIdx.x + d];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[m] = sh_like[0];
}

// Count training likelihood entries from their lossless fold tags.
extern "C" __global__ void count_likelihood_samples(
        const float *gl, int M, int N, int last, double *out) {
    const int n = blockIdx.x;
    if (n >= N) return;
    double count = 0.0;
    double info = 0.0;
    for (int m = threadIdx.x; m < M; m += FM_BLOCK) {
        const float *x = gl + ((long long)m * N + n) * 3;
        if (!signbit(x[0])) {
            count += 2.0;
            info += gl_flat(x) ? 0.0 : 1.0;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        count += __shfl_down_sync(0xffffffff, count, d);
        info += __shfl_down_sync(0xffffffff, info, d);
    }
    extern __shared__ double sh_count[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = FM_BLOCK / 32;
    if (lane == 0) {
        sh_count[warp] = count;
        sh_count[warps + warp] = info;
    }
    __syncthreads();
    if (warp == 0) {
        count = lane < warps ? sh_count[lane] : 0.0;
        info = lane < warps ? sh_count[warps + lane] : 0.0;
        for (int d = 16; d > 0; d >>= 1) {
            count += __shfl_down_sync(0xffffffff, count, d);
            info += __shfl_down_sync(0xffffffff, info, d);
        }
        if (lane == 0) {

            // Negative counts mark uninformative training data
            const double prev = out[n];
            const double total = fabs(prev) + count;
            const bool supported = prev > 0.0 || info > 0.0;
            out[n] = supported ? total : (last ? 0.0 : -total);
        }
    }
}

// Count informative entries independently of the EM normalization counts.
extern "C" __global__ void count_informative_likelihood_samples(
        const float *gl, int M, int N, int last, double *out) {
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
            const bool flat = gl_flat_triplet(l0f, l1f, x[2]);
            const double *q = Q + (long long)n * FM_K;
            double h = 0.0;
            #pragma unroll
            for (int k = 0; k < FM_K; ++k) h += p[k] * q[k];
            h = gl_clamp(h);
            const double u = 1.0 - h;
            const double l0 = (double)l0f;
            const double l1 = (double)l1f;
            const double l2 = (double)x[2];
            const double den = l0 * u * u + 2.0 * l1 * h * u + l2 * h * h;
            dev -= flat ? log((double)l0f) : log(fmax(den, 1e-300));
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
        X[z] = gl_flat(x) ? 0.0f : gl_dosagef(x, p) - 2.0f * p;
    }
}

// Estimate pooled marker frequencies from likelihoods.
extern "C" __global__ void estimate_likelihood_freq(
        const float *gl, int M, int N, float *freq) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ double partial[FM_BLOCK];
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
        for (int n = threadIdx.x; n < N; n += FM_BLOCK) {
            const float *x = gl + ((long long)m * N + n) * 3;
            const bool flat = gl_flat(x);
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
        for (int d = FM_BLOCK / 2; d > 0; d >>= 1) {
            if (threadIdx.x < d) partial[threadIdx.x] += partial[threadIdx.x + d];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const double next = observed ? gl_clamp(partial[0] / (2.0 * observed)) : -1.0;
            done = !observed || fabs(next - p) <= 1e-8;
            p = next;
        }
        __syncthreads();
        if (done) break;
    }
    if (threadIdx.x == 0) freq[m] = (float)p;
}
"""


### Accumulate the device ZAL Gram system
def _zalProducts(cp, up, vp, uq, vq, j):
    n = up.shape[0]
    threads = 256
    total = up.shape[1] + uq.shape[1]
    blocks = min(256, (total + threads - 1) // threads)
    cols = n * n + n
    out = cp.empty((blocks + 1, cols), dtype=cp.float64)
    kern = _auxKernels(cp)
    kern["zal_products"](
        (blocks,),
        (threads,),
        (
            up,
            vp,
            cp.int64(up.shape[1]),
            uq,
            vq,
            cp.int64(uq.shape[1]),
            cp.int32(n),
            cp.int32(j),
            out,
        ),
    )
    res = out[-1]
    kern["sum_rows"]((1,), (32,), (out, cp.int32(blocks), cp.int32(cols), res))
    res = res.get()
    return res[: n * n].reshape(n, n), res[n * n :]


### Apply and project one bounded device multisecant correction
def _zalCorrect(cp, X, V, a, nrm=False):
    x = X.reshape(-1)
    if x.size == 0:
        return
    V = V.reshape(V.shape[0], -1)
    kern = _auxKernels(cp)
    if nrm:
        kern["zal_correct_q"](
            (X.shape[0],),
            (32,),
            (x, V, a, cp.int32(X.shape[0]), cp.int32(X.shape[1]), cp.int32(V.shape[0])),
        )
        return
    threads = 256
    blocks = min(65_535, (x.size + threads - 1) // threads)
    kern["zal_correct_p"]((blocks,), (threads,), (x, V, a, cp.int64(x.size), cp.int32(V.shape[0])))


### Form one resident ZAL proposal
def _zalExtrapolate(cp, p, q, p1, p2, q1, q2, S):
    i = S["i"]
    blocks = min(65_535, (p.size + q.size + 255) // 256)
    _auxKernels(cp)["zal_insert"](
        (blocks,),
        (256,),
        (
            p,
            p1,
            p2,
            cp.int64(p.size),
            q,
            q1,
            q2,
            cp.int64(q.size),
            S["up"][i],
            S["vp"][i],
            S["uq"][i],
            S["vq"][i],
        ),
    )
    S["i"] = (i + 1) % S["d"]
    S["n"] = min(S["n"] + 1, S["d"])

    n = S["n"]
    up = S["up"][:n].reshape(n, -1)
    vp = S["vp"][:n].reshape(n, -1)
    uq = S["uq"][:n].reshape(n, -1)
    vq = S["vq"][:n].reshape(n, -1)
    A, b = _zalProducts(cp, up, vp, uq, vq, min(i, n - 1))
    a = _zalSolve(A, b)
    if a is None:
        zalRestart(S)
        return False

    a = cp.asarray(a)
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


### Release cached CUDA allocations after one fit or failed construction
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


### Validate storage metadata before dimension-specialized kernels
def _validateStorage(G, gl=None):
    return kernels.validateStorage(G, gl, packed_only=True, label="CUDA")


### Validate caller-owned optimizer arrays before raw kernel launches
def _validateInputs(G, P, Q, q_nrm, y, gl=False, fixed=False):
    kernels.validateOptimizerState(
        G,
        P,
        Q,
        q_nrm,
        y,
        fixed=fixed,
        likelihood=gl,
        packed_only=True,
        max_components=16,
        label="CUDA",
    )


### Select the CUDA block and shared-memory layout
def _kernelConfiguration(K):
    stats = K + K * (K + 1) // 2
    n_max = max(1, (48 << 10) // (stats * 8))
    block = min(128, 1 << (n_max.bit_length() - 1))
    warp = K == 8 or K >= 10
    shared = stats * ((block // 32) if warp else block) * 8
    return (block, shared, block * 8)


### Compile the requested K-specialized RawKernels
def _compileKernels(cp, K, block, names, gl=False, opt=False):
    names = tuple(names)
    dev = cp.cuda.Device().id
    key = (id(cp), dev, K, block, bool(gl), bool(opt), defaults.LIKELIHOOD_TRUST_RADIUS)
    ts = perf_counter()
    try:
        cached = _CUDA_MODULES.get(key)
        mod = cached[1] if cached is not None and cached[0] is cp else None
        if mod is None:
            src = _CUDA_SOURCE
            if gl:
                src = _CUDA_SOURCE + _LIKELIHOOD_CUDA_SOURCE if opt else _LIKELIHOOD_CUDA_SOURCE
            src %= {
                "components": K,
                "clip_q": int(not gl),
                "block_size": block,
                "likelihood_trust_radius": defaults.LIKELIHOOD_TRUST_RADIUS,
            }

            # Reuse each K-specialized module across CV folds and optimizer phases
            mod = cp.RawModule(code=src, options=("--std=c++17",))
            _CUDA_MODULES[key] = (cp, mod)
        kern = {name: mod.get_function(name) for name in names}
    except Exception as err:
        raise ValueError(f"CuPy could not compile the fastmixture2 CUDA kernels: {err}") from err
    return kern, perf_counter() - ts


### Compile the layout-independent fusion kernels once per device
def _auxKernels(cp):
    dev = cp.cuda.Device().id
    key = (id(cp), dev)
    cached = _AUX_KERNELS.get(key)
    kern = cached[1] if cached is not None and cached[0] is cp else None
    if kern is None:
        names = (
            "zal_insert",
            "sum_rows",
            "zal_products",
            "zal_correct_p",
            "zal_correct_q",
            "qn_products",
            "qn_coefficients",
            "qn_update_p",
            "blend",
            "qn_update_q",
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


### Prepare the fusion kernels and return their compile time
def _prepareAux(cp):
    ts = perf_counter()
    _auxKernels(cp)
    return perf_counter() - ts


### Allocate one packed or likelihood SVD tile state
def _svdTiles(cp, np, G, f, K, max_bytes):
    gl = G.get("likelihoods", False)
    X = G["data"]
    M, N = X.shape[:2] if gl else (X.shape[0], G["samples"])
    width = 16 * N if gl else 4 * N
    chunk = max(1, min(defaults.SVD_CHUNK_MARKERS, max_bytes // width))
    block, _, _ = _kernelConfiguration(K)
    names = ("center_likelihood", "estimate_likelihood_freq") if gl else ("decode_centered_packed",)
    kern, _ = _compileKernels(cp, K, block, names, gl=gl)
    shape = (chunk, N, 3) if gl else (chunk, X.shape[1])
    return {
        "cp": cp,
        "np": np,
        "gl": gl,
        "G": X,
        "M": M,
        "N": N,
        "L": X.shape[1],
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
        B.set(np.ascontiguousarray(T["G"][b:e]))
        x = T["f"][:m]
        T["estimate"]((m,), (T["block"],), (B, np.int32(m), np.int32(T["N"]), x))
        x.get(out=f[b:e])
    T["f_host"] = f
    return f


### Yield sequential or selected centered SVD tiles
def _svdRows(T, s=None):
    np = T["np"]
    if T["f_host"] is None:
        raise ValueError("Likelihood frequencies must be estimated first")
    M = T["M"] if s is None else s.shape[0]
    for b in range(0, M, T["chunk"]):
        e = min(b + T["chunk"], M)
        idx = slice(b, e) if s is None else s[b:e]
        m = e - b
        B = T["B"][:m]
        f = T["f"][:m]
        B.set(np.ascontiguousarray(T["G"][idx]))
        f.set(np.ascontiguousarray(T["f_host"][idx], dtype=np.float32))
        X = T["X"][:m]
        threads = 256
        cap = 65_535 if T["gl"] else 2_147_483_647
        blocks = min(cap, (m * T["N"] + threads - 1) // threads)
        if T["gl"]:
            args = (B, np.int32(m), np.int32(T["N"]), f, X)
        else:
            args = (B, np.int32(m), np.int32(T["N"]), np.int32(T["L"]), f, X)
        T["center"]((blocks,), (threads,), args)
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
def _randomSVD(cp, np, tiles, s, K, power, rng):
    M = tiles["M"] if s is None else s.shape[0]
    W = defaults.svdWidth(M, tiles["N"], K)
    R = cp.asarray(rng.standard_normal(size=(M, W), dtype=np.float32))
    A = cp.zeros((tiles["N"], W), dtype=cp.float32)
    T = cp.empty_like(A)

    for b, e, X in _svdRows(tiles, s):
        cp.matmul(X.T, R[b:e], out=T)
        A += T
    V, _, _ = _eigSVD(cp, A)
    A.fill(0.0)
    shift = 0.0

    for _ in range(power):
        for b, e, X in _svdRows(tiles, s):
            C = R[b:e]
            cp.matmul(X, V, out=C)
            cp.matmul(X.T, C, out=T)
            A += T
        A -= shift * V
        V, S, _ = _eigSVD(cp, A)
        A.fill(0.0)
        v = float(S[-1].get())
        if v > shift:
            shift = 0.5 * (v + shift)

    for b, e, X in _svdRows(tiles, s):
        cp.matmul(X, V, out=R[b:e])
    U, S, R0 = _eigSVD(cp, R, K)
    V = V @ R0
    return cp.asnumpy(U), cp.asnumpy(S), cp.asnumpy(V)


### Project all marker tiles onto the sample basis
def _projectSVD(cp, np, tiles, S, V):
    A = cp.asarray(np.ascontiguousarray(V * (1.0 / S)))
    U = cp.empty((tiles["M"], V.shape[1]), dtype=cp.float32)
    for b, e, X in _svdRows(tiles):
        cp.matmul(X, A, out=U[b:e])
    return cp.asnumpy(U)


### Initialize P/Q with tiled CUDA SVD and CPU ALS
def initializeUnsupervised(G, K, rng, strict=True, f=None):
    import numpy as np

    from fastmixture2 import kernels, utils

    M, N, _ = _validateStorage(G)
    if kernels.isFoldMasked(G):
        raise ValueError(
            "CUDA SVD initialization is not mask-aware; initialize CV folds on the CPU"
        )
    if (
        not isinstance(K, (int, np.integer))
        or isinstance(K, (bool, np.bool_))
        or not 2 <= int(K) <= 16
    ):
        raise ValueError("--gpu currently supports K=2..16")
    if int(K) > N or int(K) - 1 > M:
        raise ValueError("Initialization matrix is rank deficient for the selected K")
    cp = _loadCupy()
    try:
        return _initializeUnsupervised(cp, np, kernels, utils, G, int(K), rng, strict, f)
    finally:
        _releaseCuda(cp)


### Run tiled CUDA SVD and CPU ALS after validation
def _initializeUnsupervised(cp, np, kernels, utils, G, K, rng, strict, f):
    M, _ = kernels.genotypeShape(G)
    gl = kernels.isLikelihood(G)
    tiles = None
    if gl:
        tiles = _svdTiles(cp, np, G, None, K, defaults.GPU_SVD_WORKSPACE_BYTES)
        if f is None:
            f = _svdFrequencies(tiles)
        else:
            f = np.ascontiguousarray(f, dtype=np.float32)
            tiles["f_host"] = f
    elif f is None:
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(G, f, empty=-1.0)
    else:
        f = np.ascontiguousarray(f, dtype=np.float32)
    utils.prepareFrequencies(f, strict)

    m = defaults.initializationMarkerCount(M)
    s = utils.initializationMarkers(M, m) if m < M else None
    if tiles is None:
        tiles = _svdTiles(cp, np, G, f, K, defaults.GPU_SVD_WORKSPACE_BYTES)
    U, S, V = _randomSVD(cp, np, tiles, s, K - 1, defaults.SVD_POWER_ITERATIONS, rng)
    if m < M:
        U1 = _projectSVD(cp, np, tiles, S, V)
        U1[s] = U
        P, Q = utils.factorSub(
            U, U1, S, V, f, s, defaults.ALS_MAX_ITERATIONS, defaults.ALS_TOLERANCE, rng, gl=gl
        )
    else:
        P, Q = utils.factorALS(
            U, S, V, f, defaults.ALS_MAX_ITERATIONS, defaults.ALS_TOLERANCE, rng, gl=gl
        )
    return P, Q


### Allocate one resident packed-genotype backend
def _residentBackend(cp, np, G, P, Q, mixed=False, fixed=False):
    M, K = P.shape
    N = Q.shape[0]
    block, stats_mem, like_mem = _kernelConfiguration(K)
    names = ["update_q_packed", "packed_loglike"]
    if not fixed:
        names.append("update_p_packed")
    if mixed:
        names.append("update_q_packed_fp32")
        if not fixed:
            names.append("update_p_packed_fp32")
    if "fold" in G:
        names.extend(("mask_packed_fold", "count_packed_samples", "deviance_fold_packed"))
    kern, t_comp = _compileKernels(cp, K, block, names)
    t_comp += _prepareAux(cp)
    ts = perf_counter()
    D = {
        "cp": cp,
        "np": np,
        "mode": "resident",
        "M": M,
        "N": N,
        "K": K,
        "L": G["data"].shape[1],
        "block": block,
        "stats_mem": stats_mem,
        "like_mem": like_mem,
        "q_map": kern["update_q_packed"],
        "p_map": kern.get("update_p_packed"),
        "q_map32": kern.get("update_q_packed_fp32"),
        "p_map32": kern.get("update_p_packed_fp32"),
        "like": kern["packed_loglike"],
        "G": cp.asarray(G["data"]),
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "V": cp.asarray(simplexBasis(K)),
        "L_row": cp.empty(M, dtype=cp.float64),
        "dims": (np.int32(M), np.int32(N), np.int32(G["data"].shape[1])),
        "t_compile": t_comp,
        "map": None if fixed else _residentMap,
        "map_q": _residentQMap,
        "likelihood": _residentLikelihood,
        "batch_q": _residentBatchQ,
    }
    if not fixed:
        D["batch_map"] = _residentBatchMap
    _prepareFold(D, G, kern)
    _maskFoldTile(D, 0, M, D["G"])
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Apply one resident packed Q map
def _residentQMap(D, p, q, q_out, mixed=False):
    q_map = D["q_map32"] if mixed else D["q_map"]
    shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
    q_map((D["N"],), (D["block"],), (D["G"], *D["dims"], p, q, D["V"], q_out), shared_mem=shared)
    _superQ(D, q_out)


### Apply one resident packed Q/P map
def _residentMap(D, p, q, p_out, q_out, mixed=False):
    _residentQMap(D, p, q, q_out, mixed)
    p_map = D["p_map32"] if mixed else D["p_map"]
    shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
    p_map((D["M"],), (D["block"],), (D["G"], *D["dims"], p, q_out, p_out), shared_mem=shared)


### Apply one packed marker-window Q map
def _residentBatchQMap(D, G, dims, p, q, q_out, mixed):
    shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
    q_map = D["q_map32"] if mixed else D["q_map"]
    q_map((D["N"],), (D["block"],), (G, *dims, p, q, D["V"], q_out), shared_mem=shared)
    _superQ(D, q_out)


### Apply one sequential packed marker-window map
def _residentBatchOnce(D, G, dims, p, q, p_out, q_out, mixed):
    shared = D["stats_mem"] // 2 if mixed else D["stats_mem"]
    p_map = D["p_map32"] if mixed else D["p_map"]
    _residentBatchQMap(D, G, dims, p, q, q_out, mixed)
    p_map((p.shape[0],), (D["block"],), (G, *dims, p, q_out, p_out), shared_mem=shared)


### Apply one packed marker-window scalar-QN update
def _residentBatchMap(D, b, e, p, q, p1, p2, q1, q2):
    m = e - b
    G = D["G"][b:e]
    dims = (D["np"].int32(m), D["np"].int32(D["N"]), D["np"].int32(D["L"]))
    p, p1, p2 = p[b:e], p1[b:e], p2[b:e]
    mixed = D["q_map32"] is not None

    # First and second sequential SQP maps
    _residentBatchOnce(D, G, dims, p, q, p1, q1, mixed)
    _residentBatchOnce(D, G, dims, p1, q1, p2, q2, mixed)

    # QN jump into the accepted window and Q matrix
    _qnPair(D["cp"], p, p, p1, p2, q, q, q1, q2)
    _superQ(D, q)


### Apply one fixed-P packed marker-window QN update
def _residentBatchQ(D, b, e, p, q, q1, q2):
    m = e - b
    G = D["G"][b:e]
    dims = (D["np"].int32(m), D["np"].int32(D["N"]), D["np"].int32(D["L"]))
    p = p[b:e]
    mixed = D["q_map32"] is not None

    # Two fixed-P SQP maps followed by one QN jump
    _residentBatchQMap(D, G, dims, p, q, q1, mixed)
    _residentBatchQMap(D, G, dims, p, q1, q2, mixed)
    _qnQ(D["cp"], q, q, q1, q2)
    _superQ(D, q)


### Evaluate one resident data likelihood
def _residentLikelihood(D, p, q):
    D["like"](
        (D["M"],), (D["block"],), (D["G"], *D["dims"], p, q, D["L_row"]), shared_mem=D["like_mem"]
    )
    return float(D["cp"].sum(D["L_row"]).get())


### Yield device tiles through one reusable buffer
def _deviceTiles(B, G, chunk):
    M = G.shape[0]
    for b in range(0, M, chunk):
        e = min(b + chunk, M)
        m = e - b
        X = B[:m]
        X.set(G[b:e])
        yield b, e, m, X


### Allocate pinned host and double-buffered device tiles when memory permits
def _prepareAsyncTiles(D):
    cp, np = D["cp"], D["np"]
    B = D["B"]
    free, total = cp.cuda.runtime.memGetInfo()
    work = _optimizerBytes(D["M"], D["N"], D["K"], D.get("gl", False), D["fixed"])
    reserve = (
        work + D.get("supervision_bytes", 0) + max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
    )
    if free < B.nbytes + reserve:

        # Fall back to the direct buffer when prefetch is unavailable
        return
    try:
        size = int(np.prod(B.shape, dtype=np.int64))
        n_bytes = size * np.dtype(D["G_host"].dtype).itemsize
        mem = (cp.cuda.alloc_pinned_memory(n_bytes), cp.cuda.alloc_pinned_memory(n_bytes))
        host = tuple(
            np.frombuffer(x, dtype=D["G_host"].dtype, count=size).reshape(B.shape) for x in mem
        )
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

        # Cache complete and final partial tiles when VRAM permits
        free, _ = cp.cuda.runtime.memGetInfo()
        space = max(0, free - reserve)
        n_tiles = min(D["M"] // D["chunk"], space // B.nbytes)
        if D["M"] % D["chunk"] and space >= D["G_host"].nbytes:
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

        # A late stream/event failure must not leave a half-async backend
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
        mem = host = None
        _releaseCuda(cp, sync=False)


### Yield pinned tiles while overlapping host copies, H2D transfers, and kernels
def _asyncDeviceTiles(D, start=0, fill_cache=False):
    from concurrent.futures import ThreadPoolExecutor

    cp, np = D["cp"], D["np"]
    G, M, chunk = D["G_host"], D["M"], D["chunk"]
    if start >= M:
        return
    bounds = range(start, M, chunk)
    cur = cp.cuda.get_current_stream()
    with ThreadPoolExecutor(max_workers=1) as pool:
        b = bounds[0]
        e = min(b + chunk, M)
        m, slot = e - b, 0
        if D["tile_copied"][slot]:
            D["copy_done"][slot].synchronize()
        np.copyto(D["B_host"][slot][:m], G[b:e])
        with D["copy_stream"]:
            if D["tile_used"][slot]:
                D["copy_stream"].wait_event(D["compute_done"][slot])
            D["B"][slot][:m].set(D["B_host"][slot][:m], stream=D["copy_stream"])
            D["copy_done"][slot].record(D["copy_stream"])
        D["tile_copied"][slot] = True

        for i in range(len(bounds)):
            if i + 1 < len(bounds):
                b1 = bounds[i + 1]
                e1 = min(b1 + chunk, M)
                m1, slot1 = e1 - b1, 1 - slot
                if D["tile_copied"][slot1]:
                    D["copy_done"][slot1].synchronize()
                fut = pool.submit(np.copyto, D["B_host"][slot1][:m1], G[b1:e1])
            cur.wait_event(D["copy_done"][slot])
            yield b, e, m, D["B"][slot][:m]
            if fill_cache and b < D.get("cache_rows", 0):
                cp.copyto(D["G_cache"][b:e], D["B"][slot][:m])
            D["compute_done"][slot].record(cur)
            D["tile_used"][slot] = True
            if i + 1 < len(bounds):
                fut.result()
                with D["copy_stream"]:
                    if D["tile_used"][slot1]:
                        D["copy_stream"].wait_event(D["compute_done"][slot1])
                    D["B"][slot1][:m1].set(D["B_host"][slot1][:m1], stream=D["copy_stream"])
                    D["copy_done"][slot1].record(D["copy_stream"])
                D["tile_copied"][slot1] = True
                b, e, m, slot = b1, e1, m1, slot1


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
):
    X = G["data"]
    M, K = P.shape
    N, L = Q.shape[0], X.shape[1]
    max_bytes = max(1, int(max_bytes)) if exact else defaults.gpuTileBytes(X.nbytes, max_bytes)
    chunk = max(1, min(M, max_bytes // L))
    H = K * (K + 1) // 2
    block, stats_mem, like_mem = _kernelConfiguration(K)
    names = ["accumulate_q_packed", "solve_q_statistics", "packed_loglike"]
    if not fixed:
        names.append("update_p_packed")
    if "fold" in G:
        names.extend(("mask_packed_fold", "count_packed_samples", "deviance_fold_packed"))
    kern, t_comp = _compileKernels(cp, K, block, names)
    t_comp += _prepareAux(cp)
    ts = perf_counter()
    if prefetch is None:
        prefetch = (M + chunk - 1) // chunk >= defaults.GPU_PREFETCH_MIN_TILES
    prefetch = bool(prefetch and G.get("mapped", False))
    D = {
        "cp": cp,
        "np": np,
        "mode": "streamed",
        "fixed": fixed,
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
        "q_solve": kern["solve_q_statistics"],
        "p_map": kern.get("update_p_packed"),
        "like": kern["packed_loglike"],
        "G_host": X,
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "V": cp.asarray(simplexBasis(K)),
        "B": cp.empty((chunk, L), dtype=cp.uint8),
        "g_q": cp.empty((N, K), dtype=cp.float64),
        "H_q": cp.empty((N, H), dtype=cp.float64),
        "L_row": cp.empty(chunk, dtype=cp.float64),
        "supervision_bytes": supervision,
        "t_compile": t_comp,
        "map": None if fixed else _streamedMap,
        "map_q": _streamedQMap,
        "likelihood": _streamedLikelihood,
    }
    _prepareFold(D, G, kern)
    if prefetch:
        _prepareAsyncTiles(D)
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Attach likelihood counts and optional CV masking
def _prepareFold(D, G, kern):
    if D.get("gl", False):
        D["informative_count"] = kern["count_informative_likelihood_samples"]
        D["informative_nrm"] = D["cp"].empty(D["N"], dtype=D["cp"].float64)
    if "fold" not in G:
        return
    gl = D.get("gl", False)
    D.update(
        fold_mask=kern["mask_likelihood_fold" if gl else "mask_packed_fold"],
        fold=int(G["fold"]),
        folds=int(G["folds"]),
        fold_seed=int(G["fold_seed"]),
        train_nrm=D["cp"].empty(D["N"], dtype=D["cp"].float64),
        cv_rows=D["cp"].empty(
            (D["M"] if D["mode"] == "resident" else D["chunk"], 2), dtype=D["cp"].float64
        ),
    )
    if gl:
        D.update(
            fold_count=kern["count_likelihood_samples"],
            fold_deviance=kern["deviance_fold_likelihood"],
        )
        return
    D.update(
        fold_count=kern["count_packed_samples"],
        fold_deviance=kern["deviance_fold_packed"],
        G_raw=G["data"],
    )


### Mask one resident or streamed genotype tile in place
def _maskFoldTile(D, b, m, B):
    mask = D.get("fold_mask")
    if mask is None:
        return
    gl = D.get("gl", False)
    threads = 256
    size = m * (D["N"] if gl else D["L"])
    blocks = min(65_535, (size + threads - 1) // threads)
    if gl:
        mask(
            (blocks,),
            (threads,),
            (
                B,
                D["np"].int32(m),
                D["np"].int32(D["N"]),
                D["np"].int64(b),
                D["np"].int32(D["fold"]),
                D["np"].int32(D["folds"]),
                D["np"].uint64(D["fold_seed"]),
            ),
        )
        return
    mask(
        (blocks,),
        (threads,),
        (
            B,
            D["np"].int32(m),
            D["np"].int32(D["N"]),
            D["np"].int32(D["L"]),
            D["np"].int64(b),
            D["np"].int32(D["fold"]),
            D["np"].int32(D["folds"]),
            D["np"].uint64(D["fold_seed"]),
        ),
    )


### Mask fresh device tiles while preserving cached masked prefixes
def _foldTiles(D, tiles):
    for b, e, m, B in tiles:
        _maskFoldTile(D, b, m, B)
        yield b, e, m, B


### Count training entries on the device
def _foldCounts(D, informative=False):
    np = D["np"]
    gl = D.get("gl", False)
    out = D["informative_nrm"] if informative else D["train_nrm"]
    count = D["informative_count"] if informative else D["fold_count"]
    out.fill(0.0)
    if D["mode"] == "resident":
        tiles = ((0, D["M"], D["M"], D["G"]),)
    else:
        tiles = _backendTiles(D, cache=True)
    for _, e, m, B in tiles:
        args = (
            (B, np.int32(m), np.int32(D["N"]), np.int32(e == D["M"]), out)
            if gl
            else (B, np.int32(m), np.int32(D["N"]), np.int32(D["L"]), out)
        )
        count((D["N"],), (D["block"],), args, shared_mem=D["like_mem"])
    return out


### Count entries for stopping normalization
def _fitNormalization(D, q_nrm, run, gl=False):
    cp, np = D["cp"], D["np"]
    if gl:
        nrm = _foldCounts(D, informative=True)
        if "fold" in D and bool(cp.any(nrm == 0.0).get()):
            raise ValueError(
                "A CV fold leaves a sample without informative training entries. Reduce --cv"
            )
        return float(cp.sum(nrm).get() / 2.0)
    if "fold_count" not in D or run.get("host_fold_nrm", False):
        return float(np.sum(q_nrm) / 2.0)
    nrm_train = _foldCounts(D)
    if bool(cp.any(nrm_train == 0.0).get()):
        raise ValueError("A CV fold leaves a sample without observed genotypes. Reduce --cv")
    return float(cp.sum(nrm_train).get() / 2.0)


### Evaluate exact held-out deviance on original device tiles
def _foldDeviance(D, p, q):
    cp, np = D["cp"], D["np"]
    gl = D.get("gl", False)
    val = cp.zeros(2, dtype=cp.float64)
    if gl:
        tiles = (
            ((0, D["M"], D["M"], D["G"]),)
            if D["mode"] == "resident"
            else _backendTiles(D, cache=True)
        )
    elif D["mode"] == "resident":
        D["G"].set(D["G_raw"])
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
def _backendTiles(D, cache=False):
    if D.get("async_tiles", False):
        rows = D.get("cache_rows", 0) if cache else 0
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


### Apply one streamed packed Q map
def _streamedQMap(D, p, q, q_out, mixed=False):
    if mixed:
        raise ValueError("Approximate CUDA SQP currently requires resident mode")
    D["g_q"].fill(0.0)
    D["H_q"].fill(0.0)

    # Q statistics span all marker tiles and are solved once
    for b, e, m, B in _backendTiles(D, cache=True):
        D["q_acc"](
            (D["N"],),
            (D["block"],),
            (
                B,
                D["np"].int32(m),
                D["np"].int32(D["N"]),
                D["np"].int32(D["L"]),
                p[b:e],
                q,
                D["g_q"],
                D["H_q"],
            ),
            shared_mem=D["stats_mem"],
        )
    block = 64
    D["q_solve"](
        ((D["N"] + block - 1) // block,),
        (block,),
        (D["np"].int32(D["N"]), q, D["V"], D["g_q"], D["H_q"], q_out),
    )
    _superQ(D, q_out)


### Apply one streamed packed Q/P map
def _streamedMap(D, p, q, p_out, q_out, mixed=False):
    _streamedQMap(D, p, q, q_out, mixed)
    for b, e, m, B in _backendTiles(D, cache=True):
        D["p_map"](
            (m,),
            (D["block"],),
            (
                B,
                D["np"].int32(m),
                D["np"].int32(D["N"]),
                D["np"].int32(D["L"]),
                p[b:e],
                q_out,
                p_out[b:e],
            ),
            shared_mem=D["stats_mem"],
        )


### Evaluate one streamed data likelihood
def _streamedLikelihood(D, p, q):
    L = D["cp"].zeros((), dtype=D["cp"].float64)
    for b, e, m, B in _backendTiles(D, cache=True):
        rows = D["L_row"][:m]
        D["like"](
            (m,),
            (D["block"],),
            (B, D["np"].int32(m), *D["dims"], p[b:e], q, rows),
            shared_mem=D["like_mem"],
        )
        L += D["cp"].sum(rows)
    return float(L.get())


### Allocate one resident likelihood backend
def _likelihoodResidentBackend(cp, np, G, P, Q, fixed=False):
    M, K = P.shape
    N = Q.shape[0]
    block, obs_mem, like_mem = _kernelConfiguration(K)
    names = [
        "update_q_likelihood",
        "count_informative_likelihood_samples",
        "likelihood_loglike",
        "observed_q_likelihood",
        "update_q_likelihood_fp32",
    ]
    if not fixed:
        names.extend(("update_p_likelihood", "observed_p_likelihood", "update_p_likelihood_fp32"))
    if "fold" in G:
        names.extend(
            ("mask_likelihood_fold", "count_likelihood_samples", "deviance_fold_likelihood")
        )
    kern, t_comp = _compileKernels(cp, K, block, names, gl=True, opt=True)
    t_comp += _prepareAux(cp)
    ts = perf_counter()
    D = {
        "cp": cp,
        "np": np,
        "mode": "resident",
        "gl": True,
        "M": M,
        "N": N,
        "K": K,
        "block": block,
        "obs_mem": obs_mem,
        "like_mem": like_mem,
        "q_mem": K * block * 8,
        "q_map": kern["update_q_likelihood"],
        "q_map32": kern["update_q_likelihood_fp32"],
        "q_observed": kern["observed_q_likelihood"],
        "like": kern["likelihood_loglike"],
        "G": cp.asarray(G["data"]),
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "V": cp.asarray(simplexBasis(K)),
        "L_row": cp.empty(M, dtype=cp.float64),
        "dims": (np.int32(M), np.int32(N)),
        "t_compile": t_comp,
        "map_q": _likelihoodResidentQMap,
        "likelihood": _residentLikelihood,
        "observed_q": _likelihoodResidentObservedQ,
        "batch_q": _likelihoodResidentBatchQ,
    }
    if not fixed:
        D.update(
            {
                "p_mem": 2 * K * block * 8,
                "p_map": kern["update_p_likelihood"],
                "p_map32": kern["update_p_likelihood_fp32"],
                "p_observed": kern["observed_p_likelihood"],
                "q_stream": cp.cuda.Stream(non_blocking=True),
                "map_ready": cp.cuda.Event(disable_timing=True),
                "q_done": cp.cuda.Event(disable_timing=True),
                "map": _likelihoodResidentMap,
                "observed": _likelihoodResidentObserved,
                "batch_map": _likelihoodResidentBatchMap,
            }
        )
    _prepareFold(D, G, kern)
    _maskFoldTile(D, 0, M, D["G"])
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Launch independent P/Q maps on concurrent streams
def _pairedMap(D, p_fn, q_fn, m, p_args, q_args, p_mem, q_mem):
    cur = D["cp"].cuda.get_current_stream()
    D["map_ready"].record(cur)
    D["q_stream"].wait_event(D["map_ready"])
    with D["q_stream"]:
        q_fn((D["N"],), (D["block"],), q_args, shared_mem=q_mem)
        D["q_done"].record(D["q_stream"])
    p_fn((m,), (D["block"],), p_args, shared_mem=p_mem)
    cur.wait_event(D["q_done"])


### Apply one resident likelihood-EM P/Q map
def _likelihoodResidentMap(D, p, q, p_out, q_out, mixed=False):
    scale = 2 if mixed else 1
    args = (D["G"], *D["dims"], p, q)
    _pairedMap(
        D,
        D["p_map32"] if mixed else D["p_map"],
        D["q_map32"] if mixed else D["q_map"],
        D["M"],
        (*args, p_out),
        (*args, q_out),
        D["p_mem"] // scale,
        D["q_mem"] // scale,
    )


### Apply one resident fixed-P likelihood Q map
def _likelihoodResidentQMap(D, p, q, q_out, mixed=False):
    fn = D["q_map32"] if mixed else D["q_map"]
    mem = D["q_mem"] // (2 if mixed else 1)
    fn((D["N"],), (D["block"],), (D["G"], *D["dims"], p, q, q_out), shared_mem=mem)


### Apply one likelihood marker-window scalar-QN update
def _likelihoodResidentBatchMap(D, b, e, p, q, p1, p2, q1, q2):
    m = e - b
    args = (D["G"][b:e], D["np"].int32(m), D["np"].int32(D["N"]))
    p_mem = D["p_mem"] // 2
    q_mem = D["q_mem"] // 2

    # First marker-window EM map
    _pairedMap(
        D,
        D["p_map32"],
        D["q_map32"],
        m,
        (*args, p[b:e], q, p1[b:e]),
        (*args, p[b:e], q, q1),
        p_mem,
        q_mem,
    )
    _superQ(D, q1)

    # Second marker-window EM map
    _pairedMap(
        D,
        D["p_map32"],
        D["q_map32"],
        m,
        (*args, p1[b:e], q1, p2[b:e]),
        (*args, p1[b:e], q1, q2),
        p_mem,
        q_mem,
    )
    _superQ(D, q2)

    # QN jump into the accepted window and Q matrix
    _qnPair(D["cp"], p[b:e], p[b:e], p1[b:e], p2[b:e], q, q, q1, q2)
    _superQ(D, q)


### Apply one fixed-P likelihood marker-window QN update
def _likelihoodResidentBatchQ(D, b, e, p, q, q1, q2):
    m = e - b
    args = (D["G"][b:e], D["np"].int32(m), D["np"].int32(D["N"]), p[b:e])

    # Two fixed-P EM maps followed by one QN jump
    D["q_map32"]((D["N"],), (D["block"],), (*args, q, q1), shared_mem=D["q_mem"] // 2)
    _superQ(D, q1)
    D["q_map32"]((D["N"],), (D["block"],), (*args, q1, q2), shared_mem=D["q_mem"] // 2)
    _superQ(D, q2)
    _qnQ(D["cp"], q, q, q1, q2)
    _superQ(D, q)


### Apply one resident observed-information map
def _likelihoodResidentObserved(D, p, q, p_out, q_out):
    args = (D["G"], *D["dims"], p, q)
    _pairedMap(
        D,
        D["p_observed"],
        D["q_observed"],
        D["M"],
        (*args, p_out),
        (*args, D["V"], q_out),
        D["obs_mem"],
        D["obs_mem"],
    )


### Apply one resident fixed-P observed-information Q map
def _likelihoodResidentObservedQ(D, p, q, q_out):
    D["q_observed"](
        (D["N"],), (D["block"],), (D["G"], *D["dims"], p, q, D["V"], q_out), shared_mem=D["obs_mem"]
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
):
    X = G["data"]
    M, K = P.shape
    N = Q.shape[0]
    max_bytes = max(1, int(max_bytes)) if exact else defaults.gpuTileBytes(X.nbytes, max_bytes)
    chunk = max(1, min(M, max_bytes // (12 * N)))
    block, obs_mem, like_mem = _kernelConfiguration(K)
    names = [
        "accumulate_q_likelihood",
        "solve_q_likelihood",
        "likelihood_loglike",
        "count_informative_likelihood_samples",
        "accumulate_q_observed_likelihood",
        "solve_q_statistics",
        "trust_q_likelihood",
    ]
    if not fixed:
        names.extend(("update_p_likelihood", "observed_p_likelihood"))
    if "fold" in G:
        names.extend(
            ("mask_likelihood_fold", "count_likelihood_samples", "deviance_fold_likelihood")
        )
    kern, t_comp = _compileKernels(cp, K, block, names, gl=True, opt=True)
    t_comp += _prepareAux(cp)
    ts = perf_counter()
    if prefetch is None:
        prefetch = (M + chunk - 1) // chunk >= defaults.GPU_PREFETCH_MIN_TILES
    prefetch = bool(prefetch and G.get("mapped", False))
    D = {
        "cp": cp,
        "np": np,
        "mode": "streamed",
        "gl": True,
        "fixed": fixed,
        "M": M,
        "N": N,
        "K": K,
        "dims": (np.int32(N),),
        "chunk": chunk,
        "block": block,
        "like_mem": like_mem,
        "q_mem": K * block * 8,
        "obs_mem": obs_mem,
        "q_obs_acc": kern["accumulate_q_observed_likelihood"],
        "q_obs_solve": kern["solve_q_statistics"],
        "q_trust": kern["trust_q_likelihood"],
        "q_acc": kern["accumulate_q_likelihood"],
        "q_solve": kern["solve_q_likelihood"],
        "like": kern["likelihood_loglike"],
        "G_host": X,
        "P": cp.asarray(P),
        "Q": cp.asarray(Q),
        "B": cp.empty((chunk, N, 3), dtype=cp.float32),
        "q_stat": cp.empty((N, K), dtype=cp.float64),
        "H_q": cp.empty((N, K * (K + 1) // 2), dtype=cp.float64),
        "V": cp.asarray(simplexBasis(K)),
        "L_row": cp.empty(chunk, dtype=cp.float64),
        "supervision_bytes": supervision,
        "t_compile": t_comp,
        "map_q": _likelihoodStreamedQMap,
        "observed_q": _likelihoodStreamedObservedQ,
        "likelihood": _streamedLikelihood,
    }
    if not fixed:
        D.update(
            {
                "p_mem": 2 * K * block * 8,
                "p_map": kern["update_p_likelihood"],
                "map": _likelihoodStreamedMap,
                "p_observed": kern["observed_p_likelihood"],
                "observed": _likelihoodStreamedObserved,
            }
        )
    _prepareFold(D, G, kern)
    if prefetch:
        _prepareAsyncTiles(D)
    cp.cuda.runtime.deviceSynchronize()
    D["t_transfer"] = perf_counter() - ts
    return D


### Accumulate and solve one streamed likelihood-EM map
def _likelihoodStreamedStep(D, p, q, q_out, p_out=None, mixed=False):
    if mixed:
        raise ValueError("Approximate likelihood EM currently requires resident mode")
    D["q_stat"].fill(0.0)
    for b, e, m, B in _backendTiles(D, cache=True):
        D["q_acc"](
            (D["N"],),
            (D["block"],),
            (B, D["np"].int32(m), D["np"].int32(D["N"]), p[b:e], q, D["q_stat"]),
            shared_mem=D["q_mem"],
        )
        if p_out is not None:
            D["p_map"](
                (m,),
                (D["block"],),
                (B, D["np"].int32(m), D["np"].int32(D["N"]), p[b:e], q, p_out[b:e]),
                shared_mem=D["p_mem"],
            )
    block = 128
    D["q_solve"](
        ((D["N"] + block - 1) // block,),
        (block,),
        (D["np"].int32(D["M"]), D["np"].int32(D["N"]), q, D["q_stat"], q_out),
    )


### Apply one streamed likelihood-EM P/Q map
def _likelihoodStreamedMap(D, p, q, p_out, q_out, mixed=False):
    _likelihoodStreamedStep(D, p, q, q_out, p_out, mixed)


### Apply one streamed fixed-P likelihood Q map
def _likelihoodStreamedQMap(D, p, q, q_out, mixed=False):
    _likelihoodStreamedStep(D, p, q, q_out, mixed=mixed)


### Accumulate and solve one streamed observed-information map
def _likelihoodStreamedObservedStep(D, p, q, q_out, p_out=None):
    D["q_stat"].fill(0.0)
    D["H_q"].fill(0.0)
    for b, e, m, B in _backendTiles(D, cache=True):
        dims = (D["np"].int32(m), D["np"].int32(D["N"]))
        D["q_obs_acc"](
            (D["N"],),
            (D["block"],),
            (B, *dims, p[b:e], q, D["q_stat"], D["H_q"]),
            shared_mem=D["obs_mem"],
        )
        if p_out is not None:
            D["p_observed"](
                (m,), (D["block"],), (B, *dims, p[b:e], q, p_out[b:e]), shared_mem=D["obs_mem"]
            )
    n = D["np"].int32(D["N"])
    grid = ((D["N"] + 127) // 128,)
    D["q_obs_solve"](grid, (128,), (n, q, D["V"], D["q_stat"], D["H_q"], q_out))
    D["q_trust"](grid, (128,), (n, q, q_out))


### Apply one streamed observed-information P/Q map
def _likelihoodStreamedObserved(D, p, q, p_out, q_out):
    _likelihoodStreamedObservedStep(D, p, q, q_out, p_out)


### Apply one streamed fixed-P observed-information Q map
def _likelihoodStreamedObservedQ(D, p, q, q_out):
    _likelihoodStreamedObservedStep(D, p, q, q_out)


### Form paired scalar-QN proposals without a host synchronization
def _qnPair(cp, p_out, p, p1, p2, q_out, q, q1, q2):
    threads = 256
    n_p = min(256, (p.size + threads - 1) // threads)
    n_q = min(256, (q.size + threads - 1) // threads)
    red = cp.empty((n_p + n_q + 1, 2), dtype=cp.float64)
    c = red[-1]
    kern = _auxKernels(cp)
    kern["qn_products"]((n_p,), (threads,), (p, p1, p2, cp.int64(p.size), red))
    kern["qn_products"]((n_q,), (threads,), (q, q1, q2, cp.int64(q.size), red[n_p:]))
    kern["qn_coefficients"]((1,), (32,), (red, cp.int32(n_p), cp.int32(n_q), c))
    blocks = min(65_535, (p_out.size + threads - 1) // threads)
    kern["qn_update_p"]((blocks,), (threads,), (p_out, p1, p2, cp.int64(p_out.size), c))
    kern["qn_update_q"](
        (q_out.shape[0],),
        (32,),
        (q_out, q1, q2, cp.int32(q_out.shape[0]), cp.int32(q_out.shape[1]), c[1:]),
    )


### Form one fixed-P scalar-QN proposal entirely on the device
def _qnQ(cp, q_out, q, q1, q2):
    threads = 256
    n = min(256, (q.size + threads - 1) // threads)
    red = cp.empty((n + 1, 2), dtype=cp.float64)
    c = red[-1]
    kern = _auxKernels(cp)
    kern["qn_products"]((n,), (threads,), (q, q1, q2, cp.int64(q.size), red))
    kern["qn_coefficients"]((1,), (32,), (red, cp.int32(n), cp.int32(0), c))
    kern["qn_update_q"](
        (q_out.shape[0],),
        (32,),
        (q_out, q1, q2, cp.int32(q_out.shape[0]), cp.int32(q_out.shape[1]), c),
    )


### Store and restore fixed supervised Q rows on the device
def _prepareSupervision(D, y):
    if y is None:
        return
    np, cp = D["np"], D["cp"]
    idx = np.flatnonzero(y)
    if idx.size:
        D["y_idx"] = cp.asarray(idx)
        D["y_val"] = cp.asarray(np.ascontiguousarray(y[idx], dtype=np.uint8))


### Restore fixed supervised Q rows after one device proposal
def _superQ(D, q):
    if "y_idx" not in D:
        return
    cp = D["cp"]
    idx, val = D["y_idx"], D["y_val"]
    threads = 256
    blocks = min(65_535, (idx.size + threads - 1) // threads)
    _auxKernels(cp)["super_q"](
        (blocks,), (threads,), (q, idx, val, cp.int64(idx.size), cp.int32(D["K"]))
    )


### Blend two device parameter proposals
def _blend(cp, out, a, b, c):
    threads = 256
    blocks = min(65_535, (out.size + threads - 1) // threads)
    _auxKernels(cp)["blend"]((blocks,), (threads,), (out, a, b, cp.int64(out.size), cp.float64(c)))


### Return the future CUDA proposal and acceleration storage
def _optimizerBytes(M, N, K, gl=False, fixed=False):
    n = N * K + (0 if fixed else M * K)

    # Two float64 proposals plus two float32 secant histories per depth
    return n * (16 if gl else 16 + 8 * defaults.ZAL_DEPTH)


### Return compact device supervision storage
def _supervisionBytes(np, y):
    return 0 if y is None else 9 * int(np.count_nonzero(y))


### Allocate optimizer state before accepting one CUDA storage plan
def _prepareOptimizer(D, y, gl, fixed):
    cp, p, q = D["cp"], D["P"], D["Q"]
    D["p1"], D["p2"] = (None, None) if fixed else (cp.empty_like(p), cp.empty_like(p))
    D["q1"], D["q2"] = cp.empty_like(q), cp.empty_like(q)
    if not gl:
        D["Z"] = zalState(p[:0] if fixed else p, q, lib=cp)
    _prepareSupervision(D, y)
    return D


### Construct streamed storage while shrinking a failed tile allocation
def _streamedRetry(cp, np, streamed, G, P, Q, run, gl, fixed, supervision, y=None):
    row = int(G["data"][0].nbytes)
    size = defaults.gpuTileBytes(G["data"].nbytes)
    while True:
        D = None
        try:
            D = streamed(
                cp, np, G, P, Q, max_bytes=size, fixed=fixed, supervision=supervision, exact=True
            )
            return _prepareOptimizer(D, y, gl, fixed)
        except cp.cuda.memory.OutOfMemoryError:
            D = None

        # Release arrays after the failed constructor returns
        _releaseCuda(cp)
        if size <= row:
            kind = "likelihood" if gl else "packed genotype"
            raise ValueError(
                f"CUDA memory is insufficient for one {kind} marker tile and optimizer state"
            )
        size = max(row, size // 2)
        logInfo(run, f"CUDA tile allocation exhausted. Retrying with {size / 2**20:,.1f} MiB")


### Select the matching resident or streamed CUDA backend
def _selectBackend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
    # Release prior fits before sizing resident storage
    cp.get_default_memory_pool().free_all_blocks()
    free, total = cp.cuda.runtime.memGetInfo()
    reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
    y_bytes = _supervisionBytes(np, y)
    params = 8 * (P.size + Q.size) + _optimizerBytes(P.shape[0], Q.shape[0], Q.shape[1], gl, fixed)
    fold = 0
    if "fold" in G:
        fold = 8 * Q.shape[0] + 16 * P.shape[0]
    nrm_bytes = 8 * Q.shape[0] if gl else 0
    need = G["data"].nbytes + params + y_bytes + fold + nrm_bytes + 8 * P.shape[0] + (64 << 20)
    res = _likelihoodResidentBackend if gl else _residentBackend
    stream = _likelihoodStreamedBackend if gl else _streamedBackend
    if need + reserve <= free:
        D = None
        try:
            if gl:
                D = res(cp, np, G, P, Q, fixed=fixed)
            else:
                n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
                mixed = not run.get("off", 0) and run.get("iter", 0) > n_tail
                D = res(cp, np, G, P, Q, mixed=mixed, fixed=fixed)
            return _prepareOptimizer(D, y, gl, fixed)
        except cp.cuda.memory.OutOfMemoryError:
            D = None

        # Release partial resident allocations before streaming
        _releaseCuda(cp)
        logInfo(run, "CUDA resident allocation exhausted. Using streamed storage")
    return _streamedRetry(cp, np, stream, G, P, Q, run, gl, fixed, y_bytes, y)


### Record one CUDA backend configuration
def _cudaInfo(cp, D, run):
    dev = cp.cuda.Device()
    prop = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = prop.get("name", "CUDA device")
    if isinstance(name, bytes):
        name = name.decode(errors="replace")
    logInfo(run, f"CUDA backend: {name} | {D['mode']} | block {D['block']:,}")
    logInfo(run, f"CUDA setup: compile {D['t_compile']:,.2f} s | transfer {D['t_transfer']:,.2f} s")
    if D["mode"] == "streamed":
        size = D["chunk"] * (D["N"] * 12 if D.get("gl", False) else D["L"])
        logInfo(run, f"CUDA tiles: {D['chunk']:,} SNPs | {size / 2**20:,.1f} MiB")
        mode = "pinned double-buffer" if D.get("async_tiles", False) else "single-buffer"
        logInfo(run, f"CUDA streaming: {mode}")
        rows = D.get("cache_rows", 0)
        if rows:
            size = D["G_cache"].nbytes / 2**30
            logInfo(run, f"CUDA tile cache: {rows:,} SNPs | {size:,.2f} GiB")


### Form and exactly score one device proposal
def _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed=False):
    # First and second SQP maps
    if fixed:
        D["map_q"](D, p, q, q1, mixed)
        D["map_q"](D, p, q1, q2, mixed)
        E = Z["up"][0]
        ok = _zalExtrapolate(cp, E, q, E, E, q1, q2, Z)
    else:
        D["map"](D, p, q, p1, q1, mixed)
        D["map"](D, p1, q1, p2, q2, mixed)
        ok = _zalExtrapolate(cp, p, q, p1, p2, q1, q2, Z)

    # ZAL extrapolation with exact scoring
    _superQ(D, q1)
    L1 = D["likelihood"](D, p if fixed else p1, q1) if ok else float("-inf")
    if ok and kernels.scoreImproves(L1, L):
        return L1, True

    # Check the base SQP map when ZAL ties
    L2 = D["likelihood"](D, p if fixed else p2, q2)
    zalRestart(Z)
    return L2, False


### Form one exact CPU EM/QN escape from a stalled quadratic map
def _cpuEmProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed=False, tol=0.0):
    from fastmixture2.functions import qQuasi, quasi

    cp, np = D["cp"], D["np"]
    try:

        # Fixed P already has an unchanged host copy.
        P0, Q0 = P if fixed else cp.asnumpy(p), cp.asnumpy(q)
        Q1, Q2 = np.empty_like(Q0), np.empty_like(Q0)
        T = np.zeros_like(Q0)
        if fixed:
            qQuasi(G, P0, Q0, T, Q1, Q2)
            if y is not None:
                kernels.superQ(Q0, y)
                kernels.superQ(Q2, y)
        else:
            P1, P2 = np.empty_like(P0), np.empty_like(P0)
            quasi(G, P0, Q0, T, P1, P2, Q1, Q2, y)
            p1.set(P0)
        q1.set(Q0)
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
    L2 = D["likelihood"](D, p if fixed else p2, q2)
    if not first or (isfinite(L2) and L2 > L1):
        return L2, False
    return L1, True


### Form and exactly score one scalar-QN likelihood proposal
def _likelihoodProposal(D, p, q, p1, p2, q1, q2, L, mixed, fixed=False, tol=0.0):
    if fixed:
        D["map_q"](D, p, q, q1, mixed)
        _superQ(D, q1)
        D["map_q"](D, p, q1, q2, mixed)
        _superQ(D, q2)
        _qnQ(D["cp"], q1, q, q1, q2)
    else:
        D["map"](D, p, q, p1, q1, mixed)
        _superQ(D, q1)
        D["map"](D, p1, q1, p2, q2, mixed)
        _superQ(D, q2)
        _qnPair(D["cp"], p1, p, p1, p2, q1, q, q1, q2)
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


### Form and exactly safeguard one observed-information proposal
def _likelihoodObservedProposal(D, p, q, p1, p2, q1, q2, L, fixed=False, tol=0.0):
    if fixed:
        D["observed_q"](D, p, q, q1)
    else:
        D["observed"](D, p, q, p1, q1)
    _superQ(D, q1)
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
    return _likelihoodProposal(D, p, q, p1, p2, q1, q2, L, False, fixed, tol)


### Warm one resident fit with shuffled marker-window QN
def _miniBatchWarm(np, D, p, q, p1, p2, q1, q2, P, Q, rng, L, run, fixed=False):
    M = D["M"]
    m0 = run.get("hybrid_min_block_markers", defaults.HYBRID_MIN_BLOCK_MARKERS)
    B = defaults.hybridBatches(M, run.get("batches", defaults.HYBRID_BATCHES), m0)
    W = run.get("hybrid_warm_iterations", defaults.hybridWarmIterations(D.get("gl", False)))
    if D["mode"] != "resident" or B <= 1 or W == 0:
        return L

    unit = "epoch" if W == 1 else "epochs"
    desc = f"CUDA mini-batch QN warm-up ({W:,} {unit})"
    quiet = run.get("quiet", False)
    kind = "likelihood" if D.get("gl", False) else "packed"
    logInfo(run, f"Warm-up: CUDA {kind} marker-window QN | {B:,} windows | {W:,} {unit}")
    if not quiet:
        print(f"{desc}.", end="", flush=True)
    order = np.arange(B)
    ts = perf_counter()
    for w in range(1, W + 1):
        lap = perf_counter()
        rng.shuffle(order)
        for z in order:
            b = int(z) * M // B
            e = (int(z) + 1) * M // B
            if fixed:
                D["batch_q"](D, b, e, p, q, q1, q2)
            else:
                D["batch_map"](D, b, e, p, q, p1, p2, q1, q2)
        logInfo(run, f"Warm epoch {w:,}: {perf_counter() - lap:,.1f} s")

    # Accept all warm epochs using one exact full-data score
    L1 = D["likelihood"](D, p, q)
    sec = perf_counter() - ts
    if not quiet:
        printTiming(f"{desc}.", sec, replace=True)
    if not np.isfinite(L1) or L1 < L:

        # Restore from host without allocating a second device checkpoint
        if not fixed:
            p.set(P)
        q.set(Q)
        logInfo(run, f"Warm-up result: rejected | checkpoint restored | {sec:,.1f} s")
        if not quiet:
            print("Warm-up rejected. Restored the initial estimate.")
        return L
    logInfo(run, f"Warm-up result: accepted | log-likelihood {L1:,.1f} | {sec:,.1f} s")
    return L1


### Run one validated fit while owning the CUDA allocation lifetime
def _cudaRun(fn, G, P, Q, q_nrm, y, run, L0, rng, fixed, gl=False):
    import numpy as np

    _validateInputs(G, P, Q, q_nrm, y, gl=gl, fixed=fixed)
    if L0 is not None and not np.isfinite(L0):
        raise ValueError("CUDA initial log-likelihood must be finite")
    cp = _loadCupy()
    try:
        return fn(cp, np, G, P, Q, q_nrm, y, run, L0, rng, fixed)
    finally:
        _releaseCuda(cp)


### Copy back, checkpoint, and report one completed CUDA fit
def _finishCuda(D, P, Q, p, q, L, n, conv, status, ts, save, last, fixed, run):
    cp = D["cp"]
    cv = _foldDeviance(D, p, q) if "fold_deviance" in D else None
    if not fixed:
        p.get(out=P)
    q.get(out=Q)
    if save is not None and n != last:
        save(P, Q, L, n)
    sec = perf_counter() - ts
    res = finishRun(run, L, n, conv, status, sec)
    pool = cp.get_default_memory_pool()
    logInfo(
        run,
        f"CUDA memory: {pool.used_bytes() / 2**20:,.1f} MiB active | "
        f"{pool.total_bytes() / 2**20:,.1f} MiB pooled",
    )
    if cv is not None:
        res.update(cv_dev=cv[0], cv_count=cv[1])
    return res


### Run likelihood EM/QN with automatic CUDA storage
def likelihoodRun(G, P, Q, q_nrm, y, run, L0=None, rng=None, fixed=False):
    return _cudaRun(_likelihoodRun, G, P, Q, q_nrm, y, run, L0, rng, fixed, gl=True)


### Run validated likelihood EM/QN on one CUDA device
def _likelihoodRun(cp, np, G, P, Q, q_nrm, y, run, L0, rng, fixed):
    D = _selectBackend(cp, np, G, P, Q, run, gl=True, fixed=fixed, y=y)
    _cudaInfo(cp, D, run)

    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    n_tail = defaults.GPU_LIKELIHOOD_EXACT_POLISH_ITERATIONS
    nrm = _fitNormalization(D, q_nrm, run, gl=True)
    p, q = D["P"], D["Q"]
    L = D["likelihood"](D, p, q) if L0 is None else float(L0)
    p1, p2, q1, q2 = D["p1"], D["p2"], D["q1"], D["q2"]
    save = run.get("save")
    last = -1
    if save is not None:
        save(P, Q, L, off)
        last = off

    if rng is None:
        rng = np.random.default_rng(0)
    if not off:
        L = _miniBatchWarm(np, D, p, q, p1, p2, q1, q2, P, Q, rng, L, run, fixed)
    ts = perf_counter()
    n_mixed = defaults.gpuLikelihoodIterations(D["K"])
    if D["mode"] != "resident" or off:
        n_mixed = 0
    n_mixed = min(n_mixed, max(0, n_it - n_tail))
    quiet = run.get("quiet", False)
    target = "fixed-P " if fixed else ""
    logInfo(run, f"Optimizer: {target}likelihood EM/QN -> observed-information trust steps")
    logInfo(run, f"Initial log-likelihood: {L:,.1f}")
    if n_mixed:
        logInfo(run, f"Precision: float32 EM statistics <= {n_mixed:,} iterations")
    if not quiet:
        print(f"Initial log-like: {L:,.1f}")
        print()
        estimate = "Q" if fixed else "Q and P"
        print(f"Estimating {estimate} from genotype likelihoods.")
    lap = perf_counter()
    conv = False
    exact = 0
    done = 0
    status = "iteration limit"
    win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
    obs = "observed_q" in D if fixed else "observed" in D
    win_n, win_L = 0, L
    mix_n, mix_L = 0, L
    for it in range(1, n_it + 1):
        done = it
        mixed = it <= n_mixed
        if mixed or not obs:
            L1, first = _likelihoodProposal(D, p, q, p1, p2, q1, q2, L, mixed, fixed, tole * nrm)
        else:
            L1, first = _likelihoodObservedProposal(D, p, q, p1, p2, q1, q2, L, fixed, tole * nrm)
        if mixed and not kernels.scoreImproves(L1, L):
            if obs:
                L1, first = _likelihoodObservedProposal(
                    D, p, q, p1, p2, q1, q2, L, fixed, tole * nrm
                )
            else:
                L1, first = _likelihoodProposal(
                    D, p, q, p1, p2, q1, q2, L, False, fixed, tole * nrm
                )
            mixed = False
            n_mixed = it - 1
        if not np.isfinite(L1) or L1 < L:
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = L1 - L
        q0 = q
        if first:
            if not fixed:
                p, p1 = p1, p
            q, q1 = q1, q0
        else:
            if not fixed:
                p, p2 = p2, p
            q, q2 = q2, q0
        L = L1
        exact = 0 if mixed else exact + 1
        if mixed:
            if mix_n == 0:
                mix_L = L - dL
            mix_n += 1
            if mix_n == win:
                if L - mix_L <= win * tole * nrm:
                    n_mixed = it
                mix_n = 0
            win_n, win_L = 0, L
        else:
            if win_n == 0:
                win_L = L - dL
            win_n += 1
            if win_n == win:
                if exact >= n_tail and L - win_L <= win * tole * nrm:

                    # Confirm a quiet window with a float64 plain EM map
                    if fixed:
                        D["map_q"](D, p, q, q1, False)
                    else:
                        D["map"](D, p, q, p1, q1, False)
                    _superQ(D, q1)
                    L1 = D["likelihood"](D, p if fixed else p1, q1)
                    if kernels.scoreImproves(L1, L) and L1 - L > tole * nrm:
                        if not fixed:
                            p, p1 = p1, p
                        q, q1 = q1, q
                        L = L1
                        logInfo(run, f"Iteration {off + it:,}: accepted final EM improvement")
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
            lap = now
        if conv:
            break

    n = off + done
    return _finishCuda(D, P, Q, p, q, L, n, conv, status, ts, save, last, fixed, run)


### Run SQP/ZAL with automatic CUDA storage
def sqpRun(G, P, Q, q_nrm, y, run, L0=None, rng=None, fixed=False):
    return _cudaRun(_sqpRun, G, P, Q, q_nrm, y, run, L0, rng, fixed)


### Run validated SQP/ZAL on one CUDA device
def _sqpRun(cp, np, G, P, Q, q_nrm, y, run, L0, rng, fixed):
    D = _selectBackend(cp, np, G, P, Q, run, fixed=fixed, y=y)
    _superQ(D, D["Q"])
    _cudaInfo(cp, D, run)

    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    n_mixed = defaults.gpuSqpIterations(D["K"])
    n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
    if D["mode"] != "resident" or off:
        n_mixed = 0
    n_mixed = min(n_mixed, max(0, n_it - n_tail))
    n_exact = n_tail if n_mixed else 1
    nrm = _fitNormalization(D, q_nrm, run)
    p, q = D["P"], D["Q"]
    L = D["likelihood"](D, p, q) if L0 is None else float(L0)
    p1, p2, q1, q2 = D["p1"], D["p2"], D["q1"], D["q2"]
    Z = D["Z"]
    save = run.get("save")
    last = -1
    if save is not None:
        save(P, Q, L, off)
        last = off

    if rng is None:
        rng = np.random.default_rng(0)

    # Use resident marker windows only below the full-map crossover
    if not off and defaults.useBatchWarm(D["M"], D["N"], fixed):
        L = _miniBatchWarm(np, D, p, q, p1, p2, q1, q2, P, Q, rng, L, run, fixed)

    quiet = run.get("quiet", False)
    mode = "Q" if fixed else "Q and P"
    logInfo(run, f"Optimizer: CUDA bounded SQP/ZAL | {mode} | depth {Z['d']:,}")
    logInfo(run, f"Initial log-likelihood: {L:,.1f}")
    if n_mixed:
        logInfo(run, f"Precision: float32 SQP statistics <= {n_mixed:,} iterations")
    if not quiet:
        print(f"Initial log-like: {L:,.1f}")
        print()
        print(f"Estimating {mode} using bounded SQP/ZAL on CUDA.")
    ts = perf_counter()
    lap = ts
    conv = False
    status = "iteration limit"
    exact = 0
    done = 0
    for it in range(1, n_it + 1):
        done = it
        mixed = it <= n_mixed
        rescued = False
        L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed)

        # Retry an unsafe mixed map using full float64 statistics
        if mixed and not kernels.scoreImproves(L1, L):
            zalRestart(Z)
            L1, first = _sqpProposal(cp, D, p, q, p1, p2, q1, q2, Z, L, False, fixed)
            mixed = False
            n_mixed = it - 1

        # Check the base SQP map before accepting a small ZAL gain
        if first and kernels.scoreImproves(L1, L) and L1 - L <= tole * nrm:
            L2 = D["likelihood"](D, p if fixed else p2, q2)
            if kernels.scoreImproves(L2, L1):
                L1, first = L2, False
                zalRestart(Z)
        if not kernels.scoreImproves(L1, L):

            # Try exact EM/QN before declaring an SQP stall
            rescued = True
            logInfo(run, f"Iteration {off + it:,}: testing exact CPU EM/QN fallback")
            L1, first = _cpuEmProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tole * nrm)
            if np.isfinite(L1) and L1 >= L:
                zalRestart(Z)
                mixed = False
                n_mixed = it - 1
                logInfo(run, f"Iteration {off + it:,}: accepted exact CPU EM/QN fallback")
        if not np.isfinite(L1) or L1 < L:
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = L1 - L

        # Rotate device buffers after accepting either candidate map
        q0 = q
        if first:
            if not fixed:
                p, p1 = p1, p
            q, q1 = q1, q0
        else:
            if not fixed:
                p, p2 = p2, p
            q, q2 = q2, q0
        L = L1
        exact = 0 if mixed else exact + 1

        # Confirm convergence with the exact EM/QN escape map.
        if not mixed and not rescued and exact >= n_exact and dL <= tole * nrm:
            L1, first = _cpuEmProposal(D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, tole * nrm)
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
                logInfo(run, f"Iteration {off + it:,}: accepted final EM/QN improvement")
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
            lap = now
        below = dL <= tole * nrm
        if mixed:

            # Confirm small gains with float64 statistics
            if below:
                n_mixed = it
                zalRestart(Z)
                logInfo(run, f"Iteration {n:,}: switching to float64 SQP statistics (small gain)")
            continue
        if below and exact >= n_exact:
            conv = True
            status = "converged"
            break

    n = off + done
    return _finishCuda(D, P, Q, p, q, L, n, conv, status, ts, save, last, fixed, run)


_BOOT_CUDA_SOURCE = r"""
#define BK %(components)d
#define GL %(likelihood)d
#if GL
#define DATA float
#else
#define DATA unsigned char
#endif

// Reduce one statistic without atomics.
__device__ double boot_sum(double x) {
    __shared__ double buf[128];
    const int t = threadIdx.x;
    buf[t] = x;
    __syncthreads();
    for (int s = 64; s; s >>= 1) {
        if (t < s) buf[t] += buf[t + s];
        __syncthreads();
    }
    x = buf[0];
    __syncthreads();
    return x;
}

// Decode one entry and retain neutral missing/flat contributions.
__device__ double boot_entry(const DATA *G, unsigned int row, int i,
        int N, int stride, double h, bool score) {
    const double u = 1.0 - h;
#if GL
    const float *g = G + ((long long)row * N + i) * 3;
    if (g[0] == g[1] && g[1] == g[2])
        return score ? log(fmax((double)g[0], 1e-300)) : 2.0 * h;
    const double a = g[0] * u * u;
    const double b = 2.0 * g[1] * h * u;
    const double c = g[2] * h * h;
    const double den = fmax(a + b + c, 1e-300);
    return score ? log(den) : (b + 2.0 * c) / den;
#else
    const int code = (G[(long long)row * stride + (i >> 2)] >> (2 * (i & 3))) & 3;
    if (code == 1) return score ? 0.0 : 2.0 * h;
    const double d = code == 0 ? 2.0 : (code == 2 ? 1.0 : 0.0);
    return score ? d * log(h) + (2.0 - d) * log(u) : d;
#endif
}

// Preserve exactly neutral likelihood triplets in EM statistics.
__device__ void boot_ratios(const DATA *G, unsigned int row, int i,
        int N, int stride, double h, double &a, double &b) {
#if GL
    const float *g = G + ((long long)row * N + i) * 3;
    if (g[0] == g[1] && g[1] == g[2]) {
        a = b = 2.0;
        return;
    }
#endif
    const double d = boot_entry(G, row, i, N, stride, h, false);
    a = d / h;
    b = (2.0 - d) / (1.0 - h);
}

// Form compact P maps or weighted row likelihoods.
extern "C" __global__ void boot_p(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride, int score) {
    for (int j = blockIdx.x; j < M; j += gridDim.x) {
        double a[BK] = {}, b[BK] = {}, L = 0.0;
        const double *pj = p + (long long)j * BK;
        for (int i = threadIdx.x; i < N; i += 128) {
            const double *qi = q + (long long)i * BK;
            double h = 0.0;
            for (int k = 0; k < BK; ++k) h += pj[k] * qi[k];
            h = fmax(1e-5, fmin(h, 1.0 - 1e-5));
            if (score) L += boot_entry(G, s[j], i, N, stride, h, true);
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
                const double z = pj[k] * x / (pj[k] * (x - y) + y);
                if (threadIdx.x == 0)
                    out[(long long)j * BK + k] = fmax(1e-5, fmin(z, 1.0 - 1e-5));
            }
        }
    }
}

// Accumulate weighted Q statistics across streamed marker tiles.
extern "C" __global__ void boot_q(const DATA *G, const unsigned int *s,
        const unsigned int *w, const double *p, const double *q, double *out,
        int M, int N, int stride) {
    for (int i = blockIdx.x; i < N; i += gridDim.x) {
        const double *qi = q + (long long)i * BK;
        double a[BK] = {};
        for (int j = threadIdx.x; j < M; j += 128) {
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

// Normalize one Q map with the resampled marker count.
extern "C" __global__ void boot_solve(const double *q, const double *t,
        double *out, int N, double den) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
            i += blockDim.x * gridDim.x) {
        double sum = 0.0;
        const long long z = (long long)i * BK;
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
        src = _BOOT_CUDA_SOURCE % {"components": K, "likelihood": int(gl)}
        _CUDA_MODULES[key] = (cp, cp.RawModule(code=src, options=("--std=c++17",)))
    mod = _CUDA_MODULES[key][1]
    D = {"cp": cp, "np": np, "M": M, "N": N, "K": K, "fixed": fixed}
    D["kern"] = {
        n: mod.get_function(n) for n in ("boot_p", "boot_q", "boot_solve", "boot_products")
    }
    _prepareAux(cp)
    D["P"] = cp.empty_like(P)
    if not fixed:
        D["P1"], D["P2"] = cp.empty_like(P), cp.empty_like(P)
    D["Q0"] = cp.asarray(Q)
    for name in ("Q", "Q1", "Q2", "T"):
        D[name] = cp.empty_like(Q)
    for name in ("avg", "var"):
        D[name] = cp.zeros_like(Q)
    D["w"] = cp.empty(M, cp.uint32)
    D["L"] = cp.empty(M, cp.float64)
    D["red"] = cp.empty((513, 2), cp.float64)
    D["stride"] = np.int32(0 if gl else G["data"].shape[1])
    _prepareSupervision(D, y)

    # Retain genotypes when they fit, otherwise gather only sampled rows
    src = G["data"]
    free = cp.cuda.runtime.memGetInfo()[0]
    cap = run.get("boot_bytes", min(256 << 20, int(free * 0.25)))
    if src.nbytes <= int(free * 0.75) and "boot_bytes" not in run:
        try:
            D["G"] = cp.asarray(src)
            D["s"] = cp.empty(M, cp.uint32)
            return D
        except cp.cuda.memory.OutOfMemoryError:
            D.pop("G", None)
            D.pop("s", None)
            cp.get_default_memory_pool().free_all_blocks()
    row = src[0].nbytes
    if cap < row:
        raise ValueError("CUDA bootstrap has insufficient memory for one genotype row")
    chunk = min(M, cap // row)
    while True:
        try:
            D["B"] = cp.empty((chunk, *src.shape[1:]), src.dtype)
            D["idx"] = cp.arange(chunk, dtype=cp.uint32)
            break
        except cp.cuda.memory.OutOfMemoryError:
            D.pop("B", None)
            D.pop("idx", None)
            cp.get_default_memory_pool().free_all_blocks()
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
    D["H"] = np.empty(D["B"].shape, src.dtype)
    D["src"], D["chunk"] = src, chunk
    return D


### Traverse unique sampled markers using bounded transfer buffers
def _bootTiles(D):
    U = len(D["u"])
    if "G" in D:
        yield 0, U, D["G"], D["s"][:U]
        return
    cp, np = D["cp"], D["np"]
    for b in range(0, U, D["chunk"]):
        e = min(U, b + D["chunk"])
        H, B = D["H"][: e - b], D["B"][: e - b]
        np.take(D["src"], D["u"][b:e], axis=0, out=H, mode="clip")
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
            out = D["L"][b:e] if score else p1[b:e]
            kern["boot_p"]((min(65535, e - b),), (128,), (*args, out, *dims, np.int32(score)))
        if not score:
            kern["boot_q"]((min(65535, N),), (128,), (*args, D["T"], *dims))
    if score:
        return float(cp.sum(D["L"][: len(D["u"])]).item())
    kern["boot_solve"](
        (min(65535, (N + 127) // 128),),
        (128,),
        (q, D["T"], q1, np.int32(N), np.float64(2 * D["M"])),
    )
    _superQ(D, q1)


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
    kern["qn_update_q"]((D["N"],), (32,), (q1, q1, q2, np.int32(D["N"]), np.int32(D["K"]), c[1:]))
    _superQ(D, q1)


### Safeguard CUDA refits with the same weighted acceptance rule as CPU
def _bootStep(D, L):
    cp, U = D["cp"], len(D["u"])
    p, q, q1, q2 = D["P"][:U], D["Q"], D["Q1"], D["Q2"]
    fixed = D["fixed"]
    p1, p2 = (None, None) if fixed else (D["P1"][:U], D["P2"][:U])
    _bootScan(D, p, q, p1, q1)
    L1 = _bootScan(D, p if fixed else p1, q1)
    if not isfinite(L1):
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
        return L1
    return L


### Run moving-block bootstrap on CUDA and release its device buffers
def bootRun(G, P, Q, y, rng, run):
    import numpy as np

    M, N = kernels.genotypeShape(G)
    _validateInputs(
        G, P, Q, np.full(N, 2.0 * M), y, gl=kernels.isLikelihood(G), fixed=run.get("fixed", False)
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
        return _bootScan(D, p, D["Q"])

    ### Apply one safeguarded device refit
    def step(L, _u, _w):
        return _bootStep(D, L)

    return bootLoop(D["M"], S, rng, run, reset, step, cp, f"CUDA ({mode})")
