# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Bounded SQP statistics and quadratic-program kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport fabs, fmax, fmin
from libc.stdint cimport uint8_t, uint64_t
from fastmixture2.packed cimport decodeCode, decodePacked, flatLikelihood, heldOut

ctypedef uint8_t u8
ctypedef float f32
ctypedef double f64

# Bound input windows and keep each worker's active Q statistics in cache.
cdef Py_ssize_t _Q_DATA_TILE_BYTES = 16 << 20
cdef Py_ssize_t _Q_STATS_TILE_BYTES = 512 << 10

# Cython requires anonymous enum constants for fixed-size stack arrays
cdef enum:
    K_MAX = 128
    QP_MAX = K_MAX + 2

# Expose the compiled stack limit for Python-side consistency checks
COMPILED_MAX_COMPONENTS = K_MAX

cdef extern from *:
    """
    #include <math.h>

    #define FM_DEFINE_Q_STATS(K)                                          \
    static inline void fm_q_statistics_##K(                               \
            const double *__restrict q, const double *__restrict p,       \
            double *__restrict grad, double *__restrict hess,             \
            double geno) {                                                \
        double prob = 0.0;                                                \
        for (int k = 0; k < K; ++k) prob += q[k] * p[k];                  \
        prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);                      \
        const double s1 = geno / prob;                                    \
        const double s0 =                                                 \
            (2.0 - geno) / (1.0 - prob);                                  \
        const double s = s1 - s0;                                         \
        const double w = s1 / prob + s0 / (1.0 - prob);                   \
    \
        /* Drop normal terms because every feasible Q step sums to zero. */\
        for (int k = 0; k < K; ++k) {                                     \
            grad[k] += s * p[k];                                          \
            for (int l = k; l < K; ++l) {                                 \
                hess[k * K + l] += w * p[k] * p[l];                       \
            }                                                             \
        }                                                                 \
    }

    #define FM_DEFINE_P_STATS(K)                                          \
    static inline void fm_p_statistics_##K(                               \
            const double *__restrict q, const double *__restrict p,       \
            double *__restrict grad, double *__restrict hess,             \
            double geno) {                                                \
        double prob = 0.0;                                                \
        for (int k = 0; k < K; ++k) prob += q[k] * p[k];                  \
        prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10);                      \
        const double s1 = geno / prob;                                    \
        const double s0 =                                                 \
            (2.0 - geno) / (1.0 - prob);                                  \
        const double s = s1 - s0;                                         \
        const double w = s1 / prob + s0 / (1.0 - prob);                   \
        for (int k = 0; k < K; ++k) {                                     \
            grad[k] += s * q[k];                                          \
            for (int l = k; l < K; ++l) {                                 \
                hess[k * K + l] += w * q[k] * q[l];                       \
            }                                                             \
        }                                                                 \
    }

    #define FM_DEFINE_Q_STATS_FP32(K)                                     \
    static inline void fm_q_statistics_fp32_##K(                          \
            const double *__restrict q, const double *__restrict p,       \
            float *__restrict grad, float *__restrict hess,               \
            float geno) {                                                 \
        float prob = 0.0f;                                                \
        for (int k = 0; k < K; ++k) {                                     \
            prob += (float)q[k] * (float)p[k];                            \
        }                                                                 \
        prob = fmaxf(fminf(prob, 1.0f - 1e-7f), 1e-7f);                   \
        const float s1 = geno / prob;                                     \
        const float s0 =                                                  \
            (2.0f - geno) / (1.0f - prob);                                \
        const float s = s1 - s0;                                          \
        const float w = s1 / prob + s0 / (1.0f - prob);                   \
    \
        /* Drop normal terms because every feasible Q step sums to zero. */\
        for (int k = 0; k < K; ++k) {                                     \
            const float pk = (float)p[k];                                 \
            grad[k] += s * pk;                                            \
            for (int l = k; l < K; ++l) {                                 \
                const float pl = (float)p[l];                             \
                hess[k * K + l] += w * pk * pl;                           \
            }                                                             \
        }                                                                 \
    }

    #define FM_DEFINE_P_STATS_FP32(K)                                     \
    static inline void fm_p_statistics_fp32_##K(                          \
            const double *__restrict q, const double *__restrict p,       \
            float *__restrict grad, float *__restrict hess,               \
            float geno) {                                                 \
        float prob = 0.0f;                                                \
        for (int k = 0; k < K; ++k) {                                     \
            prob += (float)q[k] * (float)p[k];                            \
        }                                                                 \
        prob = fmaxf(fminf(prob, 1.0f - 1e-7f), 1e-7f);                   \
        const float s1 = geno / prob;                                     \
        const float s0 =                                                  \
            (2.0f - geno) / (1.0f - prob);                                \
        const float s = s1 - s0;                                          \
        const float w = s1 / prob + s0 / (1.0f - prob);                   \
        for (int k = 0; k < K; ++k) {                                     \
            const float qk = (float)q[k];                                 \
            grad[k] += s * qk;                                            \
            for (int l = k; l < K; ++l) {                                 \
                hess[k * K + l] += w * qk * (float)q[l];                  \
            }                                                             \
        }                                                                 \
    }

    FM_DEFINE_Q_STATS(2)
    FM_DEFINE_Q_STATS(3)
    FM_DEFINE_Q_STATS(4)
    FM_DEFINE_Q_STATS(5)
    FM_DEFINE_Q_STATS(6)
    FM_DEFINE_Q_STATS(7)
    FM_DEFINE_Q_STATS(8)
    FM_DEFINE_Q_STATS(9)
    FM_DEFINE_Q_STATS(10)
    FM_DEFINE_Q_STATS(11)
    FM_DEFINE_Q_STATS(12)
    FM_DEFINE_Q_STATS(13)
    FM_DEFINE_Q_STATS(14)
    FM_DEFINE_Q_STATS(15)
    FM_DEFINE_Q_STATS(16)

    FM_DEFINE_Q_STATS_FP32(2)
    FM_DEFINE_Q_STATS_FP32(3)
    FM_DEFINE_Q_STATS_FP32(4)
    FM_DEFINE_Q_STATS_FP32(5)
    FM_DEFINE_Q_STATS_FP32(6)
    FM_DEFINE_Q_STATS_FP32(7)
    FM_DEFINE_Q_STATS_FP32(8)
    FM_DEFINE_Q_STATS_FP32(9)
    FM_DEFINE_Q_STATS_FP32(10)
    FM_DEFINE_Q_STATS_FP32(11)
    FM_DEFINE_Q_STATS_FP32(12)
    FM_DEFINE_Q_STATS_FP32(13)
    FM_DEFINE_Q_STATS_FP32(14)
    FM_DEFINE_Q_STATS_FP32(15)
    FM_DEFINE_Q_STATS_FP32(16)

    FM_DEFINE_P_STATS(2)
    FM_DEFINE_P_STATS(3)
    FM_DEFINE_P_STATS(4)
    FM_DEFINE_P_STATS(5)
    FM_DEFINE_P_STATS(6)
    FM_DEFINE_P_STATS(7)
    FM_DEFINE_P_STATS(8)
    FM_DEFINE_P_STATS(9)
    FM_DEFINE_P_STATS(10)
    FM_DEFINE_P_STATS(11)
    FM_DEFINE_P_STATS(12)
    FM_DEFINE_P_STATS(13)
    FM_DEFINE_P_STATS(14)
    FM_DEFINE_P_STATS(15)
    FM_DEFINE_P_STATS(16)
    FM_DEFINE_P_STATS_FP32(2)
    FM_DEFINE_P_STATS_FP32(3)
    FM_DEFINE_P_STATS_FP32(4)
    FM_DEFINE_P_STATS_FP32(5)
    FM_DEFINE_P_STATS_FP32(6)
    FM_DEFINE_P_STATS_FP32(7)
    FM_DEFINE_P_STATS_FP32(8)
    FM_DEFINE_P_STATS_FP32(9)
    FM_DEFINE_P_STATS_FP32(10)
    FM_DEFINE_P_STATS_FP32(11)
    FM_DEFINE_P_STATS_FP32(12)
    FM_DEFINE_P_STATS_FP32(13)
    FM_DEFINE_P_STATS_FP32(14)
    FM_DEFINE_P_STATS_FP32(15)
    FM_DEFINE_P_STATS_FP32(16)

    """
    void fm_q_statistics_2(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_3(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_4(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_5(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_6(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_7(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_8(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_9(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_10(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_11(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_12(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_13(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_14(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_15(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_16(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_q_statistics_fp32_2(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_3(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_4(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_5(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_6(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_7(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_8(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_9(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_10(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_11(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_12(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_13(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_14(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_15(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_q_statistics_fp32_16(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_2(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_3(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_4(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_5(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_6(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_7(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_8(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_9(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_10(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_11(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_12(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_13(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_14(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_15(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_16(const f64*, const f64*, f64*, f64*, f64) noexcept nogil
    void fm_p_statistics_fp32_2(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_3(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_4(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_5(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_6(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_7(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_8(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_9(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_10(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_11(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_12(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_13(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_14(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_15(const f64*, const f64*, f32*, f32*, f32) noexcept nogil
    void fm_p_statistics_fp32_16(const f64*, const f64*, f32*, f32*, f32) noexcept nogil


### Sweep one quadratic-program tableau pivot
cdef void _sweep(f64* tab, f64* tmp, int n, int piv, bint undo) noexcept nogil:
    cdef:
        int i, j
        f64 p = tab[piv * n + piv]
        f64 inv, v
    if p == 0.0:
        return
    inv = 1.0 / p
    for i in range(n):
        tmp[i] = tab[i * n + piv]
        tab[i * n + piv] = 0.0
        tab[piv * n + i] = 0.0
    tmp[piv] = 1.0 if undo else -1.0
    for i in range(n):
        v = inv * tmp[i]
        for j in range(n):
            tab[j * n + i] -= v * tmp[j]


### Solve one bounded quadratic program
cdef void _quadraticProgram(
        u8* swept, f64* dlt, f64* tab, const f64* x,
        f64* diag, f64* tmp, int n, int c
    ) noexcept nogil:
    cdef:
        int size = n + c + 1
        int i, hit, it = 0
        bint again, viol
        f64 eps = 1e-12
        f64 rank = 1e-12
        f64 tol = 1e-8
        f64 step, cand, d, lim

    for i in range(n):
        dlt[i] = 0.0
    for i in range(size):
        diag[i] = tab[i * size + i]

    # Sweep free coordinates and equality constraints
    for i in range(n):
        if diag[i] <= 0.0 or tab[i * size + i] < diag[i] * rank:
            return
        _sweep(tab, tmp, size, i, False)
        swept[i] = 1
    for i in range(n, n + c):
        if tab[i * size + i] >= 0.0:
            return
        _sweep(tab, tmp, size, i, False)

    # Walk to each bound until the active set is stationary
    while it < 1000:
        it += 1
        step = 1.0
        hit = -1
        for i in range(n):
            if swept[i]:
                d = tab[i * size + size - 1]
                lim = 1.0 - x[i] - dlt[i] if d > 0.0 else -x[i] - dlt[i]
                if fabs(d) > 1e-10:
                    cand = lim / d
                    if cand < step:
                        step = fmax(cand, 0.0)
                        hit = i
        for i in range(n):
            if swept[i]:
                d = tab[i * size + size - 1]
                dlt[i] += step * d
                tab[i * size + size - 1] = (1.0 - step) * d
                tab[(size - 1) * size + i] = tab[i * size + size - 1]

        # Bind only the blocking coordinate using a scale-relative pivot test
        if hit >= 0 and fabs(tab[hit * size + hit]) * diag[hit] > tol:
            _sweep(tab, tmp, size, hit, True)
            swept[hit] = 0
            continue

        again = False
        for i in range(n):
            d = tab[i * size + size - 1]
            viol = (d > 0.0 and x[i] + dlt[i] <= eps) or (d < 0.0 and x[i] + dlt[i] >= 1.0 - eps)
            if not swept[i] and viol:
                _sweep(tab, tmp, size, i, False)
                swept[i] = 1
                again = True
                break
        if not again:
            return


### Project one floor-shifted vector onto the bounded simplex
cdef inline void _projectSimplexShifted(
        f64* x, int* idx, int n, f64 floor
    ) noexcept nogil:
    cdef:
        int i, j, key
        bint found = False
        f64 tgt = 1.0 - n * floor
        f64 tot = 0.0
        f64 tau = 0.0
        f64 val
    for i in range(1, n):
        key = idx[i]
        val = x[key]
        j = i - 1
        while j >= 0 and x[idx[j]] < val:
            idx[j + 1] = idx[j]
            j -= 1
        idx[j + 1] = key
    for i in range(n - 1):
        tot += x[idx[i]]
        tau = (tot - tgt) / (i + 1)
        if tau >= x[idx[i + 1]]:
            found = True
            break
    if not found:
        tau = (tot + x[idx[n - 1]] - tgt) / n
    for i in range(n):
        x[i] = fmax(x[i] - tau, 0.0) + floor


### Constrain one ancestry row for the selected input model
cdef void _projectQ(f64* x, int n, bint clip_q) noexcept nogil:
    cdef:
        int[K_MAX] idx
        int i
        f64 total = 0.0
    if not clip_q:
        for i in range(n):
            x[i] -= 1e-5
            idx[i] = i
        _projectSimplexShifted(x, idx, n, 1e-5)
        return
    for i in range(n):
        x[i] = fmin(fmax(x[i], 1e-5), 1.0 - 1e-5)
        total += x[i]
    for i in range(n):
        x[i] = x[i] / total if total > 0.0 else 1.0 / n


### Assemble one simplex-constrained Q tableau
cdef void _simplexTableau(
        const f64[:, ::1] basis, f64* tab, const f64* hess,
        const f64* grad, const f64* x, int K
    ) noexcept nogil:
    cdef:
        f64[K_MAX] a
        f64[K_MAX] b
        int size = K + 2
        int i, j
        f64 ridge, norm, x_sum
    for i in range(size * size):
        tab[i] = 0.0
    for i in range(K):
        a[i] = 0.0
        for j in range(K):
            a[i] += hess[i * K + j] * basis[j, 0]
    for i in range(K):
        b[i] = 0.0
        for j in range(K):
            b[i] += basis[i, j] * a[j]
    norm = 0.0
    for i in range(K):
        norm += fabs(b[i])

    # Stabilize only the simplex normal direction
    ridge = 2.0 * (norm - 2.0 * fabs(b[0])) / K
    ridge = fmax(ridge, 0.0)
    for i in range(K):
        for j in range(K):
            tab[i * size + j] = hess[i * K + j] + ridge
    for i in range(K):
        tab[i * size + K] = 1.0
        tab[K * size + i] = 1.0
        tab[i * size + K + 1] = grad[i]
        tab[(K + 1) * size + i] = grad[i]
    x_sum = 0.0
    for i in range(K):
        x_sum += x[i]
    tab[K * size + K + 1] = 1.0 - x_sum
    tab[(K + 1) * size + K] = 1.0 - x_sum


### Assemble one box-constrained P tableau
cdef void _boxTableau(f64* tab, const f64* hess, const f64* grad, int K) noexcept nogil:
    cdef:
        int size = K + 1
        int i, j
    for i in range(size * size):
        tab[i] = 0.0
    for i in range(K):
        for j in range(K):
            tab[i * size + j] = hess[i * K + j]
        tab[i * size + K] = grad[i]
        tab[K * size + i] = grad[i]


### Solve one ancestry-proportion row
cdef void _solveQRow(
        const f64[:, ::1] Q, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, int row, int K, bint clip_q=True
    ) noexcept nogil:
    cdef:
        u8[K_MAX] swept
        f64[QP_MAX * QP_MAX] tab
        f64[QP_MAX] diag
        f64[QP_MAX] tmp
        f64[K_MAX] dlt
        int k
    _simplexTableau(basis, tab, &hess[row, 0, 0], &grad[row, 0], &Q[row, 0], K)
    _quadraticProgram(swept, dlt, tab, &Q[row, 0], diag, tmp, K, 1)
    for k in range(K):
        out[row, k] = Q[row, k] + dlt[k]
    _projectQ(&out[row, 0], K, clip_q)


### Solve one ancestral-frequency row
cdef inline void _solvePRow(
        const f64[:, ::1] P, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad, int row, int K
    ) noexcept nogil:
    cdef:
        u8[K_MAX] swept
        f64[QP_MAX * QP_MAX] tab
        f64[QP_MAX] diag
        f64[QP_MAX] tmp
        f64[K_MAX] dlt
        int k
    _boxTableau(tab, &hess[row, 0, 0], &grad[row, 0], K)
    _quadraticProgram(swept, dlt, tab, &P[row, 0], diag, tmp, K, 0)
    for k in range(K):
        out[row, k] = fmin(fmax(P[row, k] + dlt[k], 1e-5), 1.0 - 1e-5)


### Accumulate generic Q score statistics
cdef inline void _qStatisticsGeneric(
        const f64* q, const f64* p, f64* grad,
        f64* hess, int K, f64 geno
    ) noexcept nogil:
    cdef:
        int k, l
        f64 prob = 0.0
        f64 s1, s0, s, w
    for k in range(K):
        prob += q[k] * p[k]
    prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10)
    s1 = geno / prob
    s0 = (2.0 - geno) / (1.0 - prob)
    s = s1 - s0
    w = s1 / prob + s0 / (1.0 - prob)

    # Drop normal terms since feasible Q steps sum to zero
    for k in range(K):
        grad[k] += s * p[k]
        for l in range(k, K):
            hess[k * K + l] += w * p[k] * p[l]


### Accumulate generic P score statistics
cdef inline void _pStatisticsGeneric(
        const f64* q, const f64* p, f64* grad,
        f64* hess, int K, f64 geno
    ) noexcept nogil:
    cdef:
        int k, l
        f64 prob = 0.0
        f64 s1, s0, s, w
    for k in range(K):
        prob += q[k] * p[k]
    prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10)
    s1 = geno / prob
    s0 = (2.0 - geno) / (1.0 - prob)
    s = s1 - s0
    w = s1 / prob + s0 / (1.0 - prob)
    for k in range(K):
        grad[k] += s * q[k]
        for l in range(k, K):
            hess[k * K + l] += w * q[k] * q[l]


### Accumulate one genotype-likelihood observed-information block
cdef inline void _likelihoodStatistics(
        const f32* gl, const f64* p, const f64* q,
        const f64* x, f64* grad, f64* hess, int K
    ) noexcept nogil:
    cdef:
        int k, l
        f32 g0 = gl[0]
        f32 g1 = gl[1]
        f64 h = 0.0
        f64 u, l0, l1, l2, a, den, s, w
    if flatLikelihood(g0, g1, gl[2]):
        return
    for k in range(K):
        h += p[k] * q[k]
    h = fmin(fmax(h, 1e-5), 1.0 - 1e-5)
    u = 1.0 - h
    l0 = <f64>g0
    l1 = <f64>g1
    l2 = <f64>gl[2]
    a = l0 - 2.0 * l1 + l2
    den = fmax(l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300)
    s = (2.0 * (l1 - l0) + 2.0 * a * h) / den
    w = s * s - 2.0 * a / den
    for k in range(K):
        grad[k] += s * x[k]
        for l in range(k, K):
            hess[k * K + l] += w * x[k] * x[l]


### Limit one solved row to the likelihood trust radius
cdef inline void _trustRow(const f64* x, f64* out, int K, f64 r) noexcept nogil:
    cdef:
        int k
        f64 w = 0.0
        f64 a
    for k in range(K):
        w = fmax(w, fabs(out[k] - x[k]))
    a = fmin(1.0, r / fmax(w, 1e-300))
    for k in range(K):
        out[k] = x[k] + a * (out[k] - x[k])


### Limit and project one likelihood ancestry row
cdef inline void _trustSimplexRow(
        const f64* x, f64* out, int K, f64 r, f64 floor
    ) noexcept nogil:
    cdef:
        int[K_MAX] idx
        int k
        f64 w = 0.0
        f64 a
    for k in range(K):
        w = fmax(w, fabs(out[k] - x[k]))
    a = fmin(1.0, r / fmax(w, 1e-300))
    for k in range(K):
        out[k] = x[k] + a * (out[k] - x[k])
        out[k] -= floor
        idx[k] = k
    _projectSimplexShifted(out, idx, K, floor)


### Dispatch K-specialized Q score statistics
cdef inline void _qStatistics(
        const f64* q, const f64* p, f64* grad,
        f64* hess, int K, f64 geno
    ) noexcept nogil:
    if K == 5:
        fm_q_statistics_5(q, p, grad, hess, geno)
    elif K == 2:
        fm_q_statistics_2(q, p, grad, hess, geno)
    elif K == 3:
        fm_q_statistics_3(q, p, grad, hess, geno)
    elif K == 4:
        fm_q_statistics_4(q, p, grad, hess, geno)
    elif K == 6:
        fm_q_statistics_6(q, p, grad, hess, geno)
    elif K == 7:
        fm_q_statistics_7(q, p, grad, hess, geno)
    elif K == 8:
        fm_q_statistics_8(q, p, grad, hess, geno)
    elif K == 9:
        fm_q_statistics_9(q, p, grad, hess, geno)
    elif K == 10:
        fm_q_statistics_10(q, p, grad, hess, geno)
    elif K == 11:
        fm_q_statistics_11(q, p, grad, hess, geno)
    elif K == 12:
        fm_q_statistics_12(q, p, grad, hess, geno)
    elif K == 13:
        fm_q_statistics_13(q, p, grad, hess, geno)
    elif K == 14:
        fm_q_statistics_14(q, p, grad, hess, geno)
    elif K == 15:
        fm_q_statistics_15(q, p, grad, hess, geno)
    elif K == 16:
        fm_q_statistics_16(q, p, grad, hess, geno)
    else:
        _qStatisticsGeneric(q, p, grad, hess, K, geno)


### Dispatch K-specialized float32 Q statistics
cdef inline void _qStatisticsFP32(
        f32* grad, f32* hess, const f64* q,
        const f64* p, int K, f32 geno
    ) noexcept nogil:
    cdef:
        int k, l
        f32 prob = 0.0
        f32 s1, s0, s, w, pk, pl
    if K == 2:
        fm_q_statistics_fp32_2(q, p, grad, hess, geno)
        return
    elif K == 3:
        fm_q_statistics_fp32_3(q, p, grad, hess, geno)
        return
    elif K == 4:
        fm_q_statistics_fp32_4(q, p, grad, hess, geno)
        return
    elif K == 5:
        fm_q_statistics_fp32_5(q, p, grad, hess, geno)
        return
    elif K == 6:
        fm_q_statistics_fp32_6(q, p, grad, hess, geno)
        return
    elif K == 7:
        fm_q_statistics_fp32_7(q, p, grad, hess, geno)
        return
    elif K == 8:
        fm_q_statistics_fp32_8(q, p, grad, hess, geno)
        return
    elif K == 9:
        fm_q_statistics_fp32_9(q, p, grad, hess, geno)
        return
    elif K == 10:
        fm_q_statistics_fp32_10(q, p, grad, hess, geno)
        return
    elif K == 11:
        fm_q_statistics_fp32_11(q, p, grad, hess, geno)
        return
    elif K == 12:
        fm_q_statistics_fp32_12(q, p, grad, hess, geno)
        return
    elif K == 13:
        fm_q_statistics_fp32_13(q, p, grad, hess, geno)
        return
    elif K == 14:
        fm_q_statistics_fp32_14(q, p, grad, hess, geno)
        return
    elif K == 15:
        fm_q_statistics_fp32_15(q, p, grad, hess, geno)
        return
    elif K == 16:
        fm_q_statistics_fp32_16(q, p, grad, hess, geno)
        return
    for k in range(K):
        prob += <f32>q[k] * <f32>p[k]
    prob = max(min(prob, 1.0 - 1e-7), 1e-7)
    s1 = geno / prob
    s0 = (2.0 - geno) / (1.0 - prob)
    s = s1 - s0
    w = s1 / prob + s0 / (1.0 - prob)
    for k in range(K):
        pk = <f32>p[k]
        grad[k] += s * pk
        for l in range(k, K):
            pl = <f32>p[l]
            hess[k * K + l] += w * pk * pl


### Dispatch K-specialized P score statistics
cdef inline void _pStatistics(
        const f64* q, const f64* p, f64* grad,
        f64* hess, int K, f64 geno
    ) noexcept nogil:
    if K == 5:
        fm_p_statistics_5(q, p, grad, hess, geno)
    elif K == 2:
        fm_p_statistics_2(q, p, grad, hess, geno)
    elif K == 3:
        fm_p_statistics_3(q, p, grad, hess, geno)
    elif K == 4:
        fm_p_statistics_4(q, p, grad, hess, geno)
    elif K == 6:
        fm_p_statistics_6(q, p, grad, hess, geno)
    elif K == 7:
        fm_p_statistics_7(q, p, grad, hess, geno)
    elif K == 8:
        fm_p_statistics_8(q, p, grad, hess, geno)
    elif K == 9:
        fm_p_statistics_9(q, p, grad, hess, geno)
    elif K == 10:
        fm_p_statistics_10(q, p, grad, hess, geno)
    elif K == 11:
        fm_p_statistics_11(q, p, grad, hess, geno)
    elif K == 12:
        fm_p_statistics_12(q, p, grad, hess, geno)
    elif K == 13:
        fm_p_statistics_13(q, p, grad, hess, geno)
    elif K == 14:
        fm_p_statistics_14(q, p, grad, hess, geno)
    elif K == 15:
        fm_p_statistics_15(q, p, grad, hess, geno)
    elif K == 16:
        fm_p_statistics_16(q, p, grad, hess, geno)
    else:
        _pStatisticsGeneric(q, p, grad, hess, K, geno)


### Dispatch K-specialized float32 P statistics
cdef inline void _pStatisticsFP32(
        f32* grad, f32* hess, const f64* q,
        const f64* p, int K, f32 geno
    ) noexcept nogil:
    cdef:
        int k, l
        f32 prob = 0.0
        f32 s1, s0, s, w, qk
    if K == 2:
        fm_p_statistics_fp32_2(q, p, grad, hess, geno)
        return
    elif K == 3:
        fm_p_statistics_fp32_3(q, p, grad, hess, geno)
        return
    elif K == 4:
        fm_p_statistics_fp32_4(q, p, grad, hess, geno)
        return
    elif K == 5:
        fm_p_statistics_fp32_5(q, p, grad, hess, geno)
        return
    elif K == 6:
        fm_p_statistics_fp32_6(q, p, grad, hess, geno)
        return
    elif K == 7:
        fm_p_statistics_fp32_7(q, p, grad, hess, geno)
        return
    elif K == 8:
        fm_p_statistics_fp32_8(q, p, grad, hess, geno)
        return
    elif K == 9:
        fm_p_statistics_fp32_9(q, p, grad, hess, geno)
        return
    elif K == 10:
        fm_p_statistics_fp32_10(q, p, grad, hess, geno)
        return
    elif K == 11:
        fm_p_statistics_fp32_11(q, p, grad, hess, geno)
        return
    elif K == 12:
        fm_p_statistics_fp32_12(q, p, grad, hess, geno)
        return
    elif K == 13:
        fm_p_statistics_fp32_13(q, p, grad, hess, geno)
        return
    elif K == 14:
        fm_p_statistics_fp32_14(q, p, grad, hess, geno)
        return
    elif K == 15:
        fm_p_statistics_fp32_15(q, p, grad, hess, geno)
        return
    elif K == 16:
        fm_p_statistics_fp32_16(q, p, grad, hess, geno)
        return
    for k in range(K):
        prob += <f32>q[k] * <f32>p[k]
    prob = max(min(prob, 1.0 - 1e-7), 1e-7)
    s1 = geno / prob
    s0 = (2.0 - geno) / (1.0 - prob)
    s = s1 - s0
    w = s1 / prob + s0 / (1.0 - prob)
    for k in range(K):
        qk = <f32>q[k]
        grad[k] += s * qk
        for l in range(k, K):
            hess[k * K + l] += w * qk * <f32>q[l]


### Accumulate one packed marker into Q statistics
cdef inline void _accumulatePackedQMarker(
        const f64[:, ::1] Q, f64[:, :, ::1] hess,
        f64[:, ::1] grad, const u8* row, const f64* p,
        int beg, int end, int K,
        const Py_ssize_t n0, const Py_ssize_t m,
        const Py_ssize_t N, bint masked,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8 byte, geno
        int i = beg
        Py_ssize_t sample

    sample = n0 + i
    while i < end and (sample & 3):
        if not masked or not heldOut(m, sample, N, fold, folds, seed):
            geno = decodePacked(row, sample)
            if geno != 9:
                _qStatistics(
                    &Q[i, 0], p, &grad[i, 0], &hess[i, 0, 0],
                    K, <f64>geno
                )
        i += 1
        sample += 1

    while i + 4 <= end:
        byte = row[sample >> 2]

        geno = decodeCode(byte & 3)
        if geno != 9 and (
                not masked
                or not heldOut(m, sample, N, fold, folds, seed)
            ):
            _qStatistics(&Q[i, 0], p, &grad[i, 0], &hess[i, 0, 0], K, <f64>geno)

        geno = decodeCode((byte >> 2) & 3)
        if geno != 9 and (
                not masked
                or not heldOut(m, sample + 1, N, fold, folds, seed)
            ):
            _qStatistics(
                &Q[i + 1, 0], p, &grad[i + 1, 0], &hess[i + 1, 0, 0],
                K, <f64>geno
            )

        geno = decodeCode((byte >> 4) & 3)
        if geno != 9 and (
                not masked
                or not heldOut(m, sample + 2, N, fold, folds, seed)
            ):
            _qStatistics(
                &Q[i + 2, 0], p, &grad[i + 2, 0], &hess[i + 2, 0, 0],
                K, <f64>geno
            )

        geno = decodeCode((byte >> 6) & 3)
        if geno != 9 and (
                not masked
                or not heldOut(m, sample + 3, N, fold, folds, seed)
            ):
            _qStatistics(
                &Q[i + 3, 0], p, &grad[i + 3, 0], &hess[i + 3, 0, 0],
                K, <f64>geno
            )

        i += 4
        sample += 4

    while i < end:
        if not masked or not heldOut(m, sample, N, fold, folds, seed):
            geno = decodePacked(row, sample)
            if geno != 9:
                _qStatistics(
                    &Q[i, 0], p, &grad[i, 0], &hess[i, 0, 0],
                    K, <f64>geno
                )
        i += 1
        sample += 1


### Accumulate one packed marker into float32 Q statistics
cdef inline void _accumulatePackedQMarkerFP32(
        f32[:, :, ::1] hess, f32[:, ::1] grad,
        const f64[:, ::1] Q, const u8* row, const f64* p,
        int beg, int end, int K, const Py_ssize_t n0
    ) noexcept nogil:
    cdef:
        u8 byte, geno
        int i = beg
        Py_ssize_t sample

    sample = n0 + i
    while i < end and (sample & 3):
        geno = decodePacked(row, sample)
        if geno != 9:
            _qStatisticsFP32(
                &grad[i, 0], &hess[i, 0, 0], &Q[i, 0], p, K, <f32>geno
            )
        i += 1
        sample += 1

    while i + 4 <= end:
        byte = row[sample >> 2]
        geno = decodeCode(byte & 3)
        if geno != 9:
            _qStatisticsFP32(&grad[i, 0], &hess[i, 0, 0], &Q[i, 0], p, K, <f32>geno)
        geno = decodeCode((byte >> 2) & 3)
        if geno != 9:
            _qStatisticsFP32(
                &grad[i + 1, 0], &hess[i + 1, 0, 0], &Q[i + 1, 0], p, K, <f32>geno
            )
        geno = decodeCode((byte >> 4) & 3)
        if geno != 9:
            _qStatisticsFP32(
                &grad[i + 2, 0], &hess[i + 2, 0, 0], &Q[i + 2, 0], p, K, <f32>geno
            )
        geno = decodeCode((byte >> 6) & 3)
        if geno != 9:
            _qStatisticsFP32(
                &grad[i + 3, 0], &hess[i + 3, 0, 0], &Q[i + 3, 0], p, K, <f32>geno
            )
        i += 4
        sample += 4

    while i < end:
        geno = decodePacked(row, sample)
        if geno != 9:
            _qStatisticsFP32(
                &grad[i, 0], &hess[i, 0, 0], &Q[i, 0], p, K, <f32>geno
            )
        i += 1
        sample += 1


### Update Q from one decoded genotype sample shard
cpdef void updateQ(
        const u8[:, ::1] G, const f64[:, ::1] Q, f64[:, ::1] out,
        const f64[:, ::1] P, f64[:, :, ::1] hess,
        f64[:, ::1] grad, const f64[:, ::1] basis,
        const Py_ssize_t n0
    ) noexcept nogil:
    cdef:
        const u8* g
        int M = G.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l, blk, beg, end
        f64 d
    for blk in prange((<Py_ssize_t>N + 15) // 16, schedule="static"):
        beg = blk * 16
        end = min(beg + 16, N)

        # Accumulate only the upper Hessian triangle for each sample
        for i in range(beg, end):
            for k in range(K):
                grad[i, k] = 0.0
                for l in range(k, K):
                    hess[i, k, l] = 0.0
        for j in range(M):
            g = &G[j, n0]
            for i in range(beg, end):
                d = <f64>g[i]
                if d == 9.0:
                    continue
                _qStatistics(&Q[i, 0], &P[j, 0], &grad[i, 0], &hess[i, 0, 0], K, d)
        for i in range(beg, end):
            for k in range(K):
                for l in range(k):
                    hess[i, k, l] = hess[i, l, k]
            _solveQRow(Q, out, hess, grad, basis, i, K)


### Update P from one decoded genotype block
cpdef void updateP(
        const u8[:, ::1] G, const f64[:, ::1] Q, const f64[:, ::1] P,
        f64[:, ::1] out, f64[:, :, ::1] hess, f64[:, ::1] grad
    ) noexcept nogil:
    cdef:
        int M = G.shape[0]
        int N = G.shape[1]
        int K = P.shape[1]
        int i, j, k, l
        f64 d
    for j in prange(M, schedule="static"):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        for i in range(N):
            d = <f64>G[j, i]
            if d == 9.0:
                continue
            _pStatistics(&Q[i, 0], &P[j, 0], &grad[j, 0], &hess[j, 0, 0], K, d)
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)


### Update Q from exact genotype-likelihood observed information
cpdef void updateLikelihoodQ(
        const f32[:, :, ::1] G, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, f64 radius,
        Py_ssize_t samples=0, Py_ssize_t n0=0,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0
    ) noexcept nogil:
    cdef:
        int M = G.shape[0]
        int N = G.shape[1]
        int K = Q.shape[1]
        Py_ssize_t N_all = samples if samples > 0 else N
        int i, j, k, l
    for i in prange(N, schedule="static"):

        # Store one Hessian triangle, then mirror it before the solve
        for k in range(K):
            grad[i, k] = 0.0
            for l in range(k, K):
                hess[i, k, l] = 0.0
        for j in range(M):
            if fold >= 0 and heldOut(j, n0 + i, N_all, fold, folds, seed):
                continue
            _likelihoodStatistics(
                &G[j, i, 0], &P[j, 0], &Q[i, 0], &P[j, 0],
                &grad[i, 0], &hess[i, 0, 0], K
            )
        for k in range(K):
            for l in range(k):
                hess[i, k, l] = hess[i, l, k]
        _solveQRow(Q, out, hess, grad, basis, i, K, False)
        _trustSimplexRow(&Q[i, 0], &out[i, 0], K, radius, 1e-5)


### Update Q from exact likelihood information in one marker-major pass
cpdef void updateLikelihoodQStream(
        const f32[:, :, ::1] G, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, f64 radius,
        Py_ssize_t samples=0, Py_ssize_t n0=0,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0
    ) noexcept nogil:
    cdef:
        int M = G.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        Py_ssize_t N_all = samples if samples > 0 else G.shape[1]
        int i, j, k, l, beg, end, tid, n_thr, n_use
        Py_ssize_t b, e, m, m_end, m_blk, n_blk, mb, nb
    i = j = k = l = beg = end = tid = 0
    b = e = m = m_end = mb = nb = 0
    m_blk = max(1, min(512, _Q_DATA_TILE_BYTES // (8 * G.shape[1])))
    n_blk = max(16, _Q_STATS_TILE_BYTES // (8 * (K * K + K)))
    n_thr = 1
    n_use = min(N, omp.omp_get_max_threads())
    with nogil, parallel(num_threads=n_use):
        tid = omp.omp_get_thread_num()
        n_thr = omp.omp_get_num_threads()
        beg = <Py_ssize_t>N * tid // n_thr
        end = <Py_ssize_t>N * (tid + 1) // n_thr
        for i in range(beg, end):

            # Store one Hessian triangle, then mirror it before the solve
            for k in range(K):
                grad[i, k] = 0.0
                for l in range(k, K):
                    hess[i, k, l] = 0.0
        for mb in range((<Py_ssize_t>M + m_blk - 1) // m_blk):
            m = mb * m_blk
            m_end = min(m + m_blk, M)
            for nb in range((end - beg + n_blk - 1) // n_blk):
                b = beg + nb * n_blk
                e = min(b + n_blk, end)
                for j in range(m, m_end):
                    for i in range(b, e):
                        if fold >= 0 and heldOut(j, n0 + i, N_all, fold, folds, seed):
                            continue
                        _likelihoodStatistics(
                            &G[j, n0 + i, 0], &P[j, 0], &Q[i, 0], &P[j, 0],
                            &grad[i, 0], &hess[i, 0, 0], K
                        )
        for i in range(beg, end):
            for k in range(K):
                for l in range(k):
                    hess[i, k, l] = hess[i, l, k]
            _solveQRow(Q, out, hess, grad, basis, i, K, False)
            _trustSimplexRow(&Q[i, 0], &out[i, 0], K, radius, 1e-5)


### Update P from exact genotype-likelihood observed information
cpdef void updateLikelihoodP(
        const f32[:, :, ::1] G, const f64[:, ::1] Q,
        const f64[:, ::1] P, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad, f64 radius,
        Py_ssize_t m0=0, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    cdef:
        int M = G.shape[0]
        int N = G.shape[1]
        int K = P.shape[1]
        int i, j, k, l
    for j in prange(M, schedule="guided", chunksize=64):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        for i in range(N):
            if fold >= 0 and heldOut(m0 + j, i, N, fold, folds, seed):
                continue
            _likelihoodStatistics(
                &G[j, i, 0], &P[j, 0], &Q[i, 0], &Q[i, 0],
                &grad[j, 0], &hess[j, 0, 0], K
            )
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)

        # Limit curvature steps before the final box projection
        _trustRow(&P[j, 0], &out[j, 0], K, radius)
        for k in range(K):
            out[j, k] = fmin(fmax(out[j, k], 1e-5), 1.0 - 1e-5)


### Update Q from one packed sample block
cpdef void updateQPacked(
        const u8[:, ::1] B, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, const Py_ssize_t samples,
        const Py_ssize_t n0
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l
        Py_ssize_t s
        f64 d
    for i in prange(N, schedule="static"):
        for k in range(K):
            grad[i, k] = 0.0
            for l in range(k, K):
                hess[i, k, l] = 0.0
        s = n0 + i
        for j in range(M):
            d = <f64>decodePacked(&B[j, 0], s)
            if d == 9.0:
                continue
            _qStatistics(&Q[i, 0], &P[j, 0], &grad[i, 0], &hess[i, 0, 0], K, d)
        for k in range(K):
            for l in range(k):
                hess[i, k, l] = hess[i, l, k]
        _solveQRow(Q, out, hess, grad, basis, i, K)


### Update Q with marker-blocked float32 statistics
cpdef void updateQPackedFP32(
        const u8[:, ::1] B, f32[:, :, ::1] hess32,
        f32[:, ::1] grad32, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, const Py_ssize_t n0,
        const Py_ssize_t m_blk
    ) noexcept nogil:
    cdef:
        u8 geno
        int M = B.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l
        Py_ssize_t b, n_bat, beg, end, s
    n_bat = (<Py_ssize_t>M + m_blk - 1) // m_blk
    for i in prange(N, schedule="static"):
        for k in range(K):
            grad[i, k] = 0.0
            for l in range(k, K):
                hess[i, k, l] = 0.0
        s = n0 + i
        for b in range(n_bat):
            beg = b * m_blk
            end = min(beg + m_blk, M)
            for k in range(K):
                grad32[i, k] = 0.0
                for l in range(k, K):
                    hess32[i, k, l] = 0.0
            for j in range(beg, end):
                geno = decodePacked(&B[j, 0], s)
                if geno != 9:
                    _qStatisticsFP32(
                        &grad32[i, 0], &hess32[i, 0, 0],
                        &Q[i, 0], &P[j, 0], K, <f32>geno
                    )
            for k in range(K):
                grad[i, k] += <f64>grad32[i, k]
                for l in range(k, K):
                    hess[i, k, l] += <f64>hess32[i, k, l]
        for k in range(K):
            for l in range(k):
                hess[i, k, l] = hess[i, l, k]
        _solveQRow(Q, out, hess, grad, basis, i, K)


### Update Q in one marker-major packed pass
cpdef void updateQStreamPacked(
        const u8[:, ::1] B, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, const Py_ssize_t samples,
        const Py_ssize_t n0,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l, beg, end, tid, n_thr, n_use
        Py_ssize_t b, e, m, m_end, m_blk, n_blk, mb, nb
        bint masked = fold >= 0
    i = j = k = l = beg = end = tid = 0
    b = e = m = m_end = mb = nb = 0
    m_blk = max(1, min(512, _Q_DATA_TILE_BYTES // B.shape[1]))
    n_blk = max(16, _Q_STATS_TILE_BYTES // (8 * (K * K + K)))
    n_thr = 1
    n_use = min(N, omp.omp_get_max_threads())
    with nogil, parallel(num_threads=n_use):
        tid = omp.omp_get_thread_num()
        n_thr = omp.omp_get_num_threads()
        beg = <Py_ssize_t>N * tid // n_thr
        end = <Py_ssize_t>N * (tid + 1) // n_thr
        for i in range(beg, end):
            for k in range(K):
                grad[i, k] = 0.0
                for l in range(k, K):
                    hess[i, k, l] = 0.0
        for mb in range((<Py_ssize_t>M + m_blk - 1) // m_blk):
            m = mb * m_blk
            m_end = min(m + m_blk, M)
            for nb in range((end - beg + n_blk - 1) // n_blk):
                b = beg + nb * n_blk
                e = min(b + n_blk, end)
                for j in range(m, m_end):
                    _accumulatePackedQMarker(
                        Q, hess, grad, &B[j, 0], &P[j, 0],
                        b, e, K, n0, j, samples,
                        masked, fold, folds, seed
                    )
        for i in range(beg, end):
            for k in range(K):
                for l in range(k):
                    hess[i, k, l] = hess[i, l, k]
            _solveQRow(Q, out, hess, grad, basis, i, K)


### Update streamed Q with marker-blocked float32 statistics
cpdef void updateQStreamPackedFP32(
        const u8[:, ::1] B, f32[:, :, ::1] hess32,
        f32[:, ::1] grad32, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, const Py_ssize_t n0,
        const Py_ssize_t m_blk
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l, beg, end, tid, n_thr, n_use
        Py_ssize_t b, n_bat, m_beg, m_end, n, n_end, n_blk, nb
    i = j = k = l = beg = end = tid = 0
    b = m_beg = m_end = n = n_end = nb = 0
    n_blk = max(16, _Q_STATS_TILE_BYTES // (12 * (K * K + K)))
    n_thr = 1
    n_use = min(N, omp.omp_get_max_threads())
    n_bat = (<Py_ssize_t>M + m_blk - 1) // m_blk
    with nogil, parallel(num_threads=n_use):
        tid = omp.omp_get_thread_num()
        n_thr = omp.omp_get_num_threads()
        beg = <Py_ssize_t>N * tid // n_thr
        end = <Py_ssize_t>N * (tid + 1) // n_thr
        for i in range(beg, end):
            for k in range(K):
                grad[i, k] = 0.0
                for l in range(k, K):
                    hess[i, k, l] = 0.0
        for b in range(n_bat):
            m_beg = b * m_blk
            m_end = min(m_beg + m_blk, M)
            for i in range(beg, end):
                for k in range(K):
                    grad32[i, k] = 0.0
                    for l in range(k, K):
                        hess32[i, k, l] = 0.0
            for nb in range((end - beg + n_blk - 1) // n_blk):
                n = beg + nb * n_blk
                n_end = min(n + n_blk, end)
                for j in range(m_beg, m_end):
                    _accumulatePackedQMarkerFP32(
                        hess32, grad32, Q, &B[j, 0], &P[j, 0], n, n_end, K, n0
                    )
            for i in range(beg, end):
                for k in range(K):
                    grad[i, k] += <f64>grad32[i, k]
                    for l in range(k, K):
                        hess[i, k, l] += <f64>hess32[i, k, l]
        for i in range(beg, end):
            for k in range(K):
                for l in range(k):
                    hess[i, k, l] = hess[i, l, k]
            _solveQRow(Q, out, hess, grad, basis, i, K)


### Accumulate one packed P-statistics row
cdef inline void _packedPStatistics(
        const f64[:, ::1] Q, const u8* row, const f64* p,
        f64* hess, f64* grad,
        const Py_ssize_t N, const int K
    ) noexcept nogil:
    cdef:
        u8 byte, geno
        Py_ssize_t i = 0
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = decodeCode(byte & 3)
        if geno != 9:
            _pStatistics(&Q[i, 0], p, grad, hess, K, <f64>geno)
        geno = decodeCode((byte >> 2) & 3)
        if geno != 9:
            _pStatistics(&Q[i + 1, 0], p, grad, hess, K, <f64>geno)
        geno = decodeCode((byte >> 4) & 3)
        if geno != 9:
            _pStatistics(&Q[i + 2, 0], p, grad, hess, K, <f64>geno)
        geno = decodeCode(byte >> 6)
        if geno != 9:
            _pStatistics(&Q[i + 3, 0], p, grad, hess, K, <f64>geno)
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        if geno != 9:
            _pStatistics(&Q[i, 0], p, grad, hess, K, <f64>geno)
        i += 1


### Accumulate one float32 packed P-statistics row
cdef inline void _packedPStatisticsFP32(
        const f64[:, ::1] Q, const u8* row, f32* hess,
        f32* grad, const f64* p,
        const Py_ssize_t beg, const Py_ssize_t end, const int K
    ) noexcept nogil:
    cdef:
        u8 byte, geno
        Py_ssize_t i = beg
    while i < end and (i & 3):
        geno = decodePacked(row, i)
        if geno != 9:
            _pStatisticsFP32(grad, hess, &Q[i, 0], p, K, <f32>geno)
        i += 1
    while i + 4 <= end:
        byte = row[i >> 2]
        geno = decodeCode(byte & 3)
        if geno != 9:
            _pStatisticsFP32(grad, hess, &Q[i, 0], p, K, <f32>geno)
        geno = decodeCode((byte >> 2) & 3)
        if geno != 9:
            _pStatisticsFP32(grad, hess, &Q[i + 1, 0], p, K, <f32>geno)
        geno = decodeCode((byte >> 4) & 3)
        if geno != 9:
            _pStatisticsFP32(grad, hess, &Q[i + 2, 0], p, K, <f32>geno)
        geno = decodeCode(byte >> 6)
        if geno != 9:
            _pStatisticsFP32(grad, hess, &Q[i + 3, 0], p, K, <f32>geno)
        i += 4
    while i < end:
        geno = decodePacked(row, i)
        if geno != 9:
            _pStatisticsFP32(grad, hess, &Q[i, 0], p, K, <f32>geno)
        i += 1


### Accumulate one fold-masked packed P row
cdef inline void _packedPFoldStatistics(
        const f64[:, ::1] Q, const u8* row, const f64* p,
        f64* hess, f64* grad, const Py_ssize_t marker,
        const Py_ssize_t N, const int K, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8 byte, geno
        Py_ssize_t i = 0
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = decodeCode(byte & 3)
        if geno != 9 and not heldOut(marker, i, N, fold, folds, seed):
            _pStatistics(&Q[i, 0], p, grad, hess, K, <f64>geno)
        geno = decodeCode((byte >> 2) & 3)
        if geno != 9 and not heldOut(marker, i + 1, N, fold, folds, seed):
            _pStatistics(&Q[i + 1, 0], p, grad, hess, K, <f64>geno)
        geno = decodeCode((byte >> 4) & 3)
        if geno != 9 and not heldOut(marker, i + 2, N, fold, folds, seed):
            _pStatistics(&Q[i + 2, 0], p, grad, hess, K, <f64>geno)
        geno = decodeCode(byte >> 6)
        if geno != 9 and not heldOut(marker, i + 3, N, fold, folds, seed):
            _pStatistics(&Q[i + 3, 0], p, grad, hess, K, <f64>geno)
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        if geno != 9 and not heldOut(marker, i, N, fold, folds, seed):
            _pStatistics(&Q[i, 0], p, grad, hess, K, <f64>geno)
        i += 1


### Update P from packed genotypes
cpdef void updatePPacked(
        const u8[:, ::1] B, const f64[:, ::1] Q,
        const f64[:, ::1] P, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const Py_ssize_t N
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int K = P.shape[1]
        int j, k, l
    for j in prange(M, schedule="guided", chunksize=64):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        _packedPStatistics(Q, &B[j, 0], &P[j, 0], &hess[j, 0, 0], &grad[j, 0], N, K)
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)


### Update P with blocked float32 statistics
cpdef void updatePPackedFP32(
        const u8[:, ::1] B, f32[:, :, ::1] hess32,
        f32[:, ::1] grad32, const f64[:, ::1] Q,
        const f64[:, ::1] P, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const Py_ssize_t N, const Py_ssize_t n_blk
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int K = P.shape[1]
        int j, k, l
        Py_ssize_t b, n_bat, beg, end
    n_bat = (<Py_ssize_t>N + n_blk - 1) // n_blk
    for j in prange(M, schedule="guided", chunksize=64):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        for b in range(n_bat):
            beg = b * n_blk
            end = min(beg + n_blk, N)
            for k in range(K):
                grad32[j, k] = 0.0
                for l in range(k, K):
                    hess32[j, k, l] = 0.0
            _packedPStatisticsFP32(
                Q, &B[j, 0], &hess32[j, 0, 0], &grad32[j, 0],
                &P[j, 0], beg, end, K
            )

            # Merge each float32 block before roundoff can accumulate
            for k in range(K):
                grad[j, k] += <f64>grad32[j, k]
                for l in range(k, K):
                    hess[j, k, l] += <f64>hess32[j, k, l]
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)


### Update Q from fold-masked packed genotypes
cpdef void updateQPackedFold(
        const u8[:, ::1] B, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, const Py_ssize_t samples,
        const Py_ssize_t n0,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l
        Py_ssize_t s
        f64 d
    for i in prange(N, schedule="static"):
        for k in range(K):
            grad[i, k] = 0.0
            for l in range(k, K):
                hess[i, k, l] = 0.0
        s = n0 + i
        for j in range(M):
            if heldOut(j, s, samples, fold, folds, seed):
                continue
            d = <f64>decodePacked(&B[j, 0], s)
            if d == 9.0:
                continue
            _qStatistics(&Q[i, 0], &P[j, 0], &grad[i, 0], &hess[i, 0, 0], K, d)
        for k in range(K):
            for l in range(k):
                hess[i, k, l] = hess[i, l, k]
        _solveQRow(Q, out, hess, grad, basis, i, K)


### Update P from fold-masked packed genotypes
cpdef void updatePPackedFold(
        const u8[:, ::1] B, const f64[:, ::1] Q,
        const f64[:, ::1] P, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const Py_ssize_t N, const Py_ssize_t m0,
        const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int K = P.shape[1]
        int j, k, l
    for j in prange(M, schedule="static"):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        _packedPFoldStatistics(
            Q, &B[j, 0], &P[j, 0], &hess[j, 0, 0],
            &grad[j, 0], m0 + j, N, K, fold, folds, seed
        )
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)
