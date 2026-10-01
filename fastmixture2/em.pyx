# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""EM and quasi-Newton update kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport fmax, fmin
from libc.stdint cimport uint8_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free
from fastmixture2.packed cimport decodePacked, flatLikelihood, heldOut

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

# Bound genotype tiles and each worker's Q statistics
cdef Py_ssize_t _EM_DATA_TILE_BYTES = 16 << 20
cdef Py_ssize_t _EM_STATS_TILE_BYTES = 512 << 10

cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>

    static inline double fm_em_clamp(double value) {
        return fmax(1e-5, fmin(value, 1.0 - 1e-5));
    }

    static inline size_t fm_em_workspace_bytes(size_t n, size_t k) {
        size_t nk, total, p;
        if (n == 0 || k == 0 || n > SIZE_MAX / k)
            return SIZE_MAX;
        nk = n * k;
        if (nk > SIZE_MAX / sizeof(double))
            return SIZE_MAX;
        total = nk * sizeof(double);
        if (n > SIZE_MAX - total)
            return SIZE_MAX;
        total += n;
        if (k > SIZE_MAX / (2 * sizeof(double)))
            return SIZE_MAX;
        p = 2 * k * sizeof(double);
        if (p > SIZE_MAX - total)
            return SIZE_MAX;
        return total + p;
    }

    #define FM_DOT_2(p, q) ((p)[0] * (q)[0] + (p)[1] * (q)[1])
    #define FM_DOT_3(p, q) (FM_DOT_2(p, q) + (p)[2] * (q)[2])
    #define FM_DOT_4(p, q) (FM_DOT_3(p, q) + (p)[3] * (q)[3])
    #define FM_DOT_5(p, q) (FM_DOT_4(p, q) + (p)[4] * (q)[4])
    #define FM_DOT_6(p, q) (FM_DOT_5(p, q) + (p)[5] * (q)[5])
    #define FM_DOT_7(p, q) (FM_DOT_6(p, q) + (p)[6] * (q)[6])
    #define FM_DOT_8(p, q) (FM_DOT_7(p, q) + (p)[7] * (q)[7])
    #define FM_DOT_9(p, q) (FM_DOT_8(p, q) + (p)[8] * (q)[8])
    #define FM_DOT_10(p, q) (FM_DOT_9(p, q) + (p)[9] * (q)[9])
    #define FM_DOT_11(p, q) (FM_DOT_10(p, q) + (p)[10] * (q)[10])
    #define FM_DOT_12(p, q) (FM_DOT_11(p, q) + (p)[11] * (q)[11])
    #define FM_DOT_13(p, q) (FM_DOT_12(p, q) + (p)[12] * (q)[12])
    #define FM_DOT_14(p, q) (FM_DOT_13(p, q) + (p)[13] * (q)[13])
    #define FM_DOT_15(p, q) (FM_DOT_14(p, q) + (p)[14] * (q)[14])
    #define FM_DOT_16(p, q) (FM_DOT_15(p, q) + (p)[15] * (q)[15])


    static inline void fm_em_partial_generic(
            const double *__restrict p, const double *__restrict Q,
            double *__restrict t, const uint8_t *G, size_t N,
            double *__restrict pa, double *__restrict pb, uint32_t w, size_t K) {
        for (size_t i = 0; i < N; ++i) {
            const double *q = Q + i * K;
            double h = 0.0;
            for (size_t k = 0; k < K; ++k) h += p[k] * q[k];
            const double d = G[i] == 9 ? 2.0 * h : (double)G[i];
            const double a = d / h, b = (2.0 - d) / (1.0 - h);
            for (size_t k = 0; k < K; ++k) {
                pa[k] += q[k] * a;
                pb[k] += q[k] * b;
                t[i * K + k] += w * (p[k] * (a - b) + b);
            }
        }
    }

    static inline void fm_q_weight_generic(
            const double *__restrict p, const double *__restrict Q,
            double *__restrict t, const uint8_t *G, size_t N, uint32_t w, size_t K) {
        for (size_t i = 0; i < N; ++i) {
            const double *q = Q + i * K;
            double h = 0.0;
            for (size_t k = 0; k < K; ++k) h += p[k] * q[k];
            const double d = G[i] == 9 ? 2.0 * h : (double)G[i];
            const double a = d / h, b = (2.0 - d) / (1.0 - h);
            for (size_t k = 0; k < K; ++k) t[i * K + k] += w * (p[k] * (a - b) + b);
        }
    }

    static inline void fm_gl_q(
            const double *__restrict p, double *__restrict t,
            size_t K, double a, double b, uint32_t w) {
        if (w == 1) {
            for (size_t k = 0; k < K; ++k) t[k] += p[k] * (a - b) + b;
        } else {
            for (size_t k = 0; k < K; ++k) t[k] += w * (p[k] * (a - b) + b);
        }
    }


    // Match _likelihoodDosage with nonoverlapping buffers
    static inline void fm_gl_q_row(
            const float *__restrict L, const double *__restrict p,
            const double *__restrict Q, double *__restrict t,
            size_t N, size_t K, uint32_t w) {
        for (size_t i = 0; i < N; ++i) {
            if (L[3 * i] == L[3 * i + 1] && L[3 * i + 1] == L[3 * i + 2]) {
                for (size_t k = 0; k < K; ++k) t[i * K + k] += 2.0 * w;
                continue;
            }
            const double *q = Q + i * K;
            double h = 0.0;
            for (size_t k = 0; k < K; ++k) h += p[k] * q[k];
            h = fm_em_clamp(h);
            const double l0 = L[3 * i], l1 = L[3 * i + 1];
            const double l2 = L[3 * i + 2], u = 1.0 - h;
            const double w0 = l0 * u * u, w1 = 2.0 * l1 * h * u, w2 = l2 * h * h;
            const double d = (w1 + 2.0 * w2) / fmax(w0 + w1 + w2, 1e-300);
            fm_gl_q(p, t + i * K, K, d / h, (2.0 - d) / (1.0 - h), w);
        }
    }

    #define FM_DEFINE_EM_PARTIAL(K)                                                           \
    static inline void fm_em_partial_##K(                                                     \
            const double *__restrict p, const double *__restrict Q, double *__restrict q_acc, \
            const uint8_t *__restrict G, size_t N, double *__restrict p_a, double *__restrict p_b,\
            uint32_t weight) {                                                                \
        for (size_t i = 0; i < N; ++i) {                                                      \
            const double *q = Q + i * K;                                                      \
            const double h = FM_DOT_##K(p, q);                                                \
            const double d = G[i] == 9 ? 2.0 * h : (double)G[i];                              \
            const double a = d / h;                                                           \
            const double b = (2.0 - d) / (1.0 - h);                                           \
            const double c = a - b;                                                           \
            double *t = q_acc + i * K;                                                        \
            for (size_t k = 0; k < K; ++k) {                                                  \
                p_a[k] += q[k] * a;                                                           \
                p_b[k] += q[k] * b;                                                           \
                t[k] += weight * (p[k] * c + b);                                              \
            }                                                                                 \
        }                                                                                     \
    }

    FM_DEFINE_EM_PARTIAL(2)
    FM_DEFINE_EM_PARTIAL(3)
    FM_DEFINE_EM_PARTIAL(4)
    FM_DEFINE_EM_PARTIAL(5)
    FM_DEFINE_EM_PARTIAL(6)
    FM_DEFINE_EM_PARTIAL(7)
    FM_DEFINE_EM_PARTIAL(8)
    FM_DEFINE_EM_PARTIAL(9)
    FM_DEFINE_EM_PARTIAL(10)
    FM_DEFINE_EM_PARTIAL(11)
    FM_DEFINE_EM_PARTIAL(12)
    FM_DEFINE_EM_PARTIAL(13)
    FM_DEFINE_EM_PARTIAL(14)
    FM_DEFINE_EM_PARTIAL(15)
    FM_DEFINE_EM_PARTIAL(16)

    #define FM_DEFINE_EM_ROW(K)                                               \
    static inline void fm_em_row_##K(                                         \
            const double *p, const double *Q, double *p_out,                  \
            double *q_acc, const uint8_t *G, size_t N) {                      \
        double p_a[K] = {0.0};                                                \
        double p_b[K] = {0.0};                                                \
        for (size_t i = 0; i < N; ++i) {                                      \
            const double *q = Q + i * K;                                      \
            const double h = FM_DOT_##K(p, q);                                \
            const double d = G[i] == 9 ? 2.0 * h : (double)G[i];              \
            const double a = d / h;                                           \
            const double b = (2.0 - d) / (1.0 - h);                           \
            const double c = a - b;                                           \
            double *t = q_acc + i * K;                                        \
            for (size_t k = 0; k < K; ++k) {                                  \
                p_a[k] += q[k] * a;                                           \
                p_b[k] += q[k] * b;                                           \
                t[k] += p[k] * c + b;                                         \
            }                                                                 \
        }                                                                     \
        for (size_t k = 0; k < K; ++k) {                                      \
            const double denom = p[k] * (p_a[k] - p_b[k]) + p_b[k];           \
            p_out[k] = fm_em_clamp(p_a[k] * p[k] / denom);                    \
        }                                                                     \
    }                                                                         \
    static inline void fm_em_weight_##K(                                      \
            const double *p, const double *Q, double *p_out,                  \
            double *q_acc, const uint8_t *G, size_t N, uint32_t weight) {     \
        double p_a[K] = {0.0};                                                \
        double p_b[K] = {0.0};                                                \
        for (size_t i = 0; i < N; ++i) {                                      \
            const double *q = Q + i * K;                                      \
            const double h = FM_DOT_##K(p, q);                                \
            const double d = G[i] == 9 ? 2.0 * h : (double)G[i];              \
            const double a = d / h;                                           \
            const double b = (2.0 - d) / (1.0 - h);                           \
            const double c = a - b;                                           \
            double *t = q_acc + i * K;                                        \
            for (size_t k = 0; k < K; ++k) {                                  \
                p_a[k] += q[k] * a;                                           \
                p_b[k] += q[k] * b;                                           \
                t[k] += weight * (p[k] * c + b);                              \
            }                                                                 \
        }                                                                     \
        for (size_t k = 0; k < K; ++k) {                                      \
            const double denom = p[k] * (p_a[k] - p_b[k]) + p_b[k];           \
            p_out[k] = fm_em_clamp(p_a[k] * p[k] / denom);                    \
        }                                                                     \
    }

    #define FM_DEFINE_Q_ROW(K, SUFFIX, QUALIFIER)                                             \
    FM_DEFINE_Q_WEIGHT(K, SUFFIX, QUALIFIER)                                                  \
    static inline void fm_q_row_##K##SUFFIX(                                                  \
            const double *QUALIFIER p, const double *QUALIFIER Q, double *QUALIFIER q_acc,    \
            const uint8_t *G, size_t N) {                                                     \
        for (size_t i = 0; i < N; ++i) {                                                      \
            const double *q = Q + i * K;                                                      \
            const double h = FM_DOT_##K(p, q);                                                \
            const double d = G[i] == 9 ? 2.0 * h : (double)G[i];                              \
            const double a = d / h;                                                           \
            const double b = (2.0 - d) / (1.0 - h);                                           \
            const double c = a - b;                                                           \
            double *t = q_acc + i * K;                                                        \
            for (size_t k = 0; k < K; ++k) {                                                  \
                t[k] += p[k] * c + b;                                                         \
            }                                                                                 \
        }                                                                                     \
    }

    #define FM_DEFINE_Q_WEIGHT(K, SUFFIX, QUALIFIER)                                          \
    static inline void fm_q_weight_##K##SUFFIX(                                               \
            const double *QUALIFIER p, const double *QUALIFIER Q, double *QUALIFIER q_acc,    \
            const uint8_t *G, size_t N, uint32_t weight) {                                    \
        for (size_t i = 0; i < N; ++i) {                                                      \
            const double *q = Q + i * K;                                                      \
            const double h = FM_DOT_##K(p, q);                                                \
            const double d = G[i] == 9 ? 2.0 * h : (double)G[i];                              \
            const double a = d / h;                                                           \
            const double b = (2.0 - d) / (1.0 - h);                                           \
            const double c = a - b;                                                           \
            double *t = q_acc + i * K;                                                        \
            for (size_t k = 0; k < K; ++k) {                                                  \
                t[k] += weight * (p[k] * c + b);                                              \
            }                                                                                 \
        }                                                                                     \
    }

    FM_DEFINE_EM_ROW(2)
    FM_DEFINE_EM_ROW(3)
    FM_DEFINE_EM_ROW(4)
    FM_DEFINE_EM_ROW(5)
    FM_DEFINE_EM_ROW(6)
    FM_DEFINE_EM_ROW(7)
    FM_DEFINE_EM_ROW(8)
    FM_DEFINE_EM_ROW(9)
    FM_DEFINE_EM_ROW(10)
    FM_DEFINE_EM_ROW(11)
    FM_DEFINE_EM_ROW(12)
    FM_DEFINE_EM_ROW(13)
    FM_DEFINE_EM_ROW(14)
    FM_DEFINE_EM_ROW(15)
    FM_DEFINE_EM_ROW(16)
    FM_DEFINE_Q_ROW(2, , )
    FM_DEFINE_Q_ROW(3, , )
    FM_DEFINE_Q_ROW(4, , )
    FM_DEFINE_Q_ROW(5, , )
    FM_DEFINE_Q_ROW(6, , )
    FM_DEFINE_Q_ROW(7, , )
    FM_DEFINE_Q_ROW(8, , )
    FM_DEFINE_Q_ROW(9, , )
    FM_DEFINE_Q_ROW(10, , )
    FM_DEFINE_Q_ROW(11, , )
    FM_DEFINE_Q_ROW(12, , )
    FM_DEFINE_Q_ROW(13, , )
    FM_DEFINE_Q_ROW(14, , )
    FM_DEFINE_Q_ROW(15, , )
    FM_DEFINE_Q_ROW(16, , )
    FM_DEFINE_Q_WEIGHT(2, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(3, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(4, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(5, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(6, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(7, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(8, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(9, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(10, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(11, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(12, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(13, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(14, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(15, _tiled, __restrict)
    FM_DEFINE_Q_WEIGHT(16, _tiled, __restrict)
    """
    void fm_gl_q_row(const f32*, const f64*, const f64*, f64*, size_t, size_t, u32) noexcept nogil
    void fm_em_partial_generic(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32, size_t
    ) noexcept nogil
    void fm_q_weight_generic(
        const f64*, const f64*, f64*, const u8*, size_t, u32, size_t
    ) noexcept nogil
    void fm_gl_q(const f64*, f64*, size_t, f64, f64, u32) noexcept nogil
    void fm_q_weight_2_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_3_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_4_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_5_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_6_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_7_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_8_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_9_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_10_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_11_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_12_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_13_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_14_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_15_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_16_tiled(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_partial_2(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_3(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_4(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_5(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_6(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_7(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_8(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_9(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_10(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_11(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_12(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_13(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_14(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_15(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_partial_16(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32
    ) noexcept nogil
    void fm_em_row_2(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_3(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_4(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_5(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_6(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_7(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_8(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_9(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_10(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_11(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_12(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_13(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_14(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_15(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_row_16(const f64*, const f64*, f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_em_weight_2(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_3(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_4(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_5(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_6(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_7(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_8(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_9(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_10(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_11(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_12(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_13(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_14(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_15(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_em_weight_16(const f64*, const f64*, f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_row_2(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_3(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_4(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_5(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_6(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_7(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_8(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_9(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_10(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_11(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_12(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_13(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_14(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_15(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_row_16(const f64*, const f64*, f64*, const u8*, size_t) noexcept nogil
    void fm_q_weight_2(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_3(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_4(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_5(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_6(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_7(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_8(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_9(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_10(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_11(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_12(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_13(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_14(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_15(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    void fm_q_weight_16(const f64*, const f64*, f64*, const u8*, size_t, u32) noexcept nogil
    size_t fm_em_workspace_bytes(size_t, size_t) noexcept nogil

cdef const f64 PRO_MIN = 1e-5
cdef const f64 PRO_MAX = 1.0 - 1e-5
cdef const f64 ACC_MIN = 1.0
cdef const f64 ACC_MAX = 100.0
cdef const size_t EM_SCRATCH_BYTES = 1_073_741_824


### Clamp one probability into the parameter box
cdef inline f64 _clampP(f64 a) noexcept nogil:
    return fmax(PRO_MIN, fmin(a, PRO_MAX))


### Clamp one quasi-Newton acceleration factor
cdef inline f64 _clampA(f64 a) noexcept nogil:
    return fmax(ACC_MIN, fmin(a, ACC_MAX))


### Raise a native allocation error
cdef int _memoryError() except -1 nogil:
    with gil:
        raise MemoryError("Unable to allocate EM workspace")


### Bound the EM thread count by private scratch space
cdef inline int _emWorkers(
        const Py_ssize_t N, const Py_ssize_t K,
        const Py_ssize_t n
    ) except -1 nogil:
    cdef:
        size_t mem
        size_t lim
        int n_thr = omp.omp_get_max_threads()
    if N <= 0 or K <= 0:
        with gil:
            raise ValueError("EM dimensions must be positive")
    mem = fm_em_workspace_bytes(<size_t>N, <size_t>K)
    if mem == <size_t>(-1):
        _memoryError()
    lim = EM_SCRATCH_BYTES // mem

    # Keep the complete thread-private reduction below one GiB
    if lim < <size_t>n_thr:
        n_thr = <int>lim
    if n < n_thr:
        n_thr = <int>n
    if n_thr < 1:
        return 1
    return n_thr


### Accumulate a marker slice into P/Q statistics
cdef inline bint _partialEmRow(
        const u8* g, const f64* p, const f64* q, f64* t,
        f64* a, f64* b, Py_ssize_t n, Py_ssize_t K, u32 w
    ) noexcept nogil:
    if K == 2:
        fm_em_partial_2(p, q, t, g, n, a, b, w)
    elif K == 3:
        fm_em_partial_3(p, q, t, g, n, a, b, w)
    elif K == 4:
        fm_em_partial_4(p, q, t, g, n, a, b, w)
    elif K == 5:
        fm_em_partial_5(p, q, t, g, n, a, b, w)
    elif K == 6:
        fm_em_partial_6(p, q, t, g, n, a, b, w)
    elif K == 7:
        fm_em_partial_7(p, q, t, g, n, a, b, w)
    elif K == 8:
        fm_em_partial_8(p, q, t, g, n, a, b, w)
    elif K == 9:
        fm_em_partial_9(p, q, t, g, n, a, b, w)
    elif K == 10:
        fm_em_partial_10(p, q, t, g, n, a, b, w)
    elif K == 11:
        fm_em_partial_11(p, q, t, g, n, a, b, w)
    elif K == 12:
        fm_em_partial_12(p, q, t, g, n, a, b, w)
    elif K == 13:
        fm_em_partial_13(p, q, t, g, n, a, b, w)
    elif K == 14:
        fm_em_partial_14(p, q, t, g, n, a, b, w)
    elif K == 15:
        fm_em_partial_15(p, q, t, g, n, a, b, w)
    elif K == 16:
        fm_em_partial_16(p, q, t, g, n, a, b, w)
    else:
        return False
    return True


### Dispatch one K-specialized EM row
cdef inline bint _specializedEmRow(
        const u8* G, const f64* p, const f64* q,
        f64* p_out, f64* t,
        const Py_ssize_t N, const Py_ssize_t K
    ) noexcept nogil:
    if K == 2:
        fm_em_row_2(p, q, p_out, t, G, N)
    elif K == 3:
        fm_em_row_3(p, q, p_out, t, G, N)
    elif K == 4:
        fm_em_row_4(p, q, p_out, t, G, N)
    elif K == 5:
        fm_em_row_5(p, q, p_out, t, G, N)
    elif K == 6:
        fm_em_row_6(p, q, p_out, t, G, N)
    elif K == 7:
        fm_em_row_7(p, q, p_out, t, G, N)
    elif K == 8:
        fm_em_row_8(p, q, p_out, t, G, N)
    elif K == 9:
        fm_em_row_9(p, q, p_out, t, G, N)
    elif K == 10:
        fm_em_row_10(p, q, p_out, t, G, N)
    elif K == 11:
        fm_em_row_11(p, q, p_out, t, G, N)
    elif K == 12:
        fm_em_row_12(p, q, p_out, t, G, N)
    elif K == 13:
        fm_em_row_13(p, q, p_out, t, G, N)
    elif K == 14:
        fm_em_row_14(p, q, p_out, t, G, N)
    elif K == 15:
        fm_em_row_15(p, q, p_out, t, G, N)
    elif K == 16:
        fm_em_row_16(p, q, p_out, t, G, N)
    else:
        return False
    return True


### Dispatch one multiplicity-weighted K-specialized EM row
cdef inline bint _specializedEmRowW(
        const u8* G, const f64* p, const f64* q,
        f64* p_out, f64* t, const u32 w,
        const Py_ssize_t N, const Py_ssize_t K
    ) noexcept nogil:
    if K == 2:
        fm_em_weight_2(p, q, p_out, t, G, N, w)
    elif K == 3:
        fm_em_weight_3(p, q, p_out, t, G, N, w)
    elif K == 4:
        fm_em_weight_4(p, q, p_out, t, G, N, w)
    elif K == 5:
        fm_em_weight_5(p, q, p_out, t, G, N, w)
    elif K == 6:
        fm_em_weight_6(p, q, p_out, t, G, N, w)
    elif K == 7:
        fm_em_weight_7(p, q, p_out, t, G, N, w)
    elif K == 8:
        fm_em_weight_8(p, q, p_out, t, G, N, w)
    elif K == 9:
        fm_em_weight_9(p, q, p_out, t, G, N, w)
    elif K == 10:
        fm_em_weight_10(p, q, p_out, t, G, N, w)
    elif K == 11:
        fm_em_weight_11(p, q, p_out, t, G, N, w)
    elif K == 12:
        fm_em_weight_12(p, q, p_out, t, G, N, w)
    elif K == 13:
        fm_em_weight_13(p, q, p_out, t, G, N, w)
    elif K == 14:
        fm_em_weight_14(p, q, p_out, t, G, N, w)
    elif K == 15:
        fm_em_weight_15(p, q, p_out, t, G, N, w)
    elif K == 16:
        fm_em_weight_16(p, q, p_out, t, G, N, w)
    else:
        return False
    return True


### Dispatch one K-specialized fixed-P Q row
cdef inline bint _specializedQRow(
        const u8* G, const f64* p, const f64* q,
        f64* t, const Py_ssize_t N, const Py_ssize_t K
    ) noexcept nogil:
    if K == 2:
        fm_q_row_2(p, q, t, G, N)
    elif K == 3:
        fm_q_row_3(p, q, t, G, N)
    elif K == 4:
        fm_q_row_4(p, q, t, G, N)
    elif K == 5:
        fm_q_row_5(p, q, t, G, N)
    elif K == 6:
        fm_q_row_6(p, q, t, G, N)
    elif K == 7:
        fm_q_row_7(p, q, t, G, N)
    elif K == 8:
        fm_q_row_8(p, q, t, G, N)
    elif K == 9:
        fm_q_row_9(p, q, t, G, N)
    elif K == 10:
        fm_q_row_10(p, q, t, G, N)
    elif K == 11:
        fm_q_row_11(p, q, t, G, N)
    elif K == 12:
        fm_q_row_12(p, q, t, G, N)
    elif K == 13:
        fm_q_row_13(p, q, t, G, N)
    elif K == 14:
        fm_q_row_14(p, q, t, G, N)
    elif K == 15:
        fm_q_row_15(p, q, t, G, N)
    elif K == 16:
        fm_q_row_16(p, q, t, G, N)
    else:
        return False
    return True


### Dispatch one multiplicity-weighted K-specialized fixed-P Q row
cdef inline bint _specializedQRowW(
        const u8* G, const f64* p, const f64* q,
        f64* t, const u32 w, const Py_ssize_t N, const Py_ssize_t K
    ) noexcept nogil:
    if K == 2:
        fm_q_weight_2(p, q, t, G, N, w)
    elif K == 3:
        fm_q_weight_3(p, q, t, G, N, w)
    elif K == 4:
        fm_q_weight_4(p, q, t, G, N, w)
    elif K == 5:
        fm_q_weight_5(p, q, t, G, N, w)
    elif K == 6:
        fm_q_weight_6(p, q, t, G, N, w)
    elif K == 7:
        fm_q_weight_7(p, q, t, G, N, w)
    elif K == 8:
        fm_q_weight_8(p, q, t, G, N, w)
    elif K == 9:
        fm_q_weight_9(p, q, t, G, N, w)
    elif K == 10:
        fm_q_weight_10(p, q, t, G, N, w)
    elif K == 11:
        fm_q_weight_11(p, q, t, G, N, w)
    elif K == 12:
        fm_q_weight_12(p, q, t, G, N, w)
    elif K == 13:
        fm_q_weight_13(p, q, t, G, N, w)
    elif K == 14:
        fm_q_weight_14(p, q, t, G, N, w)
    elif K == 15:
        fm_q_weight_15(p, q, t, G, N, w)
    elif K == 16:
        fm_q_weight_16(p, q, t, G, N, w)
    else:
        return False
    return True


### Accumulate one nonoverlapping sample-owned Q tile
cdef inline bint _tiledQRowW(
        const u8* G, const f64* p, const f64* q,
        f64* t, const u32 w, const Py_ssize_t N, const Py_ssize_t K
    ) noexcept nogil:
    if K == 2:
        fm_q_weight_2_tiled(p, q, t, G, N, w)
    elif K == 3:
        fm_q_weight_3_tiled(p, q, t, G, N, w)
    elif K == 4:
        fm_q_weight_4_tiled(p, q, t, G, N, w)
    elif K == 5:
        fm_q_weight_5_tiled(p, q, t, G, N, w)
    elif K == 6:
        fm_q_weight_6_tiled(p, q, t, G, N, w)
    elif K == 7:
        fm_q_weight_7_tiled(p, q, t, G, N, w)
    elif K == 8:
        fm_q_weight_8_tiled(p, q, t, G, N, w)
    elif K == 9:
        fm_q_weight_9_tiled(p, q, t, G, N, w)
    elif K == 10:
        fm_q_weight_10_tiled(p, q, t, G, N, w)
    elif K == 11:
        fm_q_weight_11_tiled(p, q, t, G, N, w)
    elif K == 12:
        fm_q_weight_12_tiled(p, q, t, G, N, w)
    elif K == 13:
        fm_q_weight_13_tiled(p, q, t, G, N, w)
    elif K == 14:
        fm_q_weight_14_tiled(p, q, t, G, N, w)
    elif K == 15:
        fm_q_weight_15_tiled(p, q, t, G, N, w)
    elif K == 16:
        fm_q_weight_16_tiled(p, q, t, G, N, w)
    else:
        return False
    return True


### Decode one packed marker row
cdef inline void _unpackPackedRow(const u8* row, u8* out, const Py_ssize_t N) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte
        Py_ssize_t i = 0
        Py_ssize_t b
        Py_ssize_t B = N >> 2
    for b in range(B):
        byte = row[b]
        out[i] = recode[byte & 3]
        out[i + 1] = recode[(byte >> 2) & 3]
        out[i + 2] = recode[(byte >> 4) & 3]
        out[i + 3] = recode[byte >> 6]
        i += 4
    if i < N:
        byte = row[B]
        while i < N:
            out[i] = recode[byte & 3]
            byte >>= 2
            i += 1


### Decode one fold-masked packed marker row
cdef inline void _unpackPackedRowFold(
        const u8* row, u8* out, const Py_ssize_t marker,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte
        Py_ssize_t i = 0
    while i + 4 <= N:
        byte = row[i >> 2]
        out[i] = (
            9 if heldOut(marker, i, N, fold, folds, seed)
            else recode[byte & 3]
        )
        out[i + 1] = (
            9 if heldOut(marker, i + 1, N, fold, folds, seed)
            else recode[(byte >> 2) & 3]
        )
        out[i + 2] = (
            9 if heldOut(marker, i + 2, N, fold, folds, seed)
            else recode[(byte >> 4) & 3]
        )
        out[i + 3] = (
            9 if heldOut(marker, i + 3, N, fold, folds, seed)
            else recode[byte >> 6]
        )
        i += 4
    if i < N:
        byte = row[i >> 2]
        while i < N:
            out[i] = (
                9 if heldOut(marker, i, N, fold, folds, seed)
                else recode[byte & 3]
            )
            byte >>= 2
            i += 1


### Compute one sample allele frequency
cdef inline f64 _computeH(const f64* p, const f64* q, const Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 h = 0.0
    for k in range(K):
        h += p[k] * q[k]
    return h


### Accumulate one genotype into P and Q statistics
cdef inline void _innerJ(
        const f64* p, const f64* q, f64* p_a, f64* p_b,
        f64* q_t, const u8 g, const Py_ssize_t K, const f64 h
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 d = 2.0 * h if g == 9 else <f64>g
        f64 a = d / h
        f64 b = (2.0 - d) / (1.0 - h)
        f64 c = a - b
        f64 q_k
    for k in range(K):
        q_k = q[k]
        p_a[k] += q_k * a
        p_b[k] += q_k * b
        q_t[k] += p[k] * c + b


### Accumulate one multiplicity-weighted genotype into P and Q statistics
cdef inline void _innerJW(
        const f64* p, const f64* q, f64* p_a, f64* p_b,
        f64* q_t, const u8 g, const u32 w,
        const Py_ssize_t K, const f64 h
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 d = 2.0 * h if g == 9 else <f64>g
        f64 a = d / h
        f64 b = (2.0 - d) / (1.0 - h)
        f64 c = a - b
        f64 q_k
    for k in range(K):
        q_k = q[k]
        p_a[k] += q_k * a
        p_b[k] += q_k * b
        q_t[k] += <f64>w * (p[k] * c + b)


### Accumulate one genotype into Q statistics
cdef inline void _innerQ(
        const f64* p, f64* q_t, const Py_ssize_t K,
        const f64 g, const f64 h
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 d = 2.0 * h if g == 9 else <f64>g
        f64 a = d / h
        f64 b = (2.0 - d) / (1.0 - h)
        f64 c = a - b
    for k in range(K):
        q_t[k] += p[k] * c + b


### Accumulate one multiplicity-weighted genotype into Q statistics
cdef inline void _innerQW(
        const f64* p, f64* q_t, const u8 g, const u32 w,
        const Py_ssize_t K, const f64 h
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 d = 2.0 * h if g == 9 else <f64>g
        f64 a = d / h
        f64 b = (2.0 - d) / (1.0 - h)
        f64 c = a - b
    for k in range(K):
        q_t[k] += <f64>w * (p[k] * c + b)


### Finalize one temporary P row
cdef inline void _outerAccelP(
        const f64* p, f64* p_n, f64* p_a, f64* p_b, const Py_ssize_t K
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 a, b, c, d
    for k in range(K):
        c = p[k]
        a = p_a[k]
        b = p_b[k]
        d = a * c / (c * (a - b) + b)
        p_n[k] = _clampP(d)
        p_a[k] = 0.0
        p_b[k] = 0.0


### Finalize one temporary Q row
cdef inline void _outerAccelQ(
        const f64* q, f64* q_n, f64* q_t,
        const Py_ssize_t K, const f64 c
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 sumQ = 0.0
        f64 a, b
    for k in range(K):
        a = q[k] * q_t[k] * c
        b = _clampP(a)
        sumQ += b
        q_n[k] = b
        q_t[k] = 0.0
    for k in range(K):
        q_n[k] = q_n[k] / sumQ


### Estimate the P quasi-Newton factor
cdef inline f64 _qnP(
        const f64* p0, const f64* p1, const f64* p2, const Py_ssize_t J
    ) noexcept nogil:
    cdef:
        Py_ssize_t j
        f64 sum1 = 0.0
        f64 sum2 = 0.0
        f64 c, u, v
    for j in prange(J, schedule="guided"):
        u = p1[j] - p0[j]
        v = p2[j] - p1[j] - u
        sum1 += u * u
        sum2 += u * v
    if sum1 == 0.0 or sum2 == 0.0:
        return ACC_MIN
    c = -(sum1 / sum2)
    return _clampA(c)


### Estimate the Q quasi-Newton factor
cdef inline f64 _qnQ(
        const f64* q0, const f64* q1, const f64* q2, const Py_ssize_t I
    ) noexcept nogil:
    cdef:
        Py_ssize_t i
        f64 sum1 = 0.0
        f64 sum2 = 0.0
        f64 c, u, v
    for i in prange(I, schedule="guided"):
        u = q1[i] - q0[i]
        v = q2[i] - q1[i] - u
        sum1 += u * u
        sum2 += u * v
    if sum1 == 0.0 or sum2 == 0.0:
        return ACC_MIN
    c = -(sum1 / sum2)
    return _clampA(c)


### Estimate the mini-batch P quasi-Newton factor
cdef inline f64 _qnB(
        const u32* s, const f64* P0,
        const f64* P1, const f64* P2,
        const Py_ssize_t M, const Py_ssize_t K
    ) noexcept nogil:
    cdef:
        const f64* p0
        const f64* p1
        const f64* p2
        Py_ssize_t j, k, l
        f64 sum1 = 0.0
        f64 sum2 = 0.0
        f64 c, u, v
    for j in prange(M, schedule="guided"):
        l = s[j] * K
        p0 = &P0[l]
        p1 = &P1[l]
        p2 = &P2[l]
        for k in range(K):
            u = p1[k] - p0[k]
            v = p2[k] - p1[k] - u
            sum1 += u * u
            sum2 += u * v
    if sum1 == 0.0 or sum2 == 0.0:
        return ACC_MIN
    c = -(sum1 / sum2)
    return _clampA(c)


### Estimate the multiplicity-weighted P quasi-Newton factor
cdef inline f64 _qnW(
        const u32* s, const u32* w, const f64* P0,
        const f64* P1, const f64* P2,
        const Py_ssize_t M, const Py_ssize_t K
    ) noexcept nogil:
    cdef:
        const f64* p0
        const f64* p1
        const f64* p2
        Py_ssize_t j, k, l
        f64 sum1 = 0.0
        f64 sum2 = 0.0
        f64 c, d1, d2, wt
    for j in prange(M, schedule="guided"):
        l = s[j] * K
        p0 = &P0[l]
        p1 = &P1[l]
        p2 = &P2[l]
        wt = <f64>w[j]
        for k in range(K):
            d1 = p1[k] - p0[k]
            d2 = p2[k] - p1[k] - d1
            sum1 += wt * d1 * d1
            sum2 += wt * d1 * d2
    if sum1 == 0.0 or sum2 == 0.0:
        return ACC_MIN
    c = -(sum1 / sum2)
    return _clampA(c)


### Apply the P quasi-Newton jump
cdef inline void _computeP(
        f64* p0, const f64* p1, const f64* p2,
        const Py_ssize_t J, const f64 c1, const f64 c2
    ) noexcept nogil:
    cdef:
        Py_ssize_t j
        f64 a
    for j in prange(J, schedule="guided"):
        a = c2 * p1[j] + c1 * p2[j]
        p0[j] = _clampP(a)


### Apply the Q quasi-Newton jump
cdef inline void _computeQ(
        f64* q0, const f64* q1, const f64* q2,
        const Py_ssize_t K, const f64 c1, const f64 c2
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 sumQ = 0.0
        f64 a, b
    for k in range(K):
        a = c2 * q1[k] + c1 * q2[k]
        b = _clampP(a)
        sumQ += b
        q0[k] = b
    for k in range(K):
        q0[k] = q0[k] / sumQ


### Apply the mini-batch P quasi-Newton jump
cdef inline void _computeB(
        f64* p0, const f64* p1, const f64* p2,
        const Py_ssize_t K, const f64 c1, const f64 c2
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 a
    for k in range(K):
        a = c2 * p1[k] + c1 * p2[k]
        p0[k] = _clampP(a)


### Form one full-data EM map
cpdef int accelP(
        const u8[:, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T
    ) except -1 nogil:
    cdef:
        const u8* g
        f64* t = &T[0, 0]
        const f64* p
        const f64* q
        f64* p_thr
        f64* q_thr
        f64* p_all
        f64* q_all
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, x
        int n_thr
        int tid
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    p_all = <f64*>calloc(n_thr * 2 * K, sizeof(f64))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    p_thr = NULL
    q_thr = NULL
    if (p_all is NULL) or (q_all is NULL):
        free(p_all)
        free(q_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        p_thr = &p_all[tid * 2 * K]
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="guided"):
            g = &G[j, 0]
            p = &P[j, 0]
            if not _specializedEmRow(g, p, &Q[0, 0], &P1[j, 0], q_thr, N, K):
                for i in range(N):
                    q = &Q[i, 0]
                    h = _computeH(p, q, K)
                    _innerJ(
                        p, q, &p_thr[0], &p_thr[K],
                        &q_thr[i * K], g[i], K, h
                    )
                _outerAccelP(p, &P1[j, 0], &p_thr[0], &p_thr[K], K)

    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(p_all)
    free(q_all)
    return 0


### Apply the full-data P jump
cpdef void jumpP(f64[:, ::1] P, const f64[:, ::1] P1, const f64[:, ::1] P2) noexcept nogil:
    cdef:
        Py_ssize_t J = P.shape[0] * P.shape[1]
        f64 c
    c = _qnP(&P[0, 0], &P1[0, 0], &P2[0, 0], J)
    _computeP(&P[0, 0], &P1[0, 0], &P2[0, 0], J, c, 1.0 - c)


### Normalize accumulated Q statistics
cpdef void accelQ(
        const f64[:, ::1] Q, f64[:, ::1] Q1,
        f64[:, ::1] T, const Py_ssize_t M
    ) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
        f64 c = 1.0 / <f64>(2 * M)
    for i in prange(N, schedule="static"):
        _outerAccelQ(&Q[i, 0], &Q1[i, 0], &T[i, 0], K, c)


### Apply the full-data Q jump
cpdef void jumpQ(
        f64[:, ::1] Q, const f64[:, ::1] Q1,
        const f64[:, ::1] Q2
    ) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
        f64 c1, c2
    c1 = _qnQ(&Q[0, 0], &Q1[0, 0], &Q2[0, 0], N * K)
    c2 = 1.0 - c1
    for i in prange(N, schedule="static"):
        _computeQ(&Q[i, 0], &Q1[i, 0], &Q2[i, 0], K, c1, c2)


### Extrapolate one out-of-place P proposal
cpdef void extrapolateP(
        const f64[:, ::1] P, f64[:, ::1] P1,
        const f64[:, ::1] P2
    ) noexcept nogil:
    cdef:
        Py_ssize_t J = P.shape[0] * P.shape[1]
        f64 c = _qnP(&P[0, 0], &P1[0, 0], &P2[0, 0], J)
    _computeP(&P1[0, 0], &P1[0, 0], &P2[0, 0], J, c, 1.0 - c)


### Extrapolate one out-of-place Q proposal
cpdef void extrapolateQ(
        const f64[:, ::1] Q, f64[:, ::1] Q1,
        const f64[:, ::1] Q2
    ) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
        f64 c = _qnQ(&Q[0, 0], &Q1[0, 0], &Q2[0, 0], N * K)
    for i in prange(N, schedule="static"):
        _computeQ(&Q1[i, 0], &Q1[i, 0], &Q2[i, 0], K, c, 1.0 - c)


### Form one optionally weighted marker-batch EM map
cdef int _batchP(
        const u8[:, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s, const u32* w
    ) except -1 nogil:
    cdef:
        const u8* g
        f64* t = &T[0, 0]
        const f64* p
        const f64* q
        f64* p_thr
        f64* q_thr
        f64* p_all
        f64* q_all
        Py_ssize_t M = s.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, l, x
        int n_thr
        int tid
        bint weighted = w != NULL
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    p_all = <f64*>calloc(n_thr * 2 * K, sizeof(f64))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    p_thr = NULL
    q_thr = NULL
    if (p_all is NULL) or (q_all is NULL):
        free(p_all)
        free(q_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        p_thr = &p_all[tid * 2 * K]
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="guided"):
            l = s[j]
            g = &G[l, 0]
            p = &P[l, 0]
            if weighted:
                if not _specializedEmRowW(
                        g, p, &Q[0, 0], &P1[l, 0], q_thr, w[j], N, K
                    ):
                    for i in range(N):
                        q = &Q[i, 0]
                        h = _computeH(p, q, K)
                        _innerJW(
                            p, q, &p_thr[0], &p_thr[K], &q_thr[i * K],
                            g[i], w[j], K, h
                        )
                    _outerAccelP(p, &P1[l, 0], &p_thr[0], &p_thr[K], K)
            elif not _specializedEmRow(g, p, &Q[0, 0], &P1[l, 0], q_thr, N, K):
                for i in range(N):
                    q = &Q[i, 0]
                    h = _computeH(p, q, K)
                    _innerJ(p, q, &p_thr[0], &p_thr[K], &q_thr[i * K], g[i], K, h)
                _outerAccelP(p, &P1[l, 0], &p_thr[0], &p_thr[K], K)

    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(p_all)
    free(q_all)
    return 0


### Form one marker-mini-batch EM map
cpdef int batchP(
        const u8[:, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s
    ) except -1 nogil:
    return _batchP(G, P, P1, Q, T, s, NULL)


### Form one multiplicity-weighted marker-bootstrap EM map
cpdef int batchW(
        const u8[:, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s, const u32[::1] w
    ) except -1 nogil:
    return _batchP(G, P, P1, Q, T, s, &w[0])


### Apply the marker-mini-batch P jump
cpdef void jumpB(
        f64[:, ::1] P, const f64[:, ::1] P1,
        const f64[:, ::1] P2, const u32[::1] s
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = s.shape[0]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t j, l
        f64 c1, c2
    c1 = _qnB(&s[0], &P[0, 0], &P1[0, 0], &P2[0, 0], M, K)
    c2 = 1.0 - c1
    for j in prange(M, schedule="guided"):
        l = s[j]
        _computeB(&P[l, 0], &P1[l, 0], &P2[l, 0], K, c1, c2)


### Extrapolate weighted P into the proposal buffer
cpdef void extrapolateW(
        const f64[:, ::1] P, f64[:, ::1] P1, const f64[:, ::1] P2,
        const u32[::1] s, const u32[::1] w
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = s.shape[0]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t j, l
        f64 c1, c2
    c1 = _qnW(&s[0], &w[0], &P[0, 0], &P1[0, 0], &P2[0, 0], M, K)
    c2 = 1.0 - c1
    for j in prange(M, schedule="guided"):
        l = s[j]
        _computeB(&P1[l, 0], &P1[l, 0], &P2[l, 0], K, c1, c2)


### Copy accepted bootstrap rows
cpdef void acceptRows(
        f64[:, ::1] P, const f64[:, ::1] candidate, const u32[::1] rows
    ) noexcept nogil:
    cdef Py_ssize_t j, k, row
    for j in prange(rows.shape[0], schedule="static"):
        row = rows[j]
        for k in range(P.shape[1]):
            P[row, k] = candidate[row, k]


### Form one fixed-P full-data Q map
cpdef int stepQ(
        const u8[:, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T
    ) except -1 nogil:
    cdef:
        const u8* g
        f64* t = &T[0, 0]
        const f64* p
        f64* q_thr
        f64* q_all
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, x
        int n_thr
        int tid
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    q_thr = NULL
    if q_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="guided"):
            g = &G[j, 0]
            p = &P[j, 0]
            if not _specializedQRow(g, p, &Q[0, 0], q_thr, N, K):
                for i in range(N):
                    h = _computeH(p, &Q[i, 0], K)
                    _innerQ(p, &q_thr[i * K], K, g[i], h)

    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(q_all)
    return 0


### Form one optionally weighted fixed-P marker-batch Q map
cdef int _stepBatchQ(
        const u8[:, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s, const u32* w
    ) except -1 nogil:
    cdef:
        const u8* g
        f64* t = &T[0, 0]
        const f64* p
        f64* q_thr
        f64* q_all
        Py_ssize_t M = s.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, l, x
        int n_thr
        int tid
        bint weighted = w != NULL
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    q_thr = NULL
    if q_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="guided"):
            l = s[j]
            g = &G[l, 0]
            p = &P[l, 0]
            if weighted:
                if not _specializedQRowW(g, p, &Q[0, 0], q_thr, w[j], N, K):
                    for i in range(N):
                        h = _computeH(p, &Q[i, 0], K)
                        _innerQW(p, &q_thr[i * K], g[i], w[j], K, h)
            elif not _specializedQRow(g, p, &Q[0, 0], q_thr, N, K):
                for i in range(N):
                    h = _computeH(p, &Q[i, 0], K)
                    _innerQ(p, &q_thr[i * K], K, g[i], h)

    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(q_all)
    return 0


### Form one fixed-P marker-mini-batch Q map
cpdef int stepBatchQ(
        const u8[:, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s
    ) except -1 nogil:
    return _stepBatchQ(G, P, Q, T, s, NULL)


### Form one multiplicity-weighted fixed-P bootstrap Q map
cpdef int stepBatchQW(
        const u8[:, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s, const u32[::1] w
    ) except -1 nogil:
    return _stepBatchQ(G, P, Q, T, s, &w[0])


### Form one packed full-data EM map
cdef int _accelPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const Py_ssize_t N, const bint masked,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) except -1 nogil:
    cdef:
        u8* g_thr
        u8* g_all
        const f64* p
        const f64* q
        f64* p_thr
        f64* q_thr
        f64* p_all
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = B.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, x
        int tid, n_thr
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    g_all = <u8*>calloc(n_thr * N, sizeof(u8))
    p_all = <f64*>calloc(n_thr * 2 * K, sizeof(f64))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    p_thr = NULL
    q_thr = NULL
    g_thr = NULL
    if (p_all is NULL) or (q_all is NULL) or (g_all is NULL):
        free(p_all)
        free(q_all)
        free(g_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        p_thr = &p_all[tid * 2 * K]
        q_thr = &q_all[tid * L]
        g_thr = &g_all[tid * N]
        for j in prange(M, schedule="static"):
            p = &P[j, 0]
            if masked:
                _unpackPackedRowFold(&B[j, 0], g_thr, j, N, fold, folds, seed)
            else:
                _unpackPackedRow(&B[j, 0], g_thr, N)
            if not _specializedEmRow(g_thr, p, &Q[0, 0], &P1[j, 0], q_thr, N, K):
                for i in range(N):
                    q = &Q[i, 0]
                    h = _computeH(p, q, K)
                    _innerJ(
                        p, q, &p_thr[0], &p_thr[K], &q_thr[i * K],
                        g_thr[i], K, h
                    )
                _outerAccelP(p, &P1[j, 0], &p_thr[0], &p_thr[K], K)
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(p_all)
    free(q_all)
    free(g_all)
    return 0


### Dispatch one packed full-data EM map
cpdef int accelPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const Py_ssize_t N,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _accelPacked(B, P, P1, Q, T, N, fold >= 0, fold, folds, seed)


### Form one packed marker-batch EM map
cdef int _batchPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s, const u32* w,
        const Py_ssize_t N, const bint masked, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) except -1 nogil:
    cdef:
        u8* g_thr
        u8* g_all
        const f64* p
        const f64* q
        f64* p_thr
        f64* q_thr
        f64* p_all
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = s.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, marker, x
        int tid, n_thr
        bint weighted = w != NULL
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    g_all = <u8*>calloc(n_thr * N, sizeof(u8))
    p_all = <f64*>calloc(n_thr * 2 * K, sizeof(f64))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    p_thr = NULL
    q_thr = NULL
    g_thr = NULL
    if (p_all is NULL) or (q_all is NULL) or (g_all is NULL):
        free(p_all)
        free(q_all)
        free(g_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        p_thr = &p_all[tid * 2 * K]
        q_thr = &q_all[tid * L]
        g_thr = &g_all[tid * N]
        for j in prange(M, schedule="static"):
            marker = s[j]
            p = &P[marker, 0]
            if masked:
                _unpackPackedRowFold(
                    &B[marker, 0], g_thr, marker, N,
                    fold, folds, seed
                )
            else:
                _unpackPackedRow(&B[marker, 0], g_thr, N)
            if weighted:
                if not _specializedEmRowW(
                        g_thr, p, &Q[0, 0], &P1[marker, 0], q_thr, w[j], N, K
                    ):
                    for i in range(N):
                        q = &Q[i, 0]
                        h = _computeH(p, q, K)
                        _innerJW(
                            p, q, &p_thr[0], &p_thr[K], &q_thr[i * K],
                            g_thr[i], w[j], K, h
                        )
                    _outerAccelP(p, &P1[marker, 0], &p_thr[0], &p_thr[K], K)
            elif not _specializedEmRow(
                    g_thr, p, &Q[0, 0], &P1[marker, 0], q_thr, N, K
                ):
                for i in range(N):
                    q = &Q[i, 0]
                    h = _computeH(p, q, K)
                    _innerJ(
                        p, q, &p_thr[0], &p_thr[K], &q_thr[i * K], g_thr[i], K, h
                    )
                _outerAccelP(p, &P1[marker, 0], &p_thr[0], &p_thr[K], K)
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(p_all)
    free(q_all)
    free(g_all)
    return 0


### Dispatch one packed marker-batch EM map
cpdef int batchPacked(
        const u8[:, ::1] B, const f64[:, ::1] P, f64[:, ::1] P1,
        const f64[:, ::1] Q, f64[:, ::1] T, const u32[::1] s,
        const Py_ssize_t N, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _batchPacked(B, P, P1, Q, T, s, NULL, N, fold >= 0, fold, folds, seed)


### Form one multiplicity-weighted packed marker-bootstrap EM map
cpdef int batchPackedW(
        const u8[:, ::1] B, const f64[:, ::1] P, f64[:, ::1] P1,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s, const u32[::1] w,
        const Py_ssize_t N, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _batchPacked(B, P, P1, Q, T, s, &w[0], N, fold >= 0, fold, folds, seed)


### Form one packed fixed-P Q map
cdef int _stepQPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const Py_ssize_t N, const bint masked, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) except -1 nogil:
    cdef:
        u8* g_thr
        u8* g_all
        f64* q_thr
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = B.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, x
        int tid, n_thr
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    g_all = <u8*>calloc(n_thr * N, sizeof(u8))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    q_thr = NULL
    g_thr = NULL
    if (q_all is NULL) or (g_all is NULL):
        free(q_all)
        free(g_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        q_thr = &q_all[tid * L]
        g_thr = &g_all[tid * N]
        for j in prange(M, schedule="static"):
            if masked:
                _unpackPackedRowFold(&B[j, 0], g_thr, j, N, fold, folds, seed)
            else:
                _unpackPackedRow(&B[j, 0], g_thr, N)
            if not _specializedQRow(g_thr, &P[j, 0], &Q[0, 0], q_thr, N, K):
                for i in range(N):
                    h = _computeH(&P[j, 0], &Q[i, 0], K)
                    _innerQ(&P[j, 0], &q_thr[i * K], K, g_thr[i], h)
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(q_all)
    free(g_all)
    return 0


### Dispatch one packed fixed-P Q map
cpdef int stepQPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const Py_ssize_t N, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _stepQPacked(B, P, Q, T, N, fold >= 0, fold, folds, seed)


### Form one packed fixed-P marker-batch Q map
cdef int _stepBatchQPacked(
        const u8[:, ::1] B, const f64[:, ::1] P, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s, const u32* w,
        const Py_ssize_t N, const bint masked, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) except -1 nogil:
    cdef:
        u8* g_thr
        u8* g_all
        f64* q_thr
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = s.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, marker, x
        int tid, n_thr
        bint weighted = w != NULL
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    g_all = <u8*>calloc(n_thr * N, sizeof(u8))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    q_thr = NULL
    g_thr = NULL
    if (q_all is NULL) or (g_all is NULL):
        free(q_all)
        free(g_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        q_thr = &q_all[tid * L]
        g_thr = &g_all[tid * N]
        for j in prange(M, schedule="static"):
            marker = s[j]
            if masked:
                _unpackPackedRowFold(
                    &B[marker, 0], g_thr, marker, N,
                    fold, folds, seed
                )
            else:
                _unpackPackedRow(&B[marker, 0], g_thr, N)
            if weighted:
                if not _specializedQRowW(
                        g_thr, &P[marker, 0], &Q[0, 0], q_thr, w[j], N, K
                    ):
                    for i in range(N):
                        h = _computeH(&P[marker, 0], &Q[i, 0], K)
                        _innerQW(&P[marker, 0], &q_thr[i * K], g_thr[i], w[j], K, h)
            elif not _specializedQRow(g_thr, &P[marker, 0], &Q[0, 0], q_thr, N, K):
                for i in range(N):
                    h = _computeH(&P[marker, 0], &Q[i, 0], K)
                    _innerQ(&P[marker, 0], &q_thr[i * K], K, g_thr[i], h)
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(q_all)
    free(g_all)
    return 0


### Dispatch one packed fixed-P marker-batch Q map
cpdef int stepBatchQPacked(
        const u8[:, ::1] B, const f64[:, ::1] P, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s,
        const Py_ssize_t N, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _stepBatchQPacked(B, P, Q, T, s, NULL, N, fold >= 0, fold, folds, seed)


### Form one multiplicity-weighted packed fixed-P bootstrap Q map
cpdef int stepBatchQPackedW(
        const u8[:, ::1] B, const f64[:, ::1] P, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s, const u32[::1] w,
        const Py_ssize_t N, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _stepBatchQPacked(B, P, Q, T, s, &w[0], N, fold >= 0, fold, folds, seed)


### Compute posterior dosage from a likelihood triplet
cdef inline f64 _likelihoodDosage(const f32* gl, const f64 h) noexcept nogil:
    cdef:
        f64 l0 = <f64>gl[0]
        f64 l1 = <f64>gl[1]
        f64 l2 = <f64>gl[2]
        f64 u = 1.0 - h
        f64 w0 = l0 * u * u
        f64 w1 = 2.0 * l1 * h * u
        f64 w2 = l2 * h * h
    return (w1 + 2.0 * w2) / fmax(w0 + w1 + w2, 1e-300)


### Compute one pair of informative EM likelihood ratios
cdef inline void _likelihoodRatios(
        const f32* gl, f64* a, f64* b, const f64 h
    ) noexcept nogil:
    cdef f64 d = _likelihoodDosage(gl, h)
    a[0] = d / h
    b[0] = (2.0 - d) / (1.0 - h)


### Accumulate one parameter-neutral likelihood entry
cdef inline void _innerFlatLikelihood(
        const f64* q, f64* p_a, f64* p_b, f64* q_t,
        const Py_ssize_t K, const u32 w
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 a
    for k in range(K):
        a = 2.0 * q[k]
        p_a[k] += a
        p_b[k] += a
        q_t[k] += 2.0 * <f64>w


### Accumulate one posterior dosage into P and Q statistics
cdef inline void _innerLikelihood(
        const f32* gl, const f64* p, const f64* q,
        f64* p_a, f64* p_b, f64* q_t,
        const Py_ssize_t K, const f64 h
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 a = 0.0
        f64 b = 0.0
        f64 c
        f64 q_k
    _likelihoodRatios(gl, &a, &b, h)
    c = a - b
    for k in range(K):
        q_k = q[k]
        p_a[k] += q_k * a
        p_b[k] += q_k * b
        q_t[k] += p[k] * c + b


### Accumulate one multiplicity-weighted likelihood into P and Q statistics
cdef inline void _innerLikelihoodW(
        const f32* gl, const f64* p, const f64* q,
        f64* p_a, f64* p_b, f64* q_t, const u32 w,
        const Py_ssize_t K, const f64 h
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 a = 0.0
        f64 b = 0.0
        f64 c
        f64 q_k
    _likelihoodRatios(gl, &a, &b, h)
    c = a - b
    for k in range(K):
        q_k = q[k]
        p_a[k] += q_k * a
        p_b[k] += q_k * b
        q_t[k] += <f64>w * (p[k] * c + b)


### Form one full genotype-likelihood EM map
cpdef int accelLikelihood(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    cdef:
        const f64* p
        const f64* q
        f64* p_thr
        f64* q_thr
        f64* p_all
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, k, x
        int tid, n_thr
        bint train
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    p_all = <f64*>calloc(n_thr * 2 * K, sizeof(f64))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    p_thr = NULL
    q_thr = NULL
    if (p_all is NULL) or (q_all is NULL):
        free(p_all)
        free(q_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        p_thr = &p_all[tid * 2 * K]
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="guided", chunksize=64):
            p = &P[j, 0]
            train = fold < 0

            # Detect training support inside the existing masked scan
            for i in range(N):
                if fold >= 0 and heldOut(j, i, N, fold, folds, seed):
                    continue
                train = True
                q = &Q[i, 0]
                if flatLikelihood(G[j, i, 0], G[j, i, 1], G[j, i, 2]):
                    _innerFlatLikelihood(
                        q, &p_thr[0], &p_thr[K], &q_thr[i * K], K, 1
                    )
                    continue
                h = _clampP(_computeH(p, q, K))
                _innerLikelihood(
                    &G[j, i, 0], p, q, &p_thr[0], &p_thr[K],
                    &q_thr[i * K], K, h
                )
            if train:
                _outerAccelP(p, &P1[j, 0], &p_thr[0], &p_thr[K], K)
            else:
                for k in range(K):
                    P1[j, k] = p[k]
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(p_all)
    free(q_all)
    return 0


### Form one optionally weighted marker-batch likelihood EM map
cdef int _batchLikelihood(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s, const u32* w,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) except -1 nogil:
    cdef:
        const f64* p
        const f64* q
        f64* p_thr
        f64* q_thr
        f64* p_all
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = s.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, k, marker, x
        int tid, n_thr
        bint train
        bint weighted = w != NULL
        f64 h
    n_thr = _emWorkers(N, K, M)
    L = N * K
    p_all = <f64*>calloc(n_thr * 2 * K, sizeof(f64))
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    p_thr = NULL
    q_thr = NULL
    if (p_all is NULL) or (q_all is NULL):
        free(p_all)
        free(q_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        p_thr = &p_all[tid * 2 * K]
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="guided", chunksize=64):
            marker = s[j]
            p = &P[marker, 0]
            train = fold < 0

            # Detect training support inside the existing masked scan
            for i in range(N):
                if fold >= 0 and heldOut(marker, i, N, fold, folds, seed):
                    continue
                train = True
                q = &Q[i, 0]
                if flatLikelihood(G[marker, i, 0], G[marker, i, 1], G[marker, i, 2]):
                    _innerFlatLikelihood(
                        q, &p_thr[0], &p_thr[K], &q_thr[i * K], K,
                        w[j] if weighted else 1
                    )
                    continue
                h = _clampP(_computeH(p, q, K))
                if weighted:
                    _innerLikelihoodW(
                        &G[marker, i, 0], p, q, &p_thr[0], &p_thr[K],
                        &q_thr[i * K], w[j], K, h
                    )
                else:
                    _innerLikelihood(
                        &G[marker, i, 0], p, q, &p_thr[0], &p_thr[K],
                        &q_thr[i * K], K, h
                    )
            if train:
                _outerAccelP(p, &P1[marker, 0], &p_thr[0], &p_thr[K], K)
            else:
                for k in range(K):
                    P1[marker, k] = p[k]
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(p_all)
    free(q_all)
    return 0


### Form one marker-batch genotype-likelihood EM map
cpdef int batchLikelihood(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0
    ) except -1 nogil:
    return _batchLikelihood(G, P, P1, Q, T, s, NULL, fold, folds, seed)


### Form one multiplicity-weighted likelihood-bootstrap EM map
cpdef int batchLikelihoodW(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s, const u32[::1] w,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0
    ) except -1 nogil:
    return _batchLikelihood(G, P, P1, Q, T, s, &w[0], fold, folds, seed)


### Form one fixed-P genotype-likelihood Q map
cpdef int stepQLikelihood(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0
    ) except -1 nogil:
    cdef:
        f64* q_thr
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, k, x
        int tid, n_thr
        bint flat
        f64 h, d, a, b, c
    n_thr = _emWorkers(N, K, M)
    L = N * K
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    q_thr = NULL
    if q_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="static"):
            for i in range(N):
                if fold >= 0 and heldOut(j, i, N, fold, folds, seed):
                    continue
                flat = flatLikelihood(G[j, i, 0], G[j, i, 1], G[j, i, 2])
                if flat:
                    for k in range(K):
                        q_thr[i * K + k] += 2.0
                    continue
                h = _clampP(_computeH(&P[j, 0], &Q[i, 0], K))
                d = _likelihoodDosage(&G[j, i, 0], h)
                a = d / h
                b = (2.0 - d) / (1.0 - h)
                c = a - b
                for k in range(K):
                    q_thr[i * K + k] += P[j, k] * c + b
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(q_all)
    return 0


### Form one optionally weighted marker-batch fixed-P likelihood Q map
cdef int _stepBatchQLikelihood(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s, const u32* w,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) except -1 nogil:
    cdef:
        f64* q_thr
        f64* q_all
        f64* t = &T[0, 0]
        Py_ssize_t M = s.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t L
        Py_ssize_t i, j, k, marker, x
        int tid, n_thr
        bint weighted = w != NULL
        bint flat
        f64 h, d, a, b, c
    n_thr = _emWorkers(N, K, M)
    L = N * K
    q_all = <f64*>calloc(n_thr * L, sizeof(f64))
    tid = 0
    q_thr = NULL
    if q_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        q_thr = &q_all[tid * L]
        for j in prange(M, schedule="static"):
            marker = s[j]
            for i in range(N):
                if fold >= 0 and heldOut(marker, i, N, fold, folds, seed):
                    continue
                flat = flatLikelihood(G[marker, i, 0], G[marker, i, 1], G[marker, i, 2])
                if flat:
                    for k in range(K):
                        q_thr[i * K + k] += 2.0 * (<f64>w[j] if weighted else 1.0)
                    continue
                h = _clampP(_computeH(&P[marker, 0], &Q[i, 0], K))
                d = _likelihoodDosage(&G[marker, i, 0], h)
                a = d / h
                b = (2.0 - d) / (1.0 - h)
                c = a - b
                if weighted:
                    for k in range(K):
                        q_thr[i * K + k] += <f64>w[j] * (P[marker, k] * c + b)
                else:
                    for k in range(K):
                        q_thr[i * K + k] += P[marker, k] * c + b
    for x in prange(L, schedule="static"):
        for tid in range(n_thr):
            t[x] += q_all[tid * L + x]
    free(q_all)
    return 0


### Form one marker-batch fixed-P likelihood Q map
cpdef int stepBatchQLikelihood(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _stepBatchQLikelihood(G, P, Q, T, s, NULL, fold, folds, seed)


### Form one multiplicity-weighted fixed-P likelihood-bootstrap Q map
cpdef int stepBatchQLikelihoodW(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s, const u32[::1] w,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _stepBatchQLikelihood(G, P, Q, T, s, &w[0], fold, folds, seed)


### Accumulate a genotype tile with sample-owned Q reductions
cdef int _tiledEm(
        const u8[:, ::1] B, const f32[:, :, ::1] L, bint packed,
        const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const Py_ssize_t N, const u32[::1] s=None, const u32[::1] weights=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    cdef:
        bint gl = L is not None
        Py_ssize_t M = (L.shape[0] if gl else B.shape[0]) if s is None else s.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t c = min(128, max(1, _EM_DATA_TILE_BYTES // (12 * N if gl else B.shape[1])))
        Py_ssize_t n_blk = min(4096, max(16, _EM_STATS_TILE_BYTES // (8 * K)))
        Py_ssize_t mb, nb, b, e, beg, end, j, marker, z, i, k, x, r
        int tid, n_thr, n_use
        int used[1]
        bint fixed = P1 is None
        bint masked = fold >= 0
        bint weighted = weights is not None
        u32 w
        u8* g_all
        const u8* g
        u8* g_buf
        f64* p_all
        f64* pa
        f64* pb
        f64 h, d, sa, sb

    # Align packed decode blocks to BED bytes
    n_blk -= n_blk & 3
    mb = nb = b = e = beg = end = j = marker = z = i = k = x = r = 0
    tid = 0
    w = 1
    h = d = sa = sb = 0.0
    g = NULL
    g_buf = NULL
    pa = pb = NULL
    n_use = min(N, omp.omp_get_max_threads())
    n_thr = n_use
    used[0] = n_use
    g_all = <u8*>calloc(n_use * n_blk, sizeof(u8)) if packed else NULL
    p_all = NULL if fixed else <f64*>calloc(n_use * c * 2 * K, sizeof(f64))
    if (packed and g_all is NULL) or (not fixed and p_all is NULL):
        free(g_all)
        free(p_all)
        _memoryError()
    for mb in range((M + c - 1) // c):
        b = mb * c
        e = min(b + c, M)
        with nogil, parallel(num_threads=n_use):
            tid = omp.omp_get_thread_num()
            n_thr = omp.omp_get_num_threads()

            # Initialize thread-local pointers before storage dispatch
            g = NULL
            g_buf = NULL
            pa = pb = NULL
            if tid == 0:
                used[0] = n_thr
            beg = N * tid // n_thr
            end = N * (tid + 1) // n_thr
            if packed:
                g_buf = &g_all[tid * n_blk]
                g = g_buf
            if not fixed:
                for x in range(c * 2 * K):
                    p_all[tid * c * 2 * K + x] = 0.0
            for nb in range((end - beg + n_blk - 1) // n_blk):
                z = beg + nb * n_blk
                r = min(n_blk, end - z)
                for j in range(b, e):
                    marker = j if s is None else s[j]
                    w = weights[j] if weighted else 1
                    if gl:
                        if fixed and not masked:
                            fm_gl_q_row(
                                &L[marker, z, 0], &P[marker, 0], &Q[z, 0], &T[z, 0], r, K, w
                            )
                            continue
                        if not fixed:
                            pa = &p_all[(tid * c + j - b) * 2 * K]
                            pb = pa + K
                        for i in range(r):
                            if masked and heldOut(marker, z + i, N, fold, folds, seed):
                                continue
                            if fixed:
                                if flatLikelihood(
                                        L[marker, z + i, 0], L[marker, z + i, 1],
                                        L[marker, z + i, 2]
                                    ):
                                    sa = sb = 2.0
                                else:
                                    h = _clampP(_computeH(&P[marker, 0], &Q[z + i, 0], K))
                                    d = _likelihoodDosage(&L[marker, z + i, 0], h)
                                    sa = d / h
                                    sb = (2.0 - d) / (1.0 - h)
                                fm_gl_q(&P[marker, 0], &T[z + i, 0], K, sa, sb, w)
                            elif flatLikelihood(
                                    L[marker, z + i, 0], L[marker, z + i, 1],
                                    L[marker, z + i, 2]
                                ):
                                _innerFlatLikelihood(&Q[z + i, 0], pa, pb, &T[z + i, 0], K, w)
                            else:
                                h = _clampP(_computeH(&P[marker, 0], &Q[z + i, 0], K))
                                _innerLikelihoodW(
                                    &L[marker, z + i, 0], &P[marker, 0], &Q[z + i, 0],
                                    pa, pb, &T[z + i, 0], w, K, h
                                )
                        continue
                    if not packed:
                        g = &B[marker, z]
                    elif not masked and (z & 3) == 0:
                        _unpackPackedRow(&B[marker, z >> 2], g_buf, r)
                    else:
                        for i in range(r):
                            if masked and heldOut(marker, z + i, N, fold, folds, seed):
                                g_buf[i] = 9
                            else:
                                g_buf[i] = decodePacked(&B[marker, 0], z + i)
                    if fixed:
                        if not _tiledQRowW(g, &P[marker, 0], &Q[z, 0], &T[z, 0], w, r, K):
                            fm_q_weight_generic(&P[marker, 0], &Q[z, 0], &T[z, 0], g, r, w, K)
                    else:
                        pa = &p_all[(tid * c + j - b) * 2 * K]
                        pb = pa + K
                        if not _partialEmRow(g, &P[marker, 0], &Q[z, 0], &T[z, 0], pa, pb, r, K, w):
                            fm_em_partial_generic(
                                &P[marker, 0], &Q[z, 0], &T[z, 0], g, r, pa, pb, w, K
                            )
        if not fixed:
            for j in prange(e - b, schedule="static", num_threads=min(n_use, e - b)):
                marker = b + j if s is None else s[b + j]
                for k in range(2 * K):
                    for tid in range(1, used[0]):
                        p_all[j * 2 * K + k] += p_all[(tid * c + j) * 2 * K + k]
                if gl and p_all[j * 2 * K] + p_all[j * 2 * K + K] == 0.0:
                    for k in range(K):
                        P1[marker, k] = P[marker, k]
                else:
                    _outerAccelP(
                        &P[marker, 0], &P1[marker, 0],
                        &p_all[j * 2 * K], &p_all[j * 2 * K + K], K
                    )
    free(g_all)
    free(p_all)
    return 0


### Apply one packed full, indexed, or weighted tiled EM map
cpdef int tiledPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const Py_ssize_t N, const u32[::1] s=None, const u32[::1] weights=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _tiledEm(B, None, True, P, P1, Q, T, N, s, weights, fold, folds, seed)


### Apply one decoded full, indexed, or weighted tiled EM map
cpdef int tiledDecoded(
        const u8[:, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s=None, const u32[::1] weights=None
    ) except -1 nogil:
    return _tiledEm(G, None, False, P, P1, Q, T, Q.shape[0], s, weights, -1, 1, 0)


### Apply one likelihood full, indexed, or weighted tiled EM map
cpdef int tiledLikelihood(
        const f32[:, :, ::1] L, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s=None, const u32[::1] weights=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _tiledEm(None, L, False, P, P1, Q, T, Q.shape[0], s, weights, fold, folds, seed)
