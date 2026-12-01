# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""EM and quasi-Newton update kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport fmax, fmin
from libc.stdint cimport uint8_t, uint32_t, uint64_t, uintptr_t
from libc.stdlib cimport calloc, free

from fastmixture2.packed cimport (
    clampP, decodePacked, dotRow, flatLikelihood, fm_barrier, fm_ctz64,
    fm_em_gl_ratio, fm_fold_base, fm_fold_bounds, fm_held_mask64,
    fm_isfinite64, fm_simd_init, heldOut, packedCount, packedRow
)

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

fm_simd_init()

# Bound genotype tiles and each worker's Q statistics
cdef Py_ssize_t _EM_DATA_TILE_BYTES = 16 << 20
cdef Py_ssize_t _EM_STATS_TILE_BYTES = 512 << 10

cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>

    static FM_ALWAYS_INLINE double fm_em_clamp(double value) {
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

    static FM_ALWAYS_INLINE void fm_gl_q(
            const double *__restrict p, double *__restrict t,
            size_t K, double a, double b, uint32_t w) {
        const double wf = (double)w;
        const double cw = wf * (a - b), bw = wf * b;
        for (size_t k = 0; k < K; ++k) t[k] += p[k] * cw + bw;
    }

    static FM_ALWAYS_INLINE void fm_em_partial_generic(
            const double *__restrict p, const double *__restrict Q,
            double *__restrict t, const uint8_t *__restrict G, size_t N,
            double *__restrict pa, double *__restrict pb, uint32_t w, size_t K) {
        const double wf = (double)w;
        for (size_t i = 0; i < N; ++i) {
            if (G[i] == 9) continue;
            const double *q = Q + i * K;
            double h = 0.0;
            for (size_t k = 0; k < K; ++k) h += p[k] * q[k];
            const double d = (double)G[i], u = 1.0 - h, inv = 1.0 / (h * u);
            const double a = d * u * inv, b = (2.0 - d) * h * inv;
            const double cw = wf * (a - b), bw = wf * b;
            double *qi = t + i * K;
            for (size_t k = 0; k < K; ++k) {
                pa[k] += q[k] * a;
                pb[k] += q[k] * b;
                qi[k] += p[k] * cw + bw;
            }
        }
    }

    static FM_ALWAYS_INLINE void fm_q_row_generic(
            const double *__restrict p, const double *__restrict Q,
            double *__restrict t, const uint8_t *__restrict G, size_t N,
            uint32_t w, size_t K) {
        for (size_t i = 0; i < N; ++i) {
            if (G[i] == 9) continue;
            const double *q = Q + i * K;
            double h = 0.0;
            for (size_t k = 0; k < K; ++k) h += p[k] * q[k];
            const double d = (double)G[i], u = 1.0 - h, inv = 1.0 / (h * u);
            fm_gl_q(p, t + i * K, K, d * u * inv, (2.0 - d) * h * inv, w);
        }
    }

    // Accumulate likelihood Q statistics with nonoverlapping buffers
    static FM_ALWAYS_INLINE void fm_gl_q_generic(
            const float *__restrict L, const double *__restrict p,
            const double *__restrict Q, double *__restrict t,
            size_t N, size_t K, uint32_t w) {
        for (size_t i = 0; i < N; ++i) {
            if (L[3 * i] == L[3 * i + 1] && L[3 * i + 1] == L[3 * i + 2]) continue;
            const double *q = Q + i * K;
            double h = 0.0;
            for (size_t k = 0; k < K; ++k) h += p[k] * q[k];
            h = fm_em_clamp(h);
            double a, b;
            fm_em_gl_ratio(L + 3 * i, h, 1.0 - h, &a, &b);
            fm_gl_q(p, t + i * K, K, a, b, w);
        }
    }

    // Accumulate a full likelihood row with nonoverlapping buffers
    static FM_ALWAYS_INLINE void fm_gl_em_generic(
            const float *__restrict L, const double *__restrict p,
            const double *__restrict Q, double *__restrict t,
            double *__restrict pa, double *__restrict pb,
            size_t N, size_t K, uint32_t w) {
        const double wf = (double)w;
        for (size_t i = 0; i < N; ++i) {
            if (L[3 * i] == L[3 * i + 1] && L[3 * i + 1] == L[3 * i + 2]) continue;
            const double *q = Q + i * K;
            double h = 0.0;
            for (size_t k = 0; k < K; ++k) h += p[k] * q[k];
            h = fm_em_clamp(h);
            double a, b;
            fm_em_gl_ratio(L + 3 * i, h, 1.0 - h, &a, &b);
            const double cw = wf * (a - b), bw = wf * b;
            double *qi = t + i * K;
            for (size_t k = 0; k < K; ++k) {
                pa[k] += q[k] * a;
                pb[k] += q[k] * b;
                qi[k] += p[k] * cw + bw;
            }
        }
    }

    #define FM_DEFINE_EM_K(K)                                                           \
    static FM_ALWAYS_INLINE void fm_gl_q_##K(                                           \
            const float *__restrict L, const double *__restrict p,                      \
            const double *__restrict Q, double *__restrict t,                           \
            size_t N, uint32_t w) {                                                     \
        for (size_t i = 0; i < N; ++i) {                                                \
            if (L[3 * i] == L[3 * i + 1] && L[3 * i + 1] == L[3 * i + 2]) continue;     \
            const double *q = Q + i * K;                                                \
            const double h = fm_em_clamp(FM_DOT_##K(p, q));                             \
            double a, b;                                                                \
            fm_em_gl_ratio(L + 3 * i, h, 1.0 - h, &a, &b);                              \
            fm_gl_q(p, t + i * K, K, a, b, w);                                          \
        }                                                                               \
    }                                                                                   \
    static FM_ALWAYS_INLINE void fm_gl_em_##K(                                          \
            const float *__restrict L, const double *__restrict p,                      \
            const double *__restrict Q, double *__restrict t,                           \
            double *__restrict pa, double *__restrict pb,                               \
            size_t N, uint32_t w) {                                                     \
        const double wf = (double)w;                                                    \
        double p_a[K] = {0.0}, p_b[K] = {0.0};                                          \
        for (size_t i = 0; i < N; ++i) {                                                \
            if (L[3 * i] == L[3 * i + 1] && L[3 * i + 1] == L[3 * i + 2]) continue;     \
            const double *q = Q + i * K;                                                \
            const double h = fm_em_clamp(FM_DOT_##K(p, q));                             \
            double a, b;                                                                \
            fm_em_gl_ratio(L + 3 * i, h, 1.0 - h, &a, &b);                              \
            const double cw = wf * (a - b), bw = wf * b;                                \
            double *qi = t + i * K;                                                     \
            for (size_t k = 0; k < K; ++k) {                                            \
                p_a[k] += q[k] * a;                                                     \
                p_b[k] += q[k] * b;                                                     \
                qi[k] += p[k] * cw + bw;                                                \
            }                                                                           \
        }                                                                               \
        for (size_t k = 0; k < K; ++k) {                                                \
            pa[k] += p_a[k];                                                            \
            pb[k] += p_b[k];                                                            \
        }                                                                               \
    }                                                                                   \
    static FM_ALWAYS_INLINE void fm_em_partial_##K(                                     \
            const double *__restrict p, const double *__restrict Q,                     \
            double *__restrict q_acc, const uint8_t *__restrict G, size_t N,            \
            double *__restrict pa, double *__restrict pb, uint32_t w) {                 \
        const double wf = (double)w;                                                    \
        double p_a[K] = {0.0}, p_b[K] = {0.0};                                          \
        for (size_t i = 0; i < N; ++i) {                                                \
            if (G[i] == 9) continue;                                                    \
            const double *q = Q + i * K;                                                \
            const double h = FM_DOT_##K(p, q), u = 1.0 - h, inv = 1.0 / (h * u);        \
            const double d = (double)G[i];                                              \
            const double a = d * u * inv, b = (2.0 - d) * h * inv;                      \
            const double cw = wf * (a - b), bw = wf * b;                                \
            double *t = q_acc + i * K;                                                  \
            for (size_t k = 0; k < K; ++k) {                                            \
                p_a[k] += q[k] * a;                                                     \
                p_b[k] += q[k] * b;                                                     \
                t[k] += p[k] * cw + bw;                                                 \
            }                                                                           \
        }                                                                               \
        for (size_t k = 0; k < K; ++k) {                                                \
            pa[k] += p_a[k];                                                            \
            pb[k] += p_b[k];                                                            \
        }                                                                               \
    }                                                                                   \
    static FM_ALWAYS_INLINE void fm_q_row_##K(                                          \
            const double *__restrict p, const double *__restrict Q,                     \
            double *__restrict q_acc, const uint8_t *__restrict G,                      \
            size_t N, uint32_t w) {                                                     \
        for (size_t i = 0; i < N; ++i) {                                                \
            if (G[i] == 9) continue;                                                    \
            const double *q = Q + i * K;                                                \
            const double h = FM_DOT_##K(p, q), u = 1.0 - h, inv = 1.0 / (h * u);        \
            const double d = (double)G[i];                                              \
            fm_gl_q(p, q_acc + i * K, K, d * u * inv, (2.0 - d) * h * inv, w);          \
        }                                                                               \
    }

    #define FM_EM_FOR_K(M) \
        M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) \
        M(10) M(11) M(12) M(13) M(14) M(15) M(16)

    FM_EM_FOR_K(FM_DEFINE_EM_K)
    #undef FM_DEFINE_EM_K

    #define FM_EM_SWITCH(FN, ARGS) \
        case 2: FN##_2 ARGS; return;   case 3: FN##_3 ARGS; return;   \
        case 4: FN##_4 ARGS; return;   case 5: FN##_5 ARGS; return;   \
        case 6: FN##_6 ARGS; return;   case 7: FN##_7 ARGS; return;   \
        case 8: FN##_8 ARGS; return;   case 9: FN##_9 ARGS; return;   \
        case 10: FN##_10 ARGS; return; case 11: FN##_11 ARGS; return; \
        case 12: FN##_12 ARGS; return; case 13: FN##_13 ARGS; return; \
        case 14: FN##_14 ARGS; return; case 15: FN##_15 ARGS; return; \
        case 16: FN##_16 ARGS; return;

    static inline void fm_em_finalize_p(
            const double *p, double *p_out, double *p_a, double *p_b, size_t K) {
        for (size_t k = 0; k < K; ++k) {
            const double c = p[k], a = p_a[k], b = p_b[k];
            const double denom = c * (a - b) + b;
            p_out[k] = denom > 0.0 ? fm_em_clamp(a * c / denom) : c;
            p_a[k] = 0.0;
            p_b[k] = 0.0;
        }
    }

    #define FM_DEFINE_EM_DISPATCH(SFX, ATTR)                                            \
    static inline ATTR void fm_gl_q_row##SFX(                                           \
            const float *L, const double *p, const double *Q, double *t,                \
            size_t N, size_t K, uint32_t w) {                                           \
        switch (K) {                                                                    \
            FM_EM_SWITCH(fm_gl_q, (L, p, Q, t, N, w))                                   \
            default: fm_gl_q_generic(L, p, Q, t, N, K, w);                              \
        }                                                                               \
    }                                                                                   \
    static inline ATTR void fm_gl_em_row##SFX(                                          \
            const float *L, const double *p, const double *Q, double *t,                \
            double *pa, double *pb, size_t N, size_t K, uint32_t w) {                   \
        switch (K) {                                                                    \
            FM_EM_SWITCH(fm_gl_em, (L, p, Q, t, pa, pb, N, w))                          \
            default: fm_gl_em_generic(L, p, Q, t, pa, pb, N, K, w);                     \
        }                                                                               \
    }                                                                                   \
    static inline ATTR void fm_em_partial##SFX(                                         \
            const double *p, const double *Q, double *q_acc, const uint8_t *G,          \
            size_t N, double *p_a, double *p_b, uint32_t w, size_t K) {                 \
        switch (K) {                                                                    \
            FM_EM_SWITCH(fm_em_partial, (p, Q, q_acc, G, N, p_a, p_b, w))               \
            default: fm_em_partial_generic(p, Q, q_acc, G, N, p_a, p_b, w, K);          \
        }                                                                               \
    }                                                                                   \
    static inline ATTR void fm_q_row##SFX(                                              \
            const double *p, const double *Q, double *q_acc,                            \
            const uint8_t *G, size_t N, uint32_t w, size_t K) {                         \
        switch (K) {                                                                    \
            FM_EM_SWITCH(fm_q_row, (p, Q, q_acc, G, N, w))                              \
            default: fm_q_row_generic(p, Q, q_acc, G, N, w, K);                         \
        }                                                                               \
    }

    FM_INSTANTIATE_X86_FMA(FM_DEFINE_EM_DISPATCH)
    #undef FM_DEFINE_EM_DISPATCH
    #undef FM_EM_SWITCH
    #undef FM_EM_FOR_K

    static inline void fm_gl_q_row(
            const float *L, const double *p, const double *Q, double *t,
            size_t N, size_t K, uint32_t w) {
        FM_DISPATCH_X86_FMA_VOID(fm_gl_q_row, L, p, Q, t, N, K, w);
    }

    static inline void fm_gl_em_row(
            const float *L, const double *p, const double *Q, double *t,
            double *pa, double *pb, size_t N, size_t K, uint32_t w) {
        FM_DISPATCH_X86_FMA_VOID(fm_gl_em_row, L, p, Q, t, pa, pb, N, K, w);
    }

    static inline void fm_em_partial(
            const double *p, const double *Q, double *q_acc, const uint8_t *G,
            size_t N, double *p_a, double *p_b, uint32_t w, size_t K) {
        FM_DISPATCH_X86_FMA_VOID(fm_em_partial, p, Q, q_acc, G, N, p_a, p_b, w, K);
    }

    static inline void fm_q_row(
            const double *p, const double *Q, double *q_acc,
            const uint8_t *G, size_t N, uint32_t w, size_t K) {
        FM_DISPATCH_X86_FMA_VOID(fm_q_row, p, Q, q_acc, G, N, w, K);
    }
    """
    void fm_em_finalize_p(const f64*, f64*, f64*, f64*, size_t) noexcept nogil
    void fm_gl_q_row(const f32*, const f64*, const f64*, f64*, size_t, size_t, u32) noexcept nogil
    void fm_gl_em_row(
        const f32*, const f64*, const f64*, f64*, f64*, f64*, size_t, size_t, u32
    ) noexcept nogil
    void fm_gl_q(const f64*, f64*, size_t, f64, f64, u32) noexcept nogil
    void fm_em_partial(
        const f64*, const f64*, f64*, const u8*, size_t, f64*, f64*, u32, size_t
    ) noexcept nogil
    void fm_q_row(const f64*, const f64*, f64*, const u8*, size_t, u32, size_t) noexcept nogil
    size_t fm_em_workspace_bytes(size_t, size_t) noexcept nogil

cdef const f64 ACC_MIN = 1.0
cdef const f64 ACC_MAX = 100.0
cdef const size_t EM_SCRATCH_BYTES = 1_073_741_824


### Clamp one quasi-Newton acceleration factor
cdef inline f64 _clampA(f64 a) noexcept nogil:
    if not fm_isfinite64(a):
        return ACC_MIN
    return fmax(ACC_MIN, fmin(a, ACC_MAX))


### Raise a native allocation error
cdef int _memoryError() except -1 nogil:
    with gil:
        raise MemoryError("Unable to allocate EM workspace")


### Raise a native input validation error
cdef int _valueError(const char* msg) except -1 nogil:
    with gil:
        raise ValueError(msg.decode("ascii"))


### Validate EM panel, factor, and marker-index dimensions
cdef int _validateEm(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const f64[:, ::1] P, f64[:, ::1] P1,
        const f64[:, ::1] Q, f64[:, ::1] T, const Py_ssize_t N,
        const u32[::1] s, const u32[::1] w,
        const uintptr_t[::1] rows
    ) except -1 nogil:
    cdef:
        bint gl = L is not None
        bint fixed = P1 is None
        bint ordered = True
        Py_ssize_t panel, M, K, j
    if P is None or Q is None or T is None:
        _valueError(b"Missing EM model buffers")
    if not gl and B is None and rows is None:
        _valueError(b"Missing EM genotype panel")
    panel = L.shape[0] if gl else packedCount(B, rows)
    M = panel if s is None else s.shape[0]
    K = Q.shape[1]
    if N < 0:
        _valueError(b"EM dimensions must be positive")
    if M <= 0 or N == 0 or K <= 0:
        return 1
    if (
        N > Q.shape[0] or T.shape[0] < N or T.shape[1] != K or P.shape[1] != K
        or (not fixed and (P1.shape[0] != P.shape[0] or P1.shape[1] != K))
    ):
        _valueError(b"Invalid EM dimensions")
    if gl:
        if L.shape[1] != N or L.shape[2] != 3:
            _valueError(b"Invalid likelihood panel dimensions")
    elif rows is None and B.shape[1] < (N + 3) // 4:
        _valueError(b"Packed genotype row width is too small")
    if w is not None and w.shape[0] != M:
        _valueError(b"Marker indices and weights must have matching lengths")
    if s is None:
        if P.shape[0] < M:
            _valueError(b"P is smaller than the genotype panel")
        return 0
    for j in range(M):
        if <Py_ssize_t>s[j] >= P.shape[0] or <Py_ssize_t>s[j] >= panel:
            _valueError(b"Weighted marker index is outside the panel")
        if not fixed and j and s[j] <= s[j - 1]:
            ordered = False
    if not fixed and not ordered:
        with gil:
            if len(set(s)) != M:
                raise ValueError("Weighted marker indices must be unique")
    return 0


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


### Mask held-out entries in an unpacked genotype span using 64-wide bitmasks
cdef inline void _maskPackedSpan(
        u8* out, const Py_ssize_t n, const Py_ssize_t marker,
        const Py_ssize_t start, const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t i = 0, blk
        uint64_t lo = 0, span = 0, base, mask
    if not fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span):
        return
    base = fm_fold_base(<uint64_t>marker, <uint64_t>start, <uint64_t>N, seed)
    while i < n:
        blk = min(<Py_ssize_t>64, n - i)
        mask = fm_held_mask64(base + <uint64_t>i, <int>blk, lo, span)
        while mask:
            out[i + fm_ctz64(mask)] = 9
            mask &= mask - 1
        i += blk


### Decode one fold-masked packed marker row
cdef inline void _unpackPackedRowFold(
        const u8* row, u8* out, const Py_ssize_t marker,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    _unpackPackedRow(row, out, N)
    _maskPackedSpan(out, N, marker, 0, N, fold, folds, seed)


### Finalize one temporary Q row
cdef inline void _outerAccelQ(
        const f64* q, f64* q_n, f64* q_t, const Py_ssize_t K
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 total = 0.0
        f64 sumQ = 0.0
        f64 a, c
    for k in range(K):
        total += q[k] * q_t[k]
    if total == 0.0:
        for k in range(K):
            q_n[k] = q[k]
            q_t[k] = 0.0
        return
    c = 1.0 / total
    for k in range(K):
        a = clampP(q[k] * q_t[k] * c)
        sumQ += a
        q_n[k] = a
        q_t[k] = 0.0
    for k in range(K):
        q_n[k] /= sumQ


### Estimate the full-data quasi-Newton factor
cdef inline f64 _qn(
        const f64* p0, const f64* p1, const f64* p2, const Py_ssize_t J
    ) noexcept nogil:
    cdef:
        Py_ssize_t j
        f64 sum1 = 0.0
        f64 sum2 = 0.0
        f64 c, u, v
    for j in prange(J, schedule="static"):
        u = p1[j] - p0[j]
        v = p2[j] - p1[j] - u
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
    for j in prange(M, schedule="static"):
        if w[j] == 0:
            continue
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
    for j in prange(J, schedule="static"):
        a = c2 * p1[j] + c1 * p2[j]
        p0[j] = clampP(a)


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
        b = clampP(a)
        sumQ += b
        q0[k] = b
    for k in range(K):
        q0[k] = q0[k] / sumQ


### Apply the full-data P jump
cpdef void jumpP(f64[:, ::1] P, const f64[:, ::1] P1, const f64[:, ::1] P2) noexcept nogil:
    cdef:
        Py_ssize_t J = P.shape[0] * P.shape[1]
        f64 c
    c = _qn(&P[0, 0], &P1[0, 0], &P2[0, 0], J)
    _computeP(&P[0, 0], &P1[0, 0], &P2[0, 0], J, c, 1.0 - c)


### Normalize accumulated Q statistics
cpdef void accelQ(
        const f64[:, ::1] Q, f64[:, ::1] Q1,
        f64[:, ::1] T
    ) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
    for i in prange(N, schedule="static"):
        _outerAccelQ(&Q[i, 0], &Q1[i, 0], &T[i, 0], K)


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
    c1 = _qn(&Q[0, 0], &Q1[0, 0], &Q2[0, 0], N * K)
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
        f64 c = _qn(&P[0, 0], &P1[0, 0], &P2[0, 0], J)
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
        f64 c = _qn(&Q[0, 0], &Q1[0, 0], &Q2[0, 0], N * K)
    for i in prange(N, schedule="static"):
        _computeQ(&Q1[i, 0], &Q1[i, 0], &Q2[i, 0], K, c, 1.0 - c)


### Extrapolate weighted P into the proposal buffer
cpdef void extrapolateW(
        const f64[:, ::1] P, f64[:, ::1] P1, const f64[:, ::1] P2,
        const u32[::1] s, const u32[::1] w
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = s.shape[0]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t j, k, l
        f64 c1, c2
    c1 = _qnW(&s[0], &w[0], &P[0, 0], &P1[0, 0], &P2[0, 0], M, K)
    c2 = 1.0 - c1
    for j in prange(M, schedule="static"):
        if w[j] == 0:
            continue
        l = s[j]
        for k in range(K):
            P1[l, k] = clampP(c2 * P1[l, k] + c1 * P2[l, k])


### Copy accepted bootstrap rows
cpdef void acceptRows(
        f64[:, ::1] P, const f64[:, ::1] candidate, const u32[::1] rows
    ) noexcept nogil:
    cdef Py_ssize_t j, k, row
    for j in prange(rows.shape[0], schedule="static"):
        row = rows[j]
        for k in range(P.shape[1]):
            P[row, k] = candidate[row, k]


### Accumulate one fold-masked likelihood sample span
cdef inline void _likelihoodFoldSpan(
        const f32* gl, const f64* p, const f64* Q, f64* q_t,
        f64* pa, f64* pb, const Py_ssize_t marker, const Py_ssize_t i0,
        const Py_ssize_t count, const Py_ssize_t N, const Py_ssize_t K,
        const u32 w, const bint fixed, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t i, k
        const f32* x
        const f64* q
        f64 h, a = 0.0, b = 0.0, c
    for i in range(count):
        if heldOut(marker, i0 + i, N, fold, folds, seed):
            continue
        x = gl + 3 * i
        if flatLikelihood(x[0], x[1], x[2]):
            continue
        q = Q + i * K
        h = clampP(dotRow(p, q, K))
        fm_em_gl_ratio(x, h, 1.0 - h, &a, &b)
        if fixed:
            fm_gl_q(p, q_t + i * K, K, a, b, w)
        else:
            c = a - b
            for k in range(K):
                pa[k] += q[k] * a
                pb[k] += q[k] * b
                q_t[i * K + k] += <f64>w * (p[k] * c + b)


### Accumulate one marker row inside a marker-owned EM team
cdef inline void _markerStep(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const f64[:, ::1] P, f64[:, ::1] P1, const f64[:, ::1] Q,
        f64* q_thr, f64* p_thr, u8* g_thr, const Py_ssize_t j,
        const Py_ssize_t N, const Py_ssize_t K,
        const u32[::1] s, const u32[::1] w,
        const bint gl, const bint fixed, const bint masked,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed,
        const uintptr_t[::1] rows
    ) noexcept nogil:
    cdef:
        Py_ssize_t k, marker = j if s is None else s[j]
        const f64* p = &P[marker, 0]
        u32 wt = 1 if w is None else w[j]
    if wt == 0:
        if not fixed:
            for k in range(K):
                P1[marker, k] = p[k]
        return
    if gl:
        if not masked:
            if fixed:
                fm_gl_q_row(&L[marker, 0, 0], p, &Q[0, 0], q_thr, N, K, wt)
            else:
                fm_gl_em_row(
                    &L[marker, 0, 0], p, &Q[0, 0], q_thr,
                    &p_thr[0], &p_thr[K], N, K, wt
                )
                fm_em_finalize_p(p, &P1[marker, 0], &p_thr[0], &p_thr[K], K)
        else:
            _likelihoodFoldSpan(
                &L[marker, 0, 0], p, &Q[0, 0], q_thr,
                NULL if fixed else &p_thr[0], NULL if fixed else &p_thr[K],
                marker, 0, N, N, K, wt, fixed, fold, folds, seed
            )
            if not fixed:
                fm_em_finalize_p(p, &P1[marker, 0], &p_thr[0], &p_thr[K], K)
        return
    if masked:
        _unpackPackedRowFold(packedRow(B, rows, marker), g_thr, marker, N, fold, folds, seed)
    else:
        _unpackPackedRow(packedRow(B, rows, marker), g_thr, N)
    if fixed:
        fm_q_row(p, &Q[0, 0], q_thr, g_thr, N, wt, K)
    else:
        fm_em_partial(p, &Q[0, 0], q_thr, g_thr, N, &p_thr[0], &p_thr[K], wt, K)
        fm_em_finalize_p(p, &P1[marker, 0], &p_thr[0], &p_thr[K], K)


### Form one marker-owned packed or likelihood EM map
cdef int _markerEm(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const f64[:, ::1] P, f64[:, ::1] P1,
        const f64[:, ::1] Q, f64[:, ::1] T, const Py_ssize_t N,
        const u32[::1] s=None, const u32[::1] w=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) except -1 nogil:
    cdef:
        bint gl = L is not None
        bint fixed = P1 is None
        bint masked = fold >= 0 and folds > 0
        Py_ssize_t M = 0, K = 0, n_q = 0, g_stride = 0, p_stride = 0, q_stride = 0
        Py_ssize_t j, x, blk, b, e
        int tid = 0, n_thr
        u8* g_thr = NULL
        u8* g_all = NULL
        f64* p_thr = NULL
        f64* q_thr = NULL
        f64* p_all = NULL
        f64* q_all = NULL
        f64* t = NULL
    if P is None or Q is None or T is None:
        _valueError(b"Missing EM model buffers")
    if not gl and B is None and rows is None:
        _valueError(b"Missing EM genotype panel")
    M = (L.shape[0] if gl else packedCount(B, rows)) if s is None else s.shape[0]
    if M <= 0:
        return 0
    K = Q.shape[1]
    n_thr = _emWorkers(N, K, M)
    if _validateEm(B, L, P, P1, Q, T, N, s, w, rows):
        return 0
    n_q = N * K
    g_stride = (N + 127) & ~127
    p_stride = (2 * K + 15) & ~15
    q_stride = (n_q + 15) & ~15
    t = &T[0, 0]
    g_all = NULL if gl else <u8*>calloc(<size_t>n_thr * <size_t>g_stride, sizeof(u8))
    p_all = NULL if fixed else <f64*>calloc(<size_t>n_thr * <size_t>p_stride, sizeof(f64))
    q_all = <f64*>calloc(<size_t>n_thr * <size_t>q_stride, sizeof(f64))
    if (not gl and g_all is NULL) or (q_all is NULL) or (not fixed and p_all is NULL):
        free(p_all)
        free(q_all)
        free(g_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        p_thr = NULL if fixed else &p_all[tid * p_stride]
        q_thr = &q_all[tid * q_stride]
        g_thr = NULL if gl else &g_all[tid * g_stride]
        for j in prange(M, schedule="static"):
            _markerStep(
                B, L, P, P1, Q, q_thr, p_thr, g_thr, j, N, K,
                s, w, gl, fixed, masked, fold, folds, seed, rows
            )
    for blk in prange((n_q + 255) // 256, schedule="static"):
        b = blk * 256
        e = min(b + 256, n_q)
        for tid in range(n_thr):
            for x in range(b, e):
                t[x] += q_all[tid * q_stride + x]
    free(p_all)
    free(q_all)
    free(g_all)
    return 0


### Form one packed full, indexed, weighted, or fixed-P EM map
cpdef int accelPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const Py_ssize_t N,
        const u32[::1] s=None, const u32[::1] w=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) except -1 nogil:
    return _markerEm(B, None, P, P1, Q, T, N, s, w, fold, folds, seed, rows)


### Form one likelihood full, indexed, weighted, or fixed-P EM map
cpdef int accelLikelihood(
        const f32[:, :, ::1] G, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q,
        f64[:, ::1] T, const u32[::1] s=None, const u32[::1] w=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _markerEm(None, G, P, P1, Q, T, 0 if Q is None else Q.shape[0], s, w, fold, folds, seed)


### Accumulate a genotype tile with sample-owned Q reductions
cdef int _tiledEm(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const Py_ssize_t N, const u32[::1] s=None, const u32[::1] weights=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) except -1 nogil:
    cdef:
        bint gl = L is not None
        Py_ssize_t M = 0, K = 0
        Py_ssize_t c, n_blk, m_blocks, g_stride, p_stride, chunks
        Py_ssize_t mb, nb, b, e, beg, end, j, marker, z, i, k, x, r
        int tid, n_thr, n_use
        bint fixed = P1 is None
        bint masked = fold >= 0 and folds > 0
        bint weighted = weights is not None
        u32 w
        u8* g_all
        u8* g_buf
        f64* p_all
        f64* pa
    if _validateEm(B, L, P, P1, Q, T, N, s, weights, rows):
        return 0
    M = (L.shape[0] if gl else packedCount(B, rows)) if s is None else s.shape[0]
    K = Q.shape[1]
    c = min(128, max(1, _EM_DATA_TILE_BYTES // (12 * N if gl else (N + 3) // 4)))
    n_blk = min(4096, max(16, _EM_STATS_TILE_BYTES // (8 * K)))
    m_blocks = (M + c - 1) // c

    # Align packed decode blocks to BED bytes
    n_blk -= n_blk & 3
    g_stride = (n_blk + 127) & ~127
    p_stride = (c * 2 * K + 15) & ~15
    chunks = (N + 15) // 16
    mb = nb = b = e = beg = end = j = marker = z = i = k = x = r = 0
    tid = 0
    w = 1
    g_buf = NULL
    pa = NULL
    n_use = min(N, omp.omp_get_max_threads())
    n_thr = n_use
    g_all = <u8*>calloc(<size_t>n_use * <size_t>g_stride, sizeof(u8)) if not gl else NULL
    p_all = NULL if fixed else <f64*>calloc(<size_t>n_use * <size_t>p_stride, sizeof(f64))
    if (not gl and g_all is NULL) or (not fixed and p_all is NULL):
        free(g_all)
        free(p_all)
        _memoryError()
    with nogil, parallel(num_threads=n_use):
        # Reuse workers and buffers across marker blocks
        tid = omp.omp_get_thread_num()
        n_thr = omp.omp_get_num_threads()
        g_buf = NULL if gl else &g_all[tid * g_stride]
        pa = NULL
        if N >= 16 * n_thr:
            beg = min(N, (chunks * tid // n_thr) * 16)
            end = N if tid + 1 == n_thr else min(N, (chunks * (tid + 1) // n_thr) * 16)
        else:
            beg = N * tid // n_thr
            end = N * (tid + 1) // n_thr
        for mb in range(m_blocks):
            b = mb * c
            e = min(b + c, M)
            if not fixed:
                for x in range(c * 2 * K):
                    p_all[tid * p_stride + x] = 0.0
            for nb in range((end - beg + n_blk - 1) // n_blk):
                z = beg + nb * n_blk
                r = min(n_blk, end - z)
                for j in range(b, e):
                    marker = j if s is None else s[j]
                    w = weights[j] if weighted else 1
                    if w == 0:
                        continue
                    pa = NULL if fixed else &p_all[tid * p_stride + (j - b) * 2 * K]
                    if gl:
                        if not masked:
                            if fixed:
                                fm_gl_q_row(
                                    &L[marker, z, 0], &P[marker, 0], &Q[z, 0],
                                    &T[z, 0], r, K, w
                                )
                            else:
                                fm_gl_em_row(
                                    &L[marker, z, 0], &P[marker, 0], &Q[z, 0],
                                    &T[z, 0], pa, pa + K, r, K, w
                                )
                        else:
                            _likelihoodFoldSpan(
                                &L[marker, z, 0], &P[marker, 0], &Q[z, 0], &T[z, 0],
                                pa, NULL if fixed else pa + K,
                                marker, z, r, N, K, w, fixed, fold, folds, seed
                            )
                        continue
                    i = 0
                    while i < r and ((z + i) & 3):
                        g_buf[i] = decodePacked(packedRow(B, rows, marker), z + i)
                        i = i + 1
                    if i < r:
                        _unpackPackedRow(
                            packedRow(B, rows, marker) + ((z + i) >> 2), g_buf + i, r - i
                        )
                    if masked:
                        _maskPackedSpan(g_buf, r, marker, z, N, fold, folds, seed)
                    if fixed:
                        fm_q_row(&P[marker, 0], &Q[z, 0], &T[z, 0], g_buf, r, w, K)
                    else:
                        fm_em_partial(&P[marker, 0], &Q[z, 0], &T[z, 0], g_buf, r, pa, pa + K, w, K)
            if not fixed:
                # Reduce P in a fixed worker order
                fm_barrier()
                for j in range((e - b) * tid // n_thr, (e - b) * (tid + 1) // n_thr):
                    marker = b + j if s is None else s[b + j]
                    for i in range(1, n_thr):
                        for k in range(2 * K):
                            p_all[j * 2 * K + k] += p_all[i * p_stride + j * 2 * K + k]
                    fm_em_finalize_p(
                        &P[marker, 0], &P1[marker, 0],
                        &p_all[j * 2 * K], &p_all[j * 2 * K + K], K
                    )
                if mb + 1 < m_blocks:
                    fm_barrier()
    free(g_all)
    free(p_all)
    return 0


### Apply one packed full, indexed, or weighted tiled EM map
cpdef int tiledPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const Py_ssize_t N, const u32[::1] s=None, const u32[::1] weights=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) except -1 nogil:
    return _tiledEm(B, None, P, P1, Q, T, N, s, weights, fold, folds, seed, rows)


### Apply one likelihood full, indexed, or weighted tiled EM map
cpdef int tiledLikelihood(
        const f32[:, :, ::1] L, const f64[:, ::1] P,
        f64[:, ::1] P1, const f64[:, ::1] Q, f64[:, ::1] T,
        const u32[::1] s=None, const u32[::1] weights=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) except -1 nogil:
    return _tiledEm(
        None, L, P, P1, Q, T, 0 if Q is None else Q.shape[0], s, weights, fold, folds, seed
    )
