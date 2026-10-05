# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Shared packed-genotype, likelihood, and utility kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport fabs, fmax, fmin, isfinite, log, pow
from libc.stdint cimport uint8_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free, malloc
from fastmixture2.packed cimport decodePacked, entryFold, flatLikelihood, heldOut
from fastmixture2.threads cimport fm_blas_init, fm_blas_serial

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64


### Apply a new CPU budget to an already loaded native runtime
def setThreads(int n):
    if n < 1:
        raise ValueError("Please select at least one thread")
    omp.omp_set_num_threads(n)
    omp.omp_set_dynamic(0)
    omp.omp_set_max_active_levels(1)

    # Accelerate has no runtime API for an arbitrary thread cap
    if fm_blas_init():
        fm_blas_serial()

cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>
    #include <string.h>

    // Read one float payload without fast-math sign assumptions.
    static inline uint32_t fm_float_bits(float x) {
        uint32_t bits;
        memcpy(&bits, &x, sizeof(bits));
        return bits;
    }

    // Validate one triplet through IEEE payloads under fast-math.
    static inline int fm_likelihood_triplet_valid(
            float a, float b, float c, int allow_signed_zero) {
        const float values[3] = {a, b, c};
        for (int i = 0; i < 3; ++i) {
            const uint32_t bits = fm_float_bits(values[i]);
            if ((bits & 0x7f800000U) == 0x7f800000U
                    || ((bits & 0x80000000U)
                        && (!allow_signed_zero || (bits & 0x7fffffffU) != 0U))) {
                return 0;
            }
        }
        const double total = (double)a + (double)b + (double)c;
        return total >= 0.999999 && total <= 1.000001;
    }

    // Clear the sign payload only when a float is exactly zero.
    static inline float fm_canonical_zero(float x) {
        uint32_t bits = fm_float_bits(x);
        if ((bits & 0x7fffffffU) == 0U) {
            bits = 0U;
            memcpy(&x, &bits, sizeof(bits));
        }
        return x;
    }

    #define FM_H_DOT_2(p, q) ((p)[0] * (q)[0] + (p)[1] * (q)[1])
    #define FM_H_DOT_3(p, q) (FM_H_DOT_2(p, q) + (p)[2] * (q)[2])
    #define FM_H_DOT_4(p, q) (FM_H_DOT_3(p, q) + (p)[3] * (q)[3])
    #define FM_H_DOT_5(p, q) (FM_H_DOT_4(p, q) + (p)[4] * (q)[4])
    #define FM_H_DOT_6(p, q) (FM_H_DOT_5(p, q) + (p)[5] * (q)[5])
    #define FM_H_DOT_7(p, q) (FM_H_DOT_6(p, q) + (p)[6] * (q)[6])
    #define FM_H_DOT_8(p, q) (FM_H_DOT_7(p, q) + (p)[7] * (q)[7])
    #define FM_H_DOT_9(p, q) (FM_H_DOT_8(p, q) + (p)[8] * (q)[8])
    #define FM_H_DOT_10(p, q) (FM_H_DOT_9(p, q) + (p)[9] * (q)[9])
    #define FM_H_DOT_11(p, q) (FM_H_DOT_10(p, q) + (p)[10] * (q)[10])
    #define FM_H_DOT_12(p, q) (FM_H_DOT_11(p, q) + (p)[11] * (q)[11])
    #define FM_H_DOT_13(p, q) (FM_H_DOT_12(p, q) + (p)[12] * (q)[12])
    #define FM_H_DOT_14(p, q) (FM_H_DOT_13(p, q) + (p)[13] * (q)[13])
    #define FM_H_DOT_15(p, q) (FM_H_DOT_14(p, q) + (p)[14] * (q)[14])
    #define FM_H_DOT_16(p, q) (FM_H_DOT_15(p, q) + (p)[15] * (q)[15])

    #define FM_DEFINE_H_ROW(K)                                             \
    static inline void fm_h_row_##K(                                       \
            const double *q_matrix, const double *p,                       \
            double *h, size_t samples) {                                   \
        for (size_t i = 0; i < samples; ++i) {                             \
            const double *q = q_matrix + i * K;                            \
            h[i] = FM_H_DOT_##K(p, q);                                     \
        }                                                                  \
    }

    FM_DEFINE_H_ROW(2)
    FM_DEFINE_H_ROW(3)
    FM_DEFINE_H_ROW(4)
    FM_DEFINE_H_ROW(5)
    FM_DEFINE_H_ROW(6)
    FM_DEFINE_H_ROW(7)
    FM_DEFINE_H_ROW(8)
    FM_DEFINE_H_ROW(9)
    FM_DEFINE_H_ROW(10)
    FM_DEFINE_H_ROW(11)
    FM_DEFINE_H_ROW(12)
    FM_DEFINE_H_ROW(13)
    FM_DEFINE_H_ROW(14)
    FM_DEFINE_H_ROW(15)
    FM_DEFINE_H_ROW(16)

    #ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
    static inline int fm_vector_log_available(void) { return 1; }
    static inline void fm_vector_logs(
            double *h, double *log_h, double *log_c, size_t n) {
        const int count = (int)n;
        vvlog(log_h, h, &count);
        for (size_t i = 0; i < n; ++i) h[i] = 1.0 - h[i];
        vvlog(log_c, h, &count);
    }
    #elif defined(__linux__)
    static inline int fm_vector_log_available(void) { return 1; }
    static inline void fm_vector_logs(
            double *h, double *log_h, double *log_c, size_t n) {
        #pragma omp simd
        for (size_t i = 0; i < n; ++i) log_h[i] = log(h[i]);
        #pragma omp simd
        for (size_t i = 0; i < n; ++i) {
            log_c[i] = log(1.0 - h[i]);
        }
    }
    #else
    static inline int fm_vector_log_available(void) { return 0; }
    static inline void fm_vector_logs(
            double *h, double *log_h, double *log_c, size_t n) {
        (void)h;
        (void)log_h;
        (void)log_c;
        (void)n;
    }
    #endif

    static inline void fm_log_values(const double *x, double *out, size_t n) {
        #ifdef __APPLE__
        const int count = (int)n;
        vvlog(out, x, &count);
        #else
        #pragma omp simd
        for (size_t i = 0; i < n; ++i) out[i] = log(x[i]);
        #endif
    }

    // Group positive likelihoods before the vector logarithm.
    static inline double fm_log_products(
            double *x, double *out, size_t n, size_t group) {
        size_t count = 0;
        double extra = 0.0;
        for (size_t i = 0; i < n; i += group) {
            const size_t end = i + group < n ? i + group : n;
            double prod = 1.0;
            for (size_t j = i; j < end; ++j) prod *= x[j];
            if (prod < 1e-280) {
                // Preserve tiny terms when their product underflows.
                for (size_t j = i; j < end; ++j) extra += log(x[j]);
                prod = 1.0;
            }
            x[count++] = prod;
        }
        fm_log_values(x, out, count);
        for (size_t i = 0; i < count; ++i) extra += out[i];
        return extra;
    }

    static inline void fm_call_values(
            const unsigned char *__restrict g, double *__restrict h,
            size_t n, int missing) {
        #pragma omp simd
        for (size_t i = 0; i < n; ++i) {
            const double a = h[i], u = 1.0 - a;
            h[i] = missing && g[i] == 9 ? 1.0 :
                (g[i] > 0 ? a : u) * (g[i] > 1 ? a : u);
        }
    }

    // Specialize weighting before the parallel reduction.
    #define FM_DEFINE_ZAL_PRODUCTS(NAME, WEIGHTED)                          \
    static inline void NAME(                                               \
            const float *up, const float *vp, size_t jp,                    \
            const float *uq, const float *vq, size_t jq,                    \
            int depth, int sel, double *gram, double *rhs,                  \
            const uint32_t *weights, size_t components) {                  \
        double a[9] = {0.0};                                               \
        double b[3] = {0.0};                                               \
        const size_t total = jp + jq;                                      \
        _Pragma("omp parallel for schedule(static) reduction(+:a[:9],b[:3])") \
        for (size_t col = 0; col < total; ++col) {                          \
            const int p_side = col < jp;                                  \
            const double wt = WEIGHTED && p_side                          \
                ? (double)weights[col / components] : 1.0;                \
            if (WEIGHTED && wt == 0.0) continue;                           \
            const float *u = p_side ? up : uq;                             \
            const float *v = p_side ? vp : vq;                             \
            const size_t width = p_side ? jp : jq;                         \
            const size_t j = p_side ? col : col - jp;                      \
            const double ref = u[(size_t)sel * width + j];                 \
            for (int row = 0; row < depth; ++row) {                         \
                const double x = WEIGHTED                                 \
                    ? wt * (double)u[(size_t)row * width + j]              \
                    : (double)u[(size_t)row * width + j];                  \
                b[row] -= x * ref;                                        \
                for (int k = 0; k < depth; ++k) {                          \
                    const size_t idx = (size_t)k * width + j;              \
                    a[row * depth + k] += x * (u[idx] - v[idx]);           \
                }                                                        \
            }                                                            \
        }                                                                \
        for (int row = 0; row < depth; ++row) {                            \
            rhs[row] = b[row];                                            \
            for (int k = 0; k < depth; ++k) {                              \
                gram[row * depth + k] = a[row * depth + k];                \
            }                                                            \
        }                                                                \
    }

    FM_DEFINE_ZAL_PRODUCTS(fm_zal_products, 0)
    FM_DEFINE_ZAL_PRODUCTS(fm_zal_products_w, 1)
    #undef FM_DEFINE_ZAL_PRODUCTS
    """
    int fm_likelihood_triplet_valid(f32, f32, f32, int) noexcept nogil
    f32 fm_canonical_zero(f32) noexcept nogil
    void fm_h_row_2(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_3(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_4(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_5(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_6(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_7(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_8(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_9(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_10(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_11(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_12(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_13(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_14(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_15(const f64*, const f64*, f64*, size_t) noexcept nogil
    void fm_h_row_16(const f64*, const f64*, f64*, size_t) noexcept nogil
    int fm_vector_log_available() noexcept nogil
    void fm_vector_logs(f64*, f64*, f64*, size_t) noexcept nogil
    void fm_log_values(const f64*, f64*, size_t) noexcept nogil
    f64 fm_log_products(f64*, f64*, size_t, size_t) noexcept nogil
    void fm_call_values(const u8*, f64*, size_t, int) noexcept nogil
    void fm_zal_products(
        const f32*, const f32*, size_t, const f32*, const f32*, size_t,
        int, int, f64*, f64*, const u32*, size_t
    ) noexcept nogil
    void fm_zal_products_w(
        const f32*, const f32*, size_t, const f32*, const f32*, size_t,
        int, int, f64*, f64*, const u32*, size_t
    ) noexcept nogil

# Cache decimal scales once for scientific-notation likelihoods
cdef f64[617] _DECIMAL_SCALE
for _exp in range(-308, 309):
    _DECIMAL_SCALE[_exp + 308] = pow(10.0, <f64>_exp)
del _exp

cdef const f64 PRO_MIN = 1e-5
cdef const f64 PRO_MAX = 1.0 - 1e-5
cdef const f64 DEV_MIN = 1e-10
# Keep blocks divisible by four for packed byte offsets
cdef const Py_ssize_t LIKELIHOOD_SAMPLE_BLOCK = 65_536
cdef const size_t SHARED_SCRATCH_BYTES = 536_870_912


### Raise a native allocation error
cdef int _memoryError() except -1 nogil:
    with gil:
        raise MemoryError("Unable to allocate shared kernel workspace")


### Check thread workspace size without overflow
cdef int _workspaceSize(
        size_t* out, const size_t n, const size_t width,
        const size_t item
    ) except -1 nogil:
    cdef:
        size_t top = <size_t>(-1)
        size_t count
    if width != 0 and n > top // width:
        _memoryError()
    count = n * width
    if item != 0 and count > top // item:
        _memoryError()
    out[0] = count * item
    return 0


### Bound private workspaces by rows and a shared scratch budget
cdef inline int _sharedWorkers(
        const Py_ssize_t n, const size_t width,
        const size_t item, const size_t copies
    ) except -1 nogil:
    cdef:
        size_t top = <size_t>(-1)
        size_t mem
        size_t lim
        int n_thr = omp.omp_get_max_threads()
    if width != 0 and item > top // width:
        _memoryError()
    mem = width * item
    if mem != 0 and copies > top // mem:
        _memoryError()
    mem *= copies
    lim = SHARED_SCRATCH_BYTES // mem if mem else <size_t>n_thr
    if lim < <size_t>n_thr:
        n_thr = <int>lim
    if n < n_thr:
        n_thr = <int>n
    return max(1, n_thr)


### Clamp one probability into the parameter box
cdef inline f64 _clampP(f64 a) noexcept nogil:
    return fmax(PRO_MIN, fmin(a, PRO_MAX))


### Clamp one likelihood probability away from zero
cdef inline f64 _clampD(f64 a) noexcept nogil:
    return fmax(DEV_MIN, a)


### Dispatch one K-specialized probability row
cdef inline bint _specializedH(
        const f64* q, const f64* p, f64* h,
        const Py_ssize_t N, const Py_ssize_t K
    ) noexcept nogil:
    if K == 2:
        fm_h_row_2(q, p, h, N)
    elif K == 3:
        fm_h_row_3(q, p, h, N)
    elif K == 4:
        fm_h_row_4(q, p, h, N)
    elif K == 5:
        fm_h_row_5(q, p, h, N)
    elif K == 6:
        fm_h_row_6(q, p, h, N)
    elif K == 7:
        fm_h_row_7(q, p, h, N)
    elif K == 8:
        fm_h_row_8(q, p, h, N)
    elif K == 9:
        fm_h_row_9(q, p, h, N)
    elif K == 10:
        fm_h_row_10(q, p, h, N)
    elif K == 11:
        fm_h_row_11(q, p, h, N)
    elif K == 12:
        fm_h_row_12(q, p, h, N)
    elif K == 13:
        fm_h_row_13(q, p, h, N)
    elif K == 14:
        fm_h_row_14(q, p, h, N)
    elif K == 15:
        fm_h_row_15(q, p, h, N)
    elif K == 16:
        fm_h_row_16(q, p, h, N)
    else:
        return False
    return True


### Count observed alleles for one decoded sample
cdef inline f64 _countDecodedSample(
        const u8* G, const Py_ssize_t M, const Py_ssize_t N,
        const Py_ssize_t n
    ) noexcept nogil:
    cdef:
        Py_ssize_t j
        f64 count = 0.0
    for j in range(M):
        if G[j * N + n] != 9:
            count += 2.0
    return count


### Estimate one packed frequency and optionally count sample missingness
cdef inline f32 _packedFrequency(
        const u8* row, u32* missing,
        const Py_ssize_t N, const f32 empty
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t i = 0
        uint64_t count = 0
        uint64_t alleles = 0

    # Decode four adjacent samples per packed byte
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = recode[byte & 3]
        if geno != 9:
            count += geno
            alleles += 2
        elif missing is not NULL:
            missing[i] += 1
        geno = recode[(byte >> 2) & 3]
        if geno != 9:
            count += geno
            alleles += 2
        elif missing is not NULL:
            missing[i + 1] += 1
        geno = recode[(byte >> 4) & 3]
        if geno != 9:
            count += geno
            alleles += 2
        elif missing is not NULL:
            missing[i + 2] += 1
        geno = recode[byte >> 6]
        if geno != 9:
            count += geno
            alleles += 2
        elif missing is not NULL:
            missing[i + 3] += 1
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        if geno != 9:
            count += geno
            alleles += 2
        elif missing is not NULL:
            missing[i] += 1
        i += 1
    return <f32>(<f64>count / <f64>alleles) if alleles > 0 else empty


### Estimate one fold-masked packed marker frequency
cdef inline f32 _packedFrequencyFold(
        const u8* row, const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed, const f32 empty
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t i = 0
        uint64_t count = 0
        uint64_t alleles = 0
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = recode[byte & 3]
        if geno != 9 and not heldOut(marker, i, N, fold, folds, seed):
            count += geno
            alleles += 2
        geno = recode[(byte >> 2) & 3]
        if geno != 9 and not heldOut(marker, i + 1, N, fold, folds, seed):
            count += geno
            alleles += 2
        geno = recode[(byte >> 4) & 3]
        if geno != 9 and not heldOut(marker, i + 2, N, fold, folds, seed):
            count += geno
            alleles += 2
        geno = recode[byte >> 6]
        if geno != 9 and not heldOut(marker, i + 3, N, fold, folds, seed):
            count += geno
            alleles += 2
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        if geno != 9 and not heldOut(marker, i, N, fold, folds, seed):
            count += geno
            alleles += 2
        i += 1
    return <f32>(<f64>count / <f64>alleles) if alleles > 0 else empty


### Evaluate one packed marker likelihood
cdef inline f64 _packedLikelihood(
        const u8* row, f64* h, const Py_ssize_t N, const bint missing
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t i = 0
        Py_ssize_t b
        f64 L = 0.0
        f64 d
    for b in range(N >> 2):
        byte = row[b]
        geno = recode[byte & 3]
        if (not missing) or geno != 9:
            d = <f64>geno
            L += d * log(h[i]) + (2.0 - d) * log(1.0 - h[i])
        geno = recode[(byte >> 2) & 3]
        if (not missing) or geno != 9:
            d = <f64>geno
            L += d * log(h[i + 1]) + (2.0 - d) * log(1.0 - h[i + 1])
        geno = recode[(byte >> 4) & 3]
        if (not missing) or geno != 9:
            d = <f64>geno
            L += d * log(h[i + 2]) + (2.0 - d) * log(1.0 - h[i + 2])
        geno = recode[byte >> 6]
        if (not missing) or geno != 9:
            d = <f64>geno
            L += d * log(h[i + 3]) + (2.0 - d) * log(1.0 - h[i + 3])
        i += 4
    if i < N:
        byte = row[N >> 2]
        while i < N:
            geno = recode[byte & 3]
            if (not missing) or geno != 9:
                d = <f64>geno
                L += d * log(h[i]) + (2.0 - d) * log(1.0 - h[i])
            i += 1
            byte >>= 2
    return L


### Initialize one random Q row
cdef inline void _begQ(f64* q, const u8 y, const Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 sumQ = 0.0
        f64 a
    if y > 0:
        for k in range(K):
            q[k] = PRO_MAX if k == (y - 1) else PRO_MIN
    for k in range(K):
        a = q[k]
        q[k] = _clampP(a)
        sumQ += q[k]
    for k in range(K):
        q[k] /= sumQ


### Initialize one supervised Q row
cdef inline void _setQ(f64* q, const u8 y, const Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 sumQ = 0.0
    for k in range(K):
        q[k] = PRO_MAX if k == y else PRO_MIN
        sumQ += q[k]
    for k in range(K):
        q[k] /= sumQ


### Compute sample probabilities for one marker
cdef inline void _computeH(
        const f64* Q, const f64* p, f64* h,
        const Py_ssize_t N, const Py_ssize_t K
    ) noexcept nogil:
    cdef:
        const f64* q
        Py_ssize_t i, k
        f64 z
    for i in range(N):
        q = &Q[i * K]
        z = 0.0
        for k in range(K):
            z += p[k] * q[k]
        h[i] = z


### Compute one P/Q allele frequency
cdef inline f64 _computeI(const f64* p, const f64* q, const Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 h = 0.0
    for k in range(K):
        h += p[k] * q[k]
    return h


### Compute one complete decoded likelihood row
cdef inline f64 _computeL(const u8* g, f64* h, const Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t i
        f64 r = 0.0
        f64 d
    for i in range(N):
        d = <f64>g[i]
        r += d * log(h[i]) + (2.0 - d) * log(1.0 - h[i])
    return r


### Compute one missing-aware decoded likelihood row
cdef inline f64 _computeM(const u8* g, f64* h, const Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t i
        f64 r = 0.0
        f64 d
    for i in range(N):
        d = <f64>g[i]
        r += d * log(h[i]) + (2.0 - d) * log(1.0 - h[i]) if g[i] != 9 else 0.0
    return r


### Compute one vectorized decoded likelihood row
cdef inline f64 _computeVectorL(
        const u8* g, f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t N
    ) noexcept nogil:
    fm_call_values(g, h, N, False)
    return fm_log_products(h, log_h, N, 16)


### Compute one missing-aware vector likelihood row
cdef inline f64 _computeVectorM(
        const u8* g, f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t N
    ) noexcept nogil:
    fm_call_values(g, h, N, True)
    return fm_log_products(h, log_h, N, 16)


### Compute one vectorized packed likelihood row
cdef inline f64 _packedVectorL(
        const u8* row, f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t N
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte
        Py_ssize_t i = 0
        Py_ssize_t b
        f64 res = 0.0
        f64 d
    fm_vector_logs(h, log_h, log_c, N)
    for b in range(N >> 2):
        byte = row[b]
        d = <f64>recode[byte & 3]
        res += d * log_h[i] + (2.0 - d) * log_c[i]
        d = <f64>recode[(byte >> 2) & 3]
        res += d * log_h[i + 1] + (2.0 - d) * log_c[i + 1]
        d = <f64>recode[(byte >> 4) & 3]
        res += d * log_h[i + 2] + (2.0 - d) * log_c[i + 2]
        d = <f64>recode[byte >> 6]
        res += d * log_h[i + 3] + (2.0 - d) * log_c[i + 3]
        i += 4
    if i < N:
        byte = row[N >> 2]
        while i < N:
            d = <f64>recode[byte & 3]
            res += d * log_h[i] + (2.0 - d) * log_c[i]
            i += 1
            byte >>= 2
    return res


### Compute one missing-aware packed vector row
cdef inline f64 _packedVectorM(
        const u8* row, f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t N
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t i = 0
        Py_ssize_t b
        f64 res = 0.0
        f64 d
    fm_vector_logs(h, log_h, log_c, N)
    for b in range(N >> 2):
        byte = row[b]
        geno = recode[byte & 3]
        if geno != 9:
            d = <f64>geno
            res += d * log_h[i] + (2.0 - d) * log_c[i]
        geno = recode[(byte >> 2) & 3]
        if geno != 9:
            d = <f64>geno
            res += d * log_h[i + 1] + (2.0 - d) * log_c[i + 1]
        geno = recode[(byte >> 4) & 3]
        if geno != 9:
            d = <f64>geno
            res += d * log_h[i + 2] + (2.0 - d) * log_c[i + 2]
        geno = recode[byte >> 6]
        if geno != 9:
            d = <f64>geno
            res += d * log_h[i + 3] + (2.0 - d) * log_c[i + 3]
        i += 4
    if i < N:
        byte = row[N >> 2]
        while i < N:
            geno = recode[byte & 3]
            if geno != 9:
                d = <f64>geno
                res += d * log_h[i] + (2.0 - d) * log_c[i]
            i += 1
            byte >>= 2
    return res


### Evaluate one vectorized fold-masked range
cdef inline f64 _packedVectorFoldRange(
        const u8* row, f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t marker,
        const Py_ssize_t n0, const Py_ssize_t n,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t off = 0
        Py_ssize_t s = n0
        f64 res = 0.0
        f64 d
    fm_vector_logs(h, log_h, log_c, n)
    while off < n and (s & 3):
        geno = decodePacked(row, s)
        if geno != 9 and not heldOut(marker, s, N, fold, folds, seed):
            d = <f64>geno
            res += d * log_h[off] + (2.0 - d) * log_c[off]
        off += 1
        s += 1
    while off + 4 <= n:
        byte = row[s >> 2]
        geno = recode[byte & 3]
        if geno != 9 and not heldOut(marker, s, N, fold, folds, seed):
            d = <f64>geno
            res += d * log_h[off] + (2.0 - d) * log_c[off]
        geno = recode[(byte >> 2) & 3]
        if geno != 9 and not heldOut(marker, s + 1, N, fold, folds, seed):
            d = <f64>geno
            res += d * log_h[off + 1] + (2.0 - d) * log_c[off + 1]
        geno = recode[(byte >> 4) & 3]
        if geno != 9 and not heldOut(marker, s + 2, N, fold, folds, seed):
            d = <f64>geno
            res += d * log_h[off + 2] + (2.0 - d) * log_c[off + 2]
        geno = recode[byte >> 6]
        if geno != 9 and not heldOut(marker, s + 3, N, fold, folds, seed):
            d = <f64>geno
            res += d * log_h[off + 3] + (2.0 - d) * log_c[off + 3]
        off += 4
        s += 4
    while off < n:
        geno = decodePacked(row, s)
        if geno != 9 and not heldOut(marker, s, N, fold, folds, seed):
            d = <f64>geno
            res += d * log_h[off] + (2.0 - d) * log_c[off]
        off += 1
        s += 1
    return res


### Evaluate one scalar fold-masked sample range
cdef inline f64 _packedLikelihoodFoldRange(
        const u8* row, f64* h, const Py_ssize_t marker,
        const Py_ssize_t n0, const Py_ssize_t n,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t off = 0
        Py_ssize_t s = n0
        f64 res = 0.0
        f64 d
    while off < n and (s & 3):
        geno = decodePacked(row, s)
        if geno != 9 and not heldOut(marker, s, N, fold, folds, seed):
            d = <f64>geno
            res += d * log(h[off]) + (2.0 - d) * log(1.0 - h[off])
        off += 1
        s += 1
    while off + 4 <= n:
        byte = row[s >> 2]
        geno = recode[byte & 3]
        if geno != 9 and not heldOut(marker, s, N, fold, folds, seed):
            d = <f64>geno
            res += d * log(h[off]) + (2.0 - d) * log(1.0 - h[off])
        geno = recode[(byte >> 2) & 3]
        if geno != 9 and not heldOut(marker, s + 1, N, fold, folds, seed):
            d = <f64>geno
            res += d * log(h[off + 1]) + (2.0 - d) * log(1.0 - h[off + 1])
        geno = recode[(byte >> 4) & 3]
        if geno != 9 and not heldOut(marker, s + 2, N, fold, folds, seed):
            d = <f64>geno
            res += d * log(h[off + 2]) + (2.0 - d) * log(1.0 - h[off + 2])
        geno = recode[byte >> 6]
        if geno != 9 and not heldOut(marker, s + 3, N, fold, folds, seed):
            d = <f64>geno
            res += d * log(h[off + 3]) + (2.0 - d) * log(1.0 - h[off + 3])
        off += 4
        s += 4
    while off < n:
        geno = decodePacked(row, s)
        if geno != 9 and not heldOut(marker, s, N, fold, folds, seed):
            d = <f64>geno
            res += d * log(h[off]) + (2.0 - d) * log(1.0 - h[off])
        off += 1
        s += 1
    return res


### Evaluate packed likelihood in sample blocks
cdef inline f64 _packedLoglikeBlocked(
        const u8* row, const f64* Q, const f64* p,
        f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t N, const Py_ssize_t K,
        const Py_ssize_t blk, const bint vec,
        const bint missing
    ) noexcept nogil:
    cdef:
        Py_ssize_t beg = 0
        Py_ssize_t n
        f64 res = 0.0
    while beg < N:
        n = min(blk, N - beg)
        if not _specializedH(&Q[beg * K], p, h, n, K):
            _computeH(&Q[beg * K], p, h, n, K)
        if vec:
            if missing:
                res += _packedVectorM(&row[beg >> 2], h, log_h, log_c, n)
            else:
                res += _packedVectorL(&row[beg >> 2], h, log_h, log_c, n)
        else:
            res += _packedLikelihood(&row[beg >> 2], h, n, missing)
        beg += blk
    return res


### Evaluate fold-masked likelihood in sample blocks
cdef inline f64 _packedLoglikeFoldBlocked(
        const u8* row, const f64* Q, const f64* p,
        f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t K, const Py_ssize_t blk,
        const bint vec, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t beg = 0
        Py_ssize_t n
        f64 res = 0.0
    while beg < N:
        n = min(blk, N - beg)
        if not _specializedH(&Q[beg * K], p, h, n, K):
            _computeH(&Q[beg * K], p, h, n, K)
        if vec:
            res += _packedVectorFoldRange(
                row, h, log_h, log_c, marker, beg, n,
                N, fold, folds, seed
            )
        else:
            res += _packedLikelihoodFoldRange(row, h, marker, beg, n, N, fold, folds, seed)
        beg += blk
    return res


### Evaluate decoded likelihood in sample blocks
cdef inline f64 _decodedLoglikeBlocked(
        const u8* g, const f64* Q, const f64* p,
        f64* h, f64* log_h, f64* log_c,
        const Py_ssize_t N, const Py_ssize_t K,
        const Py_ssize_t blk, const bint vec,
        const bint missing
    ) noexcept nogil:
    cdef:
        Py_ssize_t beg = 0
        Py_ssize_t n
        f64 res = 0.0
    while beg < N:
        n = min(blk, N - beg)
        if not _specializedH(&Q[beg * K], p, h, n, K):
            _computeH(&Q[beg * K], p, h, n, K)
        if vec:
            res += (
                _computeVectorM(&g[beg], h, log_h, log_c, n)
                if missing else _computeVectorL(&g[beg], h, log_h, log_c, n)
            )
        else:
            res += _computeM(&g[beg], h, n) if missing else _computeL(&g[beg], h, n)
        beg += blk
    return res


### Expand packed genotypes and count observed alleles
cpdef int expandPacked(
        const u8[:, ::1] B, u8[:, ::1] G, f64[::1] q_nrm
    ) except -1 nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8* g
        f64* Q_cnt
        f64* Q_all
        u8 mask = 3
        u8 byte
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t N_b = B.shape[1]
        Py_ssize_t i, j, b, x, bit
        int n_thr = _sharedWorkers(M, N, sizeof(f64), 1)
        int tid
        size_t mem = 0
    x = 0
    Q_cnt = NULL
    _workspaceSize(&mem, <size_t>n_thr, <size_t>N, sizeof(f64))
    Q_all = <f64*>calloc(1, mem)
    if Q_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        Q_cnt = &Q_all[omp.omp_get_thread_num() * N]
        for j in prange(M, schedule="guided"):
            i = 0
            g = &G[j, 0]
            for b in range(N_b):
                byte = B[j, b]
                for bit in range(4):
                    g[i] = recode[(byte >> 2 * bit) & mask]
                    if g[i] != 9:
                        Q_cnt[i] += 2.0
                    i = i + 1
                    if i == N:
                        break

    # Merge thread rows in one deterministic sample-parallel pass
    for x in prange(N, schedule="static"):
        for tid in range(n_thr):
            q_nrm[x] += Q_all[tid * N + x]
    free(Q_all)
    return 0


### Count missing entries from one packed row
cdef inline void _countPackedRowMissing(
        const u8* row, u32* missing,
        const Py_ssize_t N, const Py_ssize_t L
    ) noexcept nogil:
    cdef:
        u8 byte
        Py_ssize_t b, sample
    for b in range(L):
        byte = row[b]
        sample = b << 2
        if (byte & 3) == 1 and sample < N:
            missing[sample] += 1
        if ((byte >> 2) & 3) == 1 and sample + 1 < N:
            missing[sample + 1] += 1
        if ((byte >> 4) & 3) == 1 and sample + 2 < N:
            missing[sample + 2] += 1
        if (byte >> 6) == 1 and sample + 3 < N:
            missing[sample + 3] += 1


### Count missing or held-out packed entries
cdef inline void _countPackedRowFoldMissing(
        const u8* row, u32* missing,
        const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t i = 0
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = recode[byte & 3]
        if geno == 9 or heldOut(marker, i, N, fold, folds, seed):
            missing[i] += 1
        geno = recode[(byte >> 2) & 3]
        if geno == 9 or heldOut(marker, i + 1, N, fold, folds, seed):
            missing[i + 1] += 1
        geno = recode[(byte >> 4) & 3]
        if geno == 9 or heldOut(marker, i + 2, N, fold, folds, seed):
            missing[i + 2] += 1
        geno = recode[byte >> 6]
        if geno == 9 or heldOut(marker, i + 3, N, fold, folds, seed):
            missing[i + 3] += 1
        i += 4
    while i < N:
        if decodePacked(row, i) == 9 or heldOut(marker, i, N, fold, folds, seed):
            missing[i] += 1
        i += 1


### Inspect packed rows and optionally estimate frequencies
cdef int _inspectPackedRows(
        const u8[:, ::1] B, f32* f, f64[::1] q_nrm,
        const Py_ssize_t N, const f32 empty
    ) except -1 nogil:
    cdef:
        u32* missing
        u32* miss_all
        Py_ssize_t M = B.shape[0]
        Py_ssize_t L = B.shape[1]
        Py_ssize_t i, j
        int n_thr = _sharedWorkers(M, N, sizeof(u32), 1)
        int tid
        size_t mem = 0
    i = 0
    missing = NULL
    for i in prange(N, schedule="static"):
        q_nrm[i] = 2.0 * M
    _workspaceSize(&mem, <size_t>n_thr, <size_t>N, sizeof(u32))
    miss_all = <u32*>calloc(1, mem)
    if miss_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        # Merge thread-local counts without entry-wise atomics
        missing = &miss_all[omp.omp_get_thread_num() * N]
        for j in prange(M, schedule="static"):
            if f is NULL:
                _countPackedRowMissing(&B[j, 0], missing, N, L)
            else:
                f[j] = _packedFrequency(&B[j, 0], missing, N, empty)
    for i in prange(N, schedule="static"):
        for tid in range(n_thr):
            q_nrm[i] -= 2.0 * miss_all[tid * N + i]
    free(miss_all)
    return 0


### Count observed alleles in one packed pass
cpdef int countPackedRows(
        const u8[:, ::1] B, f64[::1] q_nrm,
        const Py_ssize_t N
    ) except -1 nogil:
    return _inspectPackedRows(B, NULL, q_nrm, N, 0.5)


### Count observed alleles and estimate frequencies in one packed pass
cpdef int inspectPackedRows(
        const u8[:, ::1] B, f32[::1] f, f64[::1] q_nrm,
        const Py_ssize_t N, f32 empty=0.5
    ) except -1 nogil:
    return _inspectPackedRows(B, &f[0], q_nrm, N, empty)


### Count fold-observed alleles in one packed pass
cpdef int countPackedRowsFold(
        const u8[:, ::1] B, f64[::1] q_nrm, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) except -1 nogil:
    cdef:
        u32* missing
        u32* miss_all
        Py_ssize_t M = B.shape[0]
        Py_ssize_t i, j
        int n_thr = _sharedWorkers(M, N, sizeof(u32), 1)
        int tid
        size_t mem = 0
    i = 0
    missing = NULL
    for i in prange(N, schedule="static"):
        q_nrm[i] = 2.0 * M
    _workspaceSize(&mem, <size_t>n_thr, <size_t>N, sizeof(u32))
    miss_all = <u32*>calloc(1, mem)
    if miss_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        missing = &miss_all[omp.omp_get_thread_num() * N]
        for j in prange(M, schedule="static"):
            _countPackedRowFoldMissing(&B[j, 0], missing, j, N, fold, folds, seed)
    for i in prange(N, schedule="static"):
        for tid in range(n_thr):
            q_nrm[i] -= 2.0 * miss_all[tid * N + i]
    free(miss_all)
    return 0


### Mask one reproducible decoded entry fold
cpdef void maskFold(
        u8[:, ::1] G, const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t i, j
    for j in prange(M, schedule="static"):
        for i in range(N):
            if G[j, i] != 9 and entryFold(j * N + i, seed, folds) == fold:
                G[j, i] = 9


### Mask one reproducible packed marker row
cdef inline void _maskPackedRow(
        u8* row, const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8 byte, code
        Py_ssize_t i, b, shift
    for b in range(N >> 2):
        i = b << 2
        byte = row[b]
        code = byte & 3
        if code != 1 and heldOut(marker, i, N, fold, folds, seed):
            byte = (byte & <u8>252) | <u8>1
        code = (byte >> 2) & 3
        if code != 1 and heldOut(marker, i + 1, N, fold, folds, seed):
            byte = (byte & <u8>243) | <u8>4
        code = (byte >> 4) & 3
        if code != 1 and heldOut(marker, i + 2, N, fold, folds, seed):
            byte = (byte & <u8>207) | <u8>16
        code = byte >> 6
        if code != 1 and heldOut(marker, i + 3, N, fold, folds, seed):
            byte = (byte & <u8>63) | <u8>64
        row[b] = byte
    i = (N >> 2) << 2
    if i < N:
        b = N >> 2
        byte = row[b]
        shift = 0
        while i < N:
            code = (byte >> shift) & 3
            if code != 1 and heldOut(marker, i, N, fold, folds, seed):
                byte = (byte & <u8>(~<u8>(3 << shift))) | <u8>(1 << shift)
            shift += 2
            i += 1
        row[b] = byte


### Mask one reproducible packed entry fold
cpdef void maskFoldPacked(
        u8[:, ::1] B, const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = B.shape[0]
        Py_ssize_t j
    for j in prange(M, schedule="static"):
        _maskPackedRow(&B[j, 0], j, N, fold, folds, seed)


### Count observed alleles without a dense mask
cpdef void countObserved(const u8[:, ::1] G, f64[::1] q_nrm) noexcept nogil:
    cdef:
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t i
    for i in prange(N, schedule="static"):
        q_nrm[i] = _countDecodedSample(&G[0, 0], M, N, i)


### Count training likelihood entries without materializing a fold
cdef inline f64 _countLikelihoodSample(
        const f32* gl, const Py_ssize_t M, const Py_ssize_t N,
        const Py_ssize_t sample, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t j
        f64 n = 0.0

    # Stop scanning once informative training data is found
    for j in range(M):
        if not heldOut(j, sample, N, fold, folds, seed):
            if not flatLikelihood(
                    gl[(j * N + sample) * 3], gl[(j * N + sample) * 3 + 1],
                    gl[(j * N + sample) * 3 + 2]
                ):
                break
    else:
        return 0.0

    # Count all unmasked entries, including uniform likelihoods
    for j in range(M):
        if not heldOut(j, sample, N, fold, folds, seed):
            n += 2.0
    return n


### Count per-sample likelihood observations outside one fold
cpdef void countLikelihoodFold(
        const f32[:, :, ::1] L, f64[::1] q_nrm,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t i
    for i in prange(N, schedule="static"):
        q_nrm[i] = _countLikelihoodSample(&L[0, 0, 0], M, N, i, fold, folds, seed)


### Count informative entries for stopping
cpdef uint64_t informativeLikelihoodCount(
        const f32[:, :, ::1] L, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t i, j
        uint64_t count = 0
    for j in prange(M, schedule="static"):
        for i in range(N):
            if fold >= 0 and heldOut(j, i, N, fold, folds, seed):
                continue
            if not flatLikelihood(L[j, i, 0], L[j, i, 1], L[j, i, 2]):
                count += 1
    return count


### Count weighted informative pairs without repeating marker rows
cpdef uint64_t informativeWeightedCount(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const u32[::1] markers, const u32[::1] weights,
        Py_ssize_t N, bint packed=False, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t z, j, i
        uint64_t count = 0
        uint64_t wt
        u8 d
    for z in prange(markers.shape[0], schedule="static"):
        wt = weights[z]
        if wt == 0:
            continue
        j = markers[z]
        for i in range(N):
            if fold >= 0 and heldOut(j, i, N, fold, folds, seed):
                continue
            if L is not None:
                if not flatLikelihood(L[j, i, 0], L[j, i, 1], L[j, i, 2]):
                    count += wt
            else:
                d = decodePacked(&B[j, 0], i) if packed else B[j, i]
                if d != 9:
                    count += wt
    return count


### Initialize supervised P
cpdef int initP(const u8[:, ::1] G, f64[:, ::1] P, const u8[::1] y) except -1 nogil:
    cdef:
        const u8* g
        f64* p
        f64* x
        f64* x_all
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t i, j, k
        f64 a
        int n_thr = _sharedWorkers(M, K, sizeof(f64), 1)
        size_t mem = 0
    x = NULL
    _workspaceSize(&mem, <size_t>n_thr, <size_t>K, sizeof(f64))
    x_all = <f64*>calloc(1, mem)
    if x_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        # Allocate thread-local ancestry counts
        x = &x_all[omp.omp_get_thread_num() * K]
        for j in prange(M, schedule="guided"):
            g = &G[j, 0]
            p = &P[j, 0]
            for i in range(N):
                if (g[i] != 9) and (y[i] > 0):
                    x[y[i] - 1] += 2.0
                    p[y[i] - 1] += <f64>g[i]
            for k in range(K):
                a = p[k]
                if x[k] > 0.0:
                    a = a / x[k]
                p[k] = _clampP(a)
                x[k] = 0.0
    free(x_all)
    return 0


### Initialize one supervised likelihood-frequency row
cdef inline void _likelihoodLabelRow(
        const u8* y, const f32* gl, f64* p, f64* total,
        const Py_ssize_t* count, const Py_ssize_t N,
        const Py_ssize_t K
    ) noexcept nogil:
    cdef:
        Py_ssize_t i, it, k
        bint flat
        f64 a, p1, d, u, l0, l1, l2, w0, w1, w2, den
    for k in range(K):
        if count[k] > 0:
            p[k] = 0.3
        else:
            p[k] = _clampP(p[k])
        total[k] = 0.0
    it = 0
    while it < 20:
        # Update every represented label in one sample scan
        for i in range(N):
            if y[i] == 0 or y[i] > K:
                continue
            k = y[i] - 1
            a = p[k]
            u = 1.0 - a
            l0 = <f64>gl[3 * i]
            l1 = <f64>gl[3 * i + 1]
            l2 = <f64>gl[3 * i + 2]
            flat = flatLikelihood(<f32>l0, <f32>l1, <f32>l2)
            w0 = l0 * u * u
            w1 = 2.0 * l1 * a * u
            w2 = l2 * a * a
            den = fmax(w0 + w1 + w2, 1e-300)
            total[k] += 2.0 * a if flat else (w1 + 2.0 * w2) / den
        d = 0.0
        for k in range(K):
            if count[k] > 0:
                p1 = _clampP(total[k] / (2.0 * count[k]))
                d = fmax(d, fabs(p1 - p[k]))
                p[k] = p1
                total[k] = 0.0
        it += 1
        if d <= 1e-8:
            break


### Initialize supervised ancestral frequencies from genotype likelihoods
cpdef int initLikelihoodP(
        const f32[:, :, ::1] L, f64[:, ::1] P,
        const u8[::1] y
    ) except -1 nogil:
    cdef:
        Py_ssize_t* count
        f64* total
        f64* total_all
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t i, j
        int n_thr = _sharedWorkers(M, K, sizeof(f64), 1)
        size_t count_mem = 0
        size_t total_mem = 0
    _workspaceSize(&count_mem, 1, <size_t>K, sizeof(Py_ssize_t))
    _workspaceSize(&total_mem, <size_t>n_thr, <size_t>K, sizeof(f64))
    count = <Py_ssize_t*>calloc(1, count_mem)
    if count is NULL:
        _memoryError()

    # Count reference groups once for every marker
    for i in range(N):
        if 0 < y[i] <= K:
            count[y[i] - 1] += 1
    total_all = <f64*>calloc(1, total_mem)
    if total_all is NULL:
        free(count)
        _memoryError()
    total = NULL
    with nogil, parallel(num_threads=n_thr):
        total = &total_all[omp.omp_get_thread_num() * K]
        for j in prange(M, schedule="guided", chunksize=64):
            _likelihoodLabelRow(
                &y[0], &L[j, 0, 0], &P[j, 0], total, count, N, K
            )
    free(total_all)
    free(count)
    return 0


### Initialize supervised Q
cpdef void initQ(f64[:, ::1] Q, const u8[::1] y) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
    for i in prange(N, schedule="guided"):
        _begQ(&Q[i, 0], y[i], K)


### Restore fixed supervised Q rows
cpdef void superQ(f64[:, ::1] Q, const u8[::1] y) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
    for i in prange(N, schedule="guided"):
        if y[i] > 0:
            _setQ(&Q[i, 0], y[i] - 1, K)


### Estimate marker allele frequencies
cpdef void estimateFreq(
        const u8[:, ::1] G, f32[::1] f, f32 empty=0.5
    ) noexcept nogil:
    cdef:
        const u8* g
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t i, j
        uint64_t c, n
    for j in prange(M, schedule="guided"):
        c = 0
        n = 0
        g = &G[j, 0]
        for i in range(N):
            if g[i] != 9:
                c = c + <uint64_t>g[i]
                n = n + 2
        f[j] = <f32>(<f64>c / <f64>n) if n > 0 else empty


### Estimate packed marker allele frequencies
cpdef void estimateFreqPacked(
        const u8[:, ::1] B, f32[::1] f, const Py_ssize_t N,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        f32 empty=0.5
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = B.shape[0]
        Py_ssize_t j
    for j in prange(M, schedule="guided"):
        if fold >= 0:
            f[j] = _packedFrequencyFold(&B[j, 0], j, N, fold, folds, seed, empty)
        else:
            f[j] = _packedFrequency(&B[j, 0], NULL, N, empty)


### Initialize supervised P from packed genotypes
cpdef int initPPacked(
        const u8[:, ::1] B, f64[:, ::1] P,
        const u8[::1] y, const Py_ssize_t N
    ) except -1 nogil:
    cdef:
        f64* x
        f64* x_all
        u8 geno
        Py_ssize_t M = B.shape[0]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t i, j, k
        f64 a
        int n_thr = _sharedWorkers(M, K, sizeof(f64), 1)
        size_t mem = 0
    x = NULL
    _workspaceSize(&mem, <size_t>n_thr, <size_t>K, sizeof(f64))
    x_all = <f64*>calloc(1, mem)
    if x_all is NULL:
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        x = &x_all[omp.omp_get_thread_num() * K]
        for j in prange(M, schedule="guided"):
            for i in range(N):
                geno = decodePacked(&B[j, 0], i)
                if (geno != 9) and (y[i] > 0):
                    x[y[i] - 1] += 2.0
                    P[j, y[i] - 1] += <f64>geno
            for k in range(K):
                a = P[j, k]
                if x[k] > 0.0:
                    a = a / x[k]
                P[j, k] = _clampP(a)
                x[k] = 0.0
    free(x_all)
    return 0


### Evaluate packed or decoded calls with bounded worker buffers
cdef f64 _calledLoglike(
        const u8[:, ::1] G, const f64[:, ::1] P, const f64[:, ::1] Q,
        const Py_ssize_t N, const bint packed, const bint missing,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) except? -1 nogil:
    cdef:
        f64* h = NULL
        f64* log_h = NULL
        f64* log_c = NULL
        f64* h_all
        f64* log_h_all
        f64* log_c_all
        Py_ssize_t M = G.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t blk = min(N, LIKELIHOOD_SAMPLE_BLOCK)
        Py_ssize_t j
        bint vec = fm_vector_log_available() != 0 and N >= 64
        f64 r = 0.0
        int n_thr = _sharedWorkers(M, blk, sizeof(f64), 3)
        size_t mem = 0
    _workspaceSize(&mem, <size_t>n_thr, <size_t>blk, sizeof(f64))
    h_all = <f64*>malloc(mem)
    log_h_all = <f64*>malloc(mem) if vec else NULL
    log_c_all = <f64*>malloc(mem) if vec else NULL
    if h_all is NULL or (vec and (log_h_all is NULL or log_c_all is NULL)):
        free(h_all)
        free(log_h_all)
        free(log_c_all)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        h = &h_all[omp.omp_get_thread_num() * blk]
        if vec:
            log_h = &log_h_all[omp.omp_get_thread_num() * blk]
            log_c = &log_c_all[omp.omp_get_thread_num() * blk]
        for j in prange(M, schedule="guided"):
            if not packed:
                r += _decodedLoglikeBlocked(
                    &G[j, 0], &Q[0, 0], &P[j, 0], h, log_h,
                    log_c, N, K, blk, vec, missing
                )
            elif fold >= 0:
                r += _packedLoglikeFoldBlocked(
                    &G[j, 0], &Q[0, 0], &P[j, 0], h, log_h,
                    log_c, j, N, K, blk, vec, fold, folds, seed
                )
            elif N <= blk:
                if not _specializedH(&Q[0, 0], &P[j, 0], h, N, K):
                    _computeH(&Q[0, 0], &P[j, 0], h, N, K)
                if vec:
                    if missing:
                        r += _packedVectorM(
                            &G[j, 0], h, log_h, log_c, N
                        )
                    else:
                        r += _packedVectorL(
                            &G[j, 0], h, log_h, log_c, N
                        )
                else:
                    r += _packedLikelihood(&G[j, 0], h, N, missing)
                continue
            else:
                r += _packedLoglikeBlocked(
                    &G[j, 0], &Q[0, 0], &P[j, 0], h, log_h,
                    log_c, N, K, blk, vec, missing
                )
    free(h_all)
    free(log_h_all)
    free(log_c_all)
    return r


### Evaluate the exact decoded log-likelihood
cpdef f64 loglike(
        const u8[:, ::1] G, const f64[:, ::1] P, const f64[:, ::1] Q,
        bint missing=False
    ) except? -1 nogil:
    return _calledLoglike(G, P, Q, G.shape[1], False, missing, -1, 1, 0)


### Evaluate the exact packed log-likelihood
cpdef f64 loglikePacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        const f64[:, ::1] Q, const Py_ssize_t N,
        bint missing=False, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) except? -1 nogil:
    return _calledLoglike(B, P, Q, N, True, missing, fold, folds, seed)


### Evaluate one decoded held-out fold
cpdef void devianceFold(
        const u8[:, ::1] G, const f64[:, ::1] P, const f64[:, ::1] Q,
        f64[::1] res,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i, j
        f64 r = 0.0
        f64 count = 0.0
        f64 d, h
    for j in prange(M, schedule="guided"):
        for i in range(N):
            if (
                G[j, i] != 9
                and entryFold(j * N + i, seed, folds) == fold
            ):
                h = 2.0 * _computeI(&P[j, 0], &Q[i, 0], K)
                d = <f64>G[j, i]
                r += d * log(_clampD(d / h))
                r += (2.0 - d) * log(_clampD((2.0 - d) / (2.0 - h)))
                count += 1.0
    res[0] = r
    res[1] = count


### Evaluate one packed held-out fold
cpdef void devianceFoldPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[::1] res,
        const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8 geno
        Py_ssize_t M = B.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i, j
        f64 r = 0.0
        f64 count = 0.0
        f64 d, h
    for j in prange(M, schedule="guided"):
        for i in range(N):
            geno = decodePacked(&B[j, 0], i)
            if (
                geno != 9
                and entryFold(j * N + i, seed, folds) == fold
            ):
                h = 2.0 * _computeI(&P[j, 0], &Q[i, 0], K)
                d = <f64>geno
                r += d * log(_clampD(d / h))
                r += (2.0 - d) * log(_clampD((2.0 - d) / (2.0 - h)))
                count += 1.0
    res[0] = r
    res[1] = count


### Store both ZAL secants in one pass
cpdef void zalInsert(
        const f64[:, ::1] X, const f64[:, ::1] X1, const f64[:, ::1] X2,
        f32[:, ::1] U, f32[:, ::1] V, const u32[::1] weights=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t N = X.shape[0]
        Py_ssize_t K = X.shape[1]
        Py_ssize_t i, k
    for i in prange(N, schedule="static", use_threads_if=N * K >= 65536):
        if weights is not None and weights[i] == 0:
            for k in range(K):
                U[i, k] = V[i, k] = 0.0
            continue
        for k in range(K):
            U[i, k] = <f32>(X1[i, k] - X[i, k])
            V[i, k] = <f32>(X2[i, k] - X1[i, k])


### Accumulate one fused depth-three ZAL Gram system
cpdef bint zalProducts(
        const f32[:, ::1] UP, const f32[:, ::1] VP,
        const f32[:, ::1] UQ, const f32[:, ::1] VQ,
        f64[:, ::1] A, f64[::1] b, const Py_ssize_t j,
        const u32[::1] weights=None
    ) noexcept nogil:
    cdef:
        const f32* up = &UQ[0, 0] if UP.shape[1] == 0 else &UP[0, 0]
        const f32* vp = &UQ[0, 0] if VP.shape[1] == 0 else &VP[0, 0]
        const u32* w = NULL
        Py_ssize_t n = UP.shape[0]
        Py_ssize_t K = 1
    if n > 3:
        return False
    if weights is not None and UP.shape[1] > 0:
        if weights.shape[0] == 0 or UP.shape[1] % weights.shape[0] != 0:
            return False
        K = UP.shape[1] // weights.shape[0]
        w = &weights[0]
    if w == NULL:
        fm_zal_products(
            up, vp, UP.shape[1], &UQ[0, 0], &VQ[0, 0], UQ.shape[1],
            n, j, &A[0, 0], &b[0], NULL, 1
        )
    else:
        fm_zal_products_w(
            up, vp, UP.shape[1], &UQ[0, 0], &VQ[0, 0], UQ.shape[1],
            n, j, &A[0, 0], &b[0], w, K
        )
    return True


### Contract one low-rank correction column
cdef inline f32 _zalDot(
        const f32* V, const f32* a,
        const Py_ssize_t I, const Py_ssize_t J, const Py_ssize_t j
    ) noexcept nogil:
    cdef:
        Py_ssize_t i
        f32 d = 0.0
    for i in range(I):
        d += a[i] * V[i * J + j]
    return d


### Apply and clamp one low-rank P correction
cpdef void zalCorrectP(
        const f32[:, ::1] V, const f32[::1] a, f64[::1] x,
        const u32[::1] weights=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t I = V.shape[0]
        Py_ssize_t J = V.shape[1]
        Py_ssize_t K, i, j, k
    if weights is not None:
        if weights.shape[0] == 0 or J % weights.shape[0] != 0:
            return
        K = J // weights.shape[0]
        for i in prange(weights.shape[0], schedule="static"):
            if weights[i] == 0:
                continue
            for k in range(K):
                j = i * K + k
                x[j] = _clampP(x[j] - _zalDot(&V[0, 0], &a[0], I, J, j))
        return
    for j in prange(J, schedule="static"):
        x[j] = _clampP(x[j] - _zalDot(&V[0, 0], &a[0], I, J, j))


### Correct and normalize one low-rank Q row
cdef inline void _zalQRow(
        const f32* V, const f32* a, f64* q,
        const Py_ssize_t I, const Py_ssize_t J,
        const Py_ssize_t K, const Py_ssize_t row
    ) noexcept nogil:
    cdef:
        Py_ssize_t k
        Py_ssize_t j = row * K
        f64 sumQ = 0.0
    for k in range(K):
        q[j + k] = _clampP(q[j + k] - _zalDot(V, a, I, J, j + k))
        sumQ += q[j + k]
    for k in range(K):
        q[j + k] = q[j + k] / sumQ if sumQ > 0.0 else 1.0 / K


### Apply and normalize one low-rank Q correction
cpdef void zalCorrectQ(
        const f32[:, ::1] V, f64[:, ::1] Q, const f32[::1] a
    ) noexcept nogil:
    cdef:
        Py_ssize_t I = V.shape[0]
        Py_ssize_t J = V.shape[1]
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
    for i in prange(N, schedule="static"):
        _zalQRow(&V[0, 0], &a[0], &Q[0, 0], I, J, K, i)


### Blend two parameter matrices into one proposal
cpdef void blend(
        const f64[:, ::1] A, const f64[:, ::1] B,
        f64[:, ::1] out, const f64 c
    ) noexcept nogil:
    cdef:
        const f64* a = &A[0, 0]
        const f64* b = &B[0, 0]
        f64* x = &out[0, 0]
        Py_ssize_t J = A.shape[0] * A.shape[1]
        Py_ssize_t j
        f64 d = 1.0 - c
    for j in prange(J, schedule="static"):
        x[j] = d * a[j] + c * b[j]


### Parse a finite decimal without locale calls or allocations
cdef inline char* _parseLikelihoodFloat(char* pos, f64* value) noexcept nogil:
    cdef:
        unsigned char c
        int digit = 0
        int exp = 0
        int exp_sign = 1
        f64 x = 0.0
        f64 place = 0.1
        f64 sign = 1.0

    # Every likelihood must begin after a horizontal delimiter
    if pos[0] != 32 and pos[0] != 9:
        return NULL
    while pos[0] == 32 or pos[0] == 9:
        pos += 1
    if pos[0] == 43:
        pos += 1
    elif pos[0] == 45:
        sign = -1.0
        pos += 1
    c = <unsigned char>pos[0]
    while 48 <= c <= 57:
        x = 10.0 * x + <f64>(c - 48)
        digit = 1
        pos += 1
        c = <unsigned char>pos[0]
    if c == 46:
        pos += 1
        c = <unsigned char>pos[0]
        while 48 <= c <= 57:
            x += <f64>(c - 48) * place
            place *= 0.1
            digit = 1
            pos += 1
            c = <unsigned char>pos[0]
    if not digit:
        return NULL
    if c == 69 or c == 101:
        pos += 1
        if pos[0] == 43:
            pos += 1
        elif pos[0] == 45:
            exp_sign = -1
            pos += 1
        c = <unsigned char>pos[0]
        if not 48 <= c <= 57:
            return NULL
        while 48 <= c <= 57:
            # Saturate before signed integer overflow
            if exp <= 308:
                exp = 10 * exp + <int>(c - 48)
                if exp > 308:
                    exp = 309
            pos += 1
            c = <unsigned char>pos[0]
        if exp > 308:
            if exp_sign > 0 and x != 0.0:
                return NULL
            x = 0.0
        else:
            x *= _DECIMAL_SCALE[308 + exp_sign * exp]
    if x > 1e300:
        return NULL
    value[0] = sign * x
    return pos


### Validate normalized likelihood triplets
cpdef bint validLikelihoods(const f32[:, :, ::1] L) noexcept nogil:
    cdef:
        const f32* x
        Py_ssize_t n = L.shape[0] * L.shape[1]
        Py_ssize_t i
        f32 a, b, c
        int bad = 0
    if n == 0 or L.shape[2] != 3:
        return False
    x = &L[0, 0, 0]
    for i in prange(n, schedule="static"):
        a = x[3 * i]
        b = x[3 * i + 1]
        c = x[3 * i + 2]
        if not fm_likelihood_triplet_valid(a, b, c, False):
            bad += 1
    return bad == 0


### Validate likelihoods while canonicalizing signed zeros in place
cpdef bint canonicalLikelihoods(f32[:, :, ::1] L) noexcept nogil:
    cdef:
        f32* x
        Py_ssize_t n = L.shape[0] * L.shape[1]
        Py_ssize_t i
        f32 a, b, c
        int bad = 0
    if n == 0 or L.shape[2] != 3:
        return False
    x = &L[0, 0, 0]
    for i in prange(n, schedule="static"):
        a = x[3 * i]
        b = x[3 * i + 1]
        c = x[3 * i + 2]
        if not fm_likelihood_triplet_valid(a, b, c, True):
            bad += 1
        x[3 * i] = fm_canonical_zero(a)
        x[3 * i + 1] = fm_canonical_zero(b)
        x[3 * i + 2] = fm_canonical_zero(c)
    return bad == 0


### Parse a Beagle marker into normalized triplets
cpdef int parseLikelihoodLine(f32[:, ::1] out, bytes line, u8[::1] support=None):
    cdef:
        char* pos = line
        Py_ssize_t N = out.shape[0]
        Py_ssize_t i
        bint track = support is not None
        f64 l0 = 0.0
        f64 l1 = 0.0
        f64 l2 = 0.0
        f64 total
    if out.shape[1] != 3:
        raise ValueError("Likelihood output must have three columns")
    if track and support.shape[0] != N:
        raise ValueError("Likelihood support does not match the sample count")
    for i in range(3):
        while pos[0] == 32 or pos[0] == 9 or pos[0] == 10 or pos[0] == 13:
            pos += 1
        if pos[0] == 0:
            return 1
        while (
            pos[0] != 0 and pos[0] != 32 and pos[0] != 9
            and pos[0] != 10 and pos[0] != 13
        ):
            pos += 1
    for i in range(N):
        pos = _parseLikelihoodFloat(pos, &l0)
        if pos is NULL:
            return 1
        pos = _parseLikelihoodFloat(pos, &l1)
        if pos is NULL:
            return 1
        pos = _parseLikelihoodFloat(pos, &l2)
        if pos is NULL:
            return 1
        total = l0 + l1 + l2
        if not (
            isfinite(l0) and isfinite(l1) and isfinite(l2)
            and isfinite(total) and l0 >= 0.0 and l1 >= 0.0
            and l2 >= 0.0 and total > 0.0
        ):
            return 2

        # Reserve zero sign bits for lossless CUDA fold tags
        out[i, 0] = fm_canonical_zero(<f32>(l0 / total))
        out[i, 1] = fm_canonical_zero(<f32>(l1 / total))
        out[i, 2] = fm_canonical_zero(<f32>(l2 / total))
        if track and not flatLikelihood(out[i, 0], out[i, 1], out[i, 2]):
            support[i] = 1
    while pos[0] == 32 or pos[0] == 9 or pos[0] == 10 or pos[0] == 13:
        pos += 1
    return 0 if pos[0] == 0 else 1


### Estimate one pooled frequency from a likelihood row
cdef inline f64 _likelihoodFreqRow(
        const f32* gl, const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed, const f32 empty
    ) noexcept nogil:
    cdef:
        Py_ssize_t i, it, count
        bint info
        f64 p, p1, u, l0, l1, l2, w0, w1, w2, den, total
    p = 0.3
    count = 0
    it = 0
    while it < 20:
        # Fold counts are fused into the first posterior sweep
        total = 0.0
        u = 1.0 - p
        for i in range(N):
            if fold >= 0 and heldOut(marker, i, N, fold, folds, seed):
                continue
            l0 = <f64>gl[3 * i]
            l1 = <f64>gl[3 * i + 1]
            l2 = <f64>gl[3 * i + 2]
            info = not flatLikelihood(<f32>l0, <f32>l1, <f32>l2)
            if it == 0:
                count += info
            w0 = l0 * u * u
            w1 = 2.0 * l1 * p * u
            w2 = l2 * p * p
            den = fmax(w0 + w1 + w2, 1e-300)
            total += <f64>info * (w1 + 2.0 * w2) / den
        if count == 0:
            return empty
        p1 = _clampP(total / (2.0 * count))
        if fabs(p1 - p) <= 1e-8:
            return p1
        p = p1
        it += 1
    return p


### Estimate pooled marker frequencies from genotype likelihoods
cpdef void estimateLikelihoodFreq(
        const f32[:, :, ::1] L, f32[::1] f,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        f32 empty=0.5
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t j
    for j in prange(M, schedule="guided", chunksize=64):
        f[j] = <f32>_likelihoodFreqRow(&L[j, 0, 0], j, N, fold, folds, seed, empty)


### Score one likelihood row with fixed-size log buffers
cdef inline f64 _likelihoodLogRow(
        const f32* gl, const f64* p, const f64* Q,
        const Py_ssize_t N, const Py_ssize_t K, const Py_ssize_t j,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        f64[512] h
        f64[512] v
        Py_ssize_t b, n, i
        f64 u, l0, l1, l2
        f64 r = 0.0
    for b in range(0, N, 512):
        n = min(512, N - b)
        if not _specializedH(&Q[b * K], p, h, n, K):
            _computeH(&Q[b * K], p, h, n, K)
        for i in range(n):
            if fold >= 0 and heldOut(j, b + i, N, fold, folds, seed):
                h[i] = 1.0
                continue
            l0 = <f64>gl[3 * (b + i)]
            l1 = <f64>gl[3 * (b + i) + 1]
            l2 = <f64>gl[3 * (b + i) + 2]
            if flatLikelihood(<f32>l0, <f32>l1, <f32>l2):
                h[i] = fmax(l0, 1e-300)
            else:
                h[i] = _clampP(h[i])
                u = 1.0 - h[i]
                h[i] = fmax(l0 * u * u + 2.0 * l1 * h[i] * u + l2 * h[i] * h[i], 1e-300)
        r = r + fm_log_products(h, v, n, 8)
    return r


### Evaluate the exact genotype-likelihood objective
cpdef f64 loglikeLikelihood(
        const f32[:, :, ::1] L, const f64[:, ::1] P,
        const f64[:, ::1] Q, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t j, b
        f64 t
        f64 r = 0.0

    # Bound accumulation error with private row and block sums
    for b in prange(0, M, 256, schedule="guided"):
        t = 0.0
        for j in range(b, min(b + 256, M)):
            t = t + _likelihoodLogRow(
                &L[j, 0, 0], &P[j, 0], &Q[0, 0], N, K, j, fold, folds, seed
            )
        r += t
    return r


### Evaluate held-out genotype-likelihood negative log likelihood
cpdef void likelihoodFold(
        const f32[:, :, ::1] L, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[::1] res,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i, j
        bint flat
        f64 h, u, l0, l1, l2, den
        f64 r = 0.0
        f64 count = 0.0
    for j in prange(M, schedule="guided", chunksize=64):
        for i in range(N):
            if not heldOut(j, i, N, fold, folds, seed):
                continue
            l0 = <f64>L[j, i, 0]
            l1 = <f64>L[j, i, 1]
            l2 = <f64>L[j, i, 2]
            flat = flatLikelihood(<f32>l0, <f32>l1, <f32>l2)
            if flat:
                r -= log(fmax(l0, 1e-300))
                count += 1.0
                continue
            h = _clampP(_computeI(&P[j, 0], &Q[i, 0], K))
            u = 1.0 - h
            den = l0 * u * u + 2.0 * l1 * h * u + l2 * h * h
            r -= log(fmax(den, 1e-300))
            count += 1.0
    res[0] = r
    res[1] = count


### Score one genotype row with bounded vector buffers
cdef inline f64 _weightedCallRow(
        const u8* row, const f64* p, const f64* Q,
        const Py_ssize_t N, const Py_ssize_t K, const Py_ssize_t j,
        const bint packed, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        f64[512] h
        f64[512] a
        f64[512] c
        Py_ssize_t b, n, i
        u8 g
        f64 d
        f64 r = 0.0
        bint vec = fm_vector_log_available() != 0 and N >= 64
    for b in range(0, N, 512):
        n = min(512, N - b)
        if not _specializedH(&Q[b * K], p, h, n, K):
            _computeH(&Q[b * K], p, h, n, K)
        for i in range(n):
            h[i] = _clampP(h[i])
        if packed:
            if fold >= 0:
                r += (
                    _packedVectorFoldRange(row, h, a, c, j, b, n, N, fold, folds, seed)
                    if vec else _packedLikelihoodFoldRange(row, h, j, b, n, N, fold, folds, seed)
                )
            else:
                r += (
                    _packedVectorM(&row[b >> 2], h, a, c, n)
                    if vec else _packedLikelihood(&row[b >> 2], h, n, True)
                )
        elif fold < 0:
            r += _computeVectorM(&row[b], h, a, c, n) if vec else _computeM(&row[b], h, n)
        else:
            if vec:
                fm_vector_logs(h, a, c, n)
            for i in range(n):
                g = row[b + i]
                if g == 9 or heldOut(j, b + i, N, fold, folds, seed):
                    continue
                d = <f64>g
                r += (
                    d * a[i] + (2.0 - d) * c[i]
                    if vec else d * log(h[i]) + (2.0 - d) * log(1.0 - h[i])
                )
    return r


### Score weighted markers without repeating rows
cpdef f64 loglikeWeighted(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const f64[:, ::1] P, const f64[:, ::1] Q,
        const u32[::1] markers, const u32[::1] weights,
        bint packed=False, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t z, j
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        f64 total = 0.0
    for z in prange(markers.shape[0], schedule="guided"):
        j = markers[z]
        if L is not None:
            total += <f64>weights[z] * _likelihoodLogRow(
                &L[j, 0, 0], &P[j, 0], &Q[0, 0], N, K, j, fold, folds, seed
            )
            continue
        total += <f64>weights[z] * _weightedCallRow(
            &B[j, 0], &P[j, 0], &Q[0, 0], N, K, j, packed, fold, folds, seed
        )
    return total
