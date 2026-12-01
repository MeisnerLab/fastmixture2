# cython: language_level=3

# Vector logarithms and grouped likelihood sums

from libc.stddef cimport size_t
from libc.stdint cimport uint8_t

from fastmixture2.packed cimport fm_simd_init

cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>
    #include <string.h>
    #ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
    #elif defined(__aarch64__) && defined(__linux__)
    #include <arm_neon.h>
    #include <dlfcn.h>
    #include <pthread.h>
    #if defined(__has_attribute)
    #if __has_attribute(aarch64_vector_pcs)
    #define FM_AARCH64_VPCS 1
    #endif
    #endif
    #elif defined(__x86_64__) && defined(__linux__)
    #include <dlfcn.h>
    #include <emmintrin.h>
    #include <pthread.h>
    #define FM_X86_64_LIBMVEC 1
    #endif

    #ifdef FM_AARCH64_VPCS
    typedef __attribute__((aarch64_vector_pcs)) float64x2_t (*fm_v2log_t)(float64x2_t);
    static fm_v2log_t fm_v2log_fn = NULL;

    static void fm_log_once(void) {
        static const char *const libs[2] = {"libmvec.so.1", "libm.so.6"};
        for (int i = 0; i < 2; ++i) {
            void *h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            void *sym = dlsym(h, "_ZGVnN2v_log");
            fm_v2log_t fn = NULL;
            memcpy(&fn, &sym, sizeof(fn));
            if (fn != NULL) {
                fm_v2log_fn = fn;
                return;
            }
            dlclose(h);
        }
    }
    #elif defined(FM_X86_64_LIBMVEC)
    // Clang lowers untargeted indirect vector calls to stack byval under target()
    #if FM_AVX512_NATIVE || (FM_AVX512 && !defined(__clang__))
    #define FM_LIBMVEC_V8 1
    #else
    #define FM_LIBMVEC_V8 0
    #endif
    #if FM_AVX2_FMA_NATIVE || (FM_AVX2_FMA && !defined(__clang__))
    #define FM_LIBMVEC_V4 1
    #else
    #define FM_LIBMVEC_V4 0
    #endif
    static void *fm_v2log_sym = NULL;
    #if FM_LIBMVEC_V4
    static void *fm_v4log_sym = NULL;
    #endif
    #if FM_LIBMVEC_V8
    static void *fm_v8log_sym = NULL;
    #endif

    static void fm_log_once(void) {
        (void)fm_simd_init();
        static const char *const libs[2] = {"libmvec.so.1", "libm.so.6"};
        for (int i = 0; i < 2; ++i) {
            void *h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            void *v2 = dlsym(h, "_ZGVbN2v_log");
            #if FM_LIBMVEC_V4
            void *v4 = dlsym(h, "_ZGVdN4v_log");
            #endif
            #if FM_LIBMVEC_V8
            void *v8 = dlsym(h, "_ZGVeN8v_log");
            #endif
            if (v2 != NULL
                #if FM_LIBMVEC_V4
                || v4 != NULL
                #endif
                #if FM_LIBMVEC_V8
                || v8 != NULL
                #endif
            ) {
                fm_v2log_sym = v2;
                #if FM_LIBMVEC_V4
                fm_v4log_sym = v4;
                #endif
                #if FM_LIBMVEC_V8
                fm_v8log_sym = v8;
                #endif
                return;
            }
            dlclose(h);
        }
    }

    #if FM_LIBMVEC_V8
    static FM_UNUSED FM_TARGET_AVX512 size_t fm_log_values_v8(
            const double *x, double *out, size_t n) {
        typedef __m512d (*fn8_t)(__m512d);
        fn8_t fn8;
        memcpy(&fn8, &fm_v8log_sym, sizeof(fn8));
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(out + i, fn8(_mm512_loadu_pd(x + i)));
        return i;
    }
    #endif

    #if FM_LIBMVEC_V4
    static FM_UNUSED FM_TARGET_AVX2_FMA size_t fm_log_values_v4(
            const double *x, double *out, size_t n) {
        typedef __m256d (*fn4_t)(__m256d);
        fn4_t fn4;
        memcpy(&fn4, &fm_v4log_sym, sizeof(fn4));
        size_t i = 0;
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(out + i, fn4(_mm256_loadu_pd(x + i)));
        return i;
    }
    #endif
    #endif

    static inline FM_UNUSED void fm_log_init(void) {
        #if defined(FM_AARCH64_VPCS) || defined(FM_X86_64_LIBMVEC)
        static pthread_once_t once = PTHREAD_ONCE_INIT;
        pthread_once(&once, fm_log_once);
        #endif
    }

    // Evaluate one positive likelihood logarithm without -ffast-math NaN folding
    static inline FM_UNUSED double fm_log_safe(
            double x, int *n_nan, int *n_ninf, int *n_pinf) {
        const uint64_t bits = fm_double_bits(x);
        if ((bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000)) {
            if (bits == UINT64_C(0x7ff0000000000000)) *n_pinf = 1;
            else *n_nan = 1;
            return 0.0;
        }
        if ((bits & UINT64_C(0x7fffffffffffffff)) == 0) {
            *n_ninf = 1;
            return 0.0;
        }
        if (bits >> 63) {
            *n_nan = 1;
            return 0.0;
        }
        return log(x);
    }

    // Evaluate one called-genotype log-likelihood term without -ffast-math NaN folding
    static inline FM_UNUSED double fm_packed_term(
            double h, int geno, int *n_nan, int *n_ninf, int *n_pinf) {
        const uint64_t bits = fm_double_bits(h);
        if ((bits - UINT64_C(1)) < UINT64_C(0x3fefffffffffffff)) {
            const double d = (double)geno;
            return d * log(h) + (2.0 - d) * log(1.0 - h);
        }
        if ((bits & UINT64_C(0x7fffffffffffffff)) == 0) {
            if (geno == 0) *n_nan = 1;
            else *n_ninf = 1;
            return 0.0;
        }
        if (bits == UINT64_C(0x3ff0000000000000)) {
            if (geno == 2) *n_nan = 1;
            else if (geno > 2) *n_pinf = 1;
            else *n_ninf = 1;
            return 0.0;
        }
        *n_nan = 1;
        return 0.0;
    }

    static inline FM_UNUSED void fm_log_values(
            const double *x, double *out, size_t n) {
        #ifdef __APPLE__
        size_t pos = 0;
        while (pos < n) {
            const int count = (n - pos) > 1073741824 ? 1073741824 : (int)(n - pos);
            vvlog(out + pos, x + pos, &count);
            pos += (size_t)count;
        }
        #elif defined(FM_AARCH64_VPCS)
        if (fm_v2log_fn != NULL) {
            size_t i = 0;
            for (; i + 2 <= n; i += 2) {
                vst1q_f64(out + i, fm_v2log_fn(vld1q_f64(x + i)));
            }
            if (i < n) out[i] = log(x[i]);
            return;
        }
        for (size_t i = 0; i < n; ++i) out[i] = log(x[i]);
        #elif defined(FM_X86_64_LIBMVEC)
        size_t i = 0;
        #if FM_LIBMVEC_V8
        if (fm_avx512 && fm_v8log_sym != NULL && n >= 8)
            i = fm_log_values_v8(x, out, n);
        #endif
        #if FM_LIBMVEC_V4
        if (fm_avx2_fma && fm_v4log_sym != NULL && i + 4 <= n)
            i += fm_log_values_v4(x + i, out + i, n - i);
        #endif
        if (fm_v2log_sym != NULL && i + 2 <= n) {
            typedef __m128d (*fn2_t)(__m128d);
            fn2_t fn2;
            memcpy(&fn2, &fm_v2log_sym, sizeof(fn2));
            for (; i + 2 <= n; i += 2)
                _mm_storeu_pd(out + i, fn2(_mm_loadu_pd(x + i)));
        }
        for (; i < n; ++i) out[i] = log(x[i]);
        #else
        for (size_t i = 0; i < n; ++i) out[i] = log(x[i]);
        #endif
    }

    // Group positive likelihoods before the vector logarithm
    static inline FM_UNUSED double fm_log_products(
            double *x, double *out, size_t rows, size_t cols, size_t group) {
        size_t count = 0;
        double extra = 0.0;
        int n_nan = 0, n_ninf = 0, n_pinf = 0;
        for (size_t row = 0; row < rows; ++row) {
            const size_t base = row * cols;
            for (size_t i = 0; i < cols; i += group) {
                const size_t n = (cols - i < group) ? (cols - i) : group;
                double prod = 1.0;
                for (size_t j = 0; j < n; ++j) prod *= x[base + i + j];
                const uint64_t bits = fm_double_bits(prod);
                if ((bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000)) {
                    if (bits == UINT64_C(0x7ff0000000000000)) n_pinf = 1;
                    else n_nan = 1;
                } else if (prod < 1e-280) {
                    // Preserve tiny terms when their product underflows
                    for (size_t j = 0; j < n; ++j)
                        extra += fm_log_safe(x[base + i + j], &n_nan, &n_ninf, &n_pinf);
                } else if (bits != UINT64_C(0x3ff0000000000000)) {
                    x[count++] = prod;
                }
            }
        }
        if (n_nan || n_ninf || n_pinf) return fm_nonfinite_value(n_nan, n_ninf, n_pinf);
        if (count) fm_log_values(x, out, count);
        for (size_t i = 0; i < count; ++i) extra += out[i];
        return extra;
    }

    // Check finite probabilities strictly inside (0, 1) via IEEE-754 bits
    static inline FM_UNUSED int fm_unit_bad(double x) {
        return (fm_double_bits(x) - UINT64_C(1)) >= UINT64_C(0x3fefffffffffffff);
    }

    typedef struct {
        double v[512];
        double w[512];
        double out[512];
        size_t count;
        double extra;
        double err;
        int n_nan;
        int n_ninf;
        int n_pinf;
    } fm_log_batch;

    static inline FM_UNUSED void fm_log_batch_init(fm_log_batch *b) {
        b->count = 0;
        b->extra = 0.0;
        b->err = 0.0;
        b->n_nan = 0;
        b->n_ninf = 0;
        b->n_pinf = 0;
    }

    static inline FM_UNUSED void fm_log_batch_add(fm_log_batch *b, double sum) {
        const int tag = fm_nonfinite_tag(sum);
        if (tag) {
            if (tag & 4) b->n_nan = 1;
            else if (tag & 1) b->n_ninf = 1;
            else b->n_pinf = 1;
            return;
        }
        // Preserve compensated sums under fast-math
        volatile double y = sum - b->err;
        volatile double t = b->extra + y;
        volatile double z = t - b->extra;
        b->err = z - y;
        b->extra = t;
    }

    static inline FM_UNUSED void fm_log_batch_flush(fm_log_batch *b) {
        if (!b->count) return;
        fm_log_values(b->v, b->out, b->count);
        for (size_t i = 0; i < b->count; i += 64) {
            const size_t end = i + 64 < b->count ? i + 64 : b->count;
            double sum = 0.0;
            FM_OMP_SIMD(omp simd reduction(+:sum))
            for (size_t j = i; j < end; ++j) sum += b->w[j] * b->out[j];
            fm_log_batch_add(b, sum);
        }
        b->count = 0;
    }

    static inline FM_UNUSED double fm_log_batch_finish(fm_log_batch *b) {
        if (b->n_nan || b->n_ninf || b->n_pinf) {
            b->count = 0;
            return fm_nonfinite_value(b->n_nan, b->n_ninf, b->n_pinf);
        }
        fm_log_batch_flush(b);
        if (b->n_nan || b->n_ninf || b->n_pinf) {
            return fm_nonfinite_value(b->n_nan, b->n_ninf, b->n_pinf);
        }
        return b->extra;
    }

    // Batch compacted packed-genotype log terms across a multi-row tile
    static inline FM_UNUSED void fm_packed_batch_push(
            fm_log_batch *b, const uint8_t *row, size_t start,
            const double *h, const double *v, size_t n,
            const uint8_t *mask, double scale) {
        static const int dosage[4] = {2, 9, 1, 0};
        for (size_t i = 0; i < n; i += 16) {
            const size_t end = i + 16 < n ? i + 16 : n;
            double prod = 1.0;
            for (size_t j = i; j < end; ++j) prod *= v[j];
            const uint64_t bits = fm_double_bits(prod);
            if ((bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000)) {
                if (bits == UINT64_C(0x7ff0000000000000)) b->n_pinf = 1;
                else b->n_nan = 1;
            } else if (prod < 1e-280) {
                double sum = 0.0;
                for (size_t j = i; j < end; ++j) {
                    const int c = (row[(start + j) >> 2] >> (((start + j) & 3) * 2)) & 3;
                    if (c == 1 || (mask && mask[j])) continue;
                    sum += fm_packed_term(h[j], dosage[c], &b->n_nan, &b->n_ninf, &b->n_pinf);
                }
                fm_log_batch_add(b, scale * sum);
            } else if (bits == UINT64_C(0x3ff0000000000000)) {
                continue;
            } else if (prod > 0.5) {
                if (b->count + (end - i) > 512) fm_log_batch_flush(b);
                for (size_t j = i; j < end; ++j) {
                    const int c = (row[(start + j) >> 2] >> (((start + j) & 3) * 2)) & 3;
                    if (c == 1 || (mask && mask[j])) continue;
                    b->v[b->count] = c == 0 ? h[j] : 1.0 - h[j];
                    b->w[b->count++] = 2.0 * scale;
                }
            } else {
                if (b->count >= 512) fm_log_batch_flush(b);
                b->v[b->count] = prod;
                b->w[b->count++] = scale;
            }
        }
    }
    static inline FM_UNUSED double fm_packed_products(
            const uint8_t *row, size_t start, const double *h,
            const double *v, size_t n, const uint8_t *mask) {
        fm_log_batch batch;
        fm_log_batch_init(&batch);
        fm_packed_batch_push(&batch, row, start, h, v, n, mask, 1.0);
        return fm_log_batch_finish(&batch);
    }
    """
    ctypedef struct fm_log_batch:
        double extra
    void fm_log_init() noexcept nogil
    void fm_log_values(const double*, double*, size_t) noexcept nogil
    double fm_packed_term(double, int, int*, int*, int*) noexcept nogil
    double fm_log_products(double*, double*, size_t, size_t, size_t) noexcept nogil
    double fm_packed_products(
        const uint8_t*, size_t, const double*, const double*, size_t, const uint8_t*
    ) noexcept nogil
    void fm_log_batch_init(fm_log_batch*) noexcept nogil
    void fm_log_batch_add(fm_log_batch*, double) noexcept nogil
    double fm_log_batch_finish(fm_log_batch*) noexcept nogil
    void fm_packed_batch_push(
        fm_log_batch*, const uint8_t*, size_t, const double*, const double*,
        size_t, const uint8_t*, double
    ) noexcept nogil
