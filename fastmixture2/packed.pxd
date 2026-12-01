# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True

# Shared genotype decoding, likelihood, and reproducible CV helpers

from cpython.pycapsule cimport PyCapsule_GetName, PyCapsule_GetPointer
from libc.stdint cimport int64_t, uint8_t, uint64_t, uintptr_t

ctypedef uint8_t u8
ctypedef float f32
ctypedef double f64
ctypedef fused real:
    f32
    f64

ctypedef void (*dgemm32)(
    char*, char*, int*, int*, int*, f64*, f64*, int*,
    f64*, int*, f64*, f64*, int*
) noexcept nogil
ctypedef void (*dgemm64)(
    char*, char*, int64_t*, int64_t*, int64_t*, f64*, f64*, int64_t*,
    f64*, int64_t*, f64*, f64*, int64_t*
) noexcept nogil
ctypedef void (*sgemm32)(
    char*, char*, int*, int*, int*, f32*, f32*, int*,
    f32*, int*, f32*, f32*, int*
) noexcept nogil
ctypedef void (*sgemm64)(
    char*, char*, int64_t*, int64_t*, int64_t*, f32*, f32*, int64_t*,
    f32*, int64_t*, f32*, f32*, int64_t*
) noexcept nogil


### Store resolved Fortran BLAS entry points and threading capability
cdef struct BlasApi:
    dgemm32 d32
    dgemm64 d64
    sgemm32 s32
    sgemm64 s64
    bint parallel


cdef extern from *:
    """
    #include <stddef.h>
    #include <stdint.h>
    #include <string.h>
    #ifdef _OPENMP
    #define FM_OMP_SIMD(...) _Pragma(#__VA_ARGS__)
    #else
    #define FM_OMP_SIMD(...)
    #endif
    #if defined(FASTMIXTURE2_DISPATCH) && \
            (defined(__x86_64__) || defined(__i386__)) && \
            (defined(__GNUC__) || defined(__clang__)) && \
            !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER)
    #define FM_X86_DISPATCH 1
    #else
    #define FM_X86_DISPATCH 0
    #endif
    #if defined(__AVX512F__) && defined(__AVX512BW__) && \
            defined(__AVX512DQ__) && defined(__AVX512VL__) && \
            defined(__AVX2__) && defined(__FMA__)
    #define FM_AVX512 1
    #define FM_AVX512_NATIVE 1
    #define FM_TARGET_AVX512
    #define fm_avx512 1
    #elif FM_X86_DISPATCH
    #define FM_AVX512 1
    #define FM_AVX512_NATIVE 0
    #define FM_TARGET_AVX512 \
        __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,popcnt")))
    static int fm_avx512 = 0;
    #else
    #define FM_AVX512 0
    #define FM_AVX512_NATIVE 0
    #define FM_TARGET_AVX512
    #define fm_avx512 0
    #endif
    #if defined(__AVX2__) && defined(__FMA__)
    #define FM_AVX2_FMA 1
    #define FM_AVX2_FMA_NATIVE 1
    #define FM_TARGET_AVX2_FMA
    #define fm_avx2_fma 1
    #elif FM_X86_DISPATCH
    #define FM_AVX2_FMA 1
    #define FM_AVX2_FMA_NATIVE 0
    #define FM_TARGET_AVX2_FMA __attribute__((target("avx2,fma,popcnt")))
    static int fm_avx2_fma = 0;
    #else
    #define FM_AVX2_FMA 0
    #define FM_AVX2_FMA_NATIVE 0
    #define FM_TARGET_AVX2_FMA
    #define fm_avx2_fma 0
    #endif
    #if defined(__AVX2__)
    #define FM_AVX2 1
    #define FM_AVX2_NATIVE 1
    #define FM_TARGET_AVX2
    #define fm_avx2 1
    #elif FM_X86_DISPATCH
    #define FM_AVX2 1
    #define FM_AVX2_NATIVE 0
    #define FM_TARGET_AVX2 __attribute__((target("avx2,popcnt")))
    static int fm_avx2 = 0;
    #else
    #define FM_AVX2 0
    #define FM_AVX2_NATIVE 0
    #define FM_TARGET_AVX2
    #define fm_avx2 0
    #endif
    #if FM_AVX512 && !FM_AVX512_NATIVE
    #define FM_DEF_AVX512(M) M(_avx512, FM_TARGET_AVX512)
    #define FM_TRY_AVX512(FN, ...) if (fm_avx512) { FN##_avx512(__VA_ARGS__); break; }
    #define FM_TRY_AVX512_RET(FN, ...) if (fm_avx512) return FN##_avx512(__VA_ARGS__);
    #else
    #define FM_DEF_AVX512(M)
    #define FM_TRY_AVX512(FN, ...)
    #define FM_TRY_AVX512_RET(FN, ...)
    #endif
    #if FM_AVX2_FMA && !FM_AVX2_FMA_NATIVE
    #define FM_DEF_AVX2_FMA(M) M(_avx2_fma, FM_TARGET_AVX2_FMA)
    #define FM_TRY_AVX2_FMA(FN, ...) if (fm_avx2_fma) { FN##_avx2_fma(__VA_ARGS__); break; }
    #define FM_TRY_AVX2_FMA_RET(FN, ...) if (fm_avx2_fma) return FN##_avx2_fma(__VA_ARGS__);
    #else
    #define FM_DEF_AVX2_FMA(M)
    #define FM_TRY_AVX2_FMA(FN, ...)
    #define FM_TRY_AVX2_FMA_RET(FN, ...)
    #endif
    #if FM_AVX2 && !FM_AVX2_NATIVE
    #define FM_DEF_AVX2(M) M(_avx2, FM_TARGET_AVX2)
    #define FM_TRY_AVX2(FN, ...) if (fm_avx2) { FN##_avx2(__VA_ARGS__); break; }
    #define FM_TRY_AVX2_RET(FN, ...) if (fm_avx2) return FN##_avx2(__VA_ARGS__);
    #else
    #define FM_DEF_AVX2(M)
    #define FM_TRY_AVX2(FN, ...)
    #define FM_TRY_AVX2_RET(FN, ...)
    #endif
    #define FM_INSTANTIATE_X86(M) FM_DEF_AVX512(M) FM_DEF_AVX2(M) M(_base, )
    #define FM_INSTANTIATE_X86_FMA(M) \
        FM_DEF_AVX512(M) FM_DEF_AVX2_FMA(M) FM_DEF_AVX2(M) M(_base, )
    #define FM_DISPATCH_X86_VOID(FN, ...) do { \
        FM_TRY_AVX512(FN, __VA_ARGS__) \
        FM_TRY_AVX2(FN, __VA_ARGS__) \
        FN##_base(__VA_ARGS__); \
    } while (0)
    #define FM_DISPATCH_X86_FMA_VOID(FN, ...) do { \
        FM_TRY_AVX512(FN, __VA_ARGS__) \
        FM_TRY_AVX2_FMA(FN, __VA_ARGS__) \
        FM_TRY_AVX2(FN, __VA_ARGS__) \
        FN##_base(__VA_ARGS__); \
    } while (0)
    #define FM_DISPATCH_X86_FMA_RET(FN, ...) do { \
        FM_TRY_AVX512_RET(FN, __VA_ARGS__) \
        FM_TRY_AVX2_FMA_RET(FN, __VA_ARGS__) \
        FM_TRY_AVX2_RET(FN, __VA_ARGS__) \
        return FN##_base(__VA_ARGS__); \
    } while (0)
    #if FM_AVX2
    #if FM_AVX2_FMA && !FM_AVX2_FMA_NATIVE
    #define FM_DEFINE_AVX2_FMA(M) M(_avx2, FM_TARGET_AVX2) M(_avx2_fma, FM_TARGET_AVX2_FMA)
    #define FM_CALL_AVX2_FMA(FN, ...) \
        (fm_avx2_fma ? FN##_avx2_fma(__VA_ARGS__) : FN##_avx2(__VA_ARGS__))
    #else
    #define FM_DEFINE_AVX2_FMA(M) M(_avx2, FM_TARGET_AVX2)
    #define FM_CALL_AVX2_FMA(FN, ...) FN##_avx2(__VA_ARGS__)
    #endif
    #endif
    #define PRO_MIN 1e-5
    #define PRO_MAX (1.0 - 1e-5)
    #if FM_AVX2 || FM_AVX512
    #include <immintrin.h>

    // Deinterleave contiguous float32 genotype-likelihood triplets without gathers
    #define FM_GL_LOAD4(ptr, l0, l1, l2) do {                                        \
        const float *_fm_g = (ptr);                                                  \
        const __m128 _fm_x0 = _mm_loadu_ps(_fm_g);                                   \
        const __m128 _fm_x1 = _mm_loadu_ps(_fm_g + 4);                               \
        const __m128 _fm_x2 = _mm_loadu_ps(_fm_g + 8);                               \
        const __m128 _fm_a0 = _mm_shuffle_ps(                                        \
            _fm_x1, _fm_x2, _MM_SHUFFLE(2, 1, 3, 2));                                \
        const __m128 _fm_b0 = _mm_shuffle_ps(                                        \
            _fm_x0, _fm_x1, _MM_SHUFFLE(1, 0, 2, 1));                                \
        (l0) = _mm_shuffle_ps(_fm_x0, _fm_a0, _MM_SHUFFLE(2, 0, 3, 0));              \
        (l1) = _mm_shuffle_ps(_fm_b0, _fm_a0, _MM_SHUFFLE(3, 1, 2, 0));              \
        (l2) = _mm_shuffle_ps(_fm_b0, _fm_x2, _MM_SHUFFLE(3, 0, 3, 1));              \
    } while (0)

    #define FM_GL_LOAD8(ptr, l0, l1, l2) do {                                        \
        const float *_fm_g = (ptr);                                                  \
        const __m256 _fm_x0 = _mm256_insertf128_ps(                                  \
            _mm256_castps128_ps256(_mm_loadu_ps(_fm_g)),                             \
            _mm_loadu_ps(_fm_g + 12), 1);                                            \
        const __m256 _fm_x1 = _mm256_insertf128_ps(                                  \
            _mm256_castps128_ps256(_mm_loadu_ps(_fm_g + 4)),                         \
            _mm_loadu_ps(_fm_g + 16), 1);                                            \
        const __m256 _fm_x2 = _mm256_insertf128_ps(                                  \
            _mm256_castps128_ps256(_mm_loadu_ps(_fm_g + 8)),                         \
            _mm_loadu_ps(_fm_g + 20), 1);                                            \
        const __m256 _fm_a0 = _mm256_shuffle_ps(                                     \
            _fm_x1, _fm_x2, _MM_SHUFFLE(2, 1, 3, 2));                                \
        const __m256 _fm_b0 = _mm256_shuffle_ps(                                     \
            _fm_x0, _fm_x1, _MM_SHUFFLE(1, 0, 2, 1));                                \
        (l0) = _mm256_shuffle_ps(_fm_x0, _fm_a0, _MM_SHUFFLE(2, 0, 3, 0));           \
        (l1) = _mm256_shuffle_ps(_fm_b0, _fm_a0, _MM_SHUFFLE(3, 1, 2, 0));           \
        (l2) = _mm256_shuffle_ps(_fm_b0, _fm_x2, _MM_SHUFFLE(3, 0, 3, 1));           \
    } while (0)
    #endif

    #if FM_AVX512
    #define FM_GL_LOAD16(ptr, l0, l1, l2) do {                                       \
        const float *_fm_g = (ptr);                                                  \
        const __m512 _fm_x0 = _mm512_loadu_ps(_fm_g);                                \
        const __m512 _fm_x1 = _mm512_loadu_ps(_fm_g + 16);                           \
        const __m512 _fm_x2 = _mm512_loadu_ps(_fm_g + 32);                           \
        const __m512i _fm_p0a = _mm512_setr_epi32(                                   \
            0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0);                  \
        const __m512i _fm_p0b = _mm512_setr_epi32(                                   \
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29);                   \
        const __m512i _fm_p1a = _mm512_setr_epi32(                                   \
            1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0);                 \
        const __m512i _fm_p1b = _mm512_setr_epi32(                                   \
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30);                   \
        const __m512i _fm_p2a = _mm512_setr_epi32(                                   \
            2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0);                  \
        const __m512i _fm_p2b = _mm512_setr_epi32(                                   \
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31);                   \
        (l0) = _mm512_permutex2var_ps(                                               \
            _mm512_permutex2var_ps(_fm_x0, _fm_p0a, _fm_x1), _fm_p0b, _fm_x2);       \
        (l1) = _mm512_permutex2var_ps(                                               \
            _mm512_permutex2var_ps(_fm_x0, _fm_p1a, _fm_x1), _fm_p1b, _fm_x2);       \
        (l2) = _mm512_permutex2var_ps(                                               \
            _mm512_permutex2var_ps(_fm_x0, _fm_p2a, _fm_x1), _fm_p2b, _fm_x2);       \
    } while (0)
    #endif
    #if (defined(__aarch64__) || defined(__arm64__)) && \
            !defined(__AARCH64EB__) && \
            !(defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    #define FM_NEON 1
    #include <arm_neon.h>
    #else
    #define FM_NEON 0
    #endif

    #if defined(__GNUC__) || defined(__clang__)
    #define FM_UNUSED __attribute__((unused))
    #define FM_BARRIER_512I(v) __asm__("" : "+v"(v))
    #define FM_BARRIER_256I(v) __asm__("" : "+x"(v))
    #define FM_BARRIER_NEON_U64(v) __asm__("" : "+w"(v))
    #else
    #define FM_UNUSED
    #define FM_BARRIER_512I(v) ((void)(v))
    #define FM_BARRIER_256I(v) ((void)(v))
    #define FM_BARRIER_NEON_U64(v) ((void)(v))
    #endif
    #if FM_X86_DISPATCH
    #define FM_ALWAYS_INLINE inline __attribute__((always_inline))
    #else
    #define FM_ALWAYS_INLINE inline
    #endif
    #define FM_RUNTIME_CPUID ((FM_AVX2 && !FM_AVX2_NATIVE) \
        || (FM_AVX2_FMA && !FM_AVX2_FMA_NATIVE) || (FM_AVX512 && !FM_AVX512_NATIVE))

    #if FM_RUNTIME_CPUID
    #include <cpuid.h>

    // Read XCR0 without requiring -mxsave at compile time
    static inline uint32_t fm_xgetbv0(void) {
        uint32_t lo = 0, hi = 0;
        __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
        return lo;
    }
    #endif

    static inline FM_UNUSED int fm_simd_init(void) {
        #if FM_RUNTIME_CPUID
        unsigned int a = 0, b = 0, c = 0, d = 0;
        __cpuid(0, a, b, c, d);
        if (a >= 7) {
            __cpuid(1, a, b, c, d);
            const int osxsave = (c & (1U << 27)) != 0;
            const int has_avx = (c & (1U << 28)) != 0;
            const int has_fma = (c & (1U << 12)) != 0;
            const int has_popcnt = (c & (1U << 23)) != 0;
            if (osxsave && has_avx) {
                const uint32_t xcr0 = fm_xgetbv0();
                const int os_avx = (xcr0 & 0x6U) == 0x6U;
                const int os_avx512 = (xcr0 & 0xe6U) == 0xe6U;
                __cpuid_count(7, 0, a, b, c, d);
                const int has_avx2 = (b & (1U << 5)) != 0 && has_popcnt;
                const int has_512 = (b & (1U << 16)) != 0
                    && (b & (1U << 17)) != 0
                    && (b & (1U << 30)) != 0
                    && (b & (1U << 31)) != 0;
                (void)has_fma;
                (void)os_avx;
                (void)os_avx512;
                (void)has_avx2;
                (void)has_512;
                #if FM_AVX2 && !FM_AVX2_NATIVE
                fm_avx2 = os_avx && has_avx2;
                #endif
                #if FM_AVX2_FMA && !FM_AVX2_FMA_NATIVE
                fm_avx2_fma = os_avx && has_avx2 && has_fma;
                #endif
                #if FM_AVX512 && !FM_AVX512_NATIVE
                fm_avx512 = os_avx && os_avx512 && has_avx2 && has_fma && has_512;
                #endif
            }
        }
        #endif
        return fm_avx512 || fm_avx2_fma || fm_avx2 || FM_NEON;
    }

    typedef int (*fm_mkl_local_fn)(int);
    static fm_mkl_local_fn fm_mkl_local = NULL;

    // Serialize Intel MKL on every OpenMP worker thread when linked against another runtime
    static inline FM_UNUSED void fm_blas_set_mkl(uintptr_t ptr) {
        fm_mkl_local_fn fn = NULL;
        memcpy(&fn, &ptr, sizeof(fn));
        fm_mkl_local = fn;
    }

    #ifdef __APPLE__
    #include <dlfcn.h>
    #include <pthread.h>

    static int (*fm_apple_get_fn)(void) = NULL;
    static int (*fm_apple_set_fn)(int) = NULL;

    static void fm_apple_blas_once(void) {
        void *lib = dlopen(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate",
            RTLD_LAZY | RTLD_LOCAL);
        if (lib == NULL) return;
        void *get_sym = dlsym(lib, "BLASGetThreading");
        void *set_sym = dlsym(lib, "BLASSetThreading");
        int (*get_fn)(void) = NULL;
        int (*set_fn)(int) = NULL;
        memcpy(&get_fn, &get_sym, sizeof(get_fn));
        memcpy(&set_fn, &set_sym, sizeof(set_fn));
        if (get_fn != NULL && set_fn != NULL) {
            fm_apple_get_fn = get_fn;
            fm_apple_set_fn = set_fn;
        } else {
            dlclose(lib);
        }
    }

    // Accelerate stores its BLAS threading mode on each calling thread
    static inline FM_UNUSED int fm_blas_ctrl(int op, int val) {
        static pthread_once_t once = PTHREAD_ONCE_INIT;
        if (op == 0) {
            pthread_once(&once, fm_apple_blas_once);
            return fm_apple_get_fn != NULL && fm_apple_set_fn != NULL;
        }
        if (op == 1) {
            if (fm_apple_get_fn == NULL || fm_apple_set_fn == NULL) return -1;
            const int old = fm_apple_get_fn();
            return fm_apple_set_fn(1) == 0 ? old : -1;
        }
        if (val >= 0 && fm_apple_set_fn != NULL) fm_apple_set_fn(val);
        return 0;
    }

    static inline FM_UNUSED int fm_blas_init(void) { return fm_blas_ctrl(0, 0); }
    static inline FM_UNUSED int fm_blas_serial(void) {
        const int a = fm_blas_ctrl(1, 0);
        const int m = fm_mkl_local != NULL ? fm_mkl_local(1) : -1;
        return (int)(((unsigned int)(a + 1) << 24) | ((unsigned int)(m + 1) & 0xffffffu));
    }
    static inline FM_UNUSED void fm_blas_restore(int old) {
        const int a = (int)((unsigned int)old >> 24) - 1;
        const int m = (old & 0xffffff) - 1;
        (void)fm_blas_ctrl(2, a);
        if (m >= 0 && fm_mkl_local != NULL) (void)fm_mkl_local(m);
    }
    #else
    static inline FM_UNUSED int fm_blas_init(void) { return 1; }
    static inline FM_UNUSED int fm_blas_serial(void) {
        return fm_mkl_local != NULL ? fm_mkl_local(1) : -1;
    }
    static inline FM_UNUSED void fm_blas_restore(int old) {
        if (old >= 0 && fm_mkl_local != NULL) (void)fm_mkl_local(old);
    }
    #endif

    static inline FM_UNUSED void fm_barrier(void) {
        #ifdef _OPENMP
        #pragma omp barrier
        #endif
    }

    // Read raw IEEE-754 bits across an optimizer barrier so -ffast-math cannot fold NaN/Inf
    static inline FM_UNUSED uint64_t fm_double_bits(double x) {
        #if defined(__GNUC__) || defined(__clang__)
        uint64_t bits;
        memcpy(&bits, &x, sizeof(bits));
        __asm__("" : "+r"(bits));
        return bits;
        #else
        union { double d; uint64_t u; } v;
        v.d = x;
        return *(const volatile uint64_t *)&v.u;
        #endif
    }

    // Inspect IEEE-754 exponent bits so NaN and Inf checks survive -ffast-math
    static inline FM_UNUSED int fm_isfinite64(double x) {
        return (fm_double_bits(x) & UINT64_C(0x7ff0000000000000))
            != UINT64_C(0x7ff0000000000000);
    }

    static inline FM_UNUSED uint64_t fm_fold_reduce(
            uint64_t value, uint64_t folds) {
    #if defined(__SIZEOF_INT128__)
        return (uint64_t)(((__uint128_t)value * folds) >> 64);
    #else
        const uint64_t a0 = value & UINT64_C(0xffffffff), a1 = value >> 32;
        const uint64_t b0 = folds & UINT64_C(0xffffffff), b1 = folds >> 32;
        const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        const uint64_t mid = (p00 >> 32) + (p01 & UINT64_C(0xffffffff))
            + (p10 & UINT64_C(0xffffffff));
        return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    #endif
    }

    static inline FM_UNUSED uint64_t fm_splitmix64(uint64_t x) {
        x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
        return x ^ (x >> 31);
    }

    static inline FM_UNUSED int fm_ctz64(uint64_t x) {
    #if defined(__GNUC__) || defined(__clang__)
        return __builtin_ctzll(x);
    #else
        int c = 0;
        while ((x & 1U) == 0) { x >>= 1; ++c; }
        return c;
    #endif
    }

    static inline FM_UNUSED int fm_ctz32(unsigned int x) {
    #if defined(__GNUC__) || defined(__clang__)
        return __builtin_ctz(x);
    #else
        int c = 0;
        while ((x & 1U) == 0) { x >>= 1; ++c; }
        return c;
    #endif
    }

    static inline FM_UNUSED uint64_t fm_fold_base(
            uint64_t marker, uint64_t start, uint64_t samples, uint64_t seed) {
        return marker * samples + start + seed + UINT64_C(0x9e3779b97f4a7c15);
    }

    // Convert fm_fold_reduce(x, folds) == fold into an exact unsigned range test
    static inline FM_UNUSED int fm_fold_bounds(
            uint64_t fold, uint64_t folds, uint64_t *lo_out, uint64_t *span_out) {
        if (folds == 0 || fold >= folds) {
            *lo_out = 0;
            *span_out = 0;
            return 0;
        }
    #if defined(__SIZEOF_INT128__)
        const __uint128_t num_lo = (__uint128_t)fold << 64;
        const uint64_t lo = fold == 0 ? 0 : (uint64_t)((num_lo + (folds - 1)) / folds);
        const uint64_t hi = fold + 1 == folds ? UINT64_MAX
            : (uint64_t)((((__uint128_t)(fold + 1) << 64) - 1) / folds);
        *lo_out = lo;
        *span_out = hi - lo;
    #else
        *lo_out = fold;
        *span_out = folds;
    #endif
        return 1;
    }

    #if FM_AVX512 && defined(__SIZEOF_INT128__)
    static FM_UNUSED FM_TARGET_AVX512 uint64_t fm_held_mask64_avx512(
            uint64_t base, int n, uint64_t lo, uint64_t span) {
        const __m512i c1 = _mm512_set1_epi64((long long)UINT64_C(0xbf58476d1ce4e5b9));
        const __m512i c2 = _mm512_set1_epi64((long long)UINT64_C(0x94d049bb133111eb));
        const __m512i vlo = _mm512_set1_epi64((long long)lo);
        const __m512i vspan = _mm512_set1_epi64((long long)span);
        const __m512i inc = _mm512_set1_epi64(8);
        __m512i vx = _mm512_add_epi64(
            _mm512_set1_epi64((long long)base), _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0));
        uint64_t mask = 0;
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            __m512i x = vx;
            x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 30)), c1);
            x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 27)), c2);
            x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
            const uint64_t m8 = (uint64_t)_mm512_cmp_epu64_mask(
                _mm512_sub_epi64(x, vlo), vspan, _MM_CMPINT_LE);
            mask |= m8 << j;
            vx = _mm512_add_epi64(vx, inc);
        }
        for (; j < n; ++j) {
            const uint64_t h = fm_splitmix64(base + (uint64_t)j);
            mask |= (uint64_t)((uint64_t)(h - lo) <= span) << j;
        }
        return mask;
    }
    #endif

    // Compute held-out membership bitmask for up to 64 contiguous sample indices
    static inline FM_UNUSED uint64_t fm_held_mask64(
            uint64_t base, int n, uint64_t lo, uint64_t span) {
    #if defined(__SIZEOF_INT128__)
        #if FM_AVX512
        if (fm_avx512 && n >= 8) return fm_held_mask64_avx512(base, n, lo, span);
        #endif
        uint64_t mask = 0;
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            const uint64_t h0 = fm_splitmix64(base + (uint64_t)j);
            const uint64_t h1 = fm_splitmix64(base + (uint64_t)(j + 1));
            const uint64_t h2 = fm_splitmix64(base + (uint64_t)(j + 2));
            const uint64_t h3 = fm_splitmix64(base + (uint64_t)(j + 3));
            const uint64_t m4 = (uint64_t)((uint64_t)(h0 - lo) <= span)
                | ((uint64_t)((uint64_t)(h1 - lo) <= span) << 1)
                | ((uint64_t)((uint64_t)(h2 - lo) <= span) << 2)
                | ((uint64_t)((uint64_t)(h3 - lo) <= span) << 3);
            mask |= m4 << j;
        }
        for (; j < n; ++j) {
            const uint64_t h = fm_splitmix64(base + (uint64_t)j);
            mask |= (uint64_t)((uint64_t)(h - lo) <= span) << j;
        }
        return mask;
    #else
        uint64_t mask = 0;
        for (int j = 0; j < n; ++j) {
            const uint64_t h = fm_splitmix64(base + (uint64_t)j);
            mask |= (uint64_t)(fm_fold_reduce(h, span) == lo) << j;
        }
        return mask;
    #endif
    }

    static inline FM_UNUSED uint64_t fm_keep_mask64(
            uint64_t base, int n, uint64_t lo, uint64_t span) {
        const uint64_t valid = n == 64 ? ~UINT64_C(0) : ((UINT64_C(1) << n) - 1);
        return valid & ~fm_held_mask64(base, n, lo, span);
    }

    static inline FM_UNUSED int fm_held_out(
            uint64_t marker, uint64_t sample, uint64_t samples,
            uint64_t fold, uint64_t folds, uint64_t seed) {
        if (folds == 0 || fold >= folds) return 0;
        const uint64_t x = fm_splitmix64(fm_fold_base(marker, sample, samples, seed));
        return fm_fold_reduce(x, folds) == fold;
    }

    // Apply BODY at each held-out index j in [0, n) using exact unsigned range tests
    #define FM_FOR_HELD(N, MARKER, START, SAMPLES, FOLD, FOLDS, SEED, BODY)          \
        do {                                                                         \
            uint64_t lo, span;                                                       \
            if (!fm_fold_bounds((FOLD), (FOLDS), &lo, &span)) return;                \
            const uint64_t base = fm_fold_base((MARKER), (START), (SAMPLES), (SEED)); \
            for (ptrdiff_t b = 0; b < (N); b += 64) {                                \
                const int m = (int)((N) - b < 64 ? (N) - b : 64);                    \
                uint64_t mask = fm_held_mask64(base + (uint64_t)b, m, lo, span);     \
                while (mask) {                                                       \
                    const ptrdiff_t j = b + fm_ctz64(mask);                          \
                    mask &= mask - 1;                                                \
                    BODY;                                                            \
                }                                                                    \
            }                                                                        \
        } while (0)

    // Zero held-out pairs or rows via 64-entry range-tested bitmasks
    #define FM_DEFINE_FOLD_MASK(SFX, REAL)                                           \
    static inline FM_UNUSED void fm_fold_mask_pair_##SFX(                            \
            REAL *t, REAL *w, int n, uint64_t marker, uint64_t start,                \
            uint64_t samples, uint64_t fold, uint64_t folds, uint64_t seed) {        \
        FM_FOR_HELD(n, marker, start, samples, fold, folds, seed,                    \
                    t[j] = (REAL)0; w[j] = (REAL)0);                                 \
    }                                                                                \
    static inline FM_UNUSED void fm_fold_zero_##SFX(                                 \
            REAL *x, ptrdiff_t n, uint64_t marker, uint64_t samples,                 \
            uint64_t fold, uint64_t folds, uint64_t seed) {                          \
        FM_FOR_HELD(n, marker, 0, samples, fold, folds, seed, x[j] = (REAL)0);       \
    }
    FM_DEFINE_FOLD_MASK(f64, double)
    FM_DEFINE_FOLD_MASK(f32, float)
    #undef FM_DEFINE_FOLD_MASK

    // Set held-out likelihood factors to 1.0 via 64-entry range-tested bitmasks
    static inline FM_UNUSED void fm_fold_mask_one_f64(
            double *h, ptrdiff_t n, uint64_t marker, uint64_t start,
            uint64_t samples, uint64_t fold, uint64_t folds, uint64_t seed) {
        FM_FOR_HELD(n, marker, start, samples, fold, folds, seed, h[j] = 1.0);
    }

    // Populate held-out mask and neutral values via 64-entry range-tested bitmasks
    static inline FM_UNUSED void fm_fold_mask_scored(
            uint8_t *held, double *c, double *t, double *w, ptrdiff_t n,
            uint64_t marker, uint64_t start, uint64_t samples,
            uint64_t fold, uint64_t folds, uint64_t seed) {
        if (n <= 0) return;
        memset(held, 0, (size_t)n);
        FM_FOR_HELD(
            n, marker, start, samples, fold, folds, seed,
            held[j] = 1; c[j] = 1.0; if (t != NULL) { t[j] = 0.0; w[j] = 0.0; });
    }
    #undef FM_FOR_HELD

    // Materialize a double from raw IEEE-754 bits across an optimizer barrier
    static inline FM_UNUSED double fm_bits_double(uint64_t bits) {
        #if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+r"(bits));
        #else
        const volatile uint64_t v = bits;
        bits = v;
        #endif
        double x;
        memcpy(&x, &bits, sizeof(x));
        return x;
    }

    // Return a quiet NaN that -ffast-math cannot fold away
    static inline FM_UNUSED double fm_qnan(void) {
        return fm_bits_double(UINT64_C(0x7ff8000000000000));
    }

    // Classify non-finite IEEE-754 doubles across an optimizer barrier for -ffast-math
    static inline FM_UNUSED int fm_nonfinite_tag(double x) {
        const uint64_t bits = fm_double_bits(x);
        if ((bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000))
            return 0;
        if ((bits & UINT64_C(0x000fffffffffffff)) != 0) return 4;
        return (bits >> 63) ? 1 : 2;
    }

    // Materialize a non-finite double without relying on -ffast-math FP arithmetic
    static inline FM_UNUSED double fm_nonfinite_value(int n_nan, int n_ninf, int n_pinf) {
        uint64_t bits = UINT64_C(0x7ff8000000000000);
        if (!n_nan) {
            if (n_ninf && !n_pinf) bits = UINT64_C(0xfff0000000000000);
            else if (n_pinf && !n_ninf) bits = UINT64_C(0x7ff0000000000000);
        }
        return fm_bits_double(bits);
    }

    static inline FM_UNUSED double fm_nonfinite_mask(int nf) {
        return fm_nonfinite_value(nf & 4, nf & 1, nf & 2);
    }

    // Check a matrix slice for NaN or Inf via raw IEEE-754 bits
    static inline FM_UNUSED int fm_any_nonfinite(const double *x, size_t n) {
        #if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+r"(x));
        #endif
        uint64_t bad = 0;
        const uint64_t exp_mask = UINT64_C(0x7ff0000000000000);
        FM_OMP_SIMD(omp simd reduction(|:bad))
        for (size_t i = 0; i < n; ++i) {
            uint64_t bits;
            memcpy(&bits, x + i, sizeof(bits));
            bad |= ((bits & exp_mask) == exp_mask);
        }
        return bad != 0;
    }

    // Check a matrix slice for NaN or Inf across OpenMP worker threads
    static inline FM_UNUSED int fm_any_nonfinite_mt(const double *x, size_t n, int n_thr) {
        if (n == 0) return 0;
        if (n < 65536 || n_thr <= 1) return fm_any_nonfinite(x, n);
        const size_t blk = 16384;
        const size_t nb = (n + blk - 1) / blk;
        const int thr = nb < (size_t)n_thr ? (int)nb : n_thr;
        (void)thr;
        int bad = 0;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(|:bad) num_threads(thr)
        #endif
        for (ptrdiff_t b = 0; b < (ptrdiff_t)nb; ++b) {
            const size_t off = (size_t)b * blk;
            const size_t len = n - off < blk ? n - off : blk;
            bad |= fm_any_nonfinite(x + off, len);
        }
        return bad != 0;
    }

    // Propagate non-finite P or Q inputs into GEMM outputs regardless of BLAS behavior
    static inline FM_UNUSED void fm_fix_h_nonfinite(
            const double *p, const double *q, double *h, int cnt, int n, int K) {
        if (cnt <= 0 || n <= 0 || K <= 0) return;
        const int p_bad = fm_any_nonfinite(p, (size_t)cnt * (size_t)K);
        const int q_bad = fm_any_nonfinite(q, (size_t)n * (size_t)K);
        if (!p_bad && !q_bad) return;
        const double qnan = fm_qnan();
        if (p_bad) {
            for (int j = 0; j < cnt; ++j) {
                if (fm_any_nonfinite(p + (ptrdiff_t)j * K, (size_t)K)) {
                    double *hj = h + (ptrdiff_t)j * n;
                    for (int i = 0; i < n; ++i) hj[i] = qnan;
                }
            }
        }
        if (q_bad) {
            for (int i = 0; i < n; ++i) {
                if (fm_any_nonfinite(q + (ptrdiff_t)i * K, (size_t)K)) {
                    for (int j = 0; j < cnt; ++j) h[(ptrdiff_t)j * n + i] = qnan;
                }
            }
        }
    }

    // Return posterior float64 EM weights at one frequency and complement
    static inline FM_UNUSED void fm_em_gl_ratio(
            const float *gl, double h, double u, double *a, double *b) {
        const double l0 = gl[0], l1 = gl[1], l2 = gl[2];
        const double w1 = 2.0 * l1 * h * u, w2 = l2 * h * h;
        const double den = l0 * u * u + w1 + w2;
        if (den < 1e-300) {
            const double d = (w1 + 2.0 * w2) / 1e-300;
            *a = d / h;
            *b = (2.0 - d) / u;
        } else {
            const double inv = 2.0 / den;
            *a = (l1 * u + l2 * h) * inv;
            *b = (l0 * u + l1 * h) * inv;
        }
    }

    """
    const f64 PRO_MIN
    const f64 PRO_MAX
    int fm_simd_init() noexcept nogil
    int fm_blas_init() noexcept nogil
    int fm_blas_serial() noexcept nogil
    void fm_blas_restore(int) noexcept nogil
    void fm_blas_set_mkl(uintptr_t) noexcept nogil
    void fm_barrier() noexcept nogil
    int fm_isfinite64(double) noexcept nogil
    double fm_qnan() noexcept nogil
    int fm_nonfinite_tag(double) noexcept nogil
    double fm_nonfinite_value(int, int, int) noexcept nogil
    double fm_nonfinite_mask(int) noexcept nogil
    int fm_any_nonfinite(const double*, size_t) noexcept nogil
    int fm_any_nonfinite_mt(const double*, size_t, int) noexcept nogil
    void fm_fix_h_nonfinite(const double*, const double*, double*, int, int, int) noexcept nogil
    int fm_ctz64(uint64_t) noexcept nogil
    uint64_t fm_fold_base(uint64_t, uint64_t, uint64_t, uint64_t) noexcept nogil
    int fm_fold_bounds(uint64_t, uint64_t, uint64_t*, uint64_t*) noexcept nogil
    uint64_t fm_held_mask64(uint64_t, int, uint64_t, uint64_t) noexcept nogil
    uint64_t fm_keep_mask64(uint64_t, int, uint64_t, uint64_t) noexcept nogil
    int fm_held_out(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) noexcept nogil
    void fm_fold_mask_pair_f64(
        double*, double*, int, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
    ) noexcept nogil
    void fm_fold_mask_pair_f32(
        f32*, f32*, int, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
    ) noexcept nogil
    void fm_fold_mask_one_f64(
        double*, Py_ssize_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
    ) noexcept nogil
    void fm_fold_mask_scored(
        uint8_t*, double*, double*, double*, Py_ssize_t,
        uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
    ) noexcept nogil
    void fm_fold_zero_f32(
        f32*, Py_ssize_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
    ) noexcept nogil
    void fm_fold_zero_f64(
        double*, Py_ssize_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
    ) noexcept nogil
    void fm_em_gl_ratio(const f32*, double, double, double*, double*) noexcept nogil


### Bind SciPy Fortran BLAS symbols once per native module
cdef inline void bindBlas(BlasApi* api) except *:
    if api.d32 != NULL or api.d64 != NULL:
        return
    import ctypes
    import scipy
    from scipy.linalg import cython_blas

    cdef:
        const char* d_name
        const char* s_name
        void* d_ptr
        void* s_ptr
        bint ilp64 = False
        bint has_blas_ctrl = False

    cap = cython_blas.__pyx_capi__["dgemm"]
    single = cython_blas.__pyx_capi__["sgemm"]
    d_name = PyCapsule_GetName(cap)
    s_name = PyCapsule_GetName(single)
    d_ptr = PyCapsule_GetPointer(cap, d_name)
    s_ptr = PyCapsule_GetPointer(single, s_name)
    if d_ptr == NULL or s_ptr == NULL:
        raise RuntimeError("SciPy cython_blas entry points are unavailable")

    # Detect ILP64 ABI directly from the Cython capsule signature before consulting metadata
    sig = d_name.decode("ascii", "ignore") if d_name != NULL else ""
    arg = ""
    if "(" in sig and ")" in sig:
        args = sig.split("(", 1)[1].split(")", 1)[0].split(",")
        arg = args[2].replace(" ", "") if len(args) >= 3 else ""
    if arg in ("int*", "int32_t*"):
        ilp64 = False
    elif "64" in arg or "longlong" in arg or ("long" in arg and sizeof(long) == 8):
        ilp64 = True
    else:
        info = {}
        try:
            cfg = scipy.show_config(mode="dicts")
            if isinstance(cfg, dict):
                info = cfg.get("Build Dependencies", {}).get("blas", {}) or {}
        except Exception:
            info = {}
        ilp64 = bool(info.get("cython blas ilp64", False))

    try:
        from threadpoolctl import ThreadpoolController

        ctrl = ThreadpoolController()
        for p in ctrl.lib_controllers:
            if p.user_api == "blas":
                has_blas_ctrl = True
                if p.internal_api == "mkl":
                    fn = getattr(p.dynlib, "MKL_Set_Num_Threads_Local", None)
                    if fn is not None:
                        fm_blas_set_mkl(<uintptr_t>ctypes.cast(fn, ctypes.c_void_p).value)
    except Exception:
        pass

    if ilp64:
        api.d64 = <dgemm64>d_ptr
        api.s64 = <sgemm64>s_ptr
    else:
        api.d32 = <dgemm32>d_ptr
        api.s32 = <sgemm32>s_ptr
    api.parallel = fm_blas_init() != 0 or has_blas_ctrl


### Multiply row-major matrices through the portable Fortran BLAS binding
cdef inline void blasGemm(
        const BlasApi* api, char ta, char tb, int m, int n, int k,
        const real* a, int lda, const real* b, int ldb,
        real beta, real* c, int ldc
    ) noexcept nogil:
    cdef:
        real one = 1.0
        int64_t m64 = m, n64 = n, k64 = k
        int64_t la64 = lda, lb64 = ldb, lc64 = ldc
    if real is f64:
        if api.d32 != NULL:
            api.d32(&tb, &ta, &n, &m, &k, &one, <f64*>b, &ldb, <f64*>a, &lda, &beta, c, &ldc)
        else:
            api.d64(
                &tb, &ta, &n64, &m64, &k64, &one,
                <f64*>b, &lb64, <f64*>a, &la64, &beta, c, &lc64
            )
    else:
        if api.s32 != NULL:
            api.s32(&tb, &ta, &n, &m, &k, &one, <f32*>b, &ldb, <f32*>a, &lda, &beta, c, &ldc)
        else:
            api.s64(
                &tb, &ta, &n64, &m64, &k64, &one,
                <f32*>b, &lb64, <f32*>a, &la64, &beta, c, &lc64
            )


### Clamp one allele frequency to the interior of the unit interval
cdef inline f64 clampP(const f64 val) noexcept nogil:
    return min(max(val, PRO_MIN), PRO_MAX)


### Clamp one float32 allele frequency to the interior of the unit interval
cdef inline f32 clampP32(const f32 val) noexcept nogil:
    return min(max(val, <f32>1e-5), <f32>(1.0 - 1e-5))


### Compute one inner product between marker and sample factors
cdef inline f64 dotRow(const f64* p, const f64* q, const int K) noexcept nogil:
    cdef:
        int k
        f64 h = 0.0
    for k in range(K):
        h += p[k] * q[k]
    return h


### Decode one PLINK two-bit genotype code
cdef inline u8 decodeCode(const u8 code) noexcept nogil:
    if code == 0:
        return 2
    if code == 1:
        return 9
    return 3 - code


### Decode one genotype from a packed row
cdef inline u8 decodePacked(
        const u8* row, const Py_ssize_t i
    ) noexcept nogil:
    return decodeCode((row[i >> 2] >> ((i & 3) << 1)) & 3)


### Identify exactly uniform likelihood triplets
cdef inline bint flatLikelihood(const f32 l0, const f32 l1, const f32 l2) noexcept nogil:
    return l0 == l1 and l1 == l2


### Test whether one genotype entry is held out
cdef inline bint heldOut(
        const Py_ssize_t j, const Py_ssize_t i, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    if fold < 0 or folds <= 0:
        return False
    return fm_held_out(
        <uint64_t>j, <uint64_t>i, <uint64_t>N, <uint64_t>fold, <uint64_t>folds, seed
    ) != 0


### Resolve one packed row without changing the numerical kernels
cdef inline const u8* packedRow(
        const u8[:, ::1] B, const uintptr_t[::1] rows, Py_ssize_t j
    ) noexcept nogil:
    if rows is None:
        return &B[j, 0]
    return <const u8*>rows[j]


### Count rows in contiguous or partitioned packed storage
cdef inline Py_ssize_t packedCount(
        const u8[:, ::1] B, const uintptr_t[::1] rows
    ) noexcept nogil:
    if rows is not None:
        return rows.shape[0]
    if B is not None:
        return B.shape[0]
    return 0
