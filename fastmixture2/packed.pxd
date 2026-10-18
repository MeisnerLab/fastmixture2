# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True

# Shared genotype decoding, likelihood, and reproducible CV helpers

from libc.stdint cimport uint8_t, uint64_t

ctypedef uint8_t u8
ctypedef float f32


cdef extern from *:
    """
    #include <stddef.h>
    #include <stdint.h>
    #include <string.h>
    #if defined(__AVX2__)
    #define FM_AVX2 1
    #define FM_TARGET_AVX2
    #define fm_avx2 1
    #elif defined(FASTMIXTURE2_DISPATCH) && \
            (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
    #define FM_AVX2 1
    #define FM_TARGET_AVX2 __attribute__((target("avx2")))
    static int fm_avx2 = 0;
    #else
    #define FM_AVX2 0
    #define FM_TARGET_AVX2
    #define fm_avx2 0
    #endif
    #if FM_AVX2
    #include <immintrin.h>
    #endif

    static inline int fm_simd_init(void) {
        #if FM_AVX2 && !defined(__AVX2__)
        __builtin_cpu_init();
        fm_avx2 = __builtin_cpu_supports("avx2") != 0;
        #endif
        return fm_avx2;
    }

    #if FM_AVX2
    static inline FM_TARGET_AVX2 ptrdiff_t fm_packed_center_avx2(
            const uint8_t *row, float *out, ptrdiff_t n, float center) {
        ptrdiff_t i = 0;

        // Preserve FP32 subtraction and zero signs under fast-math
        const __m128 t4 = _mm_blend_ps(
            _mm_sub_ps(_mm_setr_ps(2.0f, 0.0f, 1.0f, 0.0f), _mm_set1_ps(center)),
            _mm_setzero_ps(), 2);
        const __m256 t8 = _mm256_insertf128_ps(_mm256_castps128_ps256(t4), t4, 1);
        const __m256i sh0 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh1 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i mask = _mm256_set1_epi32(3);
        for (; i + 16 <= n; i += 16) {
            uint32_t b;
            memcpy(&b, row + (i >> 2), sizeof(b));
            const __m256i v = _mm256_set1_epi32(b);
            const __m256i c0 = _mm256_and_si256(_mm256_srlv_epi32(v, sh0), mask);
            const __m256i c1 = _mm256_and_si256(_mm256_srlv_epi32(v, sh1), mask);
            _mm256_storeu_ps(out + i, _mm256_permutevar8x32_ps(t8, c0));
            _mm256_storeu_ps(out + i + 8, _mm256_permutevar8x32_ps(t8, c1));
        }
        if (i + 8 <= n) {
            uint16_t b;
            memcpy(&b, row + (i >> 2), sizeof(b));
            const __m256i c = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(b), sh0), mask);
            _mm256_storeu_ps(out + i, _mm256_permutevar8x32_ps(t8, c));
            i += 8;
        }
        return i;
    }
    #endif

    static inline ptrdiff_t fm_packed_center(
            const uint8_t *row, float *out, ptrdiff_t n, float center) {
        #if FM_AVX2
        if (fm_avx2) return fm_packed_center_avx2(row, out, n, center);
        #endif
        return 0;
    }

    static inline uint64_t fm_fold_reduce(
            uint64_t value, uint64_t folds) {
    #if defined(__SIZEOF_INT128__)
        return (uint64_t)(((__uint128_t)value * folds) >> 64);
    #else
        return value % folds;
    #endif
    }

    """
    int fm_simd_init() noexcept nogil
    uint64_t fm_fold_reduce(uint64_t, uint64_t) noexcept nogil
    Py_ssize_t fm_packed_center(const u8*, f32*, Py_ssize_t, f32) noexcept nogil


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


### Hash one genotype entry for CV assignment
cdef inline uint64_t foldHash(
        const uint64_t i, const uint64_t seed
    ) noexcept nogil:
    cdef uint64_t x = i + seed + <uint64_t>0x9E3779B97F4A7C15
    x = (x ^ (x >> 30)) * <uint64_t>0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * <uint64_t>0x94D049BB133111EB
    return x ^ (x >> 31)


### Assign one genotype entry to a CV fold
cdef inline Py_ssize_t entryFold(
        const uint64_t i, const uint64_t seed, const Py_ssize_t folds
    ) noexcept nogil:
    return <Py_ssize_t>fm_fold_reduce(foldHash(i, seed), <uint64_t>folds)


### Test whether one genotype entry is held out
cdef inline bint heldOut(
        const Py_ssize_t j, const Py_ssize_t i, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    return entryFold(j * N + i, seed, folds) == fold
