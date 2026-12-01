# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Randomized-SVD genotype and projection kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport sqrt
from libc.stddef cimport size_t
from libc.stdint cimport uint8_t, uint32_t, uint64_t, uintptr_t
from libc.stdlib cimport free, malloc

from fastmixture2.packed cimport (
    BlasApi, bindBlas, blasGemm, clampP, clampP32, fm_barrier, fm_blas_restore,
    fm_blas_serial, fm_fold_zero_f32, fm_fold_zero_f64, fm_simd_init,
    packedCount, packedRow, real
)

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

cdef extern from *:
    """
    #include <math.h>

    #if FM_AVX512
    static inline FM_TARGET_AVX512 ptrdiff_t fm_packed_center_avx512(
            const uint8_t *row, float *out32, double *out64, ptrdiff_t n, float center) {
        ptrdiff_t i = 0;

        // Preserve FP32 subtraction and zero signs under fast-math
        const __m128 t4 = _mm_blend_ps(
            _mm_sub_ps(_mm_setr_ps(2.0f, 0.0f, 1.0f, 0.0f), _mm_set1_ps(center)),
            _mm_setzero_ps(), 2);
        const __m512 t16 = _mm512_broadcast_f32x4(t4);
        const __m512i sh = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i mask = _mm512_set1_epi32(3);
        for (; i + 16 <= n; i += 16) {
            uint32_t b;
            memcpy(&b, row + (i >> 2), sizeof(b));
            const __m512i c = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(b), sh), mask);
            const __m512 a = _mm512_permutexvar_ps(c, t16);
            if (out32 != NULL) {
                _mm512_storeu_ps(out32 + i, a);
            } else {
                _mm512_storeu_pd(out64 + i, _mm512_cvtps_pd(_mm512_castps512_ps256(a)));
                _mm512_storeu_pd(out64 + i + 8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(a, 1)));
            }
        }
        return i;
    }
    #endif

    #if FM_AVX2
    static inline FM_TARGET_AVX2 ptrdiff_t fm_packed_center_avx2(
            const uint8_t *row, float *out32, double *out64, ptrdiff_t n, float center) {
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
            const __m256 a = _mm256_permutevar8x32_ps(
                t8, _mm256_and_si256(_mm256_srlv_epi32(v, sh0), mask));
            const __m256 c = _mm256_permutevar8x32_ps(
                t8, _mm256_and_si256(_mm256_srlv_epi32(v, sh1), mask));
            if (out32 != NULL) {
                _mm256_storeu_ps(out32 + i, a);
                _mm256_storeu_ps(out32 + i + 8, c);
            } else {
                _mm256_storeu_pd(out64 + i, _mm256_cvtps_pd(_mm256_castps256_ps128(a)));
                _mm256_storeu_pd(out64 + i + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(a, 1)));
                _mm256_storeu_pd(out64 + i + 8, _mm256_cvtps_pd(_mm256_castps256_ps128(c)));
                _mm256_storeu_pd(out64 + i + 12, _mm256_cvtps_pd(_mm256_extractf128_ps(c, 1)));
            }
        }
        if (i + 8 <= n) {
            uint16_t b;
            memcpy(&b, row + (i >> 2), sizeof(b));
            const __m256 a = _mm256_permutevar8x32_ps(
                t8, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(b), sh0), mask));
            if (out32 != NULL) {
                _mm256_storeu_ps(out32 + i, a);
            } else {
                _mm256_storeu_pd(out64 + i, _mm256_cvtps_pd(_mm256_castps256_ps128(a)));
                _mm256_storeu_pd(out64 + i + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(a, 1)));
            }
            i += 8;
        }
        return i;
    }
    #endif

    #if FM_NEON
    static inline ptrdiff_t fm_packed_center_neon(
            const uint8_t *row, float *out32, double *out64, ptrdiff_t n, float center) {
        ptrdiff_t i = 0;
        static const float d_a[4] = {2.0f, 0.0f, 1.0f, 0.0f};
        static const int32_t sh_a[4] = {0, -2, -4, -6};
        const float32x4_t d = vld1q_f32(d_a);
        const int32x4_t sh = vld1q_s32(sh_a);
        const uint32x4_t mask = vdupq_n_u32(3), base = vdupq_n_u32(0x03020100);

        // Preserve FP32 subtraction and zero signs under fast-math
        const uint8x16_t t = vreinterpretq_u8_f32(vsetq_lane_f32(
            0.0f, vsubq_f32(d, vdupq_n_f32(center)), 1));
        for (; i + 8 <= n; i += 8) {
            const uint32x4_t c0 = vandq_u32(vshlq_u32(vdupq_n_u32(row[i >> 2]), sh), mask);
            const uint32x4_t c1 = vandq_u32(vshlq_u32(vdupq_n_u32(row[(i >> 2) + 1]), sh), mask);
            const uint8x16_t ix0 = vreinterpretq_u8_u32(
                vorrq_u32(vmulq_n_u32(c0, 0x04040404), base));
            const uint8x16_t ix1 = vreinterpretq_u8_u32(
                vorrq_u32(vmulq_n_u32(c1, 0x04040404), base));
            const float32x4_t a0 = vreinterpretq_f32_u8(vqtbl1q_u8(t, ix0));
            const float32x4_t a1 = vreinterpretq_f32_u8(vqtbl1q_u8(t, ix1));
            if (out32 != NULL) {
                vst1q_f32(out32 + i, a0);
                vst1q_f32(out32 + i + 4, a1);
            } else {
                vst1q_f64(out64 + i, vcvt_f64_f32(vget_low_f32(a0)));
                vst1q_f64(out64 + i + 2, vcvt_f64_f32(vget_high_f32(a0)));
                vst1q_f64(out64 + i + 4, vcvt_f64_f32(vget_low_f32(a1)));
                vst1q_f64(out64 + i + 6, vcvt_f64_f32(vget_high_f32(a1)));
            }
        }
        for (; i + 4 <= n; i += 4) {
            const uint32x4_t c = vandq_u32(vshlq_u32(vdupq_n_u32(row[i >> 2]), sh), mask);
            const uint8x16_t ix = vreinterpretq_u8_u32(
                vorrq_u32(vmulq_n_u32(c, 0x04040404), base));
            const float32x4_t a = vreinterpretq_f32_u8(vqtbl1q_u8(t, ix));
            if (out32 != NULL) {
                vst1q_f32(out32 + i, a);
            } else {
                vst1q_f64(out64 + i, vcvt_f64_f32(vget_low_f32(a)));
                vst1q_f64(out64 + i + 2, vcvt_f64_f32(vget_high_f32(a)));
            }
        }
        return i;
    }
    #endif

    static inline void fm_packed_center_impl(
            const uint8_t *row, float *out32, double *out64, ptrdiff_t n, float center) {
        ptrdiff_t i = 0;
        #if FM_AVX512
        if (fm_avx512) i = fm_packed_center_avx512(row, out32, out64, n, center);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 8 <= n)
            i += fm_packed_center_avx2(
                row + (i >> 2), out32 ? out32 + i : NULL,
                out64 ? out64 + i : NULL, n - i, center);
        #elif FM_NEON
        i = fm_packed_center_neon(row, out32, out64, n, center);
        #endif
        if (i < n) {
            // Preserve FP32 subtraction and zero signs under fast-math
            volatile float zero = 0.0f;
            const float d[4] = {2.0f - center, 0.0f, 1.0f - center, zero - center};
            if (out32 != NULL) {
                for (; i + 4 <= n; i += 4) {
                    const uint8_t b = row[i >> 2];
                    out32[i] = d[b & 3];
                    out32[i + 1] = d[(b >> 2) & 3];
                    out32[i + 2] = d[(b >> 4) & 3];
                    out32[i + 3] = d[b >> 6];
                }
                for (; i < n; ++i)
                    out32[i] = d[(row[i >> 2] >> ((i & 3) << 1)) & 3];
            } else {
                const double d64[4] = {d[0], d[1], d[2], d[3]};
                for (; i + 4 <= n; i += 4) {
                    const uint8_t b = row[i >> 2];
                    out64[i] = d64[b & 3];
                    out64[i + 1] = d64[(b >> 2) & 3];
                    out64[i + 2] = d64[(b >> 4) & 3];
                    out64[i + 3] = d64[b >> 6];
                }
                for (; i < n; ++i)
                    out64[i] = d64[(row[i >> 2] >> ((i & 3) << 1)) & 3];
            }
        }
    }

    static inline void fm_packed_center(
            const uint8_t *row, float *out, ptrdiff_t n, float center) {
        fm_packed_center_impl(row, out, NULL, n, center);
    }

    static inline void fm_packed_center64(
            const uint8_t *row, double *out, ptrdiff_t n, float center) {
        fm_packed_center_impl(row, NULL, out, n, center);
    }

    // Center genotype-likelihood posterior dosages in FP32 before optional widening
    #if FM_AVX512
    static inline FM_TARGET_AVX512 ptrdiff_t fm_gl_center_avx512(
            const float *gl, float *out32, double *out64, ptrdiff_t n, float p) {
        ptrdiff_t i = 0;
        const float u = 1.0f - p;
        const __m512 uu = _mm512_set1_ps(u * u);
        const __m512 pu2 = _mm512_set1_ps(2.0f * p * u);
        const __m512 pp = _mm512_set1_ps(p * p);
        const __m512 two_p = _mm512_set1_ps(2.0f * p);
        const __m512 eps = _mm512_set1_ps(1e-30f);
        for (; i + 16 <= n; i += 16) {
            __m512 l0, l1, l2;
            FM_GL_LOAD16(gl + 3 * i, l0, l1, l2);
            const __mmask16 keep = (const __mmask16)~(
                _mm512_cmp_ps_mask(l0, l1, _CMP_EQ_OQ)
                & _mm512_cmp_ps_mask(l1, l2, _CMP_EQ_OQ));
            const __m512 w0 = _mm512_mul_ps(l0, uu);
            const __m512 w1 = _mm512_mul_ps(l1, pu2);
            const __m512 w2 = _mm512_mul_ps(l2, pp);
            const __m512 den = _mm512_max_ps(_mm512_add_ps(_mm512_add_ps(w0, w1), w2), eps);
            const __m512 num = _mm512_add_ps(w1, _mm512_add_ps(w2, w2));
            const __m512 res = _mm512_maskz_sub_ps(keep, _mm512_div_ps(num, den), two_p);
            if (out32 != NULL) {
                _mm512_storeu_ps(out32 + i, res);
            } else {
                _mm512_storeu_pd(out64 + i, _mm512_cvtps_pd(_mm512_castps512_ps256(res)));
                _mm512_storeu_pd(out64 + i + 8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(res, 1)));
            }
        }
        return i;
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_GL_CENTER_AVX2(SFX, ATTR)                                          \
    static inline ATTR ptrdiff_t fm_gl_center##SFX(                                      \
            const float *gl, float *out32, double *out64, ptrdiff_t n, float p) {        \
        ptrdiff_t i = 0;                                                                 \
        const float u = 1.0f - p;                                                        \
        const __m256 uu = _mm256_set1_ps(u * u);                                         \
        const __m256 pu2 = _mm256_set1_ps(2.0f * p * u);                                 \
        const __m256 pp = _mm256_set1_ps(p * p);                                         \
        const __m256 two_p = _mm256_set1_ps(2.0f * p);                                   \
        const __m256 eps = _mm256_set1_ps(1e-30f);                                       \
        for (; i + 8 <= n; i += 8) {                                                     \
            __m256 l0, l1, l2;                                                           \
            FM_GL_LOAD8(gl + 3 * i, l0, l1, l2);                                         \
            const __m256 flat = _mm256_and_ps(                                           \
                _mm256_cmp_ps(l0, l1, _CMP_EQ_OQ),                                       \
                _mm256_cmp_ps(l1, l2, _CMP_EQ_OQ));                                      \
            const __m256 w0 = _mm256_mul_ps(l0, uu);                                     \
            const __m256 w1 = _mm256_mul_ps(l1, pu2);                                    \
            const __m256 w2 = _mm256_mul_ps(l2, pp);                                     \
            const __m256 den = _mm256_max_ps(                                            \
                _mm256_add_ps(_mm256_add_ps(w0, w1), w2), eps);                          \
            const __m256 num = _mm256_add_ps(w1, _mm256_add_ps(w2, w2));                 \
            const __m256 res = _mm256_andnot_ps(                                         \
                flat, _mm256_sub_ps(_mm256_div_ps(num, den), two_p));                    \
            if (out32 != NULL) {                                                         \
                _mm256_storeu_ps(out32 + i, res);                                        \
            } else {                                                                     \
                _mm256_storeu_pd(out64 + i, _mm256_cvtps_pd(_mm256_castps256_ps128(res))); \
                _mm256_storeu_pd(                                                        \
                    out64 + i + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(res, 1)));      \
            }                                                                            \
        }                                                                                \
        return i;                                                                        \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_GL_CENTER_AVX2)
    #undef FM_DEFINE_GL_CENTER_AVX2
    #endif

    #if FM_NEON
    static inline ptrdiff_t fm_gl_center_neon(
            const float *gl, float *out32, double *out64, ptrdiff_t n, float p) {
        ptrdiff_t i = 0;
        const float u = 1.0f - p;
        const float32x4_t uu = vdupq_n_f32(u * u);
        const float32x4_t pu2 = vdupq_n_f32(2.0f * p * u);
        const float32x4_t pp = vdupq_n_f32(p * p);
        const float32x4_t two_p = vdupq_n_f32(2.0f * p);
        const float32x4_t eps = vdupq_n_f32(1e-30f);
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (; i + 4 <= n; i += 4) {
            const float32x4x3_t g = vld3q_f32(gl + 3 * i);
            const uint32x4_t flat = vandq_u32(
                vceqq_f32(g.val[0], g.val[1]), vceqq_f32(g.val[1], g.val[2]));
            const float32x4_t w0 = vmulq_f32(g.val[0], uu);
            const float32x4_t w1 = vmulq_f32(g.val[1], pu2);
            const float32x4_t w2 = vmulq_f32(g.val[2], pp);
            const float32x4_t den = vmaxnmq_f32(vaddq_f32(vaddq_f32(w0, w1), w2), eps);
            const float32x4_t num = vaddq_f32(w1, vaddq_f32(w2, w2));
            const float32x4_t res = vbslq_f32(
                flat, zero, vsubq_f32(vdivq_f32(num, den), two_p));
            if (out32 != NULL) {
                vst1q_f32(out32 + i, res);
            } else {
                vst1q_f64(out64 + i, vcvt_f64_f32(vget_low_f32(res)));
                vst1q_f64(out64 + i + 2, vcvt_f64_f32(vget_high_f32(res)));
            }
        }
        return i;
    }
    #endif

    #if defined(__GNUC__) || defined(__clang__)
    #define FM_SVD_NOINLINE __attribute__((noinline))
    #else
    #define FM_SVD_NOINLINE
    #endif

    // Keep scalar posterior-dosage rounding identical between FP32 and widened FP64 outputs
    static FM_SVD_NOINLINE void fm_gl_center_scalar(
            const float *gl, float *out, ptrdiff_t n, float p) {
        const float u = 1.0f - p;
        const float uu = u * u, pu2 = 2.0f * p * u, pp = p * p, two_p = 2.0f * p;
        for (ptrdiff_t i = 0; i < n; ++i) {
            const float l0 = gl[3 * i], l1 = gl[3 * i + 1], l2 = gl[3 * i + 2];
            float val = 0.0f;
            if (!(l0 == l1 && l1 == l2)) {
                const float w0 = l0 * uu, w1 = l1 * pu2, w2 = l2 * pp;
                const float den = fmaxf(w0 + w1 + w2, 1e-30f);
                val = (w1 + 2.0f * w2) / den - two_p;
            }
            out[i] = val;
        }
    }

    static inline void fm_gl_center_impl(
            const float *gl, float *out32, double *out64, ptrdiff_t n, float p) {
        ptrdiff_t i = 0;
        #if FM_AVX512
        if (fm_avx512) i = fm_gl_center_avx512(gl, out32, out64, n, p);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 8 <= n)
            i += FM_CALL_AVX2_FMA(
                fm_gl_center,
                gl + 3 * i, out32 ? out32 + i : NULL,
                out64 ? out64 + i : NULL, n - i, p);
        #elif FM_NEON
        i = fm_gl_center_neon(gl, out32, out64, n, p);
        #endif
        if (i < n) {
            if (out32 != NULL) {
                fm_gl_center_scalar(gl + 3 * i, out32 + i, n - i, p);
            } else {
                float tmp[64];
                for (; i < n; i += 64) {
                    const ptrdiff_t m = n - i < 64 ? n - i : 64;
                    fm_gl_center_scalar(gl + 3 * i, tmp, m, p);
                    for (ptrdiff_t k = 0; k < m; ++k) out64[i + k] = (double)tmp[k];
                }
            }
        }
    }

    static inline void fm_gl_center(const float *gl, float *out, ptrdiff_t n, float p) {
        fm_gl_center_impl(gl, out, NULL, n, p);
    }

    static inline void fm_gl_center64(const float *gl, double *out, ptrdiff_t n, float p) {
        fm_gl_center_impl(gl, NULL, out, n, p);
    }

    // Widen float32 ALS tiles into L1-resident float64 buffers across SIMD tiers
    #define FM_DEFINE_WIDEN32(SFX, ATTR)                                            \
    static inline ATTR void fm_widen_f32_f64##SFX(                                  \
            const float *__restrict src, double *__restrict dst, ptrdiff_t n) {     \
        FM_OMP_SIMD(omp simd)                                                       \
        for (ptrdiff_t i = 0; i < n; ++i) dst[i] = (double)src[i];                  \
    }

    FM_INSTANTIATE_X86(FM_DEFINE_WIDEN32)
    #undef FM_DEFINE_WIDEN32

    static inline void fm_widen_f32_f64(const float *src, double *dst, ptrdiff_t n) {
        FM_DISPATCH_X86_VOID(fm_widen_f32_f64, src, dst, n);
    }
    """
    void fm_packed_center(const u8*, f32*, Py_ssize_t, f32) noexcept nogil
    void fm_packed_center64(const u8*, double*, Py_ssize_t, f32) noexcept nogil
    void fm_gl_center(const f32*, f32*, Py_ssize_t, f32) noexcept nogil
    void fm_gl_center64(const f32*, double*, Py_ssize_t, f32) noexcept nogil
    void fm_widen_f32_f64(const f32*, f64*, Py_ssize_t) noexcept nogil

PACKED_SIMD = bool(fm_simd_init())


### Clip and normalize one ancestry row
cdef inline void _nrmQ(f32* q, const Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f32 sumQ = 0.0
        f32 a, b
    for k in range(K):
        a = q[k]
        b = clampP32(a)
        sumQ += b
        q[k] = b
    for k in range(K):
        q[k] = q[k] / sumQ


### Share centered packed decoding across precisions and indexed panels
cdef inline void _plinkChunkPacked(
        const u8[:, ::1] B, real[:, ::1] X,
        const f32[::1] f, const Py_ssize_t N, const Py_ssize_t m,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const uintptr_t[::1] rows, const u32[::1] markers=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t j, marker
        f32 center
    for j in prange(M, schedule="static"):
        marker = m + j if markers is None else markers[m + j]
        center = 2.0 * f[marker]
        if real is f32:
            fm_packed_center(packedRow(B, rows, marker), &X[j, 0], N, center)
            if fold >= 0 and folds > 0:
                fm_fold_zero_f32(
                    &X[j, 0], N, <uint64_t>marker, <uint64_t>N,
                    <uint64_t>fold, <uint64_t>folds, seed
                )
        else:
            fm_packed_center64(packedRow(B, rows, marker), &X[j, 0], N, center)
            if fold >= 0 and folds > 0:
                fm_fold_zero_f64(
                    &X[j, 0], N, <uint64_t>marker, <uint64_t>N,
                    <uint64_t>fold, <uint64_t>folds, seed
                )


### Load one centered packed genotype tile
cpdef void plinkChunkPacked(
        const u8[:, ::1] B, f32[:, ::1] X,
        const f32[::1] f, const Py_ssize_t N, const Py_ssize_t m,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    _plinkChunkPacked[f32](B, X, f, N, m, fold, folds, seed, rows)


### Widen centered genotypes directly into a float64 tile
cpdef void plinkChunkPacked64(
        const u8[:, ::1] B, f64[:, ::1] X,
        const f32[::1] f, const Py_ssize_t N, const Py_ssize_t m,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    _plinkChunkPacked[f64](B, X, f, N, m, -1, 1, 0, rows)


### Load one indexed centered packed tile
cpdef void plinkChunkPackedIndexed(
        const u8[:, ::1] B, f32[:, ::1] X,
        const u32[::1] markers, const f32[::1] f,
        const Py_ssize_t N, const Py_ssize_t m, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    _plinkChunkPacked[f32](B, X, f, N, m, fold, folds, seed, rows, markers)


### Share posterior centering across precisions and indexed panels
cdef inline void _likelihoodChunk(
        const f32[:, :, ::1] L, real[:, ::1] X,
        const f32[::1] f, const Py_ssize_t m,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const u32[::1] markers=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t N = X.shape[1]
        Py_ssize_t j, marker
        f32 p
    for j in prange(M, schedule="static"):
        marker = m + j if markers is None else markers[m + j]
        p = f[marker]
        if real is f32:
            fm_gl_center(&L[marker, 0, 0], &X[j, 0], N, p)
            if fold >= 0 and folds > 0:
                fm_fold_zero_f32(
                    &X[j, 0], N, <uint64_t>marker, <uint64_t>N,
                    <uint64_t>fold, <uint64_t>folds, seed
                )
        else:
            fm_gl_center64(&L[marker, 0, 0], &X[j, 0], N, p)
            if fold >= 0 and folds > 0:
                fm_fold_zero_f64(
                    &X[j, 0], N, <uint64_t>marker, <uint64_t>N,
                    <uint64_t>fold, <uint64_t>folds, seed
                )


### Center posterior dosages for one SVD tile
cpdef void likelihoodChunk(
        const f32[:, :, ::1] L, f32[:, ::1] X,
        const f32[::1] f, const Py_ssize_t m,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    _likelihoodChunk(L, X, f, m, fold, folds, seed)


### Widen centered dosages directly into a projection tile
cpdef void likelihoodChunk64(
        const f32[:, :, ::1] L, f64[:, ::1] X,
        const f32[::1] f, const Py_ssize_t m,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    _likelihoodChunk(L, X, f, m, fold, folds, seed)


### Center indexed posterior dosages for one likelihood tile
cpdef void likelihoodChunkIndexed(
        const f32[:, :, ::1] L, f32[:, ::1] X,
        const u32[::1] markers, const f32[::1] f,
        const Py_ssize_t m, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    _likelihoodChunk(L, X, f, m, fold, folds, seed, markers)


### Compute Q root-mean-square error
cpdef f32 rmseQ(const f32[:, ::1] A, const f32[:, ::1] B) noexcept nogil:
    cdef:
        const f32* a
        const f32* b
        Py_ssize_t N = A.shape[0]
        Py_ssize_t K = A.shape[1]
        Py_ssize_t i
        f64 r = 0.0
        f64 d
    if N <= 0 or K <= 0 or B.shape[0] < N or B.shape[1] != K:
        return 0.0
    a = &A[0, 0]
    b = &B[0, 0]
    for i in prange(N * K, schedule="static"):
        d = <f64>a[i] - <f64>b[i]
        r += d * d
    return <f32>sqrt(r / (<f64>N * <f64>K))


### Clip and normalize Q rows
cpdef void projectQ(f32[:, ::1] Q) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i
    for i in prange(N, schedule="static"):
        _nrmQ(&Q[i, 0], K)


### Project P entries into the probability box
cpdef void projectP(f32[:, ::1] P) noexcept nogil:
    cdef:
        f32* p
        Py_ssize_t M = P.shape[0]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t j, k
    for j in prange(M, schedule="static"):
        p = &P[j, 0]
        for k in range(K):
            p[k] = clampP32(p[k])


### Scale, shift, and clamp projected frequencies in one parallel pass
cpdef void finishProjectP(f64[:, ::1] P, const f32[::1] f) noexcept nogil:
    cdef:
        f64* p
        Py_ssize_t M = P.shape[0]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t j, k
        f64 fj
    if M <= 0 or K <= 0 or f.shape[0] < M:
        return
    for j in prange(M, schedule="static", use_threads_if=M * K >= 65536):
        p = &P[j, 0]
        fj = <f64>f[j]
        for k in range(K):
            p[k] = clampP(0.5 * p[k] + fj)


cdef BlasApi _blas
cdef object _pool = None


### Bind both precisions through the runtime SciPy BLAS ABI
cdef void _bindProducts() except *:
    global _pool
    if _pool is None:
        from fastmixture2 import sqp

        bindBlas(&_blas)
        _pool = sqp.blasPool()


### Fit the cache-tiled worker team within the dense and scratch budgets
def packedWorkspace(int M, int N, int K, bint double, Py_ssize_t dense,
        Py_ssize_t limit, bint both=False):
    import numpy as np

    if M < 1 or N < 1 or K < 1:
        raise ValueError("Invalid packed product dimensions")
    cdef:
        int tj = min(M, 128 if double else 64)
        int ti = min(N, 1024 if double else 512)
        int nt = min(omp.omp_get_max_threads(), 1 + (M - 1) // tj)
        int ns = 1 + (N - 1) // ti
        int direct = 0
        Py_ssize_t tile = <Py_ssize_t>tj * ti
        Py_ssize_t a_loc = <Py_ssize_t>tj * K
        Py_ssize_t item = 8 if double else 4
        Py_ssize_t width = tile + (a_loc + <Py_ssize_t>N * K if both else 0)
        Py_ssize_t cap = min(dense - 1, limit)
    if cap <= 0:
        return None
    if width > cap // item or nt > cap // (width * item):
        if both:
            direct = min(<Py_ssize_t>nt, cap // (tile * item))
        nt = 0 if width > cap // item else min(<Py_ssize_t>nt, cap // (width * item))
        if both and min(direct, ns) > nt:
            width = tile
            nt = direct
    if nt < 1:
        return None
    _bindProducts()
    if not _blas.parallel:
        nt = 1
    return np.empty((nt, width), dtype=np.float64 if double else np.float32)


### Decode each marker directly into its worker's cache tile
cdef inline void _decodeTile(
        const u8[:, ::1] B, const f32[:, :, ::1] L, const f32[::1] f,
        const u32[::1] idx, const uintptr_t[::1] rows,
        real* x, int j0, int jm, int i0, int ni
    ) noexcept nogil:
    cdef:
        int j, marker
        f32 p
    for j in range(jm):
        marker = j0 + j if idx is None else idx[j0 + j]
        p = f[marker]
        if L is not None:
            if real is f32:
                fm_gl_center(&L[marker, i0, 0], x + j * ni, ni, p)
            else:
                fm_gl_center64(&L[marker, i0, 0], x + j * ni, ni, p)
        elif real is f32:
            fm_packed_center(packedRow(B, rows, marker) + (i0 >> 2), x + j * ni, ni, 2.0 * p)
        else:
            fm_packed_center64(packedRow(B, rows, marker) + (i0 >> 2), x + j * ni, ni, 2.0 * p)


### Form X Q, X' A or both without a dense marker panel
cdef inline void _packedTile(
        const u8[:, ::1] B, const f32[:, :, ::1] L, const f32[::1] f,
        real* a_tile, const real[:, ::1] Q, const u32[::1] idx,
        const uintptr_t[::1] rows, real* x, real* h, int j0, int jm,
        int N, int K, int ti, int stage
    ) noexcept nogil:
    cdef:
        Py_ssize_t i0 = 0
        int ni
        real beta = 0.0
    if stage > 0:
        while i0 < N:
            ni = <int>min(<Py_ssize_t>ti, N - i0)
            _decodeTile[real](B, L, f, idx, rows, x, j0, jm, <int>i0, ni)
            blasGemm[real](&_blas, b'N', b'N', jm, K, ni, x, ni, &Q[i0, 0], K, beta, a_tile, K)
            beta = 1.0
            i0 += ti
        if stage < 2:
            # Reuse the last hot decoded tile before stepping backwards
            i0 -= ti
            while i0 >= 0:
                ni = <int>min(<Py_ssize_t>ti, N - i0)
                blasGemm[real](
                    &_blas, b'T', b'N', ni, K, jm, x, ni, a_tile, K,
                    1.0, h + i0 * K, K
                )
                i0 -= ti
                if i0 >= 0:
                    _decodeTile[real](B, L, f, idx, rows, x, j0, jm, <int>i0, ti)
    else:
        while i0 < N:
            ni = <int>min(<Py_ssize_t>ti, N - i0)
            _decodeTile[real](B, L, f, idx, rows, x, j0, jm, <int>i0, ni)
            blasGemm[real](
                &_blas, b'T', b'N', ni, K, jm, x, ni, a_tile, K,
                1.0, h + i0 * K, K
            )
            i0 += ti


### Accumulate X' A for one sample tile across a sequential marker slab
cdef inline void _directSampleTile(
        const u8[:, ::1] B, const f32[:, :, ::1] L, const f32[::1] f,
        const real[:, ::1] A, real[:, ::1] H, const u32[::1] idx,
        const uintptr_t[::1] rows, real* x, int b, int e, int tj,
        int i0, int ni
    ) noexcept nogil:
    cdef:
        Py_ssize_t j0 = b
        int jm, K = A.shape[1]
        real beta = 0.0 if b == 0 else 1.0
    while j0 < e:
        jm = <int>min(<Py_ssize_t>tj, e - j0)
        _decodeTile[real](B, L, f, idx, rows, x, <int>j0, jm, i0, ni)
        blasGemm[real](&_blas, b'T', b'N', ni, K, jm, x, ni, &A[j0, 0], K, beta, &H[i0, 0], K)
        beta = 1.0
        j0 += tj


### Compute sample products (0), both products (1), or marker products (2)
cdef void _packedProducts(
        const u8[:, ::1] B, const f32[::1] f, real[:, ::1] A,
        const real[:, ::1] Q, real[:, ::1] H, real[:, ::1] work, int stage,
        const u32[::1] idx=None, const uintptr_t[::1] rows=None,
        const f32[:, :, ::1] L=None
    ) except *:
    cdef:
        int M = 0, N = 0, K = 0
        int tj = 0, ti = 0, nt = 0
        int j0 = 0, jm = 0, t = 0, mode = 0, s = 0, b = 0, e = 0
        int nt_m = 0, tj_m = 0, ns = 0, slab = 0, slabs = 0, cap_slab = 0
        Py_ssize_t i = 0, b_i = 0, e_i = 0, z = 0, panel_rows = 0, pos = 0
        Py_ssize_t tile = 0, a_off = 0, offset = 0, row_bytes = 0, cap_bytes = 0
        bint direct = False
        real* x = NULL
        real* a_loc = NULL
        real* a_ptr = NULL
        real* h = NULL
        real* dst = NULL
    if (
        _pool is None or f is None or work is None or stage < 0 or stage > 2
        or (L is None and B is None and rows is None)
    ):
        raise ValueError("Invalid packed product workspace")
    if stage != 1 and A is None:
        raise ValueError("Invalid packed product workspace")
    if stage > 0 and Q is None:
        raise ValueError("Invalid packed product workspace")
    if stage < 2 and H is None:
        raise ValueError("Invalid packed product output")
    panel_rows = L.shape[0] if L is not None else packedCount(B, rows)
    if A is not None:
        M = A.shape[0]
        K = A.shape[1]
    else:
        M = <int>(idx.shape[0] if idx is not None else panel_rows)
        K = Q.shape[1]
    N = H.shape[0] if stage == 0 else Q.shape[0]
    if (
        M < 1 or N < 1 or K < 1
        or (idx is not None and idx.shape[0] != M)
        or (idx is None and (panel_rows < M or f.shape[0] < M))
        or (stage > 0 and Q.shape[1] != K)
        or (L is not None and (L.shape[1] != N or L.shape[2] != 3))
        or (L is None and rows is None and (B is None or B.shape[1] < (N + 3) // 4))
    ):
        raise ValueError("Invalid packed product workspace")
    if idx is not None:
        for pos in range(M):
            if <Py_ssize_t>idx[pos] >= panel_rows or <Py_ssize_t>idx[pos] >= f.shape[0]:
                raise ValueError("Marker index is outside the genotype panel")
    if stage < 2 and (H.shape[0] != N or H.shape[1] != K):
        raise ValueError("Invalid packed product output")
    tj = min(M, 64 if real is f32 else 128)
    ti = min(N, 512 if real is f32 else 1024)
    nt = min(work.shape[0], omp.omp_get_max_threads()) if _blas.parallel else 1
    tile = <Py_ssize_t>tj * ti
    a_off = <Py_ssize_t>tj * K
    offset = tile + a_off
    if nt < 1 or work.shape[1] < tile:
        raise ValueError("Invalid packed product workspace")
    z = <Py_ssize_t>N * K
    if (
        stage == 1
        and <uintptr_t>&Q[0, 0] < <uintptr_t>&H[0, 0] + <size_t>z * sizeof(real)
        and <uintptr_t>&H[0, 0] < <uintptr_t>&Q[0, 0] + <size_t>z * sizeof(real)
    ):
        raise ValueError("Packed product Q and H buffers must not overlap")
    direct = stage < 2 and work.shape[1] < offset + z
    if direct and A is None:
        raise ValueError("Direct packed product requires an explicit A buffer")
    from fastmixture2.kernels import serialBlas
    if direct:
        ns = 1 + (N - 1) // ti
        if stage == 0:
            slab = M
        else:
            row_bytes = 12 * <Py_ssize_t>N if L is not None else (<Py_ssize_t>N + 3) // 4
            cap_bytes = 128 << 20 if nt >= 64 else 64 << 20
            cap_slab = max(tj, <int>((cap_bytes // max(1, row_bytes) // tj) * tj))
            slab = max(min(nt * tj, cap_slab), <int>(((32 << 20) // max(1, row_bytes) // tj) * tj))
            slab = max(tj, min(M, slab))
        slabs = 1 + (M - 1) // slab
        with serialBlas(_pool):
            with nogil, parallel(num_threads=nt):
                mode = fm_blas_serial()
                x = &work[omp.omp_get_thread_num(), 0]
                for s in range(slabs):
                    b = s * slab
                    e = b + min(slab, M - b)
                    if stage > 0:
                        tj_m = max(1, min(tj, <int>((<Py_ssize_t>e - b + 2 * nt - 1) // (2 * nt))))
                        nt_m = <int>((<Py_ssize_t>e - b + tj_m - 1) // tj_m)
                        for t in prange(nt_m, schedule="dynamic", chunksize=1):
                            j0 = b + t * tj_m
                            jm = min(tj_m, e - j0)
                            _packedTile[real](
                                B, L, f, &A[j0, 0], Q, idx, rows, x, NULL, j0, jm, N, K, ti, 2
                            )
                        fm_barrier()
                    for t in prange(ns, schedule="dynamic", chunksize=1):
                        _directSampleTile[real](
                            B, L, f, A, H, idx, rows, x, b, e, tj, t * ti, min(ti, N - t * ti)
                        )
                    if s + 1 < slabs:
                        fm_barrier()
                fm_blas_restore(mode)
        return
    dst = &H[0, 0] if stage < 2 else NULL
    with serialBlas(_pool):
        with nogil, parallel(num_threads=nt):
            mode = fm_blas_serial()
            x = &work[omp.omp_get_thread_num(), 0]
            a_loc = x + tile
            h = x + offset
            if stage < 2:
                for i in range(z):
                    h[i] = 0.0
            for t in prange(1 + (M - 1) // tj, schedule="static"):
                j0 = t * tj
                jm = min(tj, M - j0)
                a_ptr = a_loc if A is None else &A[j0, 0]
                _packedTile[real](B, L, f, a_ptr, Q, idx, rows, x, h, j0, jm, N, K, ti, stage)
            fm_blas_restore(mode)
            if stage < 2:
                fm_barrier()
                b_i = z * omp.omp_get_thread_num() // omp.omp_get_num_threads()
                e_i = z * (omp.omp_get_thread_num() + 1) // omp.omp_get_num_threads()
                for i in range(b_i, e_i):
                    dst[i] = work[0, offset + i]
                for s in range(1, omp.omp_get_num_threads()):
                    for i in range(b_i, e_i):
                        dst[i] = dst[i] + work[s, offset + i]


### Share packed and likelihood products across both precisions
def packedProducts(B, f, A, Q, H, work, int stage, idx=None, rows=None, L=None):
    if A is None and Q is None:
        raise ValueError("Invalid packed product workspace")
    dt = A.dtype.char if A is not None else Q.dtype.char
    if dt == "f":
        _packedProducts[f32](B, f, A, Q, H, work, stage, idx, rows, L)
    else:
        _packedProducts[f64](B, f, A, Q, H, work, stage, idx, rows, L)


### Accumulate one L1-resident tile into thread-local ALS normal equations
cdef inline void _alsGramTile(
        const f32* a32, const f64* a64, const f32* b32, const f64* b64,
        f64* ta, f64* tb, f64* laa, f64* lab,
        Py_ssize_t row, int m, int Ka, int Kb
    ) noexcept nogil:
    cdef:
        const f64* pa
        const f64* pb
    if a32 != NULL:
        fm_widen_f32_f64(a32 + row * Ka, ta, <Py_ssize_t>m * Ka)
        pa = ta
    else:
        pa = a64 + row * Ka
    blasGemm[f64](&_blas, b'T', b'N', Ka, Ka, m, pa, Ka, pa, Ka, 1.0, laa, Ka)
    if lab != NULL:
        if b32 != NULL:
            fm_widen_f32_f64(b32 + row * Kb, tb, <Py_ssize_t>m * Kb)
            pb = tb
        else:
            pb = b64 + row * Kb
        blasGemm[f64](&_blas, b'T', b'N', Ka, Kb, m, pa, Ka, pb, Kb, 1.0, lab, Kb)


### Run L1-tiled ALS Gram accumulation or fused apply/project/Gram/RMSE update
cdef f32 _alsRun(
        const f32* a32, const f64* a64, const f32* b32, const f64* b64,
        const f64* C, f32* out_ptr, const f32* prev_ptr,
        Py_ssize_t M, int K1, int K2, bint q_side, bint gram,
        f64[:, ::1] AA, f64[:, ::1] AB
    ) except? -1.0:
    cdef:
        int kmax = K1 if K1 >= K2 else K2
        int blk = max(32, min(256, 4096 // max(1, kmax)))
        Py_ssize_t nb = (M + blk - 1) // blk
        Py_ssize_t t1_sz = <Py_ssize_t>blk * K1 if a32 != NULL else 0
        Py_ssize_t t2_sz = (
            <Py_ssize_t>blk * K2 if (out_ptr != NULL or b32 != NULL) else 0
        )
        Py_ssize_t aa_sz = (
            <Py_ssize_t>K1 * K1 if out_ptr == NULL
            else (<Py_ssize_t>K2 * K2 if gram else 0)
        )
        Py_ssize_t ab_sz = (
            <Py_ssize_t>K1 * K2 if (AB is not None and (out_ptr == NULL or gram)) else 0
        )
        Py_ssize_t rmse_off = t1_sz + t2_sz + aa_sz + ab_sz
        Py_ssize_t stride = (rmse_off + (1 if out_ptr != NULL else 0) + 15) & ~15
        int nt = (
            min(omp.omp_get_max_threads(), <int>min(<Py_ssize_t>65536, nb))
            if _blas.parallel else 1
        )
        int max_nt = <int>max(
            <Py_ssize_t>1, (64 << 20) // max(<Py_ssize_t>1, stride * <Py_ssize_t>sizeof(f64))
        )
        int mode = 0, tid = 0, s = 0, n_act = 0
        Py_ssize_t t = 0, i = 0
        f64* buf = NULL
        f64* base = NULL
        f64* t1 = NULL
        f64* t2 = NULL
        f64* laa = NULL
        f64* lab = NULL
        f64* lr_ptr = NULL
        f64* dst_aa = &AA[0, 0] if (out_ptr == NULL or gram) else NULL
        f64* dst_ab = &AB[0, 0] if ab_sz > 0 else NULL
        bint do_gram = out_ptr == NULL or gram
        f64 total = 0.0
    if nt > max_nt:
        nt = max_nt
    if nt < 1:
        nt = 1
    buf = <f64*>malloc(<size_t>nt * <size_t>stride * sizeof(f64))
    if buf is NULL:
        raise MemoryError("Unable to allocate ALS workspace")
    try:
        from fastmixture2.kernels import serialBlas
        with serialBlas(_pool):
            with nogil, parallel(num_threads=nt):
                mode = fm_blas_serial()
                tid = omp.omp_get_thread_num()
                base = buf + <Py_ssize_t>tid * stride
                t1 = base
                t2 = t1 + t1_sz
                laa = t2 + t2_sz
                lab = laa + aa_sz if ab_sz > 0 else NULL
                if do_gram:
                    for i in range(aa_sz):
                        laa[i] = 0.0
                    for i in range(ab_sz):
                        lab[i] = 0.0
                if out_ptr == NULL:
                    for t in prange(nb, schedule="static"):
                        _alsGramTile(
                            a32, a64, b32, b64, t1, t2, laa, lab,
                            t * blk, <int>min(<Py_ssize_t>blk, M - t * blk), K1, K2
                        )
                else:
                    lr_ptr = base + rmse_off
                    lr_ptr[0] = 0.0
                    for t in prange(nb, schedule="static"):
                        _alsUpdateTile(
                            a32, a64, C, out_ptr, prev_ptr, t1, t2, laa, lab, lr_ptr,
                            t * blk, <int>min(<Py_ssize_t>blk, M - t * blk), K1, K2, q_side, gram
                        )
                fm_blas_restore(mode)
                fm_barrier()
                if tid == 0:
                    n_act = omp.omp_get_num_threads()
                    if do_gram:
                        for i in range(aa_sz):
                            dst_aa[i] = buf[t1_sz + t2_sz + i]
                        for i in range(ab_sz):
                            dst_ab[i] = buf[t1_sz + t2_sz + aa_sz + i]
                        for s in range(1, n_act):
                            laa = buf + <Py_ssize_t>s * stride + t1_sz + t2_sz
                            lab = laa + aa_sz
                            for i in range(aa_sz):
                                dst_aa[i] += laa[i]
                            for i in range(ab_sz):
                                dst_ab[i] += lab[i]
                    if prev_ptr != NULL:
                        for s in range(1, n_act):
                            buf[rmse_off] += buf[<Py_ssize_t>s * stride + rmse_off]
        if prev_ptr != NULL:
            total = buf[rmse_off]
            return <f32>sqrt(total / (<f64>M * <f64>K2))
        return 0.0
    finally:
        free(buf)


### Form float64 ALS normal equations for contiguous float32 or float64 inputs
def alsGram(A, B):
    import numpy as np

    if (
        not isinstance(A, np.ndarray)
        or not isinstance(B, np.ndarray)
        or A.ndim != 2
        or B.ndim != 2
        or A.shape[0] != B.shape[0]
        or not A.flags.c_contiguous
        or not B.flags.c_contiguous
        or A.dtype not in (np.float32, np.float64)
        or B.dtype not in (np.float32, np.float64)
    ):
        raise ValueError("ALS Gram inputs must be contiguous 2D float32/float64 arrays")
    cdef:
        Py_ssize_t M = A.shape[0], ka = A.shape[1], kb = B.shape[1]
        int Ka, Kb
        const f32[:, ::1] a32_mv
        const f64[:, ::1] a64_mv
        const f32[:, ::1] b32_mv
        const f64[:, ::1] b64_mv
        const f32* a32 = NULL
        const f64* a64 = NULL
        const f32* b32 = NULL
        const f64* b64 = NULL
    if ka < 1 or kb < 1 or ka > 0x7fffffff or kb > 0x7fffffff:
        raise ValueError("ALS Gram inputs must have positive widths")
    Ka = <int>ka
    Kb = <int>kb
    AA = np.zeros((Ka, Ka), dtype=np.float64)
    AB = np.zeros((Ka, Kb), dtype=np.float64)
    if M == 0:
        return AA, AB
    _bindProducts()
    if A.dtype == np.float32:
        a32_mv = A
        a32 = &a32_mv[0, 0]
    else:
        a64_mv = A
        a64 = &a64_mv[0, 0]
    if B.dtype == np.float32:
        b32_mv = B
        b32 = &b32_mv[0, 0]
    else:
        b64_mv = B
        b64 = &b64_mv[0, 0]
    _alsRun(a32, a64, b32, b64, NULL, NULL, NULL, M, Ka, Kb, False, True, AA, AB)
    return AA, AB


### Fuse apply, projection, RMSE, and Gram accumulation for one L1-resident tile
cdef inline void _alsUpdateTile(
        const f32* x32, const f64* x64, const f64* C, f32* out_ptr, const f32* prev_ptr,
        f64* xb, f64* yb, f64* laa, f64* lab, f64* lr_ptr,
        Py_ssize_t row, int m, int Kx, int Ko, bint q_side, bint gram
    ) noexcept nogil:
    cdef:
        const f64* px
        f32* o_blk = out_ptr + row * Ko
        f32* o_row
        const f32* p_blk = prev_ptr + row * Ko if prev_ptr != NULL else NULL
        const f32* p_row
        f64* y_row
        int r, k
        Py_ssize_t i, cnt
        f32 v32, sumQ
        f64 d, lr = lr_ptr[0]
    if x32 != NULL:
        fm_widen_f32_f64(x32 + row * Kx, xb, <Py_ssize_t>m * Kx)
        px = xb
    else:
        px = x64 + row * Kx
    blasGemm[f64](&_blas, b'N', b'T', m, Ko, Kx, px, Kx, C, Kx, 0.0, yb, Ko)
    if q_side:
        for r in range(m):
            o_row = o_blk + <Py_ssize_t>r * Ko
            y_row = yb + <Py_ssize_t>r * Ko
            sumQ = 0.0
            for k in range(Ko):
                v32 = clampP32(<f32>y_row[k])
                sumQ += v32
                o_row[k] = v32
            if p_blk != NULL:
                p_row = p_blk + <Py_ssize_t>r * Ko
                if gram:
                    for k in range(Ko):
                        v32 = o_row[k] / sumQ
                        o_row[k] = v32
                        y_row[k] = <f64>v32
                        d = <f64>v32 - <f64>p_row[k]
                        lr += d * d
                else:
                    for k in range(Ko):
                        v32 = o_row[k] / sumQ
                        o_row[k] = v32
                        d = <f64>v32 - <f64>p_row[k]
                        lr += d * d
            elif gram:
                for k in range(Ko):
                    v32 = o_row[k] / sumQ
                    o_row[k] = v32
                    y_row[k] = <f64>v32
            else:
                for k in range(Ko):
                    o_row[k] = o_row[k] / sumQ
    else:
        cnt = <Py_ssize_t>m * Ko
        if gram:
            for i in range(cnt):
                v32 = clampP32(<f32>yb[i])
                o_blk[i] = v32
                yb[i] = <f64>v32
        else:
            for i in range(cnt):
                o_blk[i] = clampP32(<f32>yb[i])
        if p_blk != NULL:
            for i in range(cnt):
                d = <f64>o_blk[i] - <f64>p_blk[i]
                lr += d * d
    lr_ptr[0] = lr
    if gram:
        blasGemm[f64](&_blas, b'T', b'N', Ko, Ko, m, yb, Ko, yb, Ko, 1.0, laa, Ko)
        blasGemm[f64](&_blas, b'T', b'N', Ko, Kx, m, yb, Ko, px, Kx, 1.0, lab, Kx)


### Apply ALS coefficients, project in float32, and accumulate next Gram/RMSE
def alsUpdate(X, const f64[:, ::1] C not None, f32[:, ::1] out not None,
        const f32[:, ::1] prev=None, bint q_side=False, bint gram=True):
    import numpy as np

    if (
        not isinstance(X, np.ndarray)
        or X.ndim != 2
        or not X.flags.c_contiguous
        or X.dtype not in (np.float32, np.float64)
    ):
        raise ValueError("ALS update factor must be a contiguous 2D float32/float64 array")
    cdef:
        Py_ssize_t M = X.shape[0], kx = X.shape[1], ko = C.shape[0]
        int Kx, Ko
        const f32[:, ::1] x32_mv
        const f64[:, ::1] x64_mv
        const f32* x32 = NULL
        const f64* x64 = NULL
        const f32* prev_ptr = NULL
        f32 rmse = 0.0
    if (
        kx < 1 or ko < 1 or kx > 0x7fffffff or ko > 0x7fffffff
        or C.shape[1] != kx or out.shape[0] != M or out.shape[1] != ko
    ):
        raise ValueError("Invalid ALS update dimensions")
    Kx = <int>kx
    Ko = <int>ko
    if M > 0 and (np.shares_memory(X, out) or np.shares_memory(C, out)):
        raise ValueError("ALS update output must not alias inputs")
    if prev is not None:
        if prev.shape[0] != M or prev.shape[1] != Ko:
            raise ValueError("Invalid previous ALS factor dimensions")
        if M > 0 and np.shares_memory(prev, out):
            raise ValueError("ALS update output and previous factor must not alias")
        if M > 0:
            prev_ptr = &prev[0, 0]
    AA = np.zeros((Ko, Ko), dtype=np.float64) if gram else None
    AB = np.zeros((Ko, Kx), dtype=np.float64) if gram else None
    if M == 0:
        return AA, AB, rmse
    _bindProducts()
    if X.dtype == np.float32:
        x32_mv = X
        x32 = &x32_mv[0, 0]
    else:
        x64_mv = X
        x64 = &x64_mv[0, 0]
    rmse = _alsRun(
        x32, x64, NULL, NULL, &C[0, 0], &out[0, 0], prev_ptr, M, Kx, Ko, q_side, gram, AA, AB
    )
    return AA, AB, rmse


### Compute C' C in float64 using L1-resident widened tiles
def gram64(C):
    import numpy as np

    if (
        not isinstance(C, np.ndarray)
        or C.ndim != 2
        or not C.flags.c_contiguous
        or C.dtype not in (np.float32, np.float64)
    ):
        raise ValueError("Gram input must be a contiguous 2D float32/float64 array")
    cdef:
        Py_ssize_t M = C.shape[0], k = C.shape[1]
        const f32[:, ::1] c32_mv
        const f64[:, ::1] c64_mv
        const f32* c32 = NULL
        const f64* c64 = NULL
    if k < 1 or k > 0x7fffffff:
        raise ValueError("Gram input must have positive width")
    G = np.zeros((k, k), dtype=np.float64)
    if M == 0:
        return G
    _bindProducts()
    if C.dtype == np.float32:
        c32_mv = C
        c32 = &c32_mv[0, 0]
    else:
        c64_mv = C
        c64 = &c64_mv[0, 0]
    _alsRun(c32, c64, NULL, NULL, NULL, NULL, NULL, M, <int>k, 0, False, True, G, None)
    return G
