# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Bounded CPU statistics, EM maps and quadratic programs."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport fabs, fmax, fmin, sqrt
from libc.stddef cimport size_t
from libc.stdint cimport int32_t, uint8_t, uint32_t, uint64_t, uintptr_t
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy

from fastmixture2.math cimport (
    fm_log_batch, fm_log_batch_add, fm_log_batch_finish, fm_log_batch_init,
    fm_log_init, fm_packed_batch_push, fm_packed_term
)
from fastmixture2.packed cimport (
    BlasApi, bindBlas, blasGemm, clampP, fm_any_nonfinite, fm_any_nonfinite_mt,
    fm_barrier, fm_blas_restore, fm_blas_serial, fm_ctz64, fm_fix_h_nonfinite,
    fm_fold_base, fm_fold_bounds, fm_fold_mask_pair_f32, fm_fold_mask_pair_f64,
    fm_fold_mask_scored, fm_held_mask64, fm_isfinite64, fm_nonfinite_mask,
    fm_nonfinite_tag, fm_nonfinite_value, fm_simd_init, packedCount, packedRow,
    real
)

ctypedef int32_t i32
ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

cdef BlasApi _blas
cdef object _blas_pool = None

PACKED_SIMD = bool(fm_simd_init())
fm_log_init()

cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>
    #if defined(__unix__) || defined(__APPLE__)
    #include <sys/mman.h>
    #include <unistd.h>
    #endif

    static inline size_t fm_sqp_page(void) {
        #ifdef MADV_WILLNEED
        const long page = sysconf(_SC_PAGESIZE);
        return page > 0 && !(page & (page - 1)) ? (size_t)page : 0;
        #else
        return 0;
        #endif
    }

    static inline size_t fm_sqp_prefetch(
            const uint8_t *data, const uintptr_t *rows, size_t stride,
            ptrdiff_t b, ptrdiff_t e, size_t lo, size_t hi, size_t cap, size_t page) {
        #ifdef MADV_WILLNEED
        const size_t initial = cap;
        uintptr_t first = 0, last = 0;
        if (!page || cap < page || b >= e || lo >= hi) return 0;
        if (stride > 2 * (hi - lo + page)) return 0;
        const uintptr_t mask = ~(uintptr_t)(page - 1);
        for (ptrdiff_t j = b; j <= e && cap >= page; ++j) {
            const uintptr_t row = j == e ? 0
                : rows ? rows[j] : (uintptr_t)(data + j * stride);
            const uintptr_t x = j == e ? 0 : (row + lo) & mask;
            const uintptr_t y = j == e ? 0 : (row + hi + page - 1) & mask;
            if (last && j < e && x >= first && x <= last) {
                if (y > last) last = y;
                if (last - first >= cap) {
                    const size_t n = cap & mask;
                    (void)madvise((void *)first, n, MADV_WILLNEED);
                    cap -= n;
                    break;
                }
                continue;
            }
            if (last) {
                size_t n = last - first;
                if (n > cap) n = cap & mask;
                (void)madvise((void *)first, n, MADV_WILLNEED);
                cap -= n;
            }
            first = x;
            last = y;
        }
        return initial - cap;
        #else
        (void)data;
        (void)rows;
        (void)stride;
        (void)b;
        (void)e;
        (void)lo;
        (void)hi;
        (void)cap;
        (void)page;
        return 0;
        #endif
    }

    static inline void fm_sqp_release(
            const uint8_t *data, const uintptr_t *rows, size_t stride,
            ptrdiff_t b, ptrdiff_t e, size_t page) {
        #ifdef MADV_DONTNEED
        uintptr_t first = 0, last = 0;
        if (!page || b >= e || !stride) return;
        const uintptr_t mask = ~(uintptr_t)(page - 1);
        for (ptrdiff_t j = b; j <= e; ++j) {
            const uintptr_t x = j == e ? 0
                : rows ? rows[j] : (uintptr_t)(data + j * stride);
            const uintptr_t y = j == e ? 0 : x + stride;
            if (last && j < e && x == last) {
                last = y;
                continue;
            }
            if (last) {
                const uintptr_t lo = (first + page - 1) & mask;
                const uintptr_t hi = last & mask;
                if (hi > lo) (void)madvise((void *)lo, hi - lo, MADV_DONTNEED);
            }
            first = x;
            last = y;
        }
        #else
        (void)data;
        (void)rows;
        (void)stride;
        (void)b;
        (void)e;
        (void)page;
        #endif
    }

    #if !FM_AVX2_NATIVE && !FM_NEON
    #define FM_SQP_DECODE(TYPE, row, start, n, d, a) do {                             \
        static const TYPE _dt[4] = {2, 0, 1, 0}, _at[4] = {0, 0, 1, 2};               \
        int _i = 0;                                                                   \
        for (; _i < (n) && (((start) + _i) & 3); ++_i) {                              \
            const uint8_t _c = ((row)[((start) + _i) >> 2]                            \
                >> ((((start) + _i) & 3) << 1)) & 3;                                  \
            (d)[_i] = _dt[_c];                                                        \
            (a)[_i] = _at[_c];                                                        \
        }                                                                             \
        for (; _i + 4 <= (n); _i += 4) {                                              \
            const uint8_t _b = (row)[((start) + _i) >> 2];                            \
            (d)[_i] = _dt[_b & 3];                                                    \
            (a)[_i] = _at[_b & 3];                                                    \
            (d)[_i + 1] = _dt[(_b >> 2) & 3];                                         \
            (a)[_i + 1] = _at[(_b >> 2) & 3];                                         \
            (d)[_i + 2] = _dt[(_b >> 4) & 3];                                         \
            (a)[_i + 2] = _at[(_b >> 4) & 3];                                         \
            (d)[_i + 3] = _dt[_b >> 6];                                               \
            (a)[_i + 3] = _at[_b >> 6];                                               \
        }                                                                             \
        for (; _i < (n); ++_i) {                                                      \
            const uint8_t _c = ((row)[((start) + _i) >> 2]                            \
                >> ((((start) + _i) & 3) << 1)) & 3;                                  \
            (d)[_i] = _dt[_c];                                                        \
            (a)[_i] = _at[_c];                                                        \
        }                                                                             \
    } while (0)
    #endif

    static inline void fm_sqp_lane(
            int code, double *t, double *w, double *v,
            float *t32, float *w32, int scored, int out32, int *bad) {
        const double d = code == 0 ? 2.0 : code == 2 ? 1.0 : 0.0;
        const double a = code == 3 ? 2.0 : code == 2 ? 1.0 : 0.0;
        double h = t[0], u = 1.0 - h;
        if (scored) {
            if (bad) *bad |= fm_unit_bad(h);
            v[0] = d + a > 0.0 ? (d > 0.0 ? h : u) * (d > 1.0 ? h : u) : 1.0;
        }
        h = fmin(fmax(h, 1e-10), 1.0 - 1e-10);
        u = 1.0 - h;
        const double inv = 1.0 / (h * u), ih = u * inv, ia = h * inv;
        const double s1 = d * ih, s0 = a * ia;
        if (out32) {
            t32[0] = (float)(s1 - s0);
            w32[0] = (float)(s1 * ih + s0 * ia);
        } else {
            t[0] = s1 - s0;
            w[0] = s1 * ih + s0 * ia;
        }
    }

    #if FM_AVX512
    #if !FM_AVX512_NATIVE
    FM_TARGET_AVX512 __attribute__((always_inline))
    #endif
    static inline int fm_sqp_fused_avx512(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v,
            float *t32, float *w32, int scored, int out32, int *bad) {
        int i = 0;
        for (; i < n && ((start + i) & 3); ++i)
            fm_sqp_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                        t + i, out32 ? NULL : w + i, scored ? v + i : NULL,
                        out32 ? t32 + i : NULL, out32 ? w32 + i : NULL,
                        scored, out32, bad);
        const __m512d td = _mm512_setr_pd(2, 0, 1, 0, 2, 0, 1, 0);
        const __m512d ta = _mm512_setr_pd(0, 0, 1, 2, 0, 0, 1, 2);
        const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i mask = _mm256_set1_epi32(3);
        const __m512d one = _mm512_set1_pd(1.0), zero = _mm512_setzero_pd();
        const __m512d lo = _mm512_set1_pd(1e-10), hi = _mm512_set1_pd(1.0 - 1e-10);
        const __m512i one_u = _mm512_set1_epi64(1);
        const __m512i lim_u = _mm512_set1_epi64(INT64_C(0x3fefffffffffffff));
        __mmask8 bad_m = 0;
        for (; i + 8 <= n; i += 8) {
            uint16_t b;
            memcpy(&b, row + ((start + i) >> 2), sizeof(b));
            const __m512i c = _mm512_cvtepu32_epi64(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(b), sh), mask));
            const __m512d d = _mm512_permutexvar_pd(c, td);
            const __m512d a = _mm512_permutexvar_pd(c, ta);
            __m512d h = _mm512_loadu_pd(t + i), u = _mm512_sub_pd(one, h);
            if (scored) {
                __m512i bits = _mm512_castpd_si512(h);
                FM_BARRIER_512I(bits);
                bad_m |= _mm512_cmpge_epu64_mask(_mm512_sub_epi64(bits, one_u), lim_u);
                const __m512d x = _mm512_mask_mov_pd(u, _mm512_cmp_pd_mask(d, zero, _CMP_GT_OQ), h);
                const __m512d y = _mm512_mask_mov_pd(u, _mm512_cmp_pd_mask(d, one, _CMP_GT_OQ), h);
                const __mmask8 obs = _mm512_cmp_pd_mask(_mm512_add_pd(d, a), zero, _CMP_GT_OQ);
                _mm512_storeu_pd(v + i, _mm512_mask_mov_pd(one, obs, _mm512_mul_pd(x, y)));
            }
            h = _mm512_min_pd(_mm512_max_pd(h, lo), hi);
            u = _mm512_sub_pd(one, h);
            const __m512d inv = _mm512_div_pd(one, _mm512_mul_pd(h, u));
            const __m512d ih = _mm512_mul_pd(u, inv), ia = _mm512_mul_pd(h, inv);
            const __m512d s1 = _mm512_mul_pd(d, ih), s0 = _mm512_mul_pd(a, ia);
            const __m512d sv = _mm512_sub_pd(s1, s0);
            const __m512d wv = _mm512_add_pd(_mm512_mul_pd(s1, ih), _mm512_mul_pd(s0, ia));
            if (out32) {
                _mm256_storeu_ps(t32 + i, _mm512_cvtpd_ps(sv));
                _mm256_storeu_ps(w32 + i, _mm512_cvtpd_ps(wv));
            } else {
                _mm512_storeu_pd(t + i, sv);
                _mm512_storeu_pd(w + i, wv);
            }
        }
        if (scored && bad && bad_m) *bad = 1;
        return i;
    }

    #if !FM_AVX512_NATIVE
    static FM_TARGET_AVX512 int fm_sqp_values_avx512(
            const uint8_t *row, ptrdiff_t start, int n, double *t, double *w) {
        return fm_sqp_fused_avx512(row, start, n, t, w, NULL, NULL, NULL, 0, 0, NULL);
    }

    static FM_TARGET_AVX512 int fm_sqp_scored_avx512(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v, int *bad) {
        return fm_sqp_fused_avx512(row, start, n, t, w, v, NULL, NULL, 1, 0, bad);
    }

    static FM_TARGET_AVX512 int fm_sqp_scored32_avx512(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, float *t32, float *w32, double *v, int *bad) {
        return fm_sqp_fused_avx512(row, start, n, t, NULL, v, t32, w32, 1, 1, bad);
    }
    #endif
    #endif

    #if FM_NEON
    static const double fm_neon_tab[16][4] = {
        {2, 2, 0, 0}, {0, 2, 0, 0}, {1, 2, 1, 0}, {0, 2, 2, 0},
        {2, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 1, 0}, {0, 0, 2, 0},
        {2, 1, 0, 1}, {0, 1, 0, 1}, {1, 1, 1, 1}, {0, 1, 2, 1},
        {2, 0, 0, 2}, {0, 0, 0, 2}, {1, 0, 1, 2}, {0, 0, 2, 2}
    };

    static inline void fm_sqp_neon_pair(
            int code, double *t, double *w, double *v,
            float *t32, float *w32, int scored, int out32, uint64x2_t *ok) {
        const float64x2_t one = vdupq_n_f64(1.0), zero = vdupq_n_f64(0.0);
        const float64x2_t d = vld1q_f64(fm_neon_tab[code]);
        const float64x2_t a = vld1q_f64(fm_neon_tab[code] + 2);
        float64x2_t h = vld1q_f64(t), u = vsubq_f64(one, h);
        if (scored) {
            const uint64x2_t one64 = vdupq_n_u64(1);
            const uint64x2_t lim_u = vdupq_n_u64(UINT64_C(0x3fefffffffffffff));
            uint64x2_t bits = vreinterpretq_u64_f64(h);
            FM_BARRIER_NEON_U64(bits);
            *ok = vandq_u64(*ok, vcltq_u64(vsubq_u64(bits, one64), lim_u));
            const float64x2_t x = vbslq_f64(vcgtq_f64(d, zero), h, u);
            const float64x2_t y = vbslq_f64(vcgtq_f64(d, one), h, u);
            const uint64x2_t obs = vcgtq_f64(vaddq_f64(d, a), zero);
            vst1q_f64(v, vbslq_f64(obs, vmulq_f64(x, y), one));
        }
        h = vminnmq_f64(vmaxnmq_f64(h, vdupq_n_f64(1e-10)),
                       vdupq_n_f64(1.0 - 1e-10));
        u = vsubq_f64(one, h);
        const float64x2_t inv = vdivq_f64(one, vmulq_f64(h, u));
        const float64x2_t ih = vmulq_f64(u, inv), ia = vmulq_f64(h, inv);
        const float64x2_t s1 = vmulq_f64(d, ih), s0 = vmulq_f64(a, ia);
        const float64x2_t sv = vsubq_f64(s1, s0);
        const float64x2_t wv = vaddq_f64(vmulq_f64(s1, ih), vmulq_f64(s0, ia));
        if (out32) {
            vst1_f32(t32, vcvt_f32_f64(sv));
            vst1_f32(w32, vcvt_f32_f64(wv));
        } else {
            vst1q_f64(t, sv);
            vst1q_f64(w, wv);
        }
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_SQP_AVX2(SFX, ATTR)                                            \
    static inline ATTR int fm_sqp_fused##SFX(                                        \
            const uint8_t *row, ptrdiff_t start, int n,                              \
            double *t, double *w, double *v,                                         \
            float *t32, float *w32, int scored, int out32, int *bad) {               \
        int i = 0;                                                                   \
        for (; i < n && ((start + i) & 3); ++i)                                      \
            fm_sqp_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,      \
                        t + i, out32 ? NULL : w + i, scored ? v + i : NULL,          \
                        out32 ? t32 + i : NULL, out32 ? w32 + i : NULL,              \
                        scored, out32, bad);                                         \
        const __m128 td = _mm_setr_ps(2, 0, 1, 0), ta = _mm_setr_ps(0, 0, 1, 2);     \
        const __m128i sh = _mm_setr_epi32(0, 2, 4, 6), mask = _mm_set1_epi32(3);     \
        const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();         \
        const __m256d lo = _mm256_set1_pd(1e-10), hi = _mm256_set1_pd(1.0 - 1e-10);  \
        const __m256i z64 = _mm256_setzero_si256();                                  \
        const __m256i hi64 = _mm256_set1_epi64x(INT64_C(0x3ff0000000000000));        \
        __m256i ok = _mm256_set1_epi64x(-1);                                         \
        for (; i + 4 <= n; i += 4) {                                                 \
            const __m128i c = _mm_and_si128(                                         \
                _mm_srlv_epi32(_mm_set1_epi32(row[(start + i) >> 2]), sh), mask);    \
            const __m256d d = _mm256_cvtps_pd(_mm_permutevar_ps(td, c));             \
            const __m256d a = _mm256_cvtps_pd(_mm_permutevar_ps(ta, c));             \
            __m256d h = _mm256_loadu_pd(t + i), u = _mm256_sub_pd(one, h);           \
            if (scored) {                                                            \
                __m256i bits = _mm256_castpd_si256(h);                               \
                FM_BARRIER_256I(bits);                                               \
                ok = _mm256_and_si256(ok, _mm256_and_si256(                          \
                    _mm256_cmpgt_epi64(bits, z64), _mm256_cmpgt_epi64(hi64, bits))); \
                const __m256d x = _mm256_blendv_pd(                                  \
                    u, h, _mm256_cmp_pd(d, zero, _CMP_GT_OQ));                       \
                const __m256d y = _mm256_blendv_pd(                                  \
                    u, h, _mm256_cmp_pd(d, one, _CMP_GT_OQ));                        \
                const __m256d obs = _mm256_cmp_pd(                                   \
                    _mm256_add_pd(d, a), zero, _CMP_GT_OQ);                          \
                _mm256_storeu_pd(                                                    \
                    v + i, _mm256_blendv_pd(one, _mm256_mul_pd(x, y), obs));         \
            }                                                                        \
            h = _mm256_min_pd(_mm256_max_pd(h, lo), hi);                             \
            u = _mm256_sub_pd(one, h);                                               \
            const __m256d inv = _mm256_div_pd(one, _mm256_mul_pd(h, u));             \
            const __m256d ih = _mm256_mul_pd(u, inv), ia = _mm256_mul_pd(h, inv);    \
            const __m256d s1 = _mm256_mul_pd(d, ih), s0 = _mm256_mul_pd(a, ia);      \
            const __m256d sv = _mm256_sub_pd(s1, s0);                                \
            const __m256d wv = _mm256_add_pd(                                        \
                _mm256_mul_pd(s1, ih), _mm256_mul_pd(s0, ia));                       \
            if (out32) {                                                             \
                _mm_storeu_ps(t32 + i, _mm256_cvtpd_ps(sv));                         \
                _mm_storeu_ps(w32 + i, _mm256_cvtpd_ps(wv));                         \
            } else {                                                                 \
                _mm256_storeu_pd(t + i, sv);                                         \
                _mm256_storeu_pd(w + i, wv);                                         \
            }                                                                        \
        }                                                                            \
        if (scored && bad && _mm256_movemask_pd(_mm256_castsi256_pd(ok)) != 15)      \
            *bad = 1;                                                                \
        return i;                                                                    \
    }                                                                                \
    static inline ATTR int fm_sqp_values##SFX(                                       \
            const uint8_t *row, ptrdiff_t start, int n, double *t, double *w) {      \
        return fm_sqp_fused##SFX(                                                    \
            row, start, n, t, w, NULL, NULL, NULL, 0, 0, NULL);                      \
    }                                                                                \
    static inline ATTR int fm_sqp_scored##SFX(                                       \
            const uint8_t *row, ptrdiff_t start, int n,                              \
            double *t, double *w, double *v, int *bad) {                             \
        return fm_sqp_fused##SFX(row, start, n, t, w, v, NULL, NULL, 1, 0, bad);     \
    }                                                                                \
    static inline ATTR int fm_sqp_scored32##SFX(                                     \
            const uint8_t *row, ptrdiff_t start, int n,                              \
            double *t, float *t32, float *w32, double *v, int *bad) {                \
        return fm_sqp_fused##SFX(row, start, n, t, NULL, v, t32, w32, 1, 1, bad);    \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_SQP_AVX2)
    #undef FM_DEFINE_SQP_AVX2
    #elif FM_NEON
    static inline int fm_sqp_fused_neon(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v,
            float *t32, float *w32, int scored, int out32, int *bad) {
        int i = 0;
        uint64x2_t ok = vdupq_n_u64(~UINT64_C(0));
        for (; i < n && ((start + i) & 3); ++i)
            fm_sqp_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                        t + i, out32 ? NULL : w + i, scored ? v + i : NULL,
                        out32 ? t32 + i : NULL, out32 ? w32 + i : NULL,
                        scored, out32, bad);
        for (; i + 4 <= n; i += 4) {
            const uint8_t b = row[(start + i) >> 2];
            fm_sqp_neon_pair(
                b & 15, t + i, out32 ? NULL : w + i, scored ? v + i : NULL,
                out32 ? t32 + i : NULL, out32 ? w32 + i : NULL, scored, out32, &ok);
            fm_sqp_neon_pair(
                b >> 4, t + i + 2, out32 ? NULL : w + i + 2, scored ? v + i + 2 : NULL,
                out32 ? t32 + i + 2 : NULL, out32 ? w32 + i + 2 : NULL,
                scored, out32, &ok);
        }
        if (scored && bad && (vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != ~UINT64_C(0))
            *bad = 1;
        return i;
    }
    #endif

    #if !FM_AVX2_NATIVE && !FM_NEON
    // Bound scalar scratch even when Q tiles span more than 128 samples
    static inline void fm_sqp_scalar(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v,
            float *t32, float *w32, int scored, int out32, int *bad) {
        double d[128], a[128];
        int row_bad = 0;
        for (int b = 0; b < n; b += 128) {
            const int size = n - b < 128 ? n - b : 128;
            if (scored && bad) {
                for (int i = 0; i < size; ++i) row_bad |= fm_unit_bad(t[b + i]);
            }
            FM_SQP_DECODE(double, row, start + b, size, d, a);
            FM_OMP_SIMD(omp simd)
            for (int i = 0; i < size; ++i) {
                const int j = b + i;
                double h = t[j], u = 1.0 - h;
                if (scored) v[j] = d[i] + a[i] > 0.0
                        ? (d[i] > 0.0 ? h : u) * (d[i] > 1.0 ? h : u) : 1.0;
                h = fmin(fmax(h, 1e-10), 1.0 - 1e-10);
                u = 1.0 - h;
                const double inv = 1.0 / (h * u), ih = u * inv, ia = h * inv;
                const double s1 = d[i] * ih, s0 = a[i] * ia;
                if (out32) {
                    t32[j] = (float)(s1 - s0);
                    w32[j] = (float)(s1 * ih + s0 * ia);
                } else {
                    t[j] = s1 - s0;
                    w[j] = s1 * ih + s0 * ia;
                }
            }
        }
        if (scored && bad && row_bad) *bad = 1;
    }
    #endif

    static inline int fm_sqp_values_impl(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v,
            float *t32, float *w32, int scored, int out32) {
        int bad = 0;
        #if !FM_AVX2_NATIVE && !FM_NEON
        if (!fm_avx512 && !fm_avx2) {
            fm_sqp_scalar(
                row, start, n, t, w, v, t32, w32, scored, out32, scored ? &bad : NULL);
            return bad;
        }
        #endif
        int i = 0;
        #if FM_AVX512_NATIVE
        if (n >= 8) {
            i = fm_sqp_fused_avx512(
                row, start, n, t, w, v, t32, w32, scored, out32, scored ? &bad : NULL);
        }
        #elif FM_AVX512
        if (fm_avx512 && n >= 8) {
            i = out32
                ? fm_sqp_scored32_avx512(row, start, n, t, t32, w32, v, &bad)
                : (scored
                    ? fm_sqp_scored_avx512(row, start, n, t, w, v, &bad)
                    : fm_sqp_values_avx512(row, start, n, t, w));
        }
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 4 <= n) {
            i += out32
                ? FM_CALL_AVX2_FMA(
                    fm_sqp_scored32, row, start + i, n - i,
                    t + i, t32 + i, w32 + i, v + i, &bad)
                : (scored
                    ? FM_CALL_AVX2_FMA(
                        fm_sqp_scored, row, start + i, n - i, t + i, w + i, v + i, &bad)
                    : FM_CALL_AVX2_FMA(
                        fm_sqp_values, row, start + i, n - i, t + i, w + i));
        }
        #elif FM_NEON
        if (i + 4 <= n) {
            i += fm_sqp_fused_neon(
                row, start + i, n - i, t + i, out32 ? NULL : w + i,
                scored ? v + i : NULL, out32 ? t32 + i : NULL, out32 ? w32 + i : NULL,
                scored, out32, scored ? &bad : NULL);
        }
        #endif
        for (; i < n; ++i)
            fm_sqp_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                        t + i, out32 ? NULL : w + i, scored ? v + i : NULL,
                        out32 ? t32 + i : NULL, out32 ? w32 + i : NULL,
                        scored, out32, scored ? &bad : NULL);
        return bad;
    }

    static inline void fm_sqp_values(
            const uint8_t *row, ptrdiff_t start, int n, double *t, double *w) {
        (void)fm_sqp_values_impl(row, start, n, t, w, NULL, NULL, NULL, 0, 0);
    }

    static inline int fm_sqp_values_scored(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v) {
        return fm_sqp_values_impl(row, start, n, t, w, v, NULL, NULL, 1, 0);
    }

    static inline int fm_sqp_values_scored_f32(
            const uint8_t *row, ptrdiff_t start, int n,
            double *h, float *t32, float *w32, double *v) {
        return fm_sqp_values_impl(row, start, n, h, NULL, v, t32, w32, 1, 1);
    }

    static inline void fm_sqp_lane32(int code, float *t, float *w) {
        const float d = code == 0 ? 2.0f : code == 2 ? 1.0f : 0.0f;
        const float a = code == 3 ? 2.0f : code == 2 ? 1.0f : 0.0f;
        const float h = fminf(fmaxf(t[0], 1e-7f), 1.0f - 1e-7f);
        const float u = 1.0f - h, inv = 1.0f / (h * u);
        const float ih = u * inv, ia = h * inv;
        const float s1 = d * ih, s0 = a * ia;
        t[0] = s1 - s0;
        w[0] = s1 * ih + s0 * ia;
    }

    #if FM_AVX512
    static inline FM_TARGET_AVX512 int fm_sqp_values32_avx512(
            const uint8_t *row, ptrdiff_t start, int n, float *t, float *w) {
        int i = 0;
        for (; i < n && ((start + i) & 3); ++i)
            fm_sqp_lane32((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                          t + i, w + i);
        const __m512 td = _mm512_broadcast_f32x4(_mm_setr_ps(2, 0, 1, 0));
        const __m512 ta = _mm512_broadcast_f32x4(_mm_setr_ps(0, 0, 1, 2));
        const __m512i sh = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i mask = _mm512_set1_epi32(3);
        const __m512 one = _mm512_set1_ps(1.0f);
        const __m512 lo = _mm512_set1_ps(1e-7f), hi = _mm512_set1_ps(1.0f - 1e-7f);
        for (; i + 16 <= n; i += 16) {
            uint32_t b;
            memcpy(&b, row + ((start + i) >> 2), sizeof(b));
            const __m512i c = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(b), sh), mask);
            const __m512 d = _mm512_permutexvar_ps(c, td);
            const __m512 a = _mm512_permutexvar_ps(c, ta);
            const __m512 h = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(t + i), lo), hi);
            const __m512 u = _mm512_sub_ps(one, h);
            const __m512 inv = _mm512_div_ps(one, _mm512_mul_ps(h, u));
            const __m512 ih = _mm512_mul_ps(u, inv), ia = _mm512_mul_ps(h, inv);
            const __m512 s1 = _mm512_mul_ps(d, ih), s0 = _mm512_mul_ps(a, ia);
            _mm512_storeu_ps(t + i, _mm512_sub_ps(s1, s0));
            _mm512_storeu_ps(w + i, _mm512_add_ps(_mm512_mul_ps(s1, ih), _mm512_mul_ps(s0, ia)));
        }
        return i;
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_SQP32_AVX2(SFX, ATTR)                                          \
    static inline ATTR int fm_sqp_values32##SFX(                                     \
            const uint8_t *row, ptrdiff_t start, int n, float *t, float *w) {        \
        int i = 0;                                                                   \
        for (; i < n && ((start + i) & 3); ++i)                                      \
            fm_sqp_lane32((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,    \
                          t + i, w + i);                                             \
        const __m256 td = _mm256_setr_ps(2, 0, 1, 0, 2, 0, 1, 0);                    \
        const __m256 ta = _mm256_setr_ps(0, 0, 1, 2, 0, 0, 1, 2);                    \
        const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);             \
        const __m256i mask = _mm256_set1_epi32(3);                                   \
        const __m256 one = _mm256_set1_ps(1.0f);                                     \
        const __m256 lo = _mm256_set1_ps(1e-7f), hi = _mm256_set1_ps(1.0f - 1e-7f);  \
        for (; i + 8 <= n; i += 8) {                                                 \
            uint16_t b;                                                              \
            memcpy(&b, row + ((start + i) >> 2), sizeof(b));                         \
            const __m256i c = _mm256_and_si256(                                      \
                _mm256_srlv_epi32(_mm256_set1_epi32(b), sh), mask);                  \
            const __m256 d = _mm256_permutevar8x32_ps(td, c);                        \
            const __m256 a = _mm256_permutevar8x32_ps(ta, c);                        \
            const __m256 h = _mm256_min_ps(                                          \
                _mm256_max_ps(_mm256_loadu_ps(t + i), lo), hi);                      \
            const __m256 u = _mm256_sub_ps(one, h);                                  \
            const __m256 inv = _mm256_div_ps(one, _mm256_mul_ps(h, u));              \
            const __m256 ih = _mm256_mul_ps(u, inv), ia = _mm256_mul_ps(h, inv);     \
            const __m256 s1 = _mm256_mul_ps(d, ih), s0 = _mm256_mul_ps(a, ia);       \
            _mm256_storeu_ps(t + i, _mm256_sub_ps(s1, s0));                          \
            _mm256_storeu_ps(                                                        \
                w + i, _mm256_add_ps(_mm256_mul_ps(s1, ih), _mm256_mul_ps(s0, ia))); \
        }                                                                            \
        return i;                                                                    \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_SQP32_AVX2)
    #undef FM_DEFINE_SQP32_AVX2
    #elif FM_NEON
    static inline int fm_sqp_values32_neon(
            const uint8_t *row, ptrdiff_t start, int n, float *t, float *w) {
        int i = 0;
        for (; i < n && ((start + i) & 3); ++i)
            fm_sqp_lane32((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                          t + i, w + i);
        static const float dt_a[4] = {2.0f, 0.0f, 1.0f, 0.0f};
        static const float at_a[4] = {0.0f, 0.0f, 1.0f, 2.0f};
        static const int32_t sh_a[4] = {0, -2, -4, -6};
        const float32x4_t dt = vld1q_f32(dt_a), at = vld1q_f32(at_a);
        const uint8x16_t td = vreinterpretq_u8_f32(dt), ta = vreinterpretq_u8_f32(at);
        const int32x4_t sh = vld1q_s32(sh_a);
        const uint32x4_t mask = vdupq_n_u32(3), base = vdupq_n_u32(0x03020100);
        const float32x4_t one = vdupq_n_f32(1.0f);
        const float32x4_t lo = vdupq_n_f32(1e-7f), hi = vdupq_n_f32(1.0f - 1e-7f);
        for (; i + 4 <= n; i += 4) {
            const uint32x4_t c = vandq_u32(
                vshlq_u32(vdupq_n_u32(row[(start + i) >> 2]), sh), mask);
            const uint8x16_t ix = vreinterpretq_u8_u32(
                vorrq_u32(vmulq_n_u32(c, 0x04040404), base));
            const float32x4_t d = vreinterpretq_f32_u8(vqtbl1q_u8(td, ix));
            const float32x4_t a = vreinterpretq_f32_u8(vqtbl1q_u8(ta, ix));
            const float32x4_t h = vminnmq_f32(vmaxnmq_f32(vld1q_f32(t + i), lo), hi);
            const float32x4_t u = vsubq_f32(one, h);
            const float32x4_t inv = vdivq_f32(one, vmulq_f32(h, u));
            const float32x4_t ih = vmulq_f32(u, inv), ia = vmulq_f32(h, inv);
            const float32x4_t s1 = vmulq_f32(d, ih), s0 = vmulq_f32(a, ia);
            vst1q_f32(t + i, vsubq_f32(s1, s0));
            vst1q_f32(w + i, vaddq_f32(vmulq_f32(s1, ih), vmulq_f32(s0, ia)));
        }
        return i;
    }
    #endif

    #if !FM_AVX2_NATIVE && !FM_NEON
    static inline void fm_sqp_scalar32(
            const uint8_t *row, ptrdiff_t start, int n, float *t, float *w) {
        float d[128], a[128];
        for (int b = 0; b < n; b += 128) {
            const int size = n - b < 128 ? n - b : 128;
            FM_SQP_DECODE(float, row, start + b, size, d, a);
            FM_OMP_SIMD(omp simd)
            for (int i = 0; i < size; ++i) {
                const float h = fminf(fmaxf(t[b + i], 1e-7f), 1.0f - 1e-7f);
                const float u = 1.0f - h, inv = 1.0f / (h * u);
                const float ih = u * inv, ia = h * inv;
                const float s1 = d[i] * ih, s0 = a[i] * ia;
                t[b + i] = s1 - s0;
                w[b + i] = s1 * ih + s0 * ia;
            }
        }
    }
    #undef FM_SQP_DECODE
    #endif

    static inline void fm_sqp_values32(
            const uint8_t *row, ptrdiff_t start, int n, float *t, float *w) {
        #if !FM_AVX2_NATIVE && !FM_NEON
        if (!fm_avx512 && !fm_avx2) {
            fm_sqp_scalar32(row, start, n, t, w);
            return;
        }
        #endif
        int i = 0;
        #if FM_AVX512
        if (fm_avx512 && n >= 16) i = fm_sqp_values32_avx512(row, start, n, t, w);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 8 <= n)
            i += FM_CALL_AVX2_FMA(fm_sqp_values32, row, start + i, n - i, t + i, w + i);
        #elif FM_NEON
        if (i + 4 <= n) i += fm_sqp_values32_neon(row, start + i, n - i, t + i, w + i);
        #endif
        for (; i < n; ++i)
            fm_sqp_lane32((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                          t + i, w + i);
    }

    static inline void fm_sqp_gl_lane(const float *x, double *t, double *w) {
        if (x[0] == x[1] && x[1] == x[2]) {
            t[0] = w[0] = 0.0;
            return;
        }
        const double h = fmin(fmax(t[0], 1e-5), 1.0 - 1e-5);
        const double u = 1.0 - h;
        const double l0 = x[0], l1 = x[1], l2 = x[2];
        const double a = l0 - 2.0 * l1 + l2;
        const double den = fmax(l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300);
        const double c = 2.0 / den;
        const double z = ((l1 - l0) + a * h) * c;
        t[0] = z;
        w[0] = z * z - a * c;
    }

    #if FM_AVX512
    static inline FM_TARGET_AVX512 int fm_sqp_gl_values_avx512(
            const float *gl, int n, double *t, double *w) {
        const __m512d one = _mm512_set1_pd(1.0), two = _mm512_set1_pd(2.0);
        const __m512d lo = _mm512_set1_pd(1e-5), hi = _mm512_set1_pd(1.0 - 1e-5);
        const __m512d eps = _mm512_set1_pd(1e-300);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 f0, f1, f2;
            FM_GL_LOAD8(gl + 3 * i, f0, f1, f2);
            const __mmask8 keep = (const __mmask8)~(
                _mm256_cmp_ps_mask(f0, f1, _CMP_EQ_OQ)
                & _mm256_cmp_ps_mask(f1, f2, _CMP_EQ_OQ));
            const __m512d l0 = _mm512_cvtps_pd(f0);
            const __m512d l1 = _mm512_cvtps_pd(f1);
            const __m512d l2 = _mm512_cvtps_pd(f2);
            const __m512d h = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(t + i), lo), hi);
            const __m512d u = _mm512_sub_pd(one, h);
            const __m512d l12 = _mm512_add_pd(l1, l1);
            const __m512d a = _mm512_add_pd(_mm512_sub_pd(l0, l12), l2);
            const __m512d w0 = _mm512_mul_pd(l0, _mm512_mul_pd(u, u));
            const __m512d w1 = _mm512_mul_pd(l12, _mm512_mul_pd(h, u));
            const __m512d w2 = _mm512_mul_pd(l2, _mm512_mul_pd(h, h));
            const __m512d den = _mm512_max_pd(_mm512_add_pd(_mm512_add_pd(w0, w1), w2), eps);
            const __m512d c = _mm512_div_pd(two, den);
            const __m512d z = _mm512_mul_pd(
                _mm512_add_pd(_mm512_sub_pd(l1, l0), _mm512_mul_pd(a, h)), c);
            const __m512d curv = _mm512_sub_pd(_mm512_mul_pd(z, z), _mm512_mul_pd(a, c));
            _mm512_storeu_pd(t + i, _mm512_maskz_mov_pd(keep, z));
            _mm512_storeu_pd(w + i, _mm512_maskz_mov_pd(keep, curv));
        }
        return i;
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_SQP_GL_AVX2(SFX, ATTR)                                        \
    static inline ATTR int fm_sqp_gl_values##SFX(                                   \
            const float *gl, int n, double *t, double *w) {                         \
        const __m256d one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0);         \
        const __m256d lo = _mm256_set1_pd(1e-5), hi = _mm256_set1_pd(1.0 - 1e-5);   \
        const __m256d eps = _mm256_set1_pd(1e-300);                                 \
        int i = 0;                                                                  \
        for (; i + 4 <= n; i += 4) {                                                \
            __m128 f0, f1, f2;                                                      \
            FM_GL_LOAD4(gl + 3 * i, f0, f1, f2);                                    \
            const __m256d l0 = _mm256_cvtps_pd(f0);                                 \
            const __m256d l1 = _mm256_cvtps_pd(f1);                                 \
            const __m256d l2 = _mm256_cvtps_pd(f2);                                 \
            const __m256d flat = _mm256_and_pd(                                     \
                _mm256_cmp_pd(l0, l1, _CMP_EQ_OQ),                                  \
                _mm256_cmp_pd(l1, l2, _CMP_EQ_OQ));                                 \
            const __m256d h = _mm256_min_pd(                                        \
                _mm256_max_pd(_mm256_loadu_pd(t + i), lo), hi);                     \
            const __m256d u = _mm256_sub_pd(one, h);                                \
            const __m256d l12 = _mm256_add_pd(l1, l1);                              \
            const __m256d a = _mm256_add_pd(_mm256_sub_pd(l0, l12), l2);            \
            const __m256d w0 = _mm256_mul_pd(l0, _mm256_mul_pd(u, u));              \
            const __m256d w1 = _mm256_mul_pd(l12, _mm256_mul_pd(h, u));             \
            const __m256d w2 = _mm256_mul_pd(l2, _mm256_mul_pd(h, h));              \
            const __m256d den = _mm256_max_pd(                                      \
                _mm256_add_pd(_mm256_add_pd(w0, w1), w2), eps);                     \
            const __m256d c = _mm256_div_pd(two, den);                              \
            const __m256d z = _mm256_mul_pd(                                        \
                _mm256_add_pd(_mm256_sub_pd(l1, l0), _mm256_mul_pd(a, h)), c);      \
            const __m256d curv = _mm256_sub_pd(                                     \
                _mm256_mul_pd(z, z), _mm256_mul_pd(a, c));                          \
            _mm256_storeu_pd(t + i, _mm256_andnot_pd(flat, z));                     \
            _mm256_storeu_pd(w + i, _mm256_andnot_pd(flat, curv));                  \
        }                                                                           \
        return i;                                                                   \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_SQP_GL_AVX2)
    #undef FM_DEFINE_SQP_GL_AVX2
    #endif

    #if FM_NEON
    static inline void fm_sqp_gl_neon_pair(
            float64x2_t l0, float64x2_t l1, float64x2_t l2, double *t, double *w) {
        const float64x2_t one = vdupq_n_f64(1.0), two = vdupq_n_f64(2.0);
        const float64x2_t zero = vdupq_n_f64(0.0), eps = vdupq_n_f64(1e-300);
        const float64x2_t lo = vdupq_n_f64(1e-5), hi = vdupq_n_f64(1.0 - 1e-5);
        const uint64x2_t flat = vandq_u64(vceqq_f64(l0, l1), vceqq_f64(l1, l2));
        const float64x2_t h = vminnmq_f64(vmaxnmq_f64(vld1q_f64(t), lo), hi);
        const float64x2_t u = vsubq_f64(one, h);
        const float64x2_t l12 = vaddq_f64(l1, l1);
        const float64x2_t a = vaddq_f64(vsubq_f64(l0, l12), l2);
        const float64x2_t w0 = vmulq_f64(l0, vmulq_f64(u, u));
        const float64x2_t w1 = vmulq_f64(l12, vmulq_f64(h, u));
        const float64x2_t w2 = vmulq_f64(l2, vmulq_f64(h, h));
        const float64x2_t den = vmaxnmq_f64(vaddq_f64(vaddq_f64(w0, w1), w2), eps);
        const float64x2_t c = vdivq_f64(two, den);
        const float64x2_t z = vmulq_f64(vaddq_f64(vsubq_f64(l1, l0), vmulq_f64(a, h)), c);
        const float64x2_t curv = vsubq_f64(vmulq_f64(z, z), vmulq_f64(a, c));
        vst1q_f64(t, vbslq_f64(flat, zero, z));
        vst1q_f64(w, vbslq_f64(flat, zero, curv));
    }

    static inline int fm_sqp_gl_values_neon(
            const float *gl, int n, double *t, double *w) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const float32x4x3_t tri = vld3q_f32(gl + 3 * i);
            fm_sqp_gl_neon_pair(
                vcvt_f64_f32(vget_low_f32(tri.val[0])),
                vcvt_f64_f32(vget_low_f32(tri.val[1])),
                vcvt_f64_f32(vget_low_f32(tri.val[2])), t + i, w + i);
            fm_sqp_gl_neon_pair(
                vcvt_f64_f32(vget_high_f32(tri.val[0])),
                vcvt_f64_f32(vget_high_f32(tri.val[1])),
                vcvt_f64_f32(vget_high_f32(tri.val[2])), t + i + 2, w + i + 2);
        }
        return i;
    }
    #endif

    static inline void fm_sqp_gl_values(
            const float *gl, int n, double *t, double *w) {
        int i = 0;
        #if FM_AVX512
        if (fm_avx512 && n >= 8) i = fm_sqp_gl_values_avx512(gl, n, t, w);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 4 <= n)
            i += FM_CALL_AVX2_FMA(fm_sqp_gl_values, gl + 3 * i, n - i, t + i, w + i);
        #elif FM_NEON
        i = fm_sqp_gl_values_neon(gl, n, t, w);
        #endif
        for (; i < n; ++i) fm_sqp_gl_lane(gl + 3 * i, t + i, w + i);
    }

    // Recompute boundary GL derivatives from float64 probabilities before casting
    static inline void fm_sqp_gl_exact32(
            const float *x, float *t, float *w,
            const double *p, const double *q, int K) {
        double h = 0.0, curv = 0.0;
        for (int k = 0; k < K; ++k) h += p[k] * q[k];
        fm_sqp_gl_lane(x, &h, &curv);
        t[0] = (float)h;
        w[0] = (float)curv;
    }

    static inline void fm_sqp_gl_lane32(
            const float *x, float *t, float *w,
            const double *p, const double *q, int K) {
        if (x[0] == x[1] && x[1] == x[2]) {
            t[0] = w[0] = 0.0f;
            return;
        }
        const float h = t[0];
        if (h < 1e-3f || h > 1.0f - 1e-3f) {
            fm_sqp_gl_exact32(x, t, w, p, q, K);
            return;
        }
        const float u = 1.0f - h;
        const float l0 = x[0], l1 = x[1], l2 = x[2];
        const float a = l0 - 2.0f * l1 + l2;
        const float den = fmaxf(l0 * u * u + 2.0f * l1 * h * u + l2 * h * h, 1e-30f);
        const float c = 2.0f / den;
        const float z = ((l1 - l0) + a * h) * c;
        t[0] = z;
        w[0] = z * z - a * c;
    }

    #if FM_AVX512
    static inline FM_TARGET_AVX512 int fm_sqp_gl_values32_avx512(
            const float *gl, int n, float *t, float *w,
            const double *p, const double *q, int K) {
        const __m512 one = _mm512_set1_ps(1.0f), two = _mm512_set1_ps(2.0f);
        const __m512 blo = _mm512_set1_ps(1e-3f), bhi = _mm512_set1_ps(1.0f - 1e-3f);
        const __m512 eps = _mm512_set1_ps(1e-30f);
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            const float *g = gl + 3 * i;
            __m512 l0, l1, l2;
            FM_GL_LOAD16(g, l0, l1, l2);
            const __mmask16 keep = (const __mmask16)~(
                _mm512_cmp_ps_mask(l0, l1, _CMP_EQ_OQ)
                & _mm512_cmp_ps_mask(l1, l2, _CMP_EQ_OQ));
            const __m512 h = _mm512_loadu_ps(t + i);
            const __mmask16 edge = (const __mmask16)((
                _mm512_cmp_ps_mask(h, blo, _CMP_LT_OQ)
                | _mm512_cmp_ps_mask(h, bhi, _CMP_GT_OQ)) & keep);
            const __m512 u = _mm512_sub_ps(one, h);
            const __m512 l12 = _mm512_add_ps(l1, l1);
            const __m512 a = _mm512_add_ps(_mm512_sub_ps(l0, l12), l2);
            const __m512 w0 = _mm512_mul_ps(l0, _mm512_mul_ps(u, u));
            const __m512 w1 = _mm512_mul_ps(l12, _mm512_mul_ps(h, u));
            const __m512 w2 = _mm512_mul_ps(l2, _mm512_mul_ps(h, h));
            const __m512 den = _mm512_max_ps(_mm512_add_ps(_mm512_add_ps(w0, w1), w2), eps);
            const __m512 c = _mm512_div_ps(two, den);
            const __m512 z = _mm512_mul_ps(
                _mm512_add_ps(_mm512_sub_ps(l1, l0), _mm512_mul_ps(a, h)), c);
            const __m512 curv = _mm512_sub_ps(_mm512_mul_ps(z, z), _mm512_mul_ps(a, c));
            _mm512_storeu_ps(t + i, _mm512_maskz_mov_ps(keep, z));
            _mm512_storeu_ps(w + i, _mm512_maskz_mov_ps(keep, curv));
            if (edge) {
                for (unsigned m = edge; m; m &= m - 1u) {
                    const unsigned lane = fm_ctz32(m);
                    fm_sqp_gl_exact32(
                        g + 3 * lane, t + i + lane, w + i + lane,
                        p, q + (ptrdiff_t)(i + lane) * K, K);
                }
            }
        }
        return i;
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_SQP_GL32_AVX2(SFX, ATTR)                                      \
    static inline ATTR int fm_sqp_gl_values32##SFX(                                 \
            const float *gl, int n, float *t, float *w,                             \
            const double *p, const double *q, int K) {                              \
        const __m256 one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f);        \
        const __m256 blo = _mm256_set1_ps(1e-3f), bhi = _mm256_set1_ps(1.0f - 1e-3f); \
        const __m256 eps = _mm256_set1_ps(1e-30f);                                  \
        int i = 0;                                                                  \
        for (; i + 8 <= n; i += 8) {                                                \
            const float *g = gl + 3 * i;                                            \
            __m256 l0, l1, l2;                                                      \
            FM_GL_LOAD8(g, l0, l1, l2);                                             \
            const __m256 flat = _mm256_and_ps(                                      \
                _mm256_cmp_ps(l0, l1, _CMP_EQ_OQ),                                  \
                _mm256_cmp_ps(l1, l2, _CMP_EQ_OQ));                                 \
            const __m256 h = _mm256_loadu_ps(t + i);                                \
            const __m256 ev = _mm256_andnot_ps(flat, _mm256_or_ps(                  \
                _mm256_cmp_ps(h, blo, _CMP_LT_OQ),                                  \
                _mm256_cmp_ps(h, bhi, _CMP_GT_OQ)));                                \
            const unsigned edge = (unsigned)_mm256_movemask_ps(ev);                 \
            const __m256 u = _mm256_sub_ps(one, h);                                 \
            const __m256 l12 = _mm256_add_ps(l1, l1);                               \
            const __m256 a = _mm256_add_ps(_mm256_sub_ps(l0, l12), l2);             \
            const __m256 w0 = _mm256_mul_ps(l0, _mm256_mul_ps(u, u));               \
            const __m256 w1 = _mm256_mul_ps(l12, _mm256_mul_ps(h, u));              \
            const __m256 w2 = _mm256_mul_ps(l2, _mm256_mul_ps(h, h));               \
            const __m256 den = _mm256_max_ps(                                       \
                _mm256_add_ps(_mm256_add_ps(w0, w1), w2), eps);                     \
            const __m256 c = _mm256_div_ps(two, den);                               \
            const __m256 z = _mm256_mul_ps(                                         \
                _mm256_add_ps(_mm256_sub_ps(l1, l0), _mm256_mul_ps(a, h)), c);      \
            const __m256 curv = _mm256_sub_ps(                                      \
                _mm256_mul_ps(z, z), _mm256_mul_ps(a, c));                          \
            _mm256_storeu_ps(t + i, _mm256_andnot_ps(flat, z));                     \
            _mm256_storeu_ps(w + i, _mm256_andnot_ps(flat, curv));                  \
            if (edge) {                                                             \
                for (unsigned m = edge; m; m &= m - 1u) {                           \
                    const unsigned lane = fm_ctz32(m);                              \
                    fm_sqp_gl_exact32(                                              \
                        g + 3 * lane, t + i + lane, w + i + lane,                   \
                        p, q + (ptrdiff_t)(i + lane) * K, K);                       \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        return i;                                                                   \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_SQP_GL32_AVX2)
    #undef FM_DEFINE_SQP_GL32_AVX2
    #endif

    #if FM_NEON
    static inline int fm_sqp_gl_values32_neon(
            const float *gl, int n, float *t, float *w,
            const double *p, const double *q, int K) {
        const float32x4_t one = vdupq_n_f32(1.0f), two = vdupq_n_f32(2.0f);
        const float32x4_t zero = vdupq_n_f32(0.0f), eps = vdupq_n_f32(1e-30f);
        const float32x4_t blo = vdupq_n_f32(1e-3f), bhi = vdupq_n_f32(1.0f - 1e-3f);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const float *g = gl + 3 * i;
            const float32x4x3_t tri = vld3q_f32(g);
            const float32x4_t l0 = tri.val[0], l1 = tri.val[1], l2 = tri.val[2];
            const uint32x4_t flat = vandq_u32(vceqq_f32(l0, l1), vceqq_f32(l1, l2));
            const float32x4_t h = vld1q_f32(t + i);
            const uint32x4_t edge = vbicq_u32(
                vorrq_u32(vcltq_f32(h, blo), vcgtq_f32(h, bhi)), flat);
            const float32x4_t u = vsubq_f32(one, h);
            const float32x4_t l12 = vaddq_f32(l1, l1);
            const float32x4_t a = vaddq_f32(vsubq_f32(l0, l12), l2);
            const float32x4_t w0 = vmulq_f32(l0, vmulq_f32(u, u));
            const float32x4_t w1 = vmulq_f32(l12, vmulq_f32(h, u));
            const float32x4_t w2 = vmulq_f32(l2, vmulq_f32(h, h));
            const float32x4_t den = vmaxnmq_f32(vaddq_f32(vaddq_f32(w0, w1), w2), eps);
            const float32x4_t c = vdivq_f32(two, den);
            const float32x4_t z = vmulq_f32(
                vaddq_f32(vsubq_f32(l1, l0), vmulq_f32(a, h)), c);
            const float32x4_t curv = vsubq_f32(vmulq_f32(z, z), vmulq_f32(a, c));
            vst1q_f32(t + i, vbslq_f32(flat, zero, z));
            vst1q_f32(w + i, vbslq_f32(flat, zero, curv));
            if (vmaxvq_u32(edge)) {
                uint32_t em[4];
                vst1q_u32(em, edge);
                for (int lane = 0; lane < 4; ++lane) {
                    if (em[lane]) {
                        fm_sqp_gl_exact32(
                            g + 3 * lane, t + i + lane, w + i + lane,
                            p, q + (ptrdiff_t)(i + lane) * K, K);
                    }
                }
            }
        }
        return i;
    }
    #endif

    static inline void fm_sqp_gl_values32(
            const float *gl, int n, float *t, float *w,
            const double *p, const double *q, int K) {
        int i = 0;
        #if FM_AVX512
        if (fm_avx512 && n >= 16) i = fm_sqp_gl_values32_avx512(gl, n, t, w, p, q, K);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 8 <= n)
            i += FM_CALL_AVX2_FMA(
                fm_sqp_gl_values32,
                gl + 3 * i, n - i, t + i, w + i, p, q + (ptrdiff_t)i * K, K);
        #elif FM_NEON
        i = fm_sqp_gl_values32_neon(gl, n, t, w, p, q, K);
        #endif
        for (; i < n; ++i)
            fm_sqp_gl_lane32(gl + 3 * i, t + i, w + i, p, q + (ptrdiff_t)i * K, K);
    }
    // Gather non-contiguous 2-bit calls into a compact stack byte buffer
    static inline void fm_pack_indexed_codes(
            const uint8_t *row, const int32_t *idx, int n, uint8_t *out) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const int32_t i0 = idx[i], i1 = idx[i + 1], i2 = idx[i + 2], i3 = idx[i + 3];
            const uint8_t c0 = (row[i0 >> 2] >> ((i0 & 3) << 1)) & 3;
            const uint8_t c1 = (row[i1 >> 2] >> ((i1 & 3) << 1)) & 3;
            const uint8_t c2 = (row[i2 >> 2] >> ((i2 & 3) << 1)) & 3;
            const uint8_t c3 = (row[i3 >> 2] >> ((i3 & 3) << 1)) & 3;
            out[i >> 2] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
        if (i < n) {
            uint8_t b = 0;
            for (int k = 0; i + k < n; ++k) {
                const int32_t ik = idx[i + k];
                b |= (uint8_t)(((row[ik >> 2] >> ((ik & 3) << 1)) & 3) << (k << 1));
            }
            out[i >> 2] = b;
        }
    }
    """
    void fm_pack_indexed_codes(const u8*, const i32*, int, u8*) noexcept nogil
    void fm_sqp_values(const u8*, Py_ssize_t, int, f64*, f64*) noexcept nogil
    void fm_sqp_values32(const u8*, Py_ssize_t, int, f32*, f32*) noexcept nogil
    int fm_sqp_values_scored(
        const u8*, Py_ssize_t, int, f64*, f64*, f64*
    ) noexcept nogil
    int fm_sqp_values_scored_f32(
        const u8*, Py_ssize_t, int, f64*, f32*, f32*, f64*
    ) noexcept nogil
    void fm_sqp_gl_values(const f32*, int, f64*, f64*) noexcept nogil
    void fm_sqp_gl_values32(
        const f32*, int, f32*, f32*, const f64*, const f64*, int
    ) noexcept nogil

# Cython requires anonymous enum constants for fixed-size stack arrays
cdef enum:
    K_MAX = 128
    QP_MAX = K_MAX + 2
    QP_STACK_K = 24
    QP_STACK_DIM = QP_STACK_K + 2
    K_CHOLESKY = 25
    Q_IDX_PBUF_BYTES = 256
    Q_IDX_TILE_MAX = Q_IDX_PBUF_BYTES * 4

# Expose the stack limit for Python validation
COMPILED_MAX_COMPONENTS = K_MAX


cdef extern from *:
    """
    #include <float.h>

    // Dispatch quadratic-program inner sweeps and Cholesky solves across x86 SIMD tiers
    #define FM_DEFINE_QP_OPS(SFX, ATTR)                                             \
    static inline ATTR void fm_sweep##SFX(                                          \
            double *__restrict tab, double *__restrict tmp,                         \
            int n, int piv, int undo) {                                             \
        double v[130];                                                              \
        const double p = tab[piv * n + piv];                                        \
        if (p == 0.0) return;                                                       \
        const double inv = 1.0 / p;                                                 \
        for (int i = 0; i <= piv; ++i) {                                            \
            tmp[i] = tab[i * n + piv];                                              \
            v[i] = inv * tmp[i];                                                    \
            tab[i * n + piv] = 0.0;                                                 \
        }                                                                           \
        for (int i = piv + 1; i < n; ++i) {                                         \
            tmp[i] = tab[piv * n + i];                                              \
            v[i] = inv * tmp[i];                                                    \
            tab[piv * n + i] = 0.0;                                                 \
        }                                                                           \
        tmp[piv] = undo ? 1.0 : -1.0;                                               \
        v[piv] = inv * tmp[piv];                                                    \
        for (int i = 0; i < n; ++i) {                                               \
            double *__restrict row = tab + i * n;                                   \
            const double a = tmp[i];                                                \
            FM_OMP_SIMD(omp simd)                                                   \
            for (int j = i; j < n; ++j) row[j] -= a * v[j];                         \
        }                                                                           \
    }                                                                               \
    static inline ATTR int fm_pc##SFX(                                              \
            int n, double *__restrict A, const double *__restrict dg,               \
            const int *__restrict fr) {                                             \
        for (int j = 0; j < n; ++j) {                                               \
            double *__restrict u = A + j * n;                                       \
            if (!fm_isfinite64(u[j]) || !(u[j] > dg[fr[j]] * 1e-12)) return 0;      \
            const double z = sqrt(u[j]), iz = 1.0 / z;                              \
            u[j] = iz;                                                              \
            FM_OMP_SIMD(omp simd)                                                   \
            for (int k = j + 1; k < n; ++k) u[k] *= iz;                             \
            for (int i = j + 1; i < n; ++i) {                                       \
                double *__restrict v = A + i * n;                                   \
                const double a = u[i];                                              \
                FM_OMP_SIMD(omp simd)                                               \
                for (int k = i; k < n; ++k) v[k] -= a * u[k];                       \
            }                                                                       \
        }                                                                           \
        return 1;                                                                   \
    }                                                                               \
    static inline ATTR void fm_ps##SFX(                                             \
            int n, const double *__restrict A, double *__restrict b) {              \
        for (int i = 0; i < n; ++i) {                                               \
            const double *__restrict u = A + i * n;                                 \
            const double z = b[i] *= u[i];                                          \
            FM_OMP_SIMD(omp simd)                                                   \
            for (int k = i + 1; k < n; ++k) b[k] -= u[k] * z;                       \
        }                                                                           \
        for (int i = n - 1; i >= 0; --i) {                                          \
            const double *__restrict u = A + i * n;                                 \
            double z = b[i];                                                        \
            FM_OMP_SIMD(omp simd reduction(+:z))                                    \
            for (int k = i + 1; k < n; ++k) z -= u[k] * b[k];                       \
            b[i] = z * u[i];                                                        \
        }                                                                           \
    }

    FM_INSTANTIATE_X86_FMA(FM_DEFINE_QP_OPS)
    #undef FM_DEFINE_QP_OPS

    static inline void fm_sweep(double *tab, double *tmp, int n, int piv, int undo) {
        FM_DISPATCH_X86_FMA_VOID(fm_sweep, tab, tmp, n, piv, undo);
    }

    static inline int fm_pc(int n, double *A, const double *dg, const int *fr) {
        FM_DISPATCH_X86_FMA_RET(fm_pc, n, A, dg, fr);
    }

    static inline void fm_ps(int n, const double *A, double *b) {
        FM_DISPATCH_X86_FMA_VOID(fm_ps, n, A, b);
    }

    #define FM_DEFINE_OUTER(NAME, TYPE, SFX, ATTR)                                  \
    static inline ATTR void NAME##SFX(                                              \
            const TYPE *__restrict x, TYPE *__restrict z, int n, int K) {           \
        if (K == 2) {                                                               \
            for (int i = 0; i < n; ++i) {                                           \
                const TYPE x0 = x[2 * i], x1 = x[2 * i + 1];                        \
                TYPE *__restrict zi = z + 3 * i;                                    \
                zi[0] = x0 * x0; zi[1] = x0 * x1; zi[2] = x1 * x1;                  \
            }                                                                       \
            return;                                                                 \
        }                                                                           \
        if (K == 3) {                                                               \
            for (int i = 0; i < n; ++i) {                                           \
                const TYPE x0 = x[3 * i], x1 = x[3 * i + 1], x2 = x[3 * i + 2];     \
                TYPE *__restrict zi = z + 6 * i;                                    \
                zi[0] = x0 * x0; zi[1] = x0 * x1; zi[2] = x0 * x2;                  \
                zi[3] = x1 * x1; zi[4] = x1 * x2; zi[5] = x2 * x2;                  \
            }                                                                       \
            return;                                                                 \
        }                                                                           \
        if (K == 4) {                                                               \
            for (int i = 0; i < n; ++i) {                                           \
                const TYPE x0 = x[4 * i], x1 = x[4 * i + 1];                        \
                const TYPE x2 = x[4 * i + 2], x3 = x[4 * i + 3];                    \
                TYPE *__restrict zi = z + 10 * i;                                   \
                zi[0] = x0 * x0; zi[1] = x0 * x1; zi[2] = x0 * x2; zi[3] = x0 * x3; \
                zi[4] = x1 * x1; zi[5] = x1 * x2; zi[6] = x1 * x3;                  \
                zi[7] = x2 * x2; zi[8] = x2 * x3; zi[9] = x3 * x3;                  \
            }                                                                       \
            return;                                                                 \
        }                                                                           \
        const int kp = K * (K + 1) / 2;                                             \
        for (int i = 0; i < n; ++i) {                                               \
            const TYPE *__restrict xi = x + i * K;                                  \
            TYPE *__restrict zi = z + i * kp;                                       \
            int c = 0;                                                              \
            for (int k = 0; k < K; ++k) {                                           \
                const TYPE xk = xi[k];                                              \
                FM_OMP_SIMD(omp simd)                                               \
                for (int l = k; l < K; ++l) zi[c + l - k] = xk * xi[l];             \
                c += K - k;                                                         \
            }                                                                       \
        }                                                                           \
    }

    // Dispatch mixed-SQP conversions and packed outer products across x86 SIMD tiers
    #define FM_DEFINE_MIX_OPS(SFX, ATTR)                                            \
    static inline ATTR void fm_cast_f64_f32##SFX(                                   \
            const double *__restrict src, float *__restrict dst, int n) {           \
        FM_OMP_SIMD(omp simd)                                                       \
        for (int i = 0; i < n; ++i) dst[i] = (float)src[i];                         \
    }                                                                               \
    static inline ATTR void fm_add_f32_f64##SFX(                                    \
            double *__restrict dst, const float *__restrict src, int n) {           \
        FM_OMP_SIMD(omp simd)                                                       \
        for (int i = 0; i < n; ++i) dst[i] += (double)src[i];                       \
    }                                                                               \
    FM_DEFINE_OUTER(fm_outer32, float, SFX, ATTR)                                   \
    FM_DEFINE_OUTER(fm_outer64, double, SFX, ATTR)

    FM_INSTANTIATE_X86(FM_DEFINE_MIX_OPS)
    #undef FM_DEFINE_MIX_OPS
    #undef FM_DEFINE_OUTER

    static inline void fm_cast_f64_f32(const double *src, float *dst, int n) {
        FM_DISPATCH_X86_VOID(fm_cast_f64_f32, src, dst, n);
    }

    static inline void fm_add_f32_f64(double *dst, const float *src, int n) {
        FM_DISPATCH_X86_VOID(fm_add_f32_f64, dst, src, n);
    }

    static inline void fm_outer32(const float *x, float *z, int n, int K) {
        FM_DISPATCH_X86_VOID(fm_outer32, x, z, n, K);
    }

    static inline void fm_outer64(const double *x, double *z, int n, int K) {
        FM_DISPATCH_X86_VOID(fm_outer64, x, z, n, K);
    }

    static inline int fm_pdqp_kkt(
            const double *T, const double *d, int n, int ld, int i, double nu,
            double *mu_out, double *z_out) {
        double mu = nu - T[i * ld + ld - 1];
        double z = fabs(nu) + fabs(T[i * ld + ld - 1]);
        for (int j = 0; j < n; ++j) {
            const double a = T[i * ld + j] * d[j];
            mu += a;
            z += fabs(a);
        }
        *mu_out = mu;
        *z_out = z;
        return fm_isfinite64(mu) && fm_isfinite64(z);
    }

    static int fm_pdqp(
            const double *T, const double *x, double *out, double *A, int n, int eq) {
        double b[128], v[128], d[128], dg[128];
        int st[128], fr[128], bd[128];
        if (A == NULL) return -1;
        const int ld = n + eq + 1;
        const double tgt = eq ? T[n * ld + ld - 1] : 0.0;
        if (!fm_isfinite64(tgt)) return -1;
        for (int i = 0; i < n; ++i) {
            dg[i] = T[i * ld + i];
            if (!fm_isfinite64(dg[i]) || !(dg[i] > 0.0)
                    || !fm_isfinite64(x[i]) || x[i] < 0.0 || x[i] > 1.0) return -1;
            st[i] = 0;
            d[i] = 0.0;
        }
        for (int it = 0; it < 8; ++it) {
            int nf = 0, nb = 0;
            double sb = 0.0, nu = 0.0;
            for (int i = 0; i < n; ++i) {
                if (!st[i]) fr[nf++] = i;
                else {
                    bd[nb++] = i;
                    d[i] = st[i] < 0 ? -x[i] : 1.0 - x[i];
                    sb += d[i];
                }
            }
            if (!nf && eq) return -2;
            if (nb == 0) {
                for (int a = 0; a < nf; ++a) {
                    const double *row = T + a * ld;
                    b[a] = row[ld - 1];
                    double *dst = A + a * nf;
                    for (int j = a; j < nf; ++j) dst[j] = row[j];
                }
            } else {
                for (int a = 0; a < nf; ++a) {
                    const int ia = fr[a];
                    const double *row = T + ia * ld;
                    double z = row[ld - 1];
                    for (int k = 0; k < nb; ++k) {
                        const int ib = bd[k];
                        z -= row[ib] * d[ib];
                    }
                    b[a] = z;
                    double *dst = A + a * nf;
                    for (int j = a; j < nf; ++j) dst[j] = row[fr[j]];
                }
            }
            if (nf) {
                if (!fm_pc(nf, A, dg, fr)) return -1;
                fm_ps(nf, A, b);
                if (eq) {
                    for (int a = 0; a < nf; ++a) v[a] = 1.0;
                    fm_ps(nf, A, v);
                    double su = 0.0, sv = 0.0;
                    for (int a = 0; a < nf; ++a) su += b[a], sv += v[a];
                    if (!fm_isfinite64(sv) || !(sv > 0.0)) return -1;
                    nu = (su + sb - tgt) / sv;
                }
                for (int a = 0; a < nf; ++a) {
                    d[fr[a]] = b[a] - (eq ? nu * v[a] : 0.0);
                    if (!fm_isfinite64(d[fr[a]])) return -1;
                }
            }
            int changed = 0, ok = 1;
            for (int i = 0; i < n; ++i) {
                int ns = 0;
                if (!st[i]) {
                    if (d[i] < -x[i]) ns = -1;
                    else if (d[i] > 1.0 - x[i]) ns = 1;
                    if (ns) ok = 0;
                } else {
                    double mu, z;
                    if (!fm_pdqp_kkt(T, d, n, ld, i, nu, &mu, &z)) return -1;
                    const double tol = 1e-12 * z + DBL_MIN;
                    ns = (st[i] < 0 ? -mu : mu) > tol ? 0 : st[i];
                    if (!ns) ok = 0;
                }
                if (ns != st[i]) st[i] = ns, changed = 1;
            }
            if (ok) {
                double sd = 0.0, ad = 0.0;
                for (int i = 0; i < n; ++i) {
                    sd += d[i];
                    ad += fabs(d[i]);
                    if (!st[i]) {
                        double mu, z;
                        if (!fm_pdqp_kkt(T, d, n, ld, i, nu, &mu, &z)
                                || fabs(mu) > 1e-12 * z + DBL_MIN) return -4;
                    }
                }
                if (eq && fabs(sd - tgt) > 1e-12 * (1.0 + ad + fabs(tgt))) return -3;
                for (int i = 0; i < n; ++i) out[i] = d[i];
                return 1;
            }
            if (!changed) return 0;
        }
        return 0;
    }
    """
    void fm_sweep(f64*, f64*, int, int, int) noexcept nogil
    void fm_cast_f64_f32(const f64*, f32*, int) noexcept nogil
    void fm_add_f32_f64(f64*, const f32*, int) noexcept nogil
    void fm_outer32(const f32*, f32*, int, int) noexcept nogil
    void fm_outer64(const f64*, f64*, int, int) noexcept nogil
    int fm_pdqp(const f64*, const f64*, f64*, f64*, int, int) noexcept nogil
    size_t fm_sqp_page() noexcept nogil
    size_t fm_sqp_prefetch(const u8*, const uintptr_t*, size_t, Py_ssize_t, Py_ssize_t,
                         size_t, size_t, size_t, size_t) noexcept nogil
    void fm_sqp_release(const u8*, const uintptr_t*, size_t, Py_ssize_t, Py_ssize_t,
                        size_t) noexcept nogil

cdef Py_ssize_t _page = fm_sqp_page()
PREFETCH = bool(_page)


### Request sample-window pages within one combined range budget
cpdef Py_ssize_t prefetch(
        const u8[:, ::1] B, const f32[:, :, ::1] L, bint gl,
        Py_ssize_t N, Py_ssize_t b, Py_ssize_t e,
        Py_ssize_t lo, Py_ssize_t hi, Py_ssize_t limit,
        const uintptr_t[::1] rows=None
    ) except -1 nogil:
    cdef Py_ssize_t M
    if (gl and L is None) or (not gl and B is None and rows is None):
        raise ValueError("Invalid prefetch buffer")
    M = L.shape[0] if gl else packedCount(B, rows)
    if (
        not 0 <= b <= e <= M or not 0 <= lo <= hi <= N or limit < 0
        or (gl and (L.shape[1] < N or L.shape[2] != 3))
        or (not gl and rows is None and B.shape[1] < (N + 3) // 4)
    ):
        raise ValueError("Invalid prefetch bounds")
    if b == e or lo == hi:
        return 0
    if gl:
        return fm_sqp_prefetch(<const u8*>&L[0, 0, 0], NULL, 12 * <size_t>L.shape[1],
                               b, e, 12 * <size_t>lo, 12 * <size_t>hi, limit, _page)
    if rows is not None:
        return fm_sqp_prefetch(
            NULL, &rows[0], (N + 3) // 4, b, e, lo // 4, (hi + 3) // 4, limit, _page
        )
    return fm_sqp_prefetch(
        &B[0, 0], NULL, <size_t>B.shape[1], b, e, lo // 4, (hi + 3) // 4, limit, _page
    )


### Solve one bounded quadratic program
cdef void _quadraticProgram(
        u8* swept, f64* dlt, f64* tab, const f64* x,
        f64* diag, f64* tmp, f64* mat, int n, int c
    ) noexcept nogil:
    cdef:
        int size = n + c + 1
        int i, hit, it = 0
        bint again, viol
        f64 eps = 1e-12
        f64 rank = 1e-12
        f64 tol = 1e-8
        f64 step, cand, d, lim, piv

    if n >= K_CHOLESKY and fm_pdqp(tab, x, dlt, mat, n, c) == 1:
        return

    for i in range(n):
        dlt[i] = 0.0
    for i in range(size):
        diag[i] = tab[i * size + i]

    # Sweep free coordinates and equality constraints
    for i in range(n):
        piv = tab[i * size + i]
        if (not fm_isfinite64(diag[i]) or not (diag[i] > 0.0)
                or not fm_isfinite64(piv) or not (piv >= diag[i] * rank)):
            return
        fm_sweep(tab, tmp, size, i, False)
        swept[i] = 1
    for i in range(n, n + c):
        piv = tab[i * size + i]
        if not fm_isfinite64(piv) or not (piv < 0.0):
            return
        fm_sweep(tab, tmp, size, i, False)

    # Walk to each bound until the active set is stationary
    while it < 1000:
        it += 1
        step = 1.0
        hit = -1
        for i in range(n):
            if swept[i]:
                d = tab[i * size + size - 1]
                if not fm_isfinite64(d):
                    return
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

        # Bind only the blocking coordinate using a scale-relative pivot test
        if hit >= 0:
            piv = tab[hit * size + hit]
            if fm_isfinite64(piv) and fabs(piv) * diag[hit] > tol:
                fm_sweep(tab, tmp, size, hit, True)
                swept[hit] = 0
                continue

        again = False
        for i in range(n):
            d = tab[i * size + size - 1]
            viol = (d > 0.0 and x[i] + dlt[i] <= eps) or (d < 0.0 and x[i] + dlt[i] >= 1.0 - eps)
            if not swept[i] and viol:
                piv = tab[i * size + i]
                if not fm_isfinite64(piv) or not (piv >= diag[i] * rank):
                    continue
                fm_sweep(tab, tmp, size, i, False)
                swept[i] = 1
                again = True
                break
        if not again:
            return


### Project one vector onto the floor-shifted simplex
cdef inline void _projectSimplexShifted(f64* x, int n, f64 floor) noexcept nogil:
    cdef:
        int[K_MAX] idx
        int i, j, key
        bint found = False
        f64 tgt = 1.0 - n * floor
        f64 tot = 0.0
        f64 tau = 0.0
        f64 val
    for i in range(n):
        x[i] -= floor
        idx[i] = i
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
        int i
        f64 total = 0.0
    if not clip_q:
        _projectSimplexShifted(x, n, 1e-5)
        return
    for i in range(n):
        x[i] = clampP(x[i])
        total += x[i]
    for i in range(n):
        x[i] = x[i] / total if total > 0.0 else 1.0 / n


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


### Assemble one simplex-constrained Q tableau from packed curvature
cdef void _simplexTableauPacked(
        f64* tab, const f64* hp, const f64* gp, const f64* x, int K
    ) noexcept nogil:
    cdef:
        f64[K_MAX] row_sum
        int size = K + 2
        int i, j, c = 0
        f64 v, sk, inv_sk, sa, scale, b0, ridge, norm, x_sum
    for i in range(K):
        row_sum[i] = 0.0
    for i in range(K):
        for j in range(i, K):
            v = hp[c]
            tab[i * size + j] = v
            tab[j * size + i] = v
            row_sum[i] += v
            if j > i:
                row_sum[j] += v
            c += 1
    sk = sqrt(<f64>K)
    inv_sk = -1.0 / sk
    sa = 0.0
    for i in range(K):
        row_sum[i] *= inv_sk
        sa += row_sum[i]
    scale = (sa + sk * row_sum[0]) / (sk * (1.0 + sk))
    b0 = -sa / sk
    norm = fabs(b0)
    for i in range(1, K):
        norm += fabs(row_sum[i] - scale)
    ridge = fmax(2.0 * (norm - 2.0 * fabs(b0)) / K, 0.0)
    for i in range(K):
        for j in range(K):
            tab[i * size + j] += ridge
    for i in range(K):
        tab[i * size + K] = 1.0
        tab[K * size + i] = 1.0
        tab[i * size + K + 1] = gp[i]
        tab[(K + 1) * size + i] = gp[i]
    x_sum = 0.0
    for i in range(K):
        x_sum += x[i]
    tab[K * size + K] = 0.0
    tab[(K + 1) * size + K + 1] = 0.0
    tab[K * size + K + 1] = 1.0 - x_sum
    tab[(K + 1) * size + K] = 1.0 - x_sum


### Assemble one box-constrained P tableau from packed curvature
cdef inline void _boxTableauPacked(
        f64* tab, const f64* hp, const f64* gp, int K
    ) noexcept nogil:
    cdef:
        int size = K + 1
        int i, j, c = 0
    for i in range(K):
        for j in range(i, K):
            tab[i * size + j] = hp[c]
            tab[j * size + i] = hp[c]
            c += 1
        tab[i * size + K] = gp[i]
        tab[K * size + i] = gp[i]
    tab[K * size + K] = 0.0


### Solve one ancestry-proportion row from packed statistics
cdef void _solvePackedQRow(
        const f64* q, f64* out, const f64* hp, const f64* gp,
        int K, bint gl, f64 radius, f64* qp_buf
    ) noexcept nogil:
    cdef:
        u8[K_MAX] swept
        f64[QP_STACK_DIM * QP_STACK_DIM] tab_buf
        f64[QP_MAX] diag
        f64[QP_MAX] tmp
        f64[K_MAX] dlt
        f64* tab = &tab_buf[0] if qp_buf == NULL else qp_buf
        f64* mat = NULL if qp_buf == NULL else qp_buf + (K + 2) * (K + 2)
        int k
    _simplexTableauPacked(tab, hp, gp, q, K)
    _quadraticProgram(swept, dlt, tab, q, diag, tmp, mat, K, 1)
    for k in range(K):
        out[k] = q[k] + dlt[k]
    _projectQ(out, K, not gl)
    if gl:
        _trustRow(q, out, K, radius)
        _projectQ(out, K, False)


### Solve one ancestral-frequency row from packed statistics
cdef inline void _solvePackedPRow(
        const f64* p, f64* out, const f64* hp, const f64* gp,
        int K, bint gl, f64 radius, f64* qp_buf
    ) noexcept nogil:
    cdef:
        u8[K_MAX] swept
        f64[QP_STACK_DIM * QP_STACK_DIM] tab_buf
        f64[QP_MAX] diag
        f64[QP_MAX] tmp
        f64[K_MAX] dlt
        f64* tab = &tab_buf[0] if qp_buf == NULL else qp_buf
        f64* mat = NULL if qp_buf == NULL else qp_buf + (K + 2) * (K + 2)
        int k
    _boxTableauPacked(tab, hp, gp, K)
    _quadraticProgram(swept, dlt, tab, p, diag, tmp, mat, K, 0)
    for k in range(K):
        out[k] = clampP(p[k] + dlt[k])
    if gl:
        _trustRow(p, out, K, radius)
        for k in range(K):
            out[k] = clampP(out[k])


### Preserve the native team when a shared OpenMP BLAS setter changes it
def _blasSetter(fn):
    # Preserve the outer OpenMP team around serial BLAS limits
    def setThreads(n):
        nt = omp.omp_get_max_threads()
        try:
            return fn(n)
        finally:
            omp.omp_set_num_threads(nt)
    return setThreads


### Balance sample tiles across worker waves
cdef inline int _sampleTile(Py_ssize_t N, int nt) noexcept nogil:
    cdef Py_ssize_t n = nt
    if nt > 1:
        n *= max(1, (N + 64 * nt - 1) // (64 * nt))
    return min(64, max(8, ((N + n - 1) // n + 7) // 8 * 8))


### Bind portable BLAS once for SQP and EM
cdef void _bindBlas() except *:
    global _blas_pool
    if _blas_pool is None:
        import ctypes
        from threadpoolctl import ThreadpoolController

        bindBlas(&_blas)
        _blas_pool = ThreadpoolController()

        # Limit inner BLAS while retaining a shared OpenMP outer team
        for p in _blas_pool.lib_controllers:
            if p.internal_api == "flexiblas":
                p.set_num_threads = _blasSetter(p.set_num_threads)
            elif p.internal_api == "openblas" and p.threading_layer == "openmp":
                fn = getattr(p.dynlib, "omp_get_max_threads", None)
                if (fn is not None and ctypes.cast(fn, ctypes.c_void_p).value
                        == <uintptr_t>omp.omp_get_max_threads):
                    p.set_num_threads = _blasSetter(p.set_num_threads)


### Share the serial BLAS controller with initialization kernels
def blasPool():
    _bindBlas()
    return _blas_pool


### Bind SciPy BLAS lazily and bound the tile scratch across workers
def blasWorkspace(
        int K, int M, int N, bint fixed=False,
        Py_ssize_t limit=64 << 20, bint score=False
    ):
    import numpy as np

    if not 1 <= K <= K_MAX or N <= 0 or M < 0:
        raise ValueError("Invalid BLAS workspace dimensions")
    cdef:
        int kp = K * (K + 1) // 2
        int nt = max(1, omp.omp_get_max_threads())
        int ti = _sampleTile(N, nt)
        int tiles = max((<Py_ssize_t>N + ti - 1) // ti, (<Py_ssize_t>M + 63) // 64)
        Py_ssize_t width = (
            2 * 64 * 64 + 64 * kp + 64 * (kp + K) + 64 * K + max(0, 64 * K - 4096)
        )
    if not fixed:
        width = max(width, 2 * 64 * 128 + 128 * kp + 64 * (kp + K) + 64 * K)
    if score and fixed:
        width += max(
            3 * 64,
            64 * 64 + max(0, (64 * K - 2 * max(0, 64 * K - 4096) + 1) // 2),
        )
    if limit < width * 8:
        raise ValueError("BLAS workspace limit cannot hold one tile")
    nt = min(nt, max(1, tiles), limit // (width * 8))
    _bindBlas()
    return _blas_pool, np.empty((nt, width))


### Convert one frequency tile to score and signed curvature
cdef inline void _tileValues(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        f64* t, f64* w, int j0, int i0, int jm, int ni,
        bint gl, Py_ssize_t m0, Py_ssize_t n0,
        Py_ssize_t samples, Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const uintptr_t[::1] rows=None, const i32* q_idx=NULL
    ) noexcept nogil:
    cdef:
        int j
        u8[Q_IDX_PBUF_BYTES] pbuf
    if gl:
        for j in range(jm):
            fm_sqp_gl_values(&L[j0 + j, n0 + i0, 0], ni, t + j * ni, w + j * ni)
    elif q_idx != NULL:
        for j in range(jm):
            fm_pack_indexed_codes(packedRow(G, rows, j0 + j), q_idx, ni, pbuf)
            fm_sqp_values(pbuf, 0, ni, t + j * ni, w + j * ni)
    else:
        for j in range(jm):
            fm_sqp_values(
                packedRow(G, rows, j0 + j), n0 + i0, ni, t + j * ni, w + j * ni
            )
    if fold >= 0 and folds > 0:
        for j in range(jm):
            fm_fold_mask_pair_f64(
                t + j * ni, w + j * ni, ni, <uint64_t>(m0 + j0 + j), <uint64_t>(n0 + i0),
                <uint64_t>samples, <uint64_t>fold, <uint64_t>folds, seed
            )


### Reuse the score kernel on selected rows and weight Q statistics
cdef inline void _tileValuesWeighted(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        f64* t, f64* w, int j0, int i0, int jm, int ni,
        bint gl, Py_ssize_t n0, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const u32* markers, const u32* weights, bint q_side,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        int j, i, off
        f64 wt
    for j in range(jm):
        off = j * ni
        wt = <f64>weights[j0 + j]
        if wt == 0.0:
            for i in range(ni):
                t[off + i] = w[off + i] = 0.0
            continue
        _tileValues(
            G, L, t + off, w + off, markers[j0 + j], i0, 1, ni,
            gl, 0, n0, samples, fold, folds, seed, rows
        )
        if q_side:
            for i in range(ni):
                t[off + i] *= wt
                w[off + i] *= wt


### Evaluate one scalar called-genotype span on boundary or non-finite frequencies
cdef inline f64 _packedLikelihoodRow(
        const u8* row, const f64* h, Py_ssize_t start, int n, const u8* mask
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        int off = 0, k, step, n_nan = 0, n_ninf = 0, n_pinf = 0
        Py_ssize_t s = start
        f64 res = 0.0
    while off < n:
        byte = row[s >> 2] >> ((s & 3) << 1)
        step = min(4 - <int>(s & 3), n - off)
        for k in range(step):
            geno = recode[byte & 3]
            if geno != 9 and (mask == NULL or mask[off + k] == 0):
                res += fm_packed_term(h[off + k], geno, &n_nan, &n_ninf, &n_pinf)
            byte >>= 2
        off += step
        s += step
    if n_nan or n_ninf or n_pinf:
        return fm_nonfinite_value(n_nan, n_ninf, n_pinf)
    return res


### Score a called-genotype tile while forming its Q statistics
cdef inline f64 _tileValuesScored(
        const u8[:, ::1] G, f64* t, f64* w, f64* v, f64* logs,
        int j0, int i0, int jm, int ni,
        Py_ssize_t m0, Py_ssize_t n0, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const uintptr_t[::1] rows=None, f32* t32=NULL, f32* w32=NULL
    ) noexcept nogil:
    cdef:
        fm_log_batch batch
        int j, bad
        bint has_fold = fold >= 0 and folds > 0
        Py_ssize_t start = n0 + i0
        const u8* row = NULL
        f64* h_row = v
        f64* f_row = v + ni
        f64* tj_row = NULL
        f64* wj_row = NULL
        f32* t32_row = NULL
        f32* w32_row = NULL
        u8* mask = <u8*>logs
    fm_log_batch_init(&batch)
    for j in range(jm):
        row = packedRow(G, rows, j0 + j)
        tj_row = t + j * ni
        if t32 != NULL:
            t32_row = t32 + j * ni
            w32_row = w32 + j * ni
            bad = fm_sqp_values_scored_f32(row, start, ni, tj_row, t32_row, w32_row, f_row)
            if has_fold:
                fm_fold_mask_scored(
                    mask, f_row, NULL, NULL, ni, <uint64_t>(m0 + j0 + j),
                    <uint64_t>start, <uint64_t>samples, <uint64_t>fold, <uint64_t>folds, seed
                )
                fm_fold_mask_pair_f32(
                    t32_row, w32_row, ni, <uint64_t>(m0 + j0 + j), <uint64_t>start,
                    <uint64_t>samples, <uint64_t>fold, <uint64_t>folds, seed
                )
            h_row = tj_row
        else:
            wj_row = w + j * ni
            h_row = v
            memcpy(h_row, tj_row, <size_t>ni * sizeof(f64))
            bad = fm_sqp_values_scored(row, start, ni, tj_row, wj_row, f_row)
            if has_fold:
                fm_fold_mask_scored(
                    mask, f_row, tj_row, wj_row, ni, <uint64_t>(m0 + j0 + j),
                    <uint64_t>start, <uint64_t>samples, <uint64_t>fold, <uint64_t>folds, seed
                )
        if bad:
            fm_log_batch_add(
                &batch, _packedLikelihoodRow(row, h_row, start, ni, mask if has_fold else NULL)
            )
        else:
            fm_packed_batch_push(
                &batch, row, start, h_row, f_row, ni, mask if has_fold else NULL, 1.0
            )
    return fm_log_batch_finish(&batch)


### Gather one bounded marker tile without reading zero-weight rows
cdef inline const f64* _gatherP(
        const f64[:, ::1] P, f64* p, const u32* markers,
        const u32* weights, int j0, int n, int K, Py_ssize_t m0
    ) noexcept nogil:
    cdef:
        int j, k
        Py_ssize_t row
    if markers == NULL and weights == NULL:
        return &P[j0, 0]
    for j in range(n):
        row = (j0 + j if markers == NULL else markers[j0 + j]) - m0
        if weights != NULL and weights[j0 + j] == 0:
            for k in range(K):
                p[j * K + k] = 0.0
            continue
        for k in range(K):
            p[j * K + k] = P[row, k]
    return p


### Pack unique outer products for the Hessian contraction
cdef inline void _outer(const real* x, real* z, int n, int K) noexcept nogil:
    if real is f32:
        fm_outer32(x, z, n, K)
    else:
        fm_outer64(x, z, n, K)


### Fill optional float32 or float64 factor and outer-product cache rows
cdef inline void _fillCache(
        const f64* src, f32* dst32, f32* prod32, f64* prod64, int rows, int K
    ) noexcept nogil:
    if dst32 != NULL:
        fm_cast_f64_f32(src, dst32, rows * K)
        if prod32 != NULL:
            _outer(dst32, prod32, rows, K)
    elif prod64 != NULL:
        _outer(src, prod64, rows, K)


### Reuse one cached scratch array when capacity and dtype match
cdef object _cacheBuf(object cache, str key, tuple shape, object dtype):
    import numpy as np
    cdef Py_ssize_t total = 1, dim
    for dim in shape:
        total *= dim
    if cache is not None:
        buf = cache.get(key)
        if buf is not None and buf.dtype == dtype and buf.size >= total:
            return buf if buf.shape == shape else buf.ravel()[:total].reshape(shape)
    buf = np.empty(shape, dtype=dtype)
    if cache is not None:
        cache[key] = buf
    return buf


### Allocate optional float32 factor and outer-product caches within the memory budget
cdef tuple _allocCache32(
        Py_ssize_t rows, int K, int kp, Py_ssize_t used, Py_ssize_t limit,
        bint outer=True, object cache=None, str tag="c"
    ):
    import numpy as np
    cdef:
        f32[:, ::1] arr = None
        f32[:, ::1] prod = None
        Py_ssize_t base = 4 * rows * K
        Py_ssize_t both = 4 * rows * (K + kp)
    if outer and used + both <= limit:
        try:
            arr = _cacheBuf(cache, tag + "32", (rows, K), np.float32)
            prod = _cacheBuf(cache, tag + "p32", (rows, kp), np.float32)
        except MemoryError:
            arr = prod = None
        else:
            return arr, prod, used + both
    if used + base <= limit:
        try:
            arr = _cacheBuf(cache, tag + "32", (rows, K), np.float32)
        except MemoryError:
            arr = None
        else:
            return arr, None, used + base
    return None, None, used


### Allocate one optional float64 outer-product cache within the memory budget
cdef tuple _allocProd64(
        Py_ssize_t rows, int kp, Py_ssize_t used, Py_ssize_t limit,
        object cache=None, str tag="p64"
    ):
    import numpy as np
    cdef Py_ssize_t size = 8 * rows * kp
    if used + size <= limit:
        try:
            return _cacheBuf(cache, tag, (rows, kp), np.float64), used + size
        except MemoryError:
            pass
    return None, used


### Precompute float64 packed outer products across shards
def prepareProd64(const f64[:, ::1] X not None, Py_ssize_t limit, object out=None):
    cdef:
        Py_ssize_t rows = X.shape[0], k_dim = X.shape[1], i, b
        int K, kp, jm
        f64[:, ::1] prod = None
    if rows == 0 or not 1 <= k_dim <= K_MAX or limit <= 0:
        return None
    K = <int>k_dim
    kp = K * (K + 1) // 2
    if out is not None and out.shape == (rows, kp) and 8 * rows * kp <= limit:
        prod = out
    if prod is None:
        prod, _ = _allocProd64(rows, kp, 0, limit)
        if prod is None:
            return None
    with nogil:
        for i in prange((rows + 63) // 64, schedule="static"):
            b = i * 64
            jm = <int>min(<Py_ssize_t>64, rows - b)
            _fillCache(&X[b, 0], NULL, NULL, &prod[b, 0], jm, K)
    return prod


### Precompute float32 factors and optional packed outer products across shards
def prepareCache32(
        const f64[:, ::1] X not None, Py_ssize_t limit, bint outer=True, object out=None
    ):
    cdef:
        Py_ssize_t rows = X.shape[0], k_dim = X.shape[1], i, b
        int K, kp, jm
        f32[:, ::1] arr = None
        f32[:, ::1] prod = None
    if rows == 0 or not 1 <= k_dim <= K_MAX or limit <= 0:
        return None, None
    K = <int>k_dim
    kp = K * (K + 1) // 2
    if out is not None and len(out) == 2:
        a_in, p_in = out
        if a_in is not None and a_in.shape == (rows, K) and 4 * rows * K <= limit:
            if not outer or 4 * rows * (K + kp) > limit:
                arr = a_in
            elif p_in is not None and p_in.shape == (rows, kp):
                arr = a_in
                prod = p_in
    if arr is None:
        arr, prod, _ = _allocCache32(rows, K, kp, 0, limit, outer)
        if arr is None:
            return None, None
    with nogil:
        for i in prange((rows + 63) // 64, schedule="static"):
            b = i * 64
            jm = <int>min(<Py_ssize_t>64, rows - b)
            _fillCache(
                &X[b, 0], &arr[b, 0], &prod[b, 0] if prod is not None else NULL, NULL, jm, K
            )
    return arr, prod


### Accumulate float64 gradient and packed Hessian contractions for one tile
cdef inline void _contractTile(
        char ta, int m, int n, int K, int kp,
        const f64* t, const f64* w, int ldt,
        const f64* x, const f64* z_in, f64* z_buf,
        f64* gp, f64* hp
    ) noexcept nogil:
    cdef const f64* zz = z_in
    if zz == NULL:
        _outer(x, z_buf, n, K)
        zz = z_buf
    blasGemm[f64](&_blas, ta, b'N', m, K, n, t, ldt, x, K, 1.0, gp, K)
    blasGemm[f64](&_blas, ta, b'N', m, kp, n, w, ldt, zz, kp, 1.0, hp, kp)


### Form tile statistics with float32 contractions and float64 sums
cdef inline void _mixedTile(
        const u8[:, ::1] G, const f32[:, :, ::1] L, const uintptr_t[::1] rows,
        const f64* p, const f64* q, const f32* p_in, const f32* q_in,
        const f32* z_in, f64* gp, f64* hp, f32* t, f32* w, f32* tail,
        bint gl, bint score, bint q_side,
        Py_ssize_t m0, Py_ssize_t start, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        int j0, int jm, int ni, int K, int kp, const i32* q_idx=NULL
    ) noexcept nogil:
    cdef:
        int i, m = ni if q_side else jm, n = jm if q_side else ni
        char ta = 'T' if q_side else 'N'
        f32* cur = tail
        const f32* p32 = p_in
        const f32* q32 = q_in
        const f32* z = z_in
        const f32* x
        f32* tmp
        f32* r
        u8[Q_IDX_PBUF_BYTES] pbuf
    if p32 == NULL:
        tmp = cur
        cur += jm * K
        fm_cast_f64_f32(p, tmp, jm * K)
        p32 = tmp
    if not score and q32 == NULL:
        tmp = cur
        cur += ni * K
        fm_cast_f64_f32(q, tmp, ni * K)
        q32 = tmp
    if not score:
        blasGemm[f32](&_blas, b'N', b'T', jm, ni, K, p32, K, q32, K, 0.0, t, ni)
        if gl:
            for i in range(jm):
                fm_sqp_gl_values32(
                    &L[j0 + i, start, 0], ni, t + i * ni, w + i * ni,
                    p + i * K, q, K
                )
        elif q_idx != NULL:
            for i in range(jm):
                fm_pack_indexed_codes(packedRow(G, rows, j0 + i), q_idx, ni, pbuf)
                fm_sqp_values32(pbuf, 0, ni, t + i * ni, w + i * ni)
        else:
            for i in range(jm):
                fm_sqp_values32(packedRow(G, rows, j0 + i), start, ni, t + i * ni, w + i * ni)
        if fold >= 0 and folds > 0:
            for i in range(jm):
                fm_fold_mask_pair_f32(
                    t + i * ni, w + i * ni, ni, <uint64_t>(m0 + j0 + i), <uint64_t>start,
                    <uint64_t>samples, <uint64_t>fold, <uint64_t>folds, seed
                )
    x = p32 if q_side else q32
    if z == NULL:
        tmp = cur
        cur += n * kp
        _outer(x, tmp, n, K)
        z = tmp
    r = cur
    blasGemm[f32](&_blas, ta, b'N', m, K, n, t, ni, x, K, 0.0, r, K)
    fm_add_f32_f64(gp, r, m * K)
    blasGemm[f32](&_blas, ta, b'N', m, kp, n, w, ni, z, kp, 0.0, r, kp)
    fm_add_f32_f64(hp, r, m * kp)


### Reduce partial score tiles while preserving non-finite semantics
cdef inline f64 _sumScoreParts(const f64[::1] parts, int count) noexcept nogil:
    cdef:
        int blk, tag, nf = 0
        f64 total = 0.0
    for blk in range(count):
        tag = fm_nonfinite_tag(parts[blk])
        if tag:
            nf |= tag
        else:
            total += parts[blk]
    if nf:
        return fm_nonfinite_mask(nf)
    return total


### Accumulate one mixed or float64 tile into gradient and Hessian buffers
cdef inline f64 _accumulateTile(
        const u8[:, ::1] G, const f32[:, :, ::1] L, const uintptr_t[::1] rows,
        const f64* p, const f64* q, const f32* p32, const f32* q32, const f32* z32,
        const f64* z64, f64* gp, f64* hp, f64* t, f64* w, f64* z, f64* v, f64* logs,
        f32* t32, f32* w32, f32* tail, bint gl, bint mixed, bint score, bint q_side,
        int j0, int i0, int jm, int ni, int K, int kp,
        Py_ssize_t m0, Py_ssize_t n0, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const u32* ms, const u32* ws, bint check_nf=True, const i32* q_idx=NULL
    ) noexcept nogil:
    cdef f64 ll = 0.0
    if not mixed or score:
        blasGemm[f64](&_blas, b'N', b'T', jm, ni, K, p, K, q, K, 0.0, t, ni)
    if score:
        if check_nf:
            fm_fix_h_nonfinite(p, q, t, jm, ni, K)
        ll = _tileValuesScored(
            G, t, w, v, logs, j0, i0, jm, ni, m0, n0, samples, fold, folds, seed,
            rows, t32 if mixed else NULL, w32 if mixed else NULL
        )
    if mixed:
        _mixedTile(
            G, L, rows, p, q, p32, q32, z32, gp, hp, t32, w32, tail,
            gl, score, q_side, m0, n0 + i0, samples, fold, folds, seed, j0, jm, ni, K, kp,
            q_idx
        )
        return ll
    if not score:
        if ms == NULL:
            _tileValues(
                G, L, t, w, j0, i0, jm, ni, gl, m0, n0, samples, fold, folds, seed, rows, q_idx
            )
        else:
            _tileValuesWeighted(
                G, L, t, w, j0, i0, jm, ni, gl, n0, samples, fold, folds, seed,
                ms, ws, q_side, rows
            )
    if q_side:
        _contractTile(b'T', ni, jm, K, kp, t, w, ni, p, z64, z, gp, hp)
    else:
        _contractTile(b'N', jm, ni, K, kp, t, w, ni, q, z64, z, gp, hp)
    return ll


### Accumulate tiled BLAS statistics and use the existing bounded QP solver
def updateBlas(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        const f64[:, ::1] P, const f64[:, ::1] Q, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad, const f64[:, ::1] basis,
        f64[:, ::1] work, bint q_side, bint gl,
        Py_ssize_t samples, Py_ssize_t n0=0, Py_ssize_t m0=0,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0, f64 radius=0.02,
        const u32[::1] markers=None, const u32[::1] weights=None, bint score=False,
        const uintptr_t[::1] rows=None, bint split=True, Py_ssize_t ahead=0,
        Py_ssize_t limit=64 << 20, bint mixed=False,
        const f32[:, ::1] p32=None, const f32[:, ::1] pprod32=None,
        const f32[:, ::1] q32=None, const f32[:, ::1] qprod32=None,
        const f64[:, ::1] pprod64=None, const f64[:, ::1] qprod64=None,
        object cache=None, const i32[::1] q_idx=None
    ):
    cdef:
        int M = 0, N = 0, K = 0, kp = 0
        int tj = 64, ti = 128
        int nt = 0
        int tiles, owner, source, nr, pre, pre_q, pre_p, mode = 0
        int ns = 1, nb, nm = 0, bi, nw, want, sp = 0, ja, batch = 1, pbatch = 1, producers
        Py_ssize_t width, size = 0, used = 0, pad = 0, need = 0, avail = 0, free_dbl = 0
        Py_ssize_t window = 0, cap = 0, nxt = 0, i1 = 0, qp_stride = 0
        Py_ssize_t panel_rows = 0, p_rows = 0
        size_t row_bytes = 0, pre_lo = 0, pre_hi = 0
        const u8* raw_ptr = NULL
        const uintptr_t* row_ptr = NULL
        const i32* q_idx_ptr = NULL
        bint wide = False, hint = False, q_bad = False, p_bad = False, tile_nf = False
        f32[:, ::1] single = None
        f32[:, ::1] p32_arr = None
        f32[:, ::1] q32_arr = None
        f32[:, ::1] prod32 = None
        const f32* p32_ptr = NULL
        const f32* q32_ptr = NULL
        const f32* z32_ptr = NULL
        const f64* z64_ptr = NULL
        f32* t32 = NULL
        f32* w32 = NULL
        f32* tail = NULL
        f32* p_blk = NULL
        f64[:, ::1] scratch = None
        f64[:, :, ::1] hh = None
        f64[:, :, ::1] gg = None
        f64[::1] qp_arr = None
        f64* t = NULL
        f64* w = NULL
        f64* z = NULL
        f64* hp = NULL
        f64* gp = NULL
        f64* pb = NULL
        f64* v = NULL
        f64* logs = NULL
        f64* qp_all = NULL
        f64* qp_thr = NULL
        f64[::1] parts = None
        f64[:, ::1] prod = None
        f64 ll, val
        const f64* p = NULL
        const u32* ms = NULL
        const u32* ws = NULL
        Py_ssize_t pos
        bint ordered = True
        int blk, beg, end, j0, i0, jm, ni, idx, row, k, l, c, count, jb, ib
        int tag, b_nf
    if score and (gl or not q_side or markers is not None or weights is not None):
        raise ValueError("Scored updates require unweighted genotype Q statistics")
    if mixed and (markers is not None or weights is not None):
        raise ValueError("Mixed statistics require unweighted inputs")
    if _blas.d32 == NULL and _blas.d64 == NULL:
        raise RuntimeError("Create the BLAS workspace before updating statistics")
    if (gl and L is None) or (not gl and G is None and rows is None):
        raise ValueError("Missing genotype input")
    if P is None or Q is None or out is None or work is None:
        raise ValueError("Invalid BLAS workspace")
    p_rows = P.shape[0]
    M = <int>p_rows
    N = Q.shape[0]
    if not 1 <= Q.shape[1] <= K_MAX:
        raise ValueError("Invalid BLAS workspace")
    K = <int>Q.shape[1]
    kp = K * (K + 1) // 2
    nt = min(work.shape[0], omp.omp_get_max_threads())
    if (
        nt < 1 or samples < 0 or P.shape[1] != K
        or out.shape[0] != (N if q_side else p_rows) or out.shape[1] != K
        or (grad is not None and (grad.shape[0] != out.shape[0] or grad.shape[1] != K))
        or (
            hess is not None
            and (hess.shape[0] != out.shape[0] or hess.shape[1] != K or hess.shape[2] != K)
        )
    ):
        raise ValueError("Invalid BLAS workspace")
    panel_rows = L.shape[0] if gl else packedCount(G, rows)
    if gl:
        if L.shape[2] != 3 or L.shape[1] < samples:
            raise ValueError("Invalid likelihood panel dimensions")
    elif rows is None and G.shape[1] < (samples + 3) // 4:
        raise ValueError("Packed genotype row width is too small")
    if (markers is None) != (weights is None):
        raise ValueError("Marker indices and weights must be paired")
    if markers is not None:
        if m0 < 0:
            raise ValueError("Weighted marker offset must be non-negative")
        if markers.shape[0] != weights.shape[0] or markers.shape[0] > p_rows:
            raise ValueError("Marker indices and weights must have matching lengths")
        for pos in range(markers.shape[0]):
            if (
                <Py_ssize_t>markers[pos] < m0
                or <Py_ssize_t>markers[pos] - m0 >= p_rows
                or <Py_ssize_t>markers[pos] >= panel_rows
            ):
                raise ValueError("Weighted marker index is outside the P shard")
            if pos and markers[pos] <= markers[pos - 1]:
                ordered = False
        if not ordered and len(set(markers)) != markers.shape[0]:
            raise ValueError("Weighted marker indices must be unique")
        M = markers.shape[0]
        if M == 0:
            return 0.0 if score else None
        ms, ws = &markers[0], &weights[0]
    elif panel_rows < M:
        raise ValueError("Genotype panel is smaller than P")
    if q_idx is not None:
        if not q_side or gl or score or fold >= 0 or markers is not None or q_idx.shape[0] != N:
            raise ValueError("Indexed Q updates require unmasked unweighted called genotypes")
        for pos in range(N):
            if q_idx[pos] < 0 or q_idx[pos] >= samples:
                raise ValueError("Sample index is outside the genotype panel")
        if N > 0:
            q_idx_ptr = &q_idx[0]
        ahead = 0
    elif n0 < 0 or n0 + N > samples:
        raise ValueError("Sample slice is outside the genotype panel")
    if q_side:
        ti = _sampleTile(N, nt)

    # Wider Q tiles retain enough tasks through bounded marker splits
    if (
        split and q_side and ms == NULL and nt > 1 and _blas.parallel
        and M >= 64 and N > 0 and (N >= 64 or M >= 4096)
    ):
        want = max(1, (2 * nt + (31 if nt >= 64 else 7)) // (32 if nt >= 64 else 8))
        bi = min(
            N,
            max(64, <int>min(<Py_ssize_t>Q_IDX_TILE_MAX, ((<Py_ssize_t>N // want + 7) // 8) * 8)),
        )
        nb, nm = (<Py_ssize_t>N + bi - 1) // bi, (<Py_ssize_t>M + 63) // 64
        ns = max(1, min(32 if nt >= 64 else 8, nm, (2 * nt + nb - 1) // nb))
        nw = 2 * 64 * bi + 64 * kp
        if score:
            nw += 3 * bi
            if mixed:
                pad = max(
                    0,
                    (64 * K + (64 + bi) * kp - 2 * (nw - 2 * 64 * bi) + 1) // 2,
                )
                nw += pad
        elif mixed:
            pad = max(0, ((64 + bi) * (K + kp) - 2 * 64 * bi - 2 * 64 * kp + 1) // 2)
            nw += pad
        size = (<Py_ssize_t>work.shape[0] * work.shape[1] + min(nt, nb * ns) * <Py_ssize_t>nw
                + ns * <Py_ssize_t>N * (kp + K) + nb * ns) * 8
        if size <= min(limit, 256 << 20 if nt >= 64 else 64 << 20):
            import numpy as np
            try:
                scratch = _cacheBuf(cache, "w_work", (min(nt, nb * ns), nw), np.float64)
                hh = _cacheBuf(cache, "w_hh", (ns, N, kp), np.float64)
                gg = _cacheBuf(cache, "w_gg", (ns, N, K), np.float64)
            except MemoryError:
                scratch, hh, gg = None, None, None
                if cache is not None:
                    for key in ("w_work", "w_hh", "w_gg"):
                        cache.pop(key, None)
            else:
                work = scratch
                nt = work.shape[0]
                ti = bi
                wide = True
        if not wide:
            ns = 1
            pad = 0
    owner = ti if q_side else tj
    source = tj if q_side else ti
    tiles = ((<Py_ssize_t>N if q_side else <Py_ssize_t>M) + owner - 1) // owner * ns
    if tiles == 0:
        return 0.0 if score else None
    nt = min(nt, tiles) if _blas.parallel else 1
    width = 2 * tj * ti + source * kp + pad
    if not wide:
        width += owner * (kp + K) + tj * K
    if score:
        width += 3 * ti
        import numpy as np
        parts = _cacheBuf(cache, "parts", (tiles,), np.float64)
    if work.shape[1] < width:
        raise ValueError("BLAS workspace is smaller than one tile")
    if not wide:
        free_dbl = <Py_ssize_t>work.shape[1] - owner * (kp + K) - tj * K

    used = size if wide else 8 * <Py_ssize_t>work.shape[0] * work.shape[1]
    if mixed:
        avail = <Py_ssize_t>work.shape[1] if wide else free_dbl
        if score:
            need = <Py_ssize_t>tj * K + <Py_ssize_t>(tj + ti) * kp
            avail = 2 * (avail - 2 * <Py_ssize_t>tj * ti)
        else:
            need = <Py_ssize_t>(tj + ti) * (K + kp)
            avail = 2 * (avail - <Py_ssize_t>tj * ti)
        if need > avail:
            width = need if score else 2 * <Py_ssize_t>tj * ti + need
            if used + 4 * <Py_ssize_t>nt * width <= limit:
                import numpy as np
                try:
                    single = _cacheBuf(cache, "single", (nt, width), np.float32)
                except MemoryError:
                    pass
                else:
                    used += 4 * <Py_ssize_t>nt * width
            mixed = single is not None
    if mixed:
        if q_side:
            if not score:
                if q32 is not None and q32.shape[0] == N and q32.shape[1] == K:
                    q32_ptr = &q32[0, 0]
                else:
                    q32_arr, _, used = _allocCache32(N, K, kp, used, limit, False, cache, "uq")
            if p32 is not None and p32.shape[0] == M and p32.shape[1] == K:
                p32_ptr = &p32[0, 0]
                if pprod32 is not None and pprod32.shape[0] == M and pprod32.shape[1] == kp:
                    z32_ptr = &pprod32[0, 0]
            elif tiles > 1:
                p32_arr, prod32, used = _allocCache32(M, K, kp, used, limit, True, cache, "up")
        else:
            if q32 is not None and q32.shape[0] == N and q32.shape[1] == K:
                q32_ptr = &q32[0, 0]
                if qprod32 is not None and qprod32.shape[0] == N and qprod32.shape[1] == kp:
                    z32_ptr = &qprod32[0, 0]
            elif tiles > 1:
                q32_arr, prod32, used = _allocCache32(N, K, kp, used, limit, True, cache, "uq")
        if p32_arr is not None:
            p32_ptr = &p32_arr[0, 0]
        if q32_arr is not None:
            q32_ptr = &q32_arr[0, 0]
        if prod32 is not None:
            z32_ptr = &prod32[0, 0]

    # Cache reused products within the worker memory budget
    nr = M if q_side else N
    if not mixed and tiles > 1:
        if (q_side and ms == NULL and pprod64 is not None
                and pprod64.shape[0] == nr and pprod64.shape[1] == kp):
            z64_ptr = &pprod64[0, 0]
        elif (not q_side and qprod64 is not None
                and qprod64.shape[0] == nr and qprod64.shape[1] == kp):
            z64_ptr = &qprod64[0, 0]
        elif not q_side or K >= 16:
            prod, used = _allocProd64(nr, kp, used, limit, cache, "up64" if q_side else "uq64")
            if prod is not None:
                z64_ptr = &prod[0, 0]
    if q_side and ahead > 0 and ms == NULL and _page:
        # One producer prepares at least one full OS page per worker wave
        batch = max(1, nt // ns)
        pbatch = max(batch, ((4 * _page if not gl else max(1, _page // 12)) + owner - 1) // owner)
        producers = ns * (((<Py_ssize_t>N + owner - 1) // owner + pbatch - 1) // pbatch)
        cap = min(ahead, max(_page, ahead // (2 * producers))) if ahead >= _page else 0
        size = min(N, pbatch * owner)
        size = 12 * size if gl else (size + 3) // 4
        window = max(64, (cap // (size + 2 * _page) // 64) * 64) if cap >= _page else 0
        if window > 0 and M > 0:
            raw_ptr = <const u8*>&L[0, 0, 0] if gl else (&G[0, 0] if rows is None else NULL)
            row_ptr = <const uintptr_t*>NULL if gl or rows is None else &rows[0]
            row_bytes = (
                12 * <size_t>L.shape[1]
                if gl
                else (<size_t>G.shape[1] if rows is None else <size_t>((samples + 3) // 4))
            )
    if K > QP_STACK_K:
        qp_stride = ((<Py_ssize_t>(K + 2) * (K + 2) + <Py_ssize_t>K * K) + 15) & ~15
        if cache is not None:
            import numpy as np
            qp_arr = _cacheBuf(cache, "qp", (<Py_ssize_t>nt * qp_stride,), np.float64)
            qp_all = &qp_arr[0]
        else:
            qp_all = <f64*>malloc(<size_t>nt * <size_t>qp_stride * sizeof(f64))
            if qp_all is NULL:
                raise MemoryError("Unable to allocate quadratic program scratch")
    if score and M > 0:
        with nogil:
            q_bad = fm_any_nonfinite_mt(&Q[0, 0], <size_t>N * <size_t>K, nt) != 0
            if not q_bad and tiles > 1:
                p_bad = fm_any_nonfinite_mt(&P[0, 0], <size_t>M * <size_t>K, nt) != 0
    try:
        with nogil, parallel(num_threads=nt):
            mode = fm_blas_serial()
            if prod is not None:
                for pre in prange((<Py_ssize_t>nr + 63) // 64, schedule="static"):
                    j0 = pre * 64
                    jm = min(64, nr - j0)
                    if q_side and ms != NULL:
                        for idx in range(jm):
                            if ws[j0 + idx] == 0:
                                for c in range(kp):
                                    prod[j0 + idx, c] = 0.0
                            else:
                                _outer(&P[ms[j0 + idx] - m0, 0], &prod[j0 + idx, 0], 1, K)
                    else:
                        _fillCache(
                            &P[j0, 0] if q_side else &Q[j0, 0], NULL, NULL, &prod[j0, 0], jm, K
                        )
            if q32_arr is not None:
                for pre_q in prange((<Py_ssize_t>N + 63) // 64, schedule="static"):
                    i0 = pre_q * 64
                    ni = min(64, N - i0)
                    _fillCache(
                        &Q[i0, 0], &q32_arr[i0, 0],
                        &prod32[i0, 0] if prod32 is not None and not q_side else NULL, NULL, ni, K
                    )
            if p32_arr is not None:
                for pre_p in prange((<Py_ssize_t>M + 63) // 64, schedule="static"):
                    j0 = pre_p * 64
                    jm = min(64, M - j0)
                    _fillCache(
                        &P[j0, 0], &p32_arr[j0, 0],
                        &prod32[j0, 0] if prod32 is not None and q_side else NULL, NULL, jm, K
                    )
            if prod is not None or q32_arr is not None or p32_arr is not None:
                # prange has no implicit barrier inside a parallel region
                fm_barrier()
            t = &work[omp.omp_get_thread_num(), 0]
            qp_thr = NULL if qp_all == NULL else &qp_all[omp.omp_get_thread_num() * qp_stride]
            w = t + tj * ti
            z = w + tj * ti
            if not wide:
                pb = t + free_dbl + owner * (kp + K)
            if score:
                v = z + source * kp
                logs = v + 2 * ti
            if mixed:
                if score:
                    t32 = <f32*>w
                    w32 = t32 + tj * ti
                    tail = &single[omp.omp_get_thread_num(), 0] if single is not None else <f32*>z
                elif single is not None:
                    t32 = &single[omp.omp_get_thread_num(), 0]
                    w32 = t32 + tj * ti
                    tail = w32 + tj * ti
                else:
                    t32 = <f32*>t
                    w32 = t32 + tj * ti
                    tail = <f32*>w
            for blk in prange(tiles, schedule="dynamic", chunksize=1):
                ll = 0.0
                b_nf = 0
                beg = (blk // ns) * owner
                end = beg + min(owner, (N if q_side else M) - beg)
                count = end - beg
                if wide:
                    sp = blk % ns
                    hp = &hh[sp, beg, 0]
                    gp = &gg[sp, beg, 0]
                else:
                    hp = t + free_dbl
                    gp = hp + owner * kp
                for idx in range(count * kp):
                    hp[idx] = 0.0
                for idx in range(count * K):
                    gp[idx] = 0.0
                if q_side:
                    i0 = beg
                    ni = count
                    ja = <int>((<Py_ssize_t>nm * sp // ns) * tj) if wide else 0
                    jb = (
                        <int>min(<Py_ssize_t>M, (<Py_ssize_t>nm * (sp + 1) // ns) * tj)
                        if wide
                        else M
                    )
                    hint = window > 0 and (i0 // owner) % pbatch == 0
                    pre_lo = 0
                    pre_hi = 0
                    if hint:
                        i1 = n0 + i0 + min(<Py_ssize_t>N - i0, <Py_ssize_t>pbatch * owner)
                        pre_lo = 12 * <size_t>(n0 + i0) if gl else <size_t>((n0 + i0) // 4)
                        pre_hi = 12 * <size_t>i1 if gl else <size_t>((i1 + 3) // 4)
                        nxt = ja
                        fm_sqp_prefetch(
                            raw_ptr, row_ptr, row_bytes, ja,
                            min(<Py_ssize_t>jb, <Py_ssize_t>ja + window),
                            pre_lo, pre_hi, cap, _page
                        )
                    for ib in range((<Py_ssize_t>jb - ja + 63) // 64):
                        j0 = ja + ib * 64
                        if hint and j0 == nxt:
                            fm_sqp_prefetch(
                                raw_ptr, row_ptr, row_bytes,
                                min(<Py_ssize_t>jb, <Py_ssize_t>j0 + window),
                                min(<Py_ssize_t>jb, <Py_ssize_t>j0 + 2 * window),
                                pre_lo, pre_hi, cap, _page
                            )
                            nxt = j0 + window
                        jm = min(tj, jb - j0)
                        p = _gatherP(P, pb, ms, ws, j0, jm, K, m0)
                        tile_nf = score and (
                            q_bad or p_bad
                            or (tiles == 1 and fm_any_nonfinite(p, <size_t>jm * <size_t>K) != 0)
                        )
                        val = _accumulateTile(
                            G, L, rows, p, &Q[i0, 0],
                            p32_ptr + <Py_ssize_t>j0 * K if p32_ptr != NULL else NULL,
                            q32_ptr + <Py_ssize_t>i0 * K if q32_ptr != NULL else NULL,
                            z32_ptr + <Py_ssize_t>j0 * kp if z32_ptr != NULL else NULL,
                            z64_ptr + <Py_ssize_t>j0 * kp if z64_ptr != NULL else NULL,
                            gp, hp, t, w, z, v, logs, t32, w32, tail, gl, mixed, score, True,
                            j0, i0, jm, ni, K, kp, m0, n0, samples, fold, folds, seed, ms, ws,
                            tile_nf, q_idx_ptr + i0 if q_idx_ptr != NULL else NULL
                        )
                        if score:
                            tag = fm_nonfinite_tag(val)
                            if tag:
                                b_nf = b_nf | tag
                            else:
                                ll = ll + val
                else:
                    j0 = beg
                    jm = count
                    p = _gatherP(P, pb, ms, ws, j0, jm, K, m0)
                    if mixed:
                        p_blk = <f32*>pb
                        fm_cast_f64_f32(p, p_blk, jm * K)
                    for ib in range((<Py_ssize_t>N + ti - 1) // ti):
                        i0 = ib * ti
                        ni = min(ti, N - i0)
                        _accumulateTile(
                            G, L, rows, p, &Q[i0, 0], p_blk,
                            q32_ptr + <Py_ssize_t>i0 * K if q32_ptr != NULL else NULL,
                            z32_ptr + <Py_ssize_t>i0 * kp if z32_ptr != NULL else NULL,
                            z64_ptr + <Py_ssize_t>i0 * kp if z64_ptr != NULL else NULL,
                            gp, hp, t, w, z, NULL, NULL, t32, w32, tail, gl, mixed, False, False,
                            j0, i0, jm, ni, K, kp, m0, n0, samples, fold, folds, seed, ms, ws
                        )
                if score:
                    parts[blk] = fm_nonfinite_mask(b_nf) if b_nf else ll
                if wide:
                    continue
                for idx in range(count):
                    row = beg + idx if q_side or ms == NULL else ms[beg + idx] - m0
                    if not q_side and ws != NULL and ws[beg + idx] == 0:
                        for k in range(K):
                            out[row, k] = P[row, k]
                            if grad is not None:
                                grad[row, k] = 0.0
                            if hess is not None:
                                for l in range(K):
                                    hess[row, k, l] = 0.0
                        continue
                    if grad is not None or hess is not None:
                        c = 0
                        for k in range(K):
                            if grad is not None:
                                grad[row, k] = gp[idx * K + k]
                            if hess is not None:
                                for l in range(k, K):
                                    hess[row, k, l] = hp[idx * kp + c]
                                    hess[row, l, k] = hp[idx * kp + c]
                                    c = c + 1
                    if q_side:
                        _solvePackedQRow(
                            &Q[row, 0], &out[row, 0], hp + idx * kp, gp + idx * K,
                            K, gl, radius, qp_thr
                        )
                    else:
                        _solvePackedPRow(
                            &P[row, 0], &out[row, 0], hp + idx * kp, gp + idx * K,
                            K, gl, radius, qp_thr
                        )
            if wide:
                fm_barrier()
                for row in prange(N, schedule="guided", chunksize=16):
                    for k in range(K):
                        val = gg[0, row, k]
                        for sp in range(1, ns):
                            val = val + gg[sp, row, k]
                        gg[0, row, k] = val
                        if grad is not None:
                            grad[row, k] = val
                    c = 0
                    for k in range(K):
                        for l in range(k, K):
                            val = hh[0, row, c]
                            for sp in range(1, ns):
                                val = val + hh[sp, row, c]
                            hh[0, row, c] = val
                            if hess is not None:
                                hess[row, k, l] = hess[row, l, k] = val
                            c = c + 1
                    _solvePackedQRow(
                        &Q[row, 0], &out[row, 0], &hh[0, row, 0], &gg[0, row, 0],
                        K, gl, radius, qp_thr
                    )
            fm_blas_restore(mode)
    finally:
        if qp_arr is None:
            free(qp_all)
    if score:
        return _sumScoreParts(parts, tiles)


### Accumulate sequential marker slabs for paired P1/Q2 or Q-only updates
cdef f64 _updateSlabBlas(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        const f64[:, ::1] P, const f64[:, ::1] Q1,
        f64[:, ::1] P1, f64[:, ::1] Q2,
        f64[:, ::1] hq, f64[:, ::1] gq,
        f64[:, ::1] work, bint gl, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed, f64 radius,
        const uintptr_t[::1] rows, Py_ssize_t limit,
        bint mixed, int slab, bint update_p, bint release=False,
        Py_ssize_t n0=0, object owner=None, object cache=None, bint score=False,
        const f32[:, ::1] p32=None, const f32[:, ::1] pprod32=None,
        const f64[:, ::1] pprod64=None, const i32[::1] q_idx=None
    ) except? -1.0:
    cdef:
        int M = 0, N = 0, stop = 0
        int K = 0, kp = 0
        int tj = 64, ti = 128, ti_q
        int nt = 0
        int nq_p, nq_q, slabs, s = 0, b = 0, e = 0, nxt = 0, nm = 0, mode = 0, cap_rows
        int pre, blk, row, j0, jm, i0, ni, idx, ib, jb, k, c
        int b_nf, tag
        bint q_bad = False, p_bad = False, tile_nf = False
        Py_ssize_t width = 0, panel_rows = 0
        Py_ssize_t used = 0, free_dbl, qp_stride = 0, need, avail
        Py_ssize_t row_bytes, cap_bytes
        f64 ll, val
        const u8* raw_ptr = NULL
        const uintptr_t* row_ptr = NULL
        const i32* q_idx_ptr = NULL
        f32[:, ::1] single = None
        f32[:, ::1] q32_arr = None
        f32[:, ::1] prod32_q = None
        f32[:, ::1] p32_slab = None
        f32[:, ::1] prod32_p = None
        f32[:, ::1] q32_sub = None
        f64[:, ::1] prod_q = None
        f64[:, ::1] prod_p = None
        f64[:, ::1] q_sub = None
        f64[::1] parts = None
        f64[::1] qp_arr = None
        f32* q32_ptr = NULL
        f32* z32_q_ptr = NULL
        f32* p32_p_ptr = NULL
        f32* z32_p_ptr = NULL
        const f32* p32_full = NULL
        const f32* z32_full = NULL
        const f64* z64_full = NULL
        const f64* q_src_ptr = NULL
        const f32* q32_sub_ptr = NULL
        f32* t32 = NULL
        f32* w32 = NULL
        f32* tail = NULL
        f32* p_blk = NULL
        f64* t = NULL
        f64* w = NULL
        f64* z = NULL
        f64* v = NULL
        f64* logs = NULL
        f64* hp = NULL
        f64* gp = NULL
        f64* pb = NULL
        f64* hp_q = NULL
        f64* gp_q = NULL
        f64* qp_all = NULL
        f64* qp_thr = NULL
        const f64* p_src = NULL
    if _blas.d32 == NULL and _blas.d64 == NULL:
        raise RuntimeError("Create the BLAS workspace before updating statistics")
    if (gl and L is None) or (not gl and G is None and rows is None):
        raise ValueError("Missing genotype input")
    if score and (gl or update_p):
        raise ValueError("Scored slab updates require called genotypes and Q updates")
    if P is None or Q1 is None or Q2 is None or hq is None or gq is None or work is None:
        raise ValueError("Invalid paired BLAS workspace")
    M = P.shape[0]
    N = Q1.shape[0]
    stop = Q2.shape[0]
    if not 1 <= Q1.shape[1] <= K_MAX:
        raise ValueError("Invalid paired BLAS workspace")
    K = <int>Q1.shape[1]
    kp = K * (K + 1) // 2
    nt = min(work.shape[0], omp.omp_get_max_threads())
    used = 8 * work.shape[0] * work.shape[1]
    width = 2 * tj * ti + ti * kp + tj * (kp + K) + tj * K
    if (nt < 1 or samples < 0 or P.shape[1] != K
            or stop < 1 or stop > N or Q2.shape[1] != K
            or hq.shape[0] != stop or hq.shape[1] != kp
            or gq.shape[0] != stop or gq.shape[1] != K):
        raise ValueError("Invalid paired BLAS workspace")
    panel_rows = L.shape[0] if gl else packedCount(G, rows)
    if panel_rows < M:
        raise ValueError("Genotype panel is smaller than P")
    if gl:
        if L.shape[2] != 3 or L.shape[1] < samples:
            raise ValueError("Invalid likelihood panel dimensions")
    elif rows is None and G.shape[1] < (samples + 3) // 4:
        raise ValueError("Packed genotype row width is too small")
    if update_p and N > samples:
        raise ValueError("Paired Q matrix exceeds the genotype panel")
    if q_idx is not None:
        if gl or score or fold >= 0 or q_idx.shape[0] != stop:
            raise ValueError("Indexed slab Q updates require unmasked called genotypes")
        for row in range(stop):
            if q_idx[row] < 0 or q_idx[row] >= (N if update_p else samples):
                raise ValueError("Sample index is outside the genotype panel")
        q_idx_ptr = &q_idx[0]
    elif n0 < 0 or n0 + stop > (N if update_p else samples):
        raise ValueError(
            "Paired Q slice is outside Q1" if update_p else "Q slice is outside the genotype panel"
        )
    if update_p:
        if work.shape[1] < width or P1 is None or P1.shape[0] != M or P1.shape[1] != K:
            raise ValueError("Invalid paired BLAS workspace")
    else:
        ti = _sampleTile(stop, nt)
        if K >= 64:
            ti = min(ti, 32)
        width = 2 * tj * ti + tj * kp + max(3 * ti if score else 0, ti * (kp + K) + tj * K)
        if work.shape[1] < width:
            raise ValueError("Invalid paired BLAS workspace")
    row_bytes = 12 * <Py_ssize_t>samples if gl else (<Py_ssize_t>samples + 3) // 4
    cap_bytes = (
        1 << 30 if (nt >= 128 and not release) else (512 << 20 if nt >= 64 else 256 << 20)
    )
    if update_p and slab <= 0 and M > 0 and nt > 1:
        while tj > 16 and (cap_bytes // max(1, row_bytes)) // tj < nt:
            tj //= 2
    ti_q = ti if not update_p else (ti if stop >= ti * nt else _sampleTile(stop, nt))
    if K >= 64:
        ti_q = min(ti_q, 32)
    nq_p = (<Py_ssize_t>N + ti - 1) // ti
    nq_q = (<Py_ssize_t>stop + ti_q - 1) // ti_q
    nt = min(nt, max((<Py_ssize_t>M + tj - 1) // tj, nq_q)) if _blas.parallel else 1
    if M == 0:
        slabs = 0
        slab = 0
    else:
        if slab <= 0:
            cap_rows = max(
                tj, min(max(8192, nt * tj), <int>((cap_bytes // max(1, row_bytes) // tj) * tj))
            )
            slab = <int>(((64 << 20) // max(1, row_bytes) // tj) * tj)
            slab = max(min(nt * tj, cap_rows), min(8192, slab))
        slab = min(M, max(tj, ((<Py_ssize_t>slab + tj - 1) // tj) * tj))
        slabs = 1 + (M - 1) // slab
    if release and slabs > 0 and _page:
        from fastmixture2 import plink

        if rows is not None:
            owner_rows = owner.get("rows") if isinstance(owner, dict) else None
            base_rows = getattr(rows, "base", None)
            same_rows = owner_rows is not None and (
                base_rows is owner_rows or getattr(base_rows, "base", None) is owner_rows
            )
            release = (
                same_rows
                and rows.shape[0] >= M
                and owner.get("shape", (0, 0))[1] == (samples + 3) // 4
                and plink.isReadonlyMapped(owner)
            )
        else:
            target = L.base if gl else G.base
            valid_shape = (
                L.shape[0] >= M and L.shape[1] == samples and L.shape[2] == 3
                if gl
                else G.shape[0] >= M and G.shape[1] == (samples + 3) // 4
            )
            release = target is not None and valid_shape and plink.isReadonlyMapped(target)
    if release and slabs > 0 and _page:
        raw_ptr = <const u8*>&L[0, 0, 0] if gl else (&G[0, 0] if rows is None else NULL)
        row_ptr = <const uintptr_t*>NULL if gl or rows is None else &rows[0]
    free_dbl = (
        <Py_ssize_t>work.shape[1] - tj * (kp + K) - tj * K
        if update_p
        else <Py_ssize_t>work.shape[1]
    )
    if score and slabs > 0:
        import numpy as np
        parts = _cacheBuf(cache, "parts", (nq_q,), np.float64)
    if slabs > 0 and mixed and score:
        need = <Py_ssize_t>tj * K + <Py_ssize_t>(tj + ti_q) * kp
        avail = 2 * (free_dbl - 2 * <Py_ssize_t>tj * ti_q)
        if need > avail:
            if used + 4 * <Py_ssize_t>nt * need <= limit:
                import numpy as np
                try:
                    single = _cacheBuf(cache, "single", (nt, need), np.float32)
                except MemoryError:
                    pass
                else:
                    used += 4 * <Py_ssize_t>nt * need
            mixed = single is not None
    if slabs > 0 and mixed:
        if not update_p and p32 is not None and p32.shape[0] == M and p32.shape[1] == K:
            p32_full = &p32[0, 0]
            if pprod32 is not None and pprod32.shape[0] == M and pprod32.shape[1] == kp:
                z32_full = &pprod32[0, 0]
        if p32_full == NULL:
            p32_slab, prod32_p, used = _allocCache32(slab, K, kp, used, limit, True, cache, "sp")
        if not score:
            q32_arr, prod32_q, used = _allocCache32(
                N if update_p else stop, K, kp, used, limit, update_p, cache, "sq"
            )
        if q32_arr is not None:
            q32_ptr = &q32_arr[0, 0]
        if prod32_q is not None:
            z32_q_ptr = &prod32_q[0, 0]
        if p32_slab is not None:
            p32_p_ptr = &p32_slab[0, 0]
        if prod32_p is not None:
            z32_p_ptr = &prod32_p[0, 0]
    elif slabs > 0:
        if (
            not update_p
            and pprod64 is not None
            and pprod64.shape[0] == M
            and pprod64.shape[1] == kp
        ):
            z64_full = &pprod64[0, 0]
        else:
            prod_p, used = _allocProd64(slab, kp, used, limit, cache, "sp64")
        if update_p:
            prod_q, used = _allocProd64(N, kp, used, limit, cache, "sq64")
    if update_p and q_idx_ptr != NULL:
        import numpy as np
        q_sub = _cacheBuf(cache, "qsub", (stop, K), np.float64)
        q_src_ptr = &q_sub[0, 0]
        if mixed and q32_ptr != NULL:
            q32_sub = _cacheBuf(cache, "qsub32", (stop, K), np.float32)
            q32_sub_ptr = &q32_sub[0, 0]
    elif update_p:
        q_src_ptr = &Q1[n0, 0]
        q32_sub_ptr = q32_ptr + <Py_ssize_t>n0 * K if q32_ptr != NULL else NULL
    else:
        q_src_ptr = &Q1[0, 0]
        q32_sub_ptr = q32_ptr

    if K > QP_STACK_K:
        qp_stride = ((<Py_ssize_t>(K + 2) * (K + 2) + <Py_ssize_t>K * K) + 15) & ~15
        if cache is not None:
            import numpy as np
            qp_arr = _cacheBuf(cache, "qp", (<Py_ssize_t>nt * qp_stride,), np.float64)
            qp_all = &qp_arr[0]
        else:
            qp_all = <f64*>malloc(<size_t>nt * <size_t>qp_stride * sizeof(f64))
            if qp_all is NULL:
                raise MemoryError("Unable to allocate quadratic program scratch")
    if score and slabs > 0:
        with nogil:
            q_bad = fm_any_nonfinite_mt(&Q1[0, 0], <size_t>stop * <size_t>K, nt) != 0
            if not q_bad and nq_q > 1:
                p_bad = fm_any_nonfinite_mt(&P[0, 0], <size_t>M * <size_t>K, nt) != 0
    try:
        with nogil, parallel(num_threads=nt):
            mode = fm_blas_serial()
            for row in prange(stop, schedule="static"):
                for c in range(kp):
                    hq[row, c] = 0.0
                for k in range(K):
                    gq[row, k] = 0.0
            if prod_q is not None or q32_arr is not None:
                for pre in prange(
                        (<Py_ssize_t>(N if update_p else stop) + 63) // 64, schedule="static"
                    ):
                    i0 = pre * 64
                    ni = min(64, (N if update_p else stop) - i0)
                    _fillCache(
                        &Q1[i0, 0],
                        &q32_arr[i0, 0] if q32_arr is not None else NULL,
                        &prod32_q[i0, 0] if prod32_q is not None else NULL,
                        &prod_q[i0, 0] if prod_q is not None else NULL,
                        ni, K
                    )
            if q_sub is not None:
                for row in prange(stop, schedule="static"):
                    idx = q_idx_ptr[row]
                    for k in range(K):
                        q_sub[row, k] = Q1[idx, k]
                        if q32_sub is not None:
                            q32_sub[row, k] = <f32>Q1[idx, k]
            fm_barrier()
            t = &work[omp.omp_get_thread_num(), 0]
            qp_thr = NULL if qp_all == NULL else &qp_all[omp.omp_get_thread_num() * qp_stride]
            w = t + tj * ti
            z = w + tj * ti
            if update_p:
                hp = t + free_dbl
                gp = hp + tj * kp
                pb = gp + tj * K
            if score:
                v = z + tj * kp
                logs = v + 2 * ti_q
            if mixed:
                if score:
                    t32 = <f32*>w
                    w32 = t32 + tj * ti_q
                    tail = &single[omp.omp_get_thread_num(), 0] if single is not None else <f32*>z
                else:
                    t32 = <f32*>t
                    w32 = t32 + tj * ti
                    tail = <f32*>w
                    if update_p:
                        p_blk = <f32*>pb
            for s in range(slabs):
                b = s * slab
                e = b + min(slab, M - b)
                nm = (<Py_ssize_t>e - b + tj - 1) // tj
                if release and _page and s + 1 < slabs and omp.omp_get_thread_num() == 0:
                    nxt = e + min(slab, M - e)
                    fm_sqp_prefetch(
                        raw_ptr, row_ptr, row_bytes, e, nxt, 0, row_bytes,
                        <size_t>(nxt - e) * <size_t>row_bytes, _page
                    )
                if update_p:
                    for blk in prange(nm, schedule="dynamic", chunksize=1):
                        j0 = b + blk * tj
                        jm = min(tj, e - j0)
                        for idx in range(jm * kp):
                            hp[idx] = 0.0
                        for idx in range(jm * K):
                            gp[idx] = 0.0
                        if mixed:
                            fm_cast_f64_f32(&P[j0, 0], p_blk, jm * K)
                        for ib in range(nq_p):
                            i0 = ib * ti
                            ni = min(ti, N - i0)
                            _accumulateTile(
                                G, L, rows, &P[j0, 0], &Q1[i0, 0], p_blk,
                                q32_ptr + <Py_ssize_t>i0 * K if q32_ptr != NULL else NULL,
                                z32_q_ptr + <Py_ssize_t>i0 * kp if z32_q_ptr != NULL else NULL,
                                &prod_q[i0, 0] if prod_q is not None else NULL,
                                gp, hp, t, w, z, NULL, NULL, t32, w32, tail, gl, mixed,
                                False, False, j0, i0, jm, ni, K, kp, 0, 0, samples,
                                fold, folds, seed, NULL, NULL
                            )
                        for idx in range(jm):
                            _solvePackedPRow(
                                &P[j0 + idx, 0], &P1[j0 + idx, 0],
                                hp + idx * kp, gp + idx * K, K, gl, radius, qp_thr
                            )
                        _fillCache(
                            &P1[j0, 0],
                            &p32_slab[j0 - b, 0] if p32_slab is not None else NULL,
                            &prod32_p[j0 - b, 0] if prod32_p is not None else NULL,
                            &prod_p[j0 - b, 0] if prod_p is not None else NULL,
                            jm, K
                        )
                    fm_barrier()
                elif p32_slab is not None or prod_p is not None:
                    for blk in prange(nm, schedule="dynamic", chunksize=4):
                        j0 = b + blk * tj
                        jm = min(tj, e - j0)
                        _fillCache(
                            &P[j0, 0],
                            &p32_slab[j0 - b, 0] if p32_slab is not None else NULL,
                            &prod32_p[j0 - b, 0] if prod32_p is not None else NULL,
                            &prod_p[j0 - b, 0] if prod_p is not None else NULL,
                            jm, K
                        )
                    fm_barrier()
                for blk in prange(nq_q, schedule="static"):
                    ll = 0.0
                    b_nf = 0
                    if score and s > 0:
                        tag = fm_nonfinite_tag(parts[blk])
                        if tag:
                            b_nf = tag
                        else:
                            ll = parts[blk]
                    i0 = blk * ti_q
                    ni = min(ti_q, stop - i0)
                    hp_q = &hq[i0, 0]
                    gp_q = &gq[i0, 0]
                    for jb in range(nm):
                        j0 = b + jb * tj
                        jm = min(tj, e - j0)
                        if update_p:
                            p_src = &P1[j0, 0]
                        else:
                            p_src = &P[j0, 0]
                        tile_nf = score and (
                            q_bad or p_bad
                            or (nq_q == 1 and fm_any_nonfinite(p_src, <size_t>jm * <size_t>K) != 0)
                        )
                        val = _accumulateTile(
                            G, L, rows, p_src, q_src_ptr + <Py_ssize_t>i0 * K,
                            p32_full + <Py_ssize_t>j0 * K if p32_full != NULL else (
                                p32_p_ptr + <Py_ssize_t>(j0 - b) * K if p32_p_ptr != NULL else NULL
                            ),
                            q32_sub_ptr + <Py_ssize_t>i0 * K if q32_sub_ptr != NULL else NULL,
                            z32_full + <Py_ssize_t>j0 * kp if z32_full != NULL else (
                                z32_p_ptr + <Py_ssize_t>(j0 - b) * kp if z32_p_ptr != NULL else NULL
                            ),
                            z64_full + <Py_ssize_t>j0 * kp if z64_full != NULL else (
                                &prod_p[j0 - b, 0] if prod_p is not None else NULL
                            ),
                            gp_q, hp_q, t, w, z, v, logs, t32, w32, tail, gl, mixed, score, True,
                            j0, i0, jm, ni, K, kp, 0, n0, samples, fold, folds, seed, NULL, NULL,
                            tile_nf, q_idx_ptr + i0 if q_idx_ptr != NULL else NULL
                        )
                        if score:
                            tag = fm_nonfinite_tag(val)
                            if tag:
                                b_nf = b_nf | tag
                            else:
                                ll = ll + val
                    if score:
                        parts[blk] = fm_nonfinite_mask(b_nf) if b_nf else ll
                fm_barrier()
                if release and _page and omp.omp_get_thread_num() == 0:
                    fm_sqp_release(raw_ptr, row_ptr, row_bytes, b, e, _page)
            for row in prange(stop, schedule="guided", chunksize=16):
                _solvePackedQRow(
                    q_src_ptr + <Py_ssize_t>row * K, &Q2[row, 0], &hq[row, 0], &gq[row, 0],
                    K, gl, radius, qp_thr
                )
            fm_blas_restore(mode)
    finally:
        if qp_arr is None:
            free(qp_all)
    if score:
        return 0.0 if slabs == 0 else _sumScoreParts(parts, nq_q)
    return 0.0


### Fuse P1 updates and Q2 accumulation over sequential marker slabs
def updatePairBlas(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        const f64[:, ::1] P, const f64[:, ::1] Q1,
        f64[:, ::1] P1, f64[:, ::1] Q2,
        f64[:, ::1] hq, f64[:, ::1] gq, const f64[:, ::1] basis,
        f64[:, ::1] work, bint gl, Py_ssize_t samples,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0, f64 radius=0.02,
        const uintptr_t[::1] rows=None, Py_ssize_t limit=64 << 20,
        bint mixed=False, int slab=0, bint release=False,
        object owner=None, object cache=None,
        Py_ssize_t n0=0, const i32[::1] q_idx=None
    ):
    _updateSlabBlas(
        G, L, P, Q1, P1, Q2, hq, gq, work, gl, samples,
        fold, folds, seed, radius, rows, limit, mixed, slab, True, release,
        n0, owner, cache, False, None, None, None, q_idx
    )


### Update Q across sequential marker slabs without random sample sweeps
def updateSlabQ(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        const f64[:, ::1] P, const f64[:, ::1] Q, f64[:, ::1] Q_out,
        f64[:, ::1] hq, f64[:, ::1] gq, const f64[:, ::1] basis,
        f64[:, ::1] work, bint gl, Py_ssize_t samples,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0, f64 radius=0.02,
        const uintptr_t[::1] rows=None, Py_ssize_t limit=64 << 20,
        bint mixed=False, int slab=0, bint release=False,
        Py_ssize_t n0=0, object owner=None, object cache=None, bint score=False,
        const f32[:, ::1] p32=None, const f32[:, ::1] pprod32=None,
        const f64[:, ::1] pprod64=None, const i32[::1] q_idx=None
    ):
    cdef f64 ll = _updateSlabBlas(
        G, L, P, Q, None, Q_out, hq, gq, work, gl, samples,
        fold, folds, seed, radius, rows, limit, mixed, slab, False, release,
        n0, owner, cache, score, p32, pprod32, pprod64, q_idx
    )
    return ll if score else None


cdef extern from *:
    """
    // Preserve compensated Q sums under fast-math
    static inline double fm_em_qc(const double *q, int k) {
        double sum = 0.0, c = 0.0;
        volatile double y, t, z;
        for (int i = 0; i < k; ++i) {
            y = q[i] - c;
            t = sum + y;
            z = t - sum;
            c = z - y;
            sum = t;
        }
        y = 1.0 - sum;
        return y + c;
    }

    // Avoid cancellation when a frequency is close to one
    #define FM_DEFINE_EM_COMPLEMENT(SFX, ATTR)                                       \
    static inline ATTR void fm_em_complement##SFX(                                   \
            const double *__restrict p, const double *__restrict q,                  \
            const double *__restrict qc, int k, int n,                               \
            const double *__restrict h, double *__restrict u) {                      \
        int near = 0;                                                                \
        FM_OMP_SIMD(omp simd reduction(|:near))                                      \
        for (int i = 0; i < n; ++i) {                                                \
            const double v = 1.0 - h[i];                                             \
            u[i] = v;                                                                \
            near |= (v < 1e-3);                                                      \
        }                                                                            \
        if (near) {                                                                  \
            for (int i = 0; i < n; ++i) {                                            \
                if (u[i] < 1e-3) {                                                   \
                    double v = qc[i];                                                \
                    for (int j = 0; j < k; ++j)                                      \
                        v += (1.0 - p[j]) * q[(ptrdiff_t)i * k + j];                 \
                    u[i] = v;                                                        \
                }                                                                    \
            }                                                                        \
        }                                                                            \
    }
    FM_INSTANTIATE_X86_FMA(FM_DEFINE_EM_COMPLEMENT)
    #undef FM_DEFINE_EM_COMPLEMENT

    static inline void fm_em_complement(
            const double *p, const double *q, const double *qc, int k,
            int n, const double *h, double *u) {
        FM_DISPATCH_X86_FMA_VOID(fm_em_complement, p, q, qc, k, n, h, u);
    }

    static inline void fm_em_lane(
            int code, double *s, double *a, double *b, double *bias,
            double w, double v) {
        const double d = code == 0 ? 2.0 : code == 2 ? 1.0 : 0.0;
        const double c = code == 3 ? 2.0 : code == 2 ? 1.0 : 0.0;
        const double h = s[0], inv = 1.0 / (h * v);
        const double x = (d * v) * inv, y = (c * h) * inv;
        if (a != NULL) {
            a[0] = x;
            b[0] = y;
        }
        s[0] = w * (x - y);
        bias[0] += w * y;
    }

    #if FM_AVX512
    static inline FM_TARGET_AVX512 int fm_em_values_avx512(
            const uint8_t *row, ptrdiff_t start, int n,
            double *s, double *a, double *b, double *bias, double w, const double *u) {
        int i = 0;
        for (; i < n && ((start + i) & 3); ++i)
            fm_em_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                       s + i, a ? a + i : NULL, b ? b + i : NULL, bias + i, w, u[i]);
        const __m512d td = _mm512_setr_pd(2, 0, 1, 0, 2, 0, 1, 0);
        const __m512d tc = _mm512_setr_pd(0, 0, 1, 2, 0, 0, 1, 2);
        const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i mask = _mm256_set1_epi32(3);
        const __m512d wt = _mm512_set1_pd(w), one = _mm512_set1_pd(1.0);
        for (; i + 8 <= n; i += 8) {
            uint16_t raw;
            memcpy(&raw, row + ((start + i) >> 2), sizeof(raw));
            const __m512i code = _mm512_cvtepu32_epi64(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(raw), sh), mask));
            const __m512d d = _mm512_permutexvar_pd(code, td);
            const __m512d c = _mm512_permutexvar_pd(code, tc);
            const __m512d h = _mm512_loadu_pd(s + i);
            const __m512d v = _mm512_loadu_pd(u + i);
            const __m512d inv = _mm512_div_pd(one, _mm512_mul_pd(h, v));
            const __m512d x = _mm512_mul_pd(_mm512_mul_pd(d, v), inv);
            const __m512d y = _mm512_mul_pd(_mm512_mul_pd(c, h), inv);
            if (a != NULL) {
                _mm512_storeu_pd(a + i, x);
                _mm512_storeu_pd(b + i, y);
            }
            _mm512_storeu_pd(s + i, _mm512_mul_pd(wt, _mm512_sub_pd(x, y)));
            _mm512_storeu_pd(
                bias + i, _mm512_add_pd(_mm512_loadu_pd(bias + i), _mm512_mul_pd(wt, y)));
        }
        return i;
    }
    #endif
    #if FM_AVX2
    #define FM_DEFINE_EM_AVX2(SFX, ATTR)                                             \
    static inline ATTR int fm_em_values##SFX(                                        \
            const uint8_t *row, ptrdiff_t start, int n,                              \
            double *s, double *a, double *b, double *bias, double w,                 \
            const double *u) {                                                       \
        int i = 0;                                                                   \
        for (; i < n && ((start + i) & 3); ++i)                                      \
            fm_em_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,       \
                       s + i, a ? a + i : NULL, b ? b + i : NULL,                    \
                       bias + i, w, u[i]);                                           \
        const __m128 td = _mm_setr_ps(2, 0, 1, 0), tc = _mm_setr_ps(0, 0, 1, 2);     \
        const __m128i sh = _mm_setr_epi32(0, 2, 4, 6), mask = _mm_set1_epi32(3);     \
        const __m256d wt = _mm256_set1_pd(w), one = _mm256_set1_pd(1.0);             \
        for (; i + 4 <= n; i += 4) {                                                 \
            const __m128i code = _mm_and_si128(                                      \
                _mm_srlv_epi32(_mm_set1_epi32(row[(start + i) >> 2]), sh), mask);    \
            const __m256d d = _mm256_cvtps_pd(_mm_permutevar_ps(td, code));          \
            const __m256d c = _mm256_cvtps_pd(_mm_permutevar_ps(tc, code));          \
            const __m256d h = _mm256_loadu_pd(s + i);                                \
            const __m256d v = _mm256_loadu_pd(u + i);                                \
            const __m256d inv = _mm256_div_pd(one, _mm256_mul_pd(h, v));             \
            const __m256d x = _mm256_mul_pd(_mm256_mul_pd(d, v), inv);               \
            const __m256d y = _mm256_mul_pd(_mm256_mul_pd(c, h), inv);               \
            if (a != NULL) {                                                         \
                _mm256_storeu_pd(a + i, x);                                          \
                _mm256_storeu_pd(b + i, y);                                          \
            }                                                                        \
            _mm256_storeu_pd(s + i, _mm256_mul_pd(wt, _mm256_sub_pd(x, y)));         \
            _mm256_storeu_pd(                                                        \
                bias + i, _mm256_add_pd(_mm256_loadu_pd(bias + i),                   \
                                        _mm256_mul_pd(wt, y)));                      \
        }                                                                            \
        return i;                                                                    \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_EM_AVX2)
    #undef FM_DEFINE_EM_AVX2
    #endif
    #if FM_NEON
    static inline void fm_em_neon_pair(
            int code, double *s, double *a, double *b, double *bias,
            float64x2_t wt, const double *u) {
        const float64x2_t one = vdupq_n_f64(1.0);
        const float64x2_t d = vld1q_f64(fm_neon_tab[code]);
        const float64x2_t c = vld1q_f64(fm_neon_tab[code] + 2);
        const float64x2_t h = vld1q_f64(s), v = vld1q_f64(u);
        const float64x2_t inv = vdivq_f64(one, vmulq_f64(h, v));
        const float64x2_t x = vmulq_f64(vmulq_f64(d, v), inv);
        const float64x2_t y = vmulq_f64(vmulq_f64(c, h), inv);
        if (a != NULL) {
            vst1q_f64(a, x);
            vst1q_f64(b, y);
        }
        vst1q_f64(s, vmulq_f64(wt, vsubq_f64(x, y)));
        vst1q_f64(bias, vaddq_f64(vld1q_f64(bias), vmulq_f64(wt, y)));
    }

    static inline int fm_em_values_neon(
            const uint8_t *row, ptrdiff_t start, int n,
            double *s, double *a, double *b, double *bias, double w, const double *u) {
        const float64x2_t wt = vdupq_n_f64(w);
        int i = 0;
        for (; i < n && ((start + i) & 3); ++i)
            fm_em_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                       s + i, a ? a + i : NULL, b ? b + i : NULL, bias + i, w, u[i]);
        for (; i + 4 <= n; i += 4) {
            const uint8_t raw = row[(start + i) >> 2];
            fm_em_neon_pair(
                raw & 15, s + i, a ? a + i : NULL, b ? b + i : NULL, bias + i, wt, u + i);
            fm_em_neon_pair(
                raw >> 4, s + i + 2, a ? a + i + 2 : NULL, b ? b + i + 2 : NULL,
                bias + i + 2, wt, u + i + 2);
        }
        return i;
    }
    #endif

    // Decode packed dosages directly into vector float64 EM ratios
    static inline void fm_em_values(
            const uint8_t *row, ptrdiff_t start, int n,
            double *s, double *a, double *b, double *bias, double w, const double *u) {
        int i = 0;
        #if FM_AVX512
        if (fm_avx512 && n >= 8) i = fm_em_values_avx512(row, start, n, s, a, b, bias, w, u);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 4 <= n)
            i += FM_CALL_AVX2_FMA(
                fm_em_values,
                row, start + i, n - i, s + i, a ? a + i : NULL, b ? b + i : NULL,
                bias + i, w, u + i);
        #elif FM_NEON
        if (i + 4 <= n) i = fm_em_values_neon(row, start, n, s, a, b, bias, w, u);
        #endif
        for (; i < n; ++i)
            fm_em_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                       s + i, a ? a + i : NULL, b ? b + i : NULL, bias + i, w, u[i]);
    }

    static inline void fm_em_gl_fallback(
            const float *x, double h, double v, double *s,
            double *a, double *b, double *bias, double w) {
        double av, bv;
        fm_em_gl_ratio(x, h, v, &av, &bv);
        if (a != NULL) {
            *a = av;
            *b = bv;
        }
        *s = w * (av - bv);
        *bias += w * bv;
    }

    #if FM_AVX512
    static inline FM_TARGET_AVX512 int fm_em_gl_values_avx512(
            const float *gl, int n, double *s, double *a,
            double *b, double *bias, double w, const double *u) {
        const __m512d wt = _mm512_set1_pd(w), one = _mm512_set1_pd(1.0);
        const __m512d two = _mm512_set1_pd(2.0), eps = _mm512_set1_pd(1e-300);
        const __m512d lo = _mm512_set1_pd(1e-5), hi = _mm512_set1_pd(1.0 - 1e-5);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const float *g = gl + 3 * i;
            __m256 f0, f1, f2;
            FM_GL_LOAD8(g, f0, f1, f2);
            const __mmask8 flat = (const __mmask8)(
                _mm256_cmp_ps_mask(f0, f1, _CMP_EQ_OQ)
                & _mm256_cmp_ps_mask(f1, f2, _CMP_EQ_OQ));
            const __m512d l0 = _mm512_cvtps_pd(f0);
            const __m512d l1 = _mm512_cvtps_pd(f1);
            const __m512d l2 = _mm512_cvtps_pd(f2);
            const __m512d hr = _mm512_loadu_pd(s + i);
            const __m512d h = _mm512_min_pd(_mm512_max_pd(hr, lo), hi);
            const __m512d v = _mm512_mask_mov_pd(
                _mm512_sub_pd(one, h),
                _mm512_cmp_pd_mask(h, hr, _CMP_EQ_OQ),
                _mm512_loadu_pd(u + i));
            const __m512d w0 = _mm512_mul_pd(l0, _mm512_mul_pd(v, v));
            const __m512d w1 = _mm512_mul_pd(_mm512_add_pd(l1, l1), _mm512_mul_pd(h, v));
            const __m512d w2 = _mm512_mul_pd(l2, _mm512_mul_pd(h, h));
            const __m512d den = _mm512_add_pd(_mm512_add_pd(w0, w1), w2);
            const __mmask8 tiny = _mm512_cmp_pd_mask(den, eps, _CMP_LT_OQ);
            const __mmask8 keep = (const __mmask8)~(flat | tiny);
            const __mmask8 bad = (const __mmask8)(tiny & ~flat);
            const __m512d inv = _mm512_div_pd(two, _mm512_max_pd(eps, den));
            const __m512d x = _mm512_maskz_mul_pd(
                keep, _mm512_add_pd(_mm512_mul_pd(l1, v), _mm512_mul_pd(l2, h)), inv);
            const __m512d y = _mm512_maskz_mul_pd(
                keep, _mm512_add_pd(_mm512_mul_pd(l0, v), _mm512_mul_pd(l1, h)), inv);
            if (a != NULL) {
                _mm512_storeu_pd(a + i, x);
                _mm512_storeu_pd(b + i, y);
            }
            _mm512_storeu_pd(s + i, _mm512_mul_pd(wt, _mm512_sub_pd(x, y)));
            _mm512_storeu_pd(
                bias + i, _mm512_add_pd(_mm512_loadu_pd(bias + i), _mm512_mul_pd(wt, y)));
            if (bad) {
                double hv[8], vv[8];
                _mm512_storeu_pd(hv, h);
                _mm512_storeu_pd(vv, v);
                for (unsigned m = bad, lane = 0; m; ++lane, m >>= 1) {
                    if (m & 1u) {
                        fm_em_gl_fallback(
                            g + 3 * lane, hv[lane], vv[lane], s + i + lane,
                            a ? a + i + lane : NULL, b ? b + i + lane : NULL,
                            bias + i + lane, w);
                    }
                }
            }
        }
        return i;
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_EM_GL_AVX2(SFX, ATTR)                                         \
    static inline ATTR int fm_em_gl_values##SFX(                                    \
            const float *gl, int n, double *s, double *a,                           \
            double *b, double *bias, double w, const double *u) {                   \
        const __m256d wt = _mm256_set1_pd(w), one = _mm256_set1_pd(1.0);            \
        const __m256d two = _mm256_set1_pd(2.0), eps = _mm256_set1_pd(1e-300);      \
        const __m256d lo = _mm256_set1_pd(1e-5), hi = _mm256_set1_pd(1.0 - 1e-5);   \
        int i = 0;                                                                  \
        for (; i + 4 <= n; i += 4) {                                                \
            const float *g = gl + 3 * i;                                            \
            __m128 f0, f1, f2;                                                      \
            FM_GL_LOAD4(g, f0, f1, f2);                                             \
            const __m256d l0 = _mm256_cvtps_pd(f0);                                 \
            const __m256d l1 = _mm256_cvtps_pd(f1);                                 \
            const __m256d l2 = _mm256_cvtps_pd(f2);                                 \
            const __m256d flat = _mm256_and_pd(                                     \
                _mm256_cmp_pd(l0, l1, _CMP_EQ_OQ),                                  \
                _mm256_cmp_pd(l1, l2, _CMP_EQ_OQ));                                 \
            const __m256d hr = _mm256_loadu_pd(s + i);                              \
            const __m256d h = _mm256_min_pd(_mm256_max_pd(hr, lo), hi);             \
            const __m256d v = _mm256_blendv_pd(                                     \
                _mm256_sub_pd(one, h), _mm256_loadu_pd(u + i),                      \
                _mm256_cmp_pd(h, hr, _CMP_EQ_OQ));                                  \
            const __m256d w0 = _mm256_mul_pd(l0, _mm256_mul_pd(v, v));              \
            const __m256d w1 = _mm256_mul_pd(                                       \
                _mm256_add_pd(l1, l1), _mm256_mul_pd(h, v));                        \
            const __m256d w2 = _mm256_mul_pd(l2, _mm256_mul_pd(h, h));              \
            const __m256d den = _mm256_add_pd(_mm256_add_pd(w0, w1), w2);           \
            const __m256d tiny = _mm256_cmp_pd(den, eps, _CMP_LT_OQ);               \
            const __m256d skip = _mm256_or_pd(flat, tiny);                          \
            const unsigned bad = (unsigned)_mm256_movemask_pd(                      \
                _mm256_andnot_pd(flat, tiny));                                      \
            const __m256d inv = _mm256_div_pd(two, _mm256_max_pd(eps, den));        \
            const __m256d x = _mm256_andnot_pd(skip, _mm256_mul_pd(                 \
                _mm256_add_pd(_mm256_mul_pd(l1, v), _mm256_mul_pd(l2, h)), inv));   \
            const __m256d y = _mm256_andnot_pd(skip, _mm256_mul_pd(                 \
                _mm256_add_pd(_mm256_mul_pd(l0, v), _mm256_mul_pd(l1, h)), inv));   \
            if (a != NULL) {                                                        \
                _mm256_storeu_pd(a + i, x);                                         \
                _mm256_storeu_pd(b + i, y);                                         \
            }                                                                       \
            _mm256_storeu_pd(s + i, _mm256_mul_pd(wt, _mm256_sub_pd(x, y)));        \
            _mm256_storeu_pd(                                                       \
                bias + i,                                                           \
                _mm256_add_pd(_mm256_loadu_pd(bias + i), _mm256_mul_pd(wt, y)));    \
            if (bad) {                                                              \
                double hv[4], vv[4];                                                \
                _mm256_storeu_pd(hv, h);                                            \
                _mm256_storeu_pd(vv, v);                                            \
                for (unsigned m = bad, lane = 0; m; ++lane, m >>= 1) {              \
                    if (m & 1u) {                                                   \
                        fm_em_gl_fallback(                                          \
                            g + 3 * lane, hv[lane], vv[lane], s + i + lane,         \
                            a ? a + i + lane : NULL, b ? b + i + lane : NULL,       \
                            bias + i + lane, w);                                    \
                    }                                                               \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        return i;                                                                   \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_EM_GL_AVX2)
    #undef FM_DEFINE_EM_GL_AVX2
    #endif

    #if FM_NEON
    static inline void fm_em_gl_neon_pair(
            const float *g, float64x2_t l0, float64x2_t l1, float64x2_t l2,
            double *s, double *a, double *b, double *bias, double w, const double *u) {
        const float64x2_t wt = vdupq_n_f64(w), one = vdupq_n_f64(1.0);
        const float64x2_t two = vdupq_n_f64(2.0), zero = vdupq_n_f64(0.0);
        const float64x2_t eps = vdupq_n_f64(1e-300);
        const float64x2_t lo = vdupq_n_f64(1e-5), hi = vdupq_n_f64(1.0 - 1e-5);
        const uint64x2_t flat = vandq_u64(vceqq_f64(l0, l1), vceqq_f64(l1, l2));
        const float64x2_t hr = vld1q_f64(s);
        const float64x2_t h = vminnmq_f64(vmaxnmq_f64(hr, lo), hi);
        const float64x2_t v = vbslq_f64(vceqq_f64(h, hr), vld1q_f64(u), vsubq_f64(one, h));
        const float64x2_t w0 = vmulq_f64(l0, vmulq_f64(v, v));
        const float64x2_t w1 = vmulq_f64(vaddq_f64(l1, l1), vmulq_f64(h, v));
        const float64x2_t w2 = vmulq_f64(l2, vmulq_f64(h, h));
        const float64x2_t den = vaddq_f64(vaddq_f64(w0, w1), w2);
        const uint64x2_t tiny = vcltq_f64(den, eps);
        const uint64x2_t skip = vorrq_u64(flat, tiny);
        const uint64x2_t bad = vbicq_u64(tiny, flat);
        const float64x2_t inv = vdivq_f64(two, vmaxq_f64(den, eps));
        const float64x2_t x = vbslq_f64(skip, zero, vmulq_f64(
            vaddq_f64(vmulq_f64(l1, v), vmulq_f64(l2, h)), inv));
        const float64x2_t y = vbslq_f64(skip, zero, vmulq_f64(
            vaddq_f64(vmulq_f64(l0, v), vmulq_f64(l1, h)), inv));
        if (a != NULL) {
            vst1q_f64(a, x);
            vst1q_f64(b, y);
        }
        vst1q_f64(s, vmulq_f64(wt, vsubq_f64(x, y)));
        vst1q_f64(bias, vaddq_f64(vld1q_f64(bias), vmulq_f64(wt, y)));
        if (vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) {
            double hv[2], vv[2];
            vst1q_f64(hv, h);
            vst1q_f64(vv, v);
            if (vgetq_lane_u64(bad, 0))
                fm_em_gl_fallback(g, hv[0], vv[0], s, a, b, bias, w);
            if (vgetq_lane_u64(bad, 1))
                fm_em_gl_fallback(
                    g + 3, hv[1], vv[1], s + 1, a ? a + 1 : NULL,
                    b ? b + 1 : NULL, bias + 1, w);
        }
    }

    static inline int fm_em_gl_values_neon(
            const float *gl, int n, double *s, double *a,
            double *b, double *bias, double w, const double *u) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const float *g = gl + 3 * i;
            const float32x4x3_t tri = vld3q_f32(g);
            fm_em_gl_neon_pair(
                g, vcvt_f64_f32(vget_low_f32(tri.val[0])),
                vcvt_f64_f32(vget_low_f32(tri.val[1])),
                vcvt_f64_f32(vget_low_f32(tri.val[2])),
                s + i, a ? a + i : NULL, b ? b + i : NULL, bias + i, w, u + i);
            fm_em_gl_neon_pair(
                g + 6, vcvt_f64_f32(vget_high_f32(tri.val[0])),
                vcvt_f64_f32(vget_high_f32(tri.val[1])),
                vcvt_f64_f32(vget_high_f32(tri.val[2])),
                s + i + 2, a ? a + i + 2 : NULL, b ? b + i + 2 : NULL,
                bias + i + 2, w, u + i + 2);
        }
        return i;
    }
    #endif

    static inline void fm_em_gl_values(
            const float *gl, int n, double *s, double *a,
            double *b, double *bias, double w, const double *u) {
        int i = 0;
        #if FM_AVX512
        if (fm_avx512 && n >= 8) i = fm_em_gl_values_avx512(gl, n, s, a, b, bias, w, u);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 4 <= n)
            i += FM_CALL_AVX2_FMA(
                fm_em_gl_values, gl + 3 * i, n - i, s + i,
                a ? a + i : NULL, b ? b + i : NULL, bias + i, w, u + i);
        #elif FM_NEON
        i = fm_em_gl_values_neon(gl, n, s, a, b, bias, w, u);
        #endif
        for (; i < n; ++i) {
            const float *x = gl + 3 * i;
            if (x[0] == x[1] && x[1] == x[2]) {
                if (a != NULL) a[i] = b[i] = 0.0;
                s[i] = 0.0;
            } else {
                const double h = fmin(fmax(s[i], 1e-5), 1.0 - 1e-5);
                fm_em_gl_fallback(
                    x, h, h == s[i] ? u[i] : 1.0 - h, s + i,
                    a ? a + i : NULL, b ? b + i : NULL, bias + i, w);
            }
        }
    }
    """
    f64 fm_em_qc(const f64*, int) noexcept nogil
    void fm_em_complement(
        const f64*, const f64*, const f64*, int, int, const f64*, f64*
    ) noexcept nogil
    void fm_em_values(
        const u8*, Py_ssize_t, int, f64*, f64*, f64*, f64*, f64, const f64*
    ) noexcept nogil
    void fm_em_gl_values(
        const f32*, int, f64*, f64*, f64*, f64*, f64, const f64*
    ) noexcept nogil


### Share FP64 BLAS and bound simultaneous EM scratch
def emWorkspace(
        int K, Py_ssize_t M, Py_ssize_t N, bint fixed=False,
        Py_ssize_t limit=64 << 20
    ):
    import numpy as np
    cdef:
        int nt = min(omp.omp_get_max_threads(), N)
        Py_ssize_t width = (1 if fixed else 3) * 128 * 128 + (1 if fixed else 3) * 128 * K + 128
        Py_ssize_t span = N * (K + 1)
        bint private
    if not 1 <= K <= K_MAX or M <= 0 or N <= 0 or nt < 1:
        raise ValueError("Invalid EM workspace dimensions")
    _bindBlas()
    if not _blas.parallel:
        return None
    private = M >= 128 * nt and 8 * (nt * (width + span) + N) <= limit
    if not private:
        nt = min(nt, max(0, (limit - 16 * N) // (8 * width)))
        if nt == 0:
            return None
    sums = np.empty((nt, span)) if private else np.empty((1, N))
    return _blas_pool, np.empty((nt, width)), sums, np.empty(N)


### Form likelihood ratios with the original missing and CV masks
cdef inline void _emValues(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        int j0, int i0, int jm, int ni, int N,
        f64* s, f64* ab, f64* bias, const f64* p, const f64* q,
        const f64* qc, int K, f64* u, const u32[::1] markers,
        const u32[::1] weights, Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const uintptr_t[::1] rows
    ) noexcept nogil:
    cdef:
        int j, i, marker, off, chunk, b, step, k, m, n_held
        u32 w = 1
        bint gl = L is not None
        bint has_fold = False
        uint64_t lo = 0, span = 0, base0, mask
        f64[128] saved_bias
        u8[128] held_idx
        f64* aa
        f64* bb
        f64* ss
        const u8* row
    if fold >= 0 and folds > 0:
        has_fold = fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span) != 0
    for j in range(jm):
        marker = j0 + j if markers is None else markers[j0 + j]
        w = 1 if weights is None else weights[j0 + j]
        aa = NULL if ab == NULL else ab + j * ni
        bb = NULL if ab == NULL else ab + (jm + j) * ni
        ss = s + j * ni
        if w == 0:
            for i in range(ni):
                ss[i] = 0.0
                if aa != NULL:
                    aa[i] = bb[i] = 0.0
            continue
        fm_em_complement(p + j * K, q, qc, K, ni, ss, u)
        if not has_fold:
            if gl:
                fm_em_gl_values(&L[marker, i0, 0], ni, ss, aa, bb, bias, w, u)
            else:
                fm_em_values(packedRow(G, rows, marker), i0, ni, ss, aa, bb, bias, w, u)
        else:
            row = <const u8*>NULL if gl else packedRow(G, rows, marker)
            base0 = fm_fold_base(<uint64_t>marker, <uint64_t>i0, <uint64_t>N, seed)
            off = 0
            while off < ni:
                chunk = min(128, ni - off)
                n_held = 0
                b = 0
                while b < chunk:
                    step = min(64, chunk - b)
                    mask = fm_held_mask64(base0 + <uint64_t>(off + b), step, lo, span)
                    while mask:
                        k = b + fm_ctz64(mask)
                        mask &= mask - 1
                        held_idx[n_held] = <u8>k
                        saved_bias[n_held] = bias[off + k]
                        n_held += 1
                    b += 64
                if gl:
                    fm_em_gl_values(
                        &L[marker, i0 + off, 0], chunk, ss + off,
                        aa + off if aa != NULL else NULL,
                        bb + off if bb != NULL else NULL,
                        bias + off, w, u + off
                    )
                else:
                    fm_em_values(
                        row, i0 + off, chunk, ss + off,
                        aa + off if aa != NULL else NULL,
                        bb + off if bb != NULL else NULL,
                        bias + off, w, u + off
                    )
                for m in range(n_held):
                    k = held_idx[m]
                    bias[off + k] = saved_bias[m]
                    ss[off + k] = 0.0
                    if aa != NULL:
                        aa[off + k] = 0.0
                        bb[off + k] = 0.0
                off += chunk


### Multiply one simultaneous EM tile without Hessian products
cdef inline void _emTile(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        const f64* p, const f64[:, ::1] Q, int j0, int i0, int jm, int ni,
        f64* h, f64* ab, f64* bias, f64* qt, f64* stat,
        bint fixed, f64 beta, const f64* qc, f64* u,
        const u32[::1] markers, const u32[::1] weights,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed, const uintptr_t[::1] rows
    ) noexcept nogil:
    cdef int K = Q.shape[1]
    blasGemm[f64](&_blas, b'N', b'T', jm, ni, K, p, K, &Q[i0, 0], K, 0.0, h, ni)
    _emValues(
        G, L, j0, i0, jm, ni, Q.shape[0], h, ab, bias, p, &Q[i0, 0],
        qc, K, u, markers, weights, fold, folds, seed, rows
    )
    blasGemm[f64](&_blas, b'T', b'N', ni, K, jm, h, ni, p, K, 1.0, qt, K)
    if not fixed:
        blasGemm[f64](&_blas, b'N', b'N', 2 * jm, K, ni, ab, ni, &Q[i0, 0], K, beta, stat, K)


### Finish selected P rows from their two posterior sums
cdef inline void _emP(
        const f64[:, ::1] P, f64[:, ::1] out, int j0, int jm,
        const f64* stat, int span, const u32[::1] markers, const u32[::1] weights
    ) noexcept nogil:
    cdef:
        int j, k, row, K = P.shape[1]
        f64 p, a, b, den
    for j in range(jm):
        row = j0 + j if markers is None else markers[j0 + j]
        if weights is not None and weights[j0 + j] == 0:
            for k in range(K):
                out[row, k] = P[row, k]
            continue
        for k in range(K):
            p = P[row, k]
            a, b = stat[j * K + k], stat[(span + j) * K + k]
            den = p * a + (1.0 - p) * b
            out[row, k] = clampP(p * a / den) if den > 0.0 else p


### Apply bounded simultaneous EM with sample or marker ownership
def updateEm(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        const f64[:, ::1] P, f64[:, ::1] out, const f64[:, ::1] Q, f64[:, ::1] T,
        f64[:, ::1] work, f64[:, ::1] sums, f64[::1] qc, const u32[::1] markers=None,
        const u32[::1] weights=None, Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0, const uintptr_t[::1] rows=None
    ):
    cdef:
        int M = 0, N = 0, K = 0
        bint fixed = out is None, sample = False, ordered = True
        int tj = 128, ti = 128, off = (1 if fixed else 3) * 128 * 128
        int nt = 0
        int tid = 0, threads = 0, mode = 0, blk = 0, nb = 0, j0 = 0, i0 = 0
        int blocks = 0
        int jm = 0, ni = 0, beg = 0, end = 0, j = 0, k = 0, t = 0
        Py_ssize_t pos = 0, qspan = 0, span = 0, panel_rows = 0
        const u32* ms = NULL
        const u32* ws = NULL
        const f64* p = NULL
        f64* h = NULL
        f64* ab = NULL
        f64* stat = NULL
        f64* qt = NULL
        f64* bias = NULL
        f64* buf = NULL
        f64* u = NULL
        f64 beta = 0.0, bval = 0.0
    if _blas.d32 == NULL and _blas.d64 == NULL:
        raise RuntimeError("Create the EM workspace before updating")
    if P is None or Q is None or T is None or work is None or sums is None or qc is None:
        raise ValueError("Invalid EM workspace")
    M = P.shape[0] if markers is None else markers.shape[0]
    N = Q.shape[0]
    if not 1 <= Q.shape[1] <= K_MAX:
        raise ValueError("Invalid EM workspace")
    K = <int>Q.shape[1]
    sample = sums.shape[1] == N
    nt = min(work.shape[0], omp.omp_get_max_threads(), N)
    blocks = (<Py_ssize_t>M + tj - 1) // tj
    qspan = <Py_ssize_t>N * K
    span = <Py_ssize_t>N * (K + 1)
    if M > 0 and L is None and G is None and rows is None:
        raise ValueError("Missing genotype input")
    if (
        nt < 1 or P.shape[1] != K or T.shape[0] != N or T.shape[1] != K
        or qc.shape[0] < N
        or work.shape[1] < <Py_ssize_t>off + <Py_ssize_t>(1 if fixed else 3) * tj * K + ti
        or (not fixed and (out.shape[0] != P.shape[0] or out.shape[1] != K))
        or (sample and sums.shape[0] < 1)
        or (not sample and (sums.shape[0] < nt or sums.shape[1] < span))
        or (weights is not None and weights.shape[0] != M)
    ):
        raise ValueError("Invalid EM workspace")
    if M > 0:
        panel_rows = L.shape[0] if L is not None else packedCount(G, rows)
        if L is not None:
            if L.shape[1] < N or L.shape[2] != 3:
                raise ValueError("Invalid likelihood panel dimensions")
        elif rows is None and G.shape[1] < (N + 3) // 4:
            raise ValueError("Packed genotype row width is too small")
        if markers is None:
            if panel_rows < M:
                raise ValueError("Genotype panel is smaller than P")
        else:
            for pos in range(M):
                if <Py_ssize_t>markers[pos] >= P.shape[0] or <Py_ssize_t>markers[pos] >= panel_rows:
                    raise ValueError("Weighted marker index is outside the panel")
                if not fixed and pos and markers[pos] <= markers[pos - 1]:
                    ordered = False
            if not fixed and not ordered and len(set(markers)) != M:
                raise ValueError("Weighted marker indices must be unique")
        ms = <const u32*>NULL if markers is None else &markers[0]
        ws = <const u32*>NULL if weights is None else &weights[0]
    with nogil, parallel(num_threads=nt):
        mode = fm_blas_serial()
        tid = omp.omp_get_thread_num()
        threads = omp.omp_get_num_threads()
        h = &work[tid, 0]
        ab = NULL if fixed else h + tj * ti
        stat = h + off
        buf = stat if fixed else stat + 2 * tj * K
        u = buf + tj * K
        beg = <Py_ssize_t>N * tid // threads
        end = <Py_ssize_t>N * (tid + 1) // threads
        for i0 in range(beg, end):
            qc[i0] = fm_em_qc(&Q[i0, 0], K)
        fm_barrier()
        if sample:
            bias = &sums[0, 0]
            for i0 in range(beg, end):
                bias[i0] = 0.0
            for blk in range(blocks):
                j0 = blk * tj
                jm = min(tj, M - j0)
                p = _gatherP(P, buf, ms, ws, j0, jm, K, 0)
                beta = 0.0
                for nb in range((<Py_ssize_t>end - beg + ti - 1) // ti):
                    i0 = beg + nb * ti
                    ni = min(ti, end - i0)
                    _emTile(
                        G, L, p, Q, j0, i0, jm, ni, h, ab, bias + i0, &T[i0, 0],
                        stat, fixed, beta, &qc[i0], u, markers, weights, fold, folds, seed, rows
                    )
                    beta = 1.0
                if not fixed:
                    fm_barrier()
                    for j in range(jm * tid // threads, jm * (tid + 1) // threads):
                        for t in range(1, threads):
                            for k in range(K):
                                work[0, off + j * K + k] += work[t, off + j * K + k]
                                work[0, off + (jm + j) * K + k] += work[t, off + (jm + j) * K + k]
                        _emP(P, out, j0 + j, 1, &work[0, off + j * K], jm, markers, weights)
                    if blk + 1 < blocks:
                        fm_barrier()
            for i0 in range(beg, end):
                for k in range(K):
                    T[i0, k] += bias[i0]
        else:
            qt = &sums[tid, 0]
            bias = qt + qspan
            for pos in range(span):
                qt[pos] = 0.0
            for blk in range(
                    <Py_ssize_t>blocks * tid // threads,
                    <Py_ssize_t>blocks * (tid + 1) // threads
                ):
                j0 = blk * tj
                jm = min(tj, M - j0)
                p = _gatherP(P, buf, ms, ws, j0, jm, K, 0)
                beta = 0.0
                for nb in range((<Py_ssize_t>N + ti - 1) // ti):
                    i0 = nb * ti
                    ni = min(ti, N - i0)
                    _emTile(
                        G, L, p, Q, j0, i0, jm, ni, h, ab, bias + i0, qt + <Py_ssize_t>i0 * K,
                        stat, fixed, beta, &qc[i0], u, markers, weights, fold, folds, seed, rows
                    )
                    beta = 1.0
                if not fixed:
                    _emP(P, out, j0, jm, stat, jm, markers, weights)
            fm_barrier()
            for t in range(threads):
                for i0 in range(beg, end):
                    bval = sums[t, qspan + i0]
                    for k in range(K):
                        T[i0, k] += sums[t, <Py_ssize_t>i0 * K + k] + bval
        fm_blas_restore(mode)
