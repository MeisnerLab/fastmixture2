# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Shared packed-genotype, likelihood, and utility kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cpython.unicode cimport Py_UNICODE_ISSPACE, PyUnicode_1BYTE_DATA, PyUnicode_New
from cython.parallel import parallel, prange
from libc.math cimport fabs, fmax, log
from libc.stddef cimport size_t
from libc.stdint cimport uint8_t, uint32_t, uint64_t, uintptr_t
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memchr, memcpy, memset

from fastmixture2.math cimport (
    fm_log_batch, fm_log_batch_add, fm_log_batch_finish, fm_log_batch_init,
    fm_log_init, fm_log_products, fm_log_values, fm_packed_batch_push,
    fm_packed_products, fm_packed_term
)
from fastmixture2.packed cimport (
    BlasApi, PRO_MAX, PRO_MIN, bindBlas, blasGemm, clampP, decodePacked, dotRow,
    flatLikelihood, fm_any_nonfinite, fm_any_nonfinite_mt, fm_barrier,
    fm_blas_restore, fm_blas_serial, fm_ctz64, fm_fix_h_nonfinite, fm_fold_base,
    fm_fold_bounds, fm_fold_mask_one_f64, fm_fold_mask_scored, fm_held_mask64,
    fm_isfinite64, fm_keep_mask64, fm_nonfinite_mask, fm_nonfinite_tag,
    fm_nonfinite_value, fm_qnan, fm_simd_init, heldOut, packedCount, packedRow
)

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

cdef:
    BlasApi _blas
    object _blas_pool = None

fm_simd_init()
fm_log_init()


### Bind portable FP64 BLAS lazily through the shared SQP pool
cdef object _bindBlas():
    global _blas_pool
    if _blas_pool is None:
        from fastmixture2 import sqp

        bindBlas(&_blas)
        _blas_pool = sqp.blasPool()
    return _blas_pool


### Apply a new CPU budget to an already loaded native runtime
def setThreads(int n):
    if n < 1:
        raise ValueError("Please select at least one thread")
    omp.omp_set_num_threads(n)
    omp.omp_set_dynamic(0)
    omp.omp_set_max_active_levels(1)

    # Accelerate has no runtime API for an arbitrary thread cap
    fm_blas_threads_apple(n)


### Return the active OpenMP thread count
def getThreads():
    return omp.omp_get_max_threads()


cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    // Build exact decimal powers without fast-math pow(10, e) drift
    static inline void fm_init_decimal_scale(double *out) {
        char buf[24];
        for (int e = -308; e <= 308; ++e) {
            snprintf(buf, sizeof(buf), "1e%d", e);
            out[e + 308] = strtod(buf, NULL);
        }
    }

    static inline void fm_blas_threads_apple(int n) {
        #ifdef __APPLE__
        static int saved = -1;
        if (!fm_blas_init()) return;
        if (n == 1) {
            const int old = fm_blas_ctrl(1, 0);
            if (saved < 0 && old >= 0) saved = old;
        } else if (saved >= 0) {
            (void)fm_blas_ctrl(2, saved);
            saved = -1;
        }
        #else
        (void)n;
        #endif
    }

    static inline int fm_fixed_supported(void) {
        #ifdef __SIZEOF_INT128__
        return 1;
        #else
        return 0;
        #endif
    }

    static inline int fm_fixed_valid(const double *x, size_t n) {
        uint64_t bad = 0;
        FM_OMP_SIMD(omp simd reduction(|:bad))
        for (size_t i = 0; i < n; ++i) {
            uint64_t bits;
            memcpy(&bits, x + i, sizeof(bits));
            bad |= bits > UINT64_C(0x3ff0000000000000);
        }
        return bad == 0;
    }

    // Round stored unit doubles exactly before emitting decimal pairs
    static inline void fm_fixed_value(double x, uint8_t *out) {
        #ifdef __SIZEOF_INT128__
        static const char digits[] =
            "00010203040506070809101112131415161718192021222324"
            "25262728293031323334353637383940414243444546474849"
            "50515253545556575859606162636465666768697071727374"
            "75767778798081828384858687888990919293949596979899";
        uint64_t bits, value = 0;
        memcpy(&bits, &x, sizeof(bits));
        const int shift = 1075 - (int)((bits >> 52) & 2047);
        if (shift < 128) {
            const uint64_t sig = (bits & UINT64_C(0xfffffffffffff))
                    | UINT64_C(0x10000000000000);
            const __uint128_t p = (__uint128_t)sig * UINT64_C(10000000000);
            const __uint128_t half = (__uint128_t)1 << (shift - 1);
            value = (uint64_t)(p >> shift);
            const __uint128_t rem = p - ((__uint128_t)value << shift);
            value += rem > half || (rem == half && (value & 1));
        }
        out[0] = value == UINT64_C(10000000000) ? '1' : '0';
        out[1] = '.';
        if (out[0] == '1') value = 0;
        for (int j = 10; j >= 2; j -= 2) {
            const unsigned pair = value % 100;
            value /= 100;
            memcpy(out + j, digits + 2 * pair, 2);
        }
        #else
        (void)x;
        (void)out;
        #endif
    }

    static inline void fm_fixed_row(
            const double *x, uint8_t *out, size_t k, uint8_t sep) {
        for (size_t j = 0; j < k; ++j) {
            fm_fixed_value(x[j], out + 13 * j);
            out[13 * j + 12] = j + 1 == k ? 10 : sep;
        }
    }

    static inline int fm_projection_space(uint8_t c) {
        return c == ' ' || c == 9;
    }

    // Read fixed-text frequencies with a single rounded division
    #if defined(__GNUC__) && !defined(__clang__) && \
            !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER)
    __attribute__((optimize("no-fast-math", "no-reciprocal-math")))
    #endif
    static int fm_projection_row(
            const uint8_t *p, const uint8_t *e, double *out, size_t k, int info) {
        #if defined(__clang__)
        #pragma float_control(precise, on)
        #endif
        static const double pow10[16] = {
            1.0,
            10.0,
            100.0,
            1000.0,
            10000.0,
            100000.0,
            1000000.0,
            10000000.0,
            100000000.0,
            1000000000.0,
            10000000000.0,
            100000000000.0,
            1000000000000.0,
            10000000000000.0,
            100000000000000.0,
            1000000000000000.0,
        };
        if (info) {
            for (int j = 0; j < 3; ++j) {
                while (p < e && fm_projection_space(*p)) ++p;
                if (p == e) return 1;
                for (; p < e && !fm_projection_space(*p); ++p) {
                    if (*p == '#' || *p < 32) return 1;
                }
            }
        }
        for (size_t j = 0; j < k; ++j) {
            while (p < e && fm_projection_space(*p)) ++p;
            if (p == e || (p[0] != '0' && p[0] != '1')) return 1;
            const uint8_t head = *p++;
            if (p < e && *p == '.') {
                ++p;
                uint64_t n = 0;
                int nd = 0;
                while (p < e) {
                    const unsigned int d = (unsigned int)(*p) - '0';
                    if (d > 9) break;
                    if (nd == 15) return 1;
                    n = 10 * n + d;
                    ++nd;
                    ++p;
                }
                if (nd == 0) return 1;
                if (head == '1') {
                    if (n != 0) return 1;
                    out[j] = 1.0;
                } else {
                    #if defined(__INTEL_COMPILER) || defined(__NVCOMPILER)
                    const volatile double scale = pow10[nd];
                    #else
                    const double scale = pow10[nd];
                    #endif
                    out[j] = (double)n / scale;
                }
            } else {
                out[j] = head == '1' ? 1.0 : 0.0;
            }
            if (j + 1 < k) {
                if (p == e || !fm_projection_space(*p)) return 1;
            } else if (p < e && !fm_projection_space(*p) && (info || *p != '#')) {
                return 1;
            }
        }
        while (p < e && fm_projection_space(*p)) ++p;
        return p != e && (info || *p != '#');
    }

    static inline int fm_ascii_space(uint8_t c) {
        return c == 32 || (c >= 9 && c <= 13);
    }

    static inline uint8_t fm_upper_ascii(uint8_t c) {
        return (c >= 'a' && c <= 'z') ? (uint8_t)(c - 32) : c;
    }

    static inline uint8_t fm_comp_base(uint8_t c) {
        switch (c) {
            case 'A': return 'T';
            case 'T': return 'A';
            case 'C': return 'G';
            case 'G': return 'C';
            default: return 0;
        }
    }

    static inline int fm_eq_ci(
            const uint8_t *a, size_t la, const uint8_t *b, size_t lb) {
        if (la != lb) return 0;
        for (size_t i = 0; i < la; ++i) {
            if (fm_upper_ascii(a[i]) != fm_upper_ascii(b[i])) return 0;
        }
        return 1;
    }

    // Match one projection row against target variant tokens
    static inline int fm_align_projection_tokens(
            const uint8_t *pb, const uint8_t *pe,
            const uint8_t *ts, size_t lts,
            const uint8_t *t1, size_t lt1,
            const uint8_t *t2, size_t lt2,
            int allow_ambig) {
        const uint8_t *p = pb;
        const uint8_t *tok[3];
        size_t len[3];
        for (int j = 0; j < 3; ++j) {
            while (p < pe && fm_projection_space(*p)) ++p;
            if (p == pe) return -1;
            tok[j] = p;
            while (p < pe && !fm_projection_space(*p)) {
                if (*p < 32 || *p >= 127) return -1;
                ++p;
            }
            len[j] = (size_t)(p - tok[j]);
        }
        while (p < pe && fm_projection_space(*p)) ++p;
        if (p == pe) return -1;
        if (len[0] != lts || memcmp(tok[0], ts, lts) != 0) return -1;
        if (lt1 == 0 || lt2 == 0) return -1;
        const uint8_t ut1 = lt1 == 1 ? fm_upper_ascii(t1[0]) : 0;
        const uint8_t ut2 = lt2 == 1 ? fm_upper_ascii(t2[0]) : 0;
        const uint8_t ct1 = lt1 == 1 ? fm_comp_base(ut1) : 0;
        const int ambig = (ct1 != 0 && ct1 == ut2);
        const uint8_t cp1 = len[1] == 1 ? fm_comp_base(fm_upper_ascii(tok[1][0])) : 0;
        const uint8_t cp2 = len[2] == 1 ? fm_comp_base(fm_upper_ascii(tok[2][0])) : 0;
        int flip = -1;
        if (fm_eq_ci(tok[1], len[1], t1, lt1) && fm_eq_ci(tok[2], len[2], t2, lt2)) {
            flip = 0;
        } else if (fm_eq_ci(tok[1], len[1], t2, lt2) && fm_eq_ci(tok[2], len[2], t1, lt1)) {
            flip = 1;
        } else if (cp1 != 0 && cp2 != 0 && cp1 == ut1 && cp2 == ut2) {
            flip = 0;
        } else if (cp1 != 0 && cp2 != 0 && cp1 == ut2 && cp2 == ut1) {
            flip = 1;
        } else {
            return -1;
        }
        if (ambig && !allow_ambig) return -1;
        return (ambig << 1) | flip;
    }

    // Match one projection row against a raw BIM or meta row
    static inline int fm_align_projection_line(
            const uint8_t *pb, const uint8_t *pe,
            const uint8_t *rb, const uint8_t *re,
            int bim, int allow_ambig) {
        const uint8_t *r = rb;
        const uint8_t *rtok[6];
        size_t rlen[6];
        const int need = bim ? 6 : 3;
        for (int j = 0; j < need; ++j) {
            while (r < re && fm_ascii_space(*r)) ++r;
            if (r == re) return -1;
            rtok[j] = r;
            while (r < re && !fm_ascii_space(*r)) {
                if (*r < 32 || *r >= 127) return -1;
                ++r;
            }
            rlen[j] = (size_t)(r - rtok[j]);
        }
        if (!bim) {
            while (r < re && fm_ascii_space(*r)) ++r;
            if (r != re) return -1;
            return fm_align_projection_tokens(
                pb, pe, rtok[0], rlen[0], rtok[1], rlen[1], rtok[2], rlen[2], allow_ambig);
        }
        return fm_align_projection_tokens(
            pb, pe, rtok[1], rlen[1], rtok[4], rlen[4], rtok[5], rlen[5], allow_ambig);
    }

    typedef struct {
        uint32_t off[3];
        uint32_t len[3];
        size_t prefix;
    } fm_meta_span;

    // Parse raw FAM (0), BIM (1), or Beagle metadata (2) token spans
    static inline int fm_parse_meta_line(
            const uint8_t *rb, const uint8_t *re, int mode, fm_meta_span *out) {
        if ((size_t)(re - rb) > UINT32_MAX) return -1;
        const uint8_t *r = rb;
        const uint8_t *tok[6];
        uint32_t len[6];
        const int need = mode == 0 ? 2 : (mode == 1 ? 6 : 3);
        for (int j = 0; j < need; ++j) {
            while (r < re && fm_ascii_space(*r)) ++r;
            if (r == re) return -1;
            tok[j] = r;
            while (r < re && !fm_ascii_space(*r)) {
                if (*r < 33 || *r > 126) return -1;
                ++r;
            }
            len[j] = (uint32_t)(r - tok[j]);
        }
        if (mode == 2) {
            while (r < re && fm_ascii_space(*r)) ++r;
            if (r != re) return -1;
        }
        if (mode == 0) {
            out->off[0] = (uint32_t)(tok[0] - rb);
            out->len[0] = len[0];
            out->off[1] = (uint32_t)(tok[1] - rb);
            out->len[1] = len[1];
            out->off[2] = 0;
            out->len[2] = 0;
            out->prefix = (size_t)len[0] + (size_t)len[1] + 2;
        } else if (mode == 1) {
            out->off[0] = (uint32_t)(tok[1] - rb);
            out->len[0] = len[1];
            out->off[1] = (uint32_t)(tok[4] - rb);
            out->len[1] = len[4];
            out->off[2] = (uint32_t)(tok[5] - rb);
            out->len[2] = len[5];
            out->prefix = (size_t)len[1] + (size_t)len[4] + (size_t)len[5] + 3;
        } else {
            out->off[0] = (uint32_t)(tok[0] - rb);
            out->len[0] = len[0];
            out->off[1] = (uint32_t)(tok[1] - rb);
            out->len[1] = len[1];
            out->off[2] = (uint32_t)(tok[2] - rb);
            out->len[2] = len[2];
            out->prefix = (size_t)len[0] + (size_t)len[1] + (size_t)len[2] + 3;
        }
        return 0;
    }

    // Emit one annotated metadata prefix followed by tab-separated fixed values
    static inline void fm_write_annotated_row(
            const uint8_t *rb, const fm_meta_span *sp, const double *x,
            uint8_t *dst, size_t k, int mode) {
        memcpy(dst, rb + sp->off[0], sp->len[0]);
        dst += sp->len[0];
        *dst++ = 9;
        if (mode == 1) {
            const uint8_t *s1 = rb + sp->off[1];
            for (uint32_t j = 0; j < sp->len[1]; ++j) dst[j] = fm_upper_ascii(s1[j]);
            dst += sp->len[1];
            *dst++ = 9;
            const uint8_t *s2 = rb + sp->off[2];
            for (uint32_t j = 0; j < sp->len[2]; ++j) dst[j] = fm_upper_ascii(s2[j]);
            dst += sp->len[2];
            *dst++ = 9;
        } else {
            memcpy(dst, rb + sp->off[1], sp->len[1]);
            dst += sp->len[1];
            *dst++ = 9;
            if (mode == 2) {
                memcpy(dst, rb + sp->off[2], sp->len[2]);
                dst += sp->len[2];
                *dst++ = 9;
            }
        }
        fm_fixed_row(x, dst, k, 9);
    }

    #if FM_AVX512 || FM_AVX2
    static inline int fm_popcnt32(unsigned int x) {
    #if defined(__GNUC__) || defined(__clang__)
        return __builtin_popcount(x);
    #else
        int c = 0;
        while (x) { x &= x - 1; ++c; }
        return c;
    #endif
    }
    #endif

    #if FM_AVX512
    static FM_TARGET_AVX512 uint64_t fm_gl_info_avx512(
            const float *gl, ptrdiff_t n, ptrdiff_t *done) {
        ptrdiff_t i = 0;
        uint64_t count = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 l0, l1, l2;
            FM_GL_LOAD16(gl + 3 * i, l0, l1, l2);
            const unsigned int keep = (unsigned int)(uint16_t)~(
                _mm512_cmp_ps_mask(l0, l1, _CMP_EQ_OQ)
                & _mm512_cmp_ps_mask(l1, l2, _CMP_EQ_OQ));
            count += (uint64_t)fm_popcnt32(keep);
        }
        *done = i;
        return count;
    }
    #endif

    #if FM_AVX2
    static FM_TARGET_AVX2 uint64_t fm_gl_info_avx2(
            const float *gl, ptrdiff_t n, ptrdiff_t *done) {
        ptrdiff_t i = 0;
        uint64_t count = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 l0, l1, l2;
            FM_GL_LOAD8(gl + 3 * i, l0, l1, l2);
            const __m256 flat = _mm256_and_ps(
                _mm256_cmp_ps(l0, l1, _CMP_EQ_OQ),
                _mm256_cmp_ps(l1, l2, _CMP_EQ_OQ));
            const unsigned int keep = (unsigned int)(~_mm256_movemask_ps(flat) & 0xff);
            count += (uint64_t)fm_popcnt32(keep);
        }
        *done = i;
        return count;
    }
    #endif

    #if FM_NEON
    static inline uint64_t fm_gl_info_neon(const float *gl, ptrdiff_t n, ptrdiff_t *done) {
        ptrdiff_t i = 0;
        uint64_t count = 0;
        const uint32x4_t one = vdupq_n_u32(1);
        for (; i + 4 <= n; i += 4) {
            const float32x4x3_t g = vld3q_f32(gl + 3 * i);
            const uint32x4_t flat = vandq_u32(
                vceqq_f32(g.val[0], g.val[1]), vceqq_f32(g.val[1], g.val[2]));
            count += (uint64_t)vaddvq_u32(vbicq_u32(one, flat));
        }
        *done = i;
        return count;
    }
    #endif

    // Count non-flat genotype-likelihood triplets across SIMD tiers
    static inline uint64_t fm_gl_informative_count(const float *gl, ptrdiff_t n) {
        ptrdiff_t i = 0;
        uint64_t count = 0;
        #if FM_AVX512
        if (fm_avx512 && n >= 16) count = fm_gl_info_avx512(gl, n, &i);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 8 <= n) {
            ptrdiff_t d = 0;
            count += fm_gl_info_avx2(gl + 3 * i, n - i, &d);
            i += d;
        }
        #elif FM_NEON
        if (n >= 4) count = fm_gl_info_neon(gl, n, &i);
        #endif
        for (; i < n; ++i) {
            const float a = gl[3 * i], b = gl[3 * i + 1], c = gl[3 * i + 2];
            if (!(a == b && b == c)) ++count;
        }
        return count;
    }

    // Sum packed calls with byte lookup tables
    #if FM_AVX512 || FM_AVX2 || FM_NEON
    static inline void fm_freq_miss_byte(
            uint8_t byte, uint32_t *missing, const uint8_t *miss, ptrdiff_t j) {
        const uint8_t bits = miss[byte];
        if (bits) {
            missing[4 * j] += bits & 1;
            missing[4 * j + 1] += (bits >> 1) & 1;
            missing[4 * j + 2] += (bits >> 2) & 1;
            missing[4 * j + 3] += (bits >> 3) & 1;
        }
    }
    #endif

    #if FM_NEON
    static inline void fm_freq_miss(
            const uint8_t *row, uint32_t *missing, const uint8_t *miss,
            ptrdiff_t b, ptrdiff_t n) {
        for (ptrdiff_t j = b; j < b + n; ++j)
            fm_freq_miss_byte(row[j], missing, miss, j);
    }
    #endif

    #if FM_AVX512
    static inline FM_TARGET_AVX512 ptrdiff_t fm_freq_avx512(
            const uint8_t *row, uint32_t *missing, const uint8_t *miss,
            ptrdiff_t n, uint64_t *count, uint64_t *alleles) {
        const __m512i mask = _mm512_set1_epi8(15);
        const __m128i s = _mm_setr_epi8(4, 2, 3, 2, 2, 0, 1, 0, 3, 1, 2, 1, 2, 0, 1, 0);
        const __m128i a = _mm_setr_epi8(4, 2, 4, 4, 2, 0, 2, 2, 4, 2, 4, 4, 4, 2, 4, 4);
        const __m512i st = _mm512_broadcast_i32x4(s);
        const __m512i at = _mm512_broadcast_i32x4(a);
        const __m512i eight = _mm512_set1_epi8(8);
        const __m512i zero = _mm512_setzero_si512();
        __m512i sum = zero, obs = zero;
        const ptrdiff_t lim = n / 4;
        ptrdiff_t b = 0;
        while (b + 64 <= lim) {
            ptrdiff_t end = b + 30 * 64;
            if (end > lim) end = lim;
            __m512i sv = zero, sw = zero;
            for (; b + 64 <= end; b += 64) {
                const __m512i x = _mm512_loadu_si512((const void *)(row + b));
                const __m512i lo = _mm512_and_si512(x, mask);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask);
                const __m512i v = _mm512_add_epi8(
                    _mm512_shuffle_epi8(st, lo), _mm512_shuffle_epi8(st, hi));
                const __m512i w = _mm512_add_epi8(
                    _mm512_shuffle_epi8(at, lo), _mm512_shuffle_epi8(at, hi));
                sv = _mm512_add_epi8(sv, v);
                sw = _mm512_add_epi8(sw, w);
                if (missing) {
                    uint64_t mm = ~(uint64_t)_mm512_cmpeq_epi8_mask(w, eight);
                    while (mm) {
                        const int k = fm_ctz64(mm);
                        mm &= mm - 1;
                        fm_freq_miss_byte(row[b + k], missing, miss, b + k);
                    }
                }
            }
            sum = _mm512_add_epi64(sum, _mm512_sad_epu8(sv, zero));
            obs = _mm512_add_epi64(obs, _mm512_sad_epu8(sw, zero));
        }
        uint64_t z[8];
        _mm512_storeu_si512((void *)z, sum);
        *count = z[0] + z[1] + z[2] + z[3] + z[4] + z[5] + z[6] + z[7];
        _mm512_storeu_si512((void *)z, obs);
        *alleles = z[0] + z[1] + z[2] + z[3] + z[4] + z[5] + z[6] + z[7];
        return 4 * b;
    }
    #endif

    #if FM_AVX2
    static inline FM_TARGET_AVX2 ptrdiff_t fm_freq_avx2(
            const uint8_t *row, uint32_t *missing, const uint8_t *miss,
            ptrdiff_t n, uint64_t *count, uint64_t *alleles) {
        const __m256i mask = _mm256_set1_epi8(15);
        const __m128i s = _mm_setr_epi8(4, 2, 3, 2, 2, 0, 1, 0, 3, 1, 2, 1, 2, 0, 1, 0);
        const __m128i a = _mm_setr_epi8(4, 2, 4, 4, 2, 0, 2, 2, 4, 2, 4, 4, 4, 2, 4, 4);
        const __m256i st = _mm256_broadcastsi128_si256(s);
        const __m256i at = _mm256_broadcastsi128_si256(a);
        const __m256i eight = _mm256_set1_epi8(8);
        const __m256i zero = _mm256_setzero_si256();
        __m256i sum = zero, obs = zero;
        const ptrdiff_t lim = n / 4;
        ptrdiff_t b = 0;
        while (b + 32 <= lim) {
            ptrdiff_t end = b + 30 * 32;
            if (end > lim) end = lim;
            __m256i sv = zero, sw = zero;
            for (; b + 32 <= end; b += 32) {
                const __m256i x = _mm256_loadu_si256((const __m256i *)(row + b));
                const __m256i lo = _mm256_and_si256(x, mask);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask);
                const __m256i v = _mm256_add_epi8(
                    _mm256_shuffle_epi8(st, lo), _mm256_shuffle_epi8(st, hi));
                const __m256i w = _mm256_add_epi8(
                    _mm256_shuffle_epi8(at, lo), _mm256_shuffle_epi8(at, hi));
                sv = _mm256_add_epi8(sv, v);
                sw = _mm256_add_epi8(sw, w);
                if (missing) {
                    uint32_t mm = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(w, eight));
                    while (mm) {
                        const int k = fm_ctz32(mm);
                        mm &= mm - 1;
                        fm_freq_miss_byte(row[b + k], missing, miss, b + k);
                    }
                }
            }
            sum = _mm256_add_epi64(sum, _mm256_sad_epu8(sv, zero));
            obs = _mm256_add_epi64(obs, _mm256_sad_epu8(sw, zero));
        }
        uint64_t z[4];
        _mm256_storeu_si256((__m256i *)z, sum);
        *count = z[0] + z[1] + z[2] + z[3];
        _mm256_storeu_si256((__m256i *)z, obs);
        *alleles = z[0] + z[1] + z[2] + z[3];
        return 4 * b;
    }
    #endif

    #if FM_NEON
    static inline ptrdiff_t fm_freq_neon(
            const uint8_t *row, uint32_t *missing, const uint8_t *miss,
            ptrdiff_t n, uint64_t *count, uint64_t *alleles) {
        static const uint8_t st_a[16] = {
            4, 2, 3, 2, 2, 0, 1, 0, 3, 1, 2, 1, 2, 0, 1, 0
        };
        static const uint8_t at_a[16] = {
            4, 2, 4, 4, 2, 0, 2, 2, 4, 2, 4, 4, 4, 2, 4, 4
        };
        const uint8x16_t mask = vdupq_n_u8(15);
        const uint8x16_t st = vld1q_u8(st_a), at = vld1q_u8(at_a);
        uint64x2_t sum = vdupq_n_u64(0), obs = vdupq_n_u64(0);
        const ptrdiff_t lim = n / 4;
        ptrdiff_t b = 0;
        while (b + 16 <= lim) {
            ptrdiff_t end = b + 30 * 16;
            if (end > lim) end = lim;
            uint8x16_t sv = vdupq_n_u8(0), sw = vdupq_n_u8(0);
            for (; b + 16 <= end; b += 16) {
                const uint8x16_t x = vld1q_u8(row + b);
                const uint8x16_t lo = vandq_u8(x, mask), hi = vshrq_n_u8(x, 4);
                const uint8x16_t v = vaddq_u8(vqtbl1q_u8(st, lo), vqtbl1q_u8(st, hi));
                const uint8x16_t w = vaddq_u8(vqtbl1q_u8(at, lo), vqtbl1q_u8(at, hi));
                sv = vaddq_u8(sv, v);
                sw = vaddq_u8(sw, w);
                if (missing && vminvq_u8(w) != 8)
                    fm_freq_miss(row, missing, miss, b, 16);
            }
            sum = vpadalq_u32(sum, vpaddlq_u16(vpaddlq_u8(sv)));
            obs = vpadalq_u32(obs, vpaddlq_u16(vpaddlq_u8(sw)));
        }
        *count = vaddvq_u64(sum);
        *alleles = vaddvq_u64(obs);
        return 4 * b;
    }
    #endif

    static inline ptrdiff_t fm_freq(
            const uint8_t *row, uint32_t *missing, const uint8_t *miss,
            ptrdiff_t n, uint64_t *count, uint64_t *alleles) {
        ptrdiff_t i = 0;
        *count = 0;
        *alleles = 0;
        #if FM_AVX512
        if (fm_avx512 && n >= 256)
            i = fm_freq_avx512(row, missing, miss, n, count, alleles);
        #endif
        #if FM_AVX2
        if (fm_avx2 && n - i >= 128) {
            uint64_t c = 0, a = 0;
            i += fm_freq_avx2(
                row + (i >> 2), missing ? missing + i : NULL, miss, n - i, &c, &a);
            *count += c;
            *alleles += a;
        }
        #elif FM_NEON
        if (n >= 64) i = fm_freq_neon(row, missing, miss, n, count, alleles);
        #endif
        #if !FM_AVX512 && !FM_AVX2 && !FM_NEON
        (void)row;
        (void)missing;
        (void)miss;
        (void)n;
        #endif
        return i;
    }

    // Fault marker-owned pages before sample-owned packed contractions
    static inline void fm_touch_packed(
            const uint8_t *row, ptrdiff_t lo, ptrdiff_t hi) {
        const volatile uint8_t *p = row;
        for (ptrdiff_t j = lo; j < hi; j += 4096) {
            (void)p[j];
        }
        (void)p[hi];
    }

    // Read one float payload without fast-math sign or finiteness assumptions
    static inline uint32_t fm_float_bits(float x) {
        #if defined(__GNUC__) || defined(__clang__)
        uint32_t bits;
        memcpy(&bits, &x, sizeof(bits));
        __asm__("" : "+r"(bits));
        return bits;
        #else
        union { float f; uint32_t u; } v;
        v.f = x;
        return *(const volatile uint32_t *)&v.u;
        #endif
    }

    // Validate a likelihood triplet under fast-math
    static inline int fm_likelihood_triplet_valid(float a, float b, float c, int signed_zero) {
        const float v[3] = {a, b, c};
        for (int i = 0; i < 3; ++i) {
            const uint32_t bits = fm_float_bits(v[i]);
            if ((bits & 0x7f800000U) == 0x7f800000U
                    || ((bits & 0x80000000U)
                        && (!signed_zero || (bits & 0x7fffffffU) != 0U))) {
                return 0;
            }
        }
        const double s = (double)a + (double)b + (double)c;
        return s >= 0.999999 && s <= 1.000001;
    }

    // Store a validated likelihood with its sign bit clear for CUDA fold tags
    static inline void fm_store_likelihood(float *out, float x) {
        const uint32_t bits = fm_float_bits(x) & 0x7fffffffU;
        memcpy(out, &bits, sizeof(bits));
    }

    // Evaluate marker-by-sample allele probabilities with contiguous K vectorization
    #define FM_DEFINE_H_ROW(SFX, ATTR)                                             \
    static inline ATTR void fm_h_row##SFX(                                         \
            const double *__restrict Q, const double *__restrict p,                \
            double *__restrict h, size_t N, size_t K) {                            \
        if (K == 1) {                                                              \
            const double p0 = p[0];                                                \
            for (size_t i = 0; i < N; ++i) h[i] = p0 * Q[i];                       \
            return;                                                                \
        }                                                                          \
        if (K == 2) {                                                              \
            const double p0 = p[0], p1 = p[1];                                     \
            for (size_t i = 0; i < N; ++i) {                                       \
                h[i] = p0 * Q[2 * i] + p1 * Q[2 * i + 1];                          \
            }                                                                      \
            return;                                                                \
        }                                                                          \
        if (K == 3) {                                                              \
            const double p0 = p[0], p1 = p[1], p2 = p[2];                          \
            for (size_t i = 0; i < N; ++i) {                                       \
                const double *q = Q + 3 * i;                                       \
                h[i] = p0 * q[0] + p1 * q[1] + p2 * q[2];                          \
            }                                                                      \
            return;                                                                \
        }                                                                          \
        for (size_t i = 0; i < N; ++i) {                                           \
            const double *q = Q + i * K;                                           \
            double z = 0.0;                                                        \
            FM_OMP_SIMD(omp simd reduction(+:z))                                   \
            for (size_t k = 0; k < K; ++k) z += p[k] * q[k];                       \
            h[i] = z;                                                              \
        }                                                                          \
    }

    FM_INSTANTIATE_X86_FMA(FM_DEFINE_H_ROW)
    #undef FM_DEFINE_H_ROW

    static inline void fm_h_row(
            const double *__restrict Q, const double *__restrict p,
            double *__restrict h, size_t N, size_t K) {
        FM_DISPATCH_X86_FMA_VOID(fm_h_row, Q, p, h, N, K);
    }

    // Form one binomial probability without a missing-call branch
    static inline double fm_call_factor(int c, double h) {
        const double u = 1.0 - h;
        return c == 1 ? 1.0 : (c == 0 ? h : u) * (c == 3 ? u : h);
    }

    #if FM_AVX512
    // Form eight binomial factors and preserve the scalar fallback flags
    static inline FM_TARGET_AVX512 int fm_call_factors_avx512(
            const uint8_t *row, size_t n, const double *h, double *out) {
        const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i z = _mm256_setzero_si256();
        const __m256i onei = _mm256_set1_epi32(1), mask = _mm256_set1_epi32(3);
        const __m512d one = _mm512_set1_pd(1.0);
        const __m512i one_u = _mm512_set1_epi64(1);
        const __m512i lim_u = _mm512_set1_epi64(INT64_C(0x3fefffffffffffff));
        __mmask8 miss = 0, bad = 0;
        for (size_t i = 0; i < n; i += 8) {
            uint16_t b;
            memcpy(&b, row + (i >> 2), sizeof(b));
            const __m256i c = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(b), sh), mask);
            const __mmask8 m = _mm256_cmpeq_epi32_mask(c, onei);
            const __mmask8 even = _mm256_cmpeq_epi32_mask(_mm256_and_si256(c, onei), z);
            const __mmask8 hom = _mm256_cmpeq_epi32_mask(c, z);
            const __m512d p = _mm512_loadu_pd(h + i), u = _mm512_sub_pd(one, p);
            const __m512d x = _mm512_mask_mov_pd(u, even, p);
            const __m512d y = _mm512_mask_mov_pd(u, hom, p);
            const __m512d v = _mm512_mask_mov_pd(_mm512_mul_pd(x, y), m, one);
            _mm512_storeu_pd(out + i, v);
            miss |= m;
            __m512i bits = _mm512_castpd_si512(p);
            FM_BARRIER_512I(bits);
            bad |= _mm512_cmpge_epu64_mask(_mm512_sub_epi64(bits, one_u), lim_u);
        }
        return (miss != 0) | ((bad != 0) << 1);
    }
    #endif

    #if FM_AVX2
    // Form four binomial factors and preserve the scalar fallback flags
    static inline FM_TARGET_AVX2 int fm_call_factors_avx2(
            const uint8_t *row, size_t n, const double *h, double *out) {
        const __m128i sh = _mm_setr_epi32(0, 2, 4, 6), z = _mm_setzero_si128();
        const __m128i onei = _mm_set1_epi32(1), mask = _mm_set1_epi32(3);
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256i z64 = _mm256_setzero_si256();
        const __m256i hi64 = _mm256_set1_epi64x(INT64_C(0x3ff0000000000000));
        __m128i miss = z;
        __m256i ok = _mm256_set1_epi64x(-1);
        for (size_t i = 0; i < n; i += 4) {
            const __m128i c = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(row[i >> 2]), sh), mask);
            const __m128i m = _mm_cmpeq_epi32(c, onei);
            const __m128i even = _mm_cmpeq_epi32(_mm_and_si128(c, onei), z);
            const __m128i hom = _mm_cmpeq_epi32(c, z);
            const __m256d p = _mm256_loadu_pd(h + i), u = _mm256_sub_pd(one, p);
            const __m256d x = _mm256_blendv_pd(u, p,
                _mm256_castsi256_pd(_mm256_cvtepi32_epi64(even)));
            const __m256d y = _mm256_blendv_pd(u, p,
                _mm256_castsi256_pd(_mm256_cvtepi32_epi64(hom)));
            const __m256d v = _mm256_blendv_pd(_mm256_mul_pd(x, y), one,
                _mm256_castsi256_pd(_mm256_cvtepi32_epi64(m)));
            _mm256_storeu_pd(out + i, v);
            miss = _mm_or_si128(miss, m);
            __m256i bits = _mm256_castpd_si256(p);
            FM_BARRIER_256I(bits);
            const __m256i good = _mm256_and_si256(
                _mm256_cmpgt_epi64(bits, z64), _mm256_cmpgt_epi64(hi64, bits));
            ok = _mm256_and_si256(ok, good);
        }
        const int bad = _mm256_movemask_pd(_mm256_castsi256_pd(ok)) != 15;
        return (_mm_movemask_epi8(miss) != 0) | (bad << 1);
    }
    #endif

    #if FM_NEON
    // Form four binomial factors on NEON and preserve the scalar fallback flags
    static inline int fm_call_factors_neon(
            const uint8_t *row, size_t n, const double *h, double *out) {
        static const int64_t sh0_a[2] = {0, -2}, sh1_a[2] = {-4, -6};
        const float64x2_t one = vdupq_n_f64(1.0);
        const int64x2_t sh0 = vld1q_s64(sh0_a), sh1 = vld1q_s64(sh1_a);
        const uint64x2_t mask3 = vdupq_n_u64(3);
        const uint64x2_t z64 = vdupq_n_u64(0), one64 = vdupq_n_u64(1);
        const uint64x2_t lim_u = vdupq_n_u64(UINT64_C(0x3fefffffffffffff));
        uint64x2_t ok = vdupq_n_u64(~UINT64_C(0)), miss = z64;
        for (size_t i = 0; i < n; i += 4) {
            const uint64x2_t bv = vdupq_n_u64(row[i >> 2]);
            const uint64x2_t c0 = vandq_u64(vshlq_u64(bv, sh0), mask3);
            const uint64x2_t c1 = vandq_u64(vshlq_u64(bv, sh1), mask3);
            const float64x2_t p0 = vld1q_f64(h + i);
            const float64x2_t p1 = vld1q_f64(h + i + 2);
            const float64x2_t u0 = vsubq_f64(one, p0);
            const float64x2_t u1 = vsubq_f64(one, p1);
            const uint64x2_t ms0 = vceqq_u64(c0, one64), ms1 = vceqq_u64(c1, one64);
            const uint64x2_t ev0 = vceqq_u64(vandq_u64(c0, one64), z64);
            const uint64x2_t ev1 = vceqq_u64(vandq_u64(c1, one64), z64);
            const uint64x2_t hm0 = vceqq_u64(c0, z64), hm1 = vceqq_u64(c1, z64);
            miss = vorrq_u64(miss, vorrq_u64(ms0, ms1));
            vst1q_f64(out + i, vbslq_f64(ms0, one, vmulq_f64(
                vbslq_f64(ev0, p0, u0), vbslq_f64(hm0, p0, u0))));
            vst1q_f64(out + i + 2, vbslq_f64(ms1, one, vmulq_f64(
                vbslq_f64(ev1, p1, u1), vbslq_f64(hm1, p1, u1))));
            uint64x2_t b0 = vreinterpretq_u64_f64(p0);
            uint64x2_t b1 = vreinterpretq_u64_f64(p1);
            FM_BARRIER_NEON_U64(b0);
            FM_BARRIER_NEON_U64(b1);
            ok = vandq_u64(ok, vandq_u64(
                vcltq_u64(vsubq_u64(b0, one64), lim_u),
                vcltq_u64(vsubq_u64(b1, one64), lim_u)));
        }
        const int has_miss = (vgetq_lane_u64(miss, 0) | vgetq_lane_u64(miss, 1)) != 0;
        const int bad = (vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != ~UINT64_C(0);
        return has_miss | (bad << 1);
    }
    #endif

    static inline int fm_call_factors(
            const uint8_t *__restrict row, size_t start, size_t n,
            const double *__restrict h, double *__restrict out) {
        size_t i = 0;
        int bad = 0;
        for (; i < n && ((start + i) & 3); ++i) {
            const int c = (row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3;
            out[i] = fm_call_factor(c, h[i]);
            bad |= (c == 1) | (fm_unit_bad(h[i]) << 1);
        }
        #if FM_AVX512
        if (fm_avx512 && i + 8 <= n) {
            const size_t len = (n - i) & ~(size_t)7;
            bad |= fm_call_factors_avx512(row + ((start + i) >> 2), len, h + i, out + i);
            i += len;
        }
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 4 <= n) {
            const size_t len = (n - i) & ~(size_t)3;
            bad |= fm_call_factors_avx2(row + ((start + i) >> 2), len, h + i, out + i);
            i += len;
        }
        #elif FM_NEON
        if (i + 4 <= n) {
            const size_t len = (n - i) & ~(size_t)3;
            bad |= fm_call_factors_neon(row + ((start + i) >> 2), len, h + i, out + i);
            i += len;
        }
        #endif
        for (; i + 4 <= n; i += 4) {
            const uint8_t b = row[(start + i) >> 2];
            const int c0 = b & 3, c1 = (b >> 2) & 3, c2 = (b >> 4) & 3, c3 = b >> 6;
            out[i] = fm_call_factor(c0, h[i]);
            out[i + 1] = fm_call_factor(c1, h[i + 1]);
            out[i + 2] = fm_call_factor(c2, h[i + 2]);
            out[i + 3] = fm_call_factor(c3, h[i + 3]);
            bad |= (c0 == 1) | (c1 == 1) | (c2 == 1) | (c3 == 1);
            bad |= (fm_unit_bad(h[i]) | fm_unit_bad(h[i + 1])
                    | fm_unit_bad(h[i + 2]) | fm_unit_bad(h[i + 3])) << 1;
        }
        for (; i < n; ++i) {
            const int c = (row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3;
            out[i] = fm_call_factor(c, h[i]);
            bad |= (c == 1) | (fm_unit_bad(h[i]) << 1);
        }
        return bad;
    }

    // Evaluate genotype-likelihood marginal probabilities in FP64 with SIMD dispatch
    #if FM_AVX512
    static inline FM_TARGET_AVX512 size_t fm_gl_factors_avx512(
            const float *gl, size_t n, double *h) {
        size_t i = 0;
        const __m512d lo = _mm512_set1_pd(1e-5), hi = _mm512_set1_pd(1.0 - 1e-5);
        const __m512d one = _mm512_set1_pd(1.0), two = _mm512_set1_pd(2.0);
        const __m512d floor = _mm512_set1_pd(1e-300);
        const __m512i exp_mask = _mm512_set1_epi64(0x7ff0000000000000LL);
        const __m512i qnan_i = _mm512_set1_epi64(0x7ff8000000000000LL);
        for (; i + 8 <= n; i += 8) {
            __m256 f0, f1, f2;
            FM_GL_LOAD8(gl + 3 * i, f0, f1, f2);
            const __mmask8 flat = _mm256_cmp_ps_mask(f0, f1, _CMP_EQ_OQ)
                & _mm256_cmp_ps_mask(f1, f2, _CMP_EQ_OQ);
            const __m512d l0 = _mm512_cvtps_pd(f0);
            const __m512d l1 = _mm512_cvtps_pd(f1);
            const __m512d l2 = _mm512_cvtps_pd(f2);
            __m512i bits = _mm512_castpd_si512(_mm512_loadu_pd(h + i));
            FM_BARRIER_512I(bits);
            const __mmask8 bad = _mm512_cmpeq_epi64_mask(
                _mm512_and_si512(bits, exp_mask), exp_mask);
            const __m512d raw_h = _mm512_castsi512_pd(bits);
            const __m512d p = _mm512_min_pd(hi, _mm512_max_pd(lo, raw_h));
            const __m512d u = _mm512_sub_pd(one, p);
            const __m512d val = _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(_mm512_mul_pd(l0, u), u),
                    _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(two, l1), p), u)),
                _mm512_mul_pd(_mm512_mul_pd(l2, p), p));
            const __m512d res = _mm512_max_pd(floor, _mm512_mask_blend_pd(flat, val, l0));
            const __m512i out_i = _mm512_mask_blend_epi64(
                (const __mmask8)(bad & ~flat), _mm512_castpd_si512(res), qnan_i);
            _mm512_storeu_pd(h + i, _mm512_castsi512_pd(out_i));
        }
        return i;
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_GL_FACTORS_AVX2(SFX, ATTR)                                     \
    static inline ATTR size_t fm_gl_factors##SFX(                                    \
            const float *gl, size_t n, double *h) {                                  \
        size_t i = 0;                                                                \
        const __m256d lo = _mm256_set1_pd(1e-5), hi = _mm256_set1_pd(1.0 - 1e-5);    \
        const __m256d one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0);          \
        const __m256d floor = _mm256_set1_pd(1e-300);                                \
        const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);           \
        const __m256i qnan_i = _mm256_set1_epi64x(0x7ff8000000000000LL);             \
        for (; i + 4 <= n; i += 4) {                                                 \
            __m128 f0, f1, f2;                                                       \
            FM_GL_LOAD4(gl + 3 * i, f0, f1, f2);                                     \
            const __m256d l0 = _mm256_cvtps_pd(f0);                                  \
            const __m256d l1 = _mm256_cvtps_pd(f1);                                  \
            const __m256d l2 = _mm256_cvtps_pd(f2);                                  \
            const __m256d flat = _mm256_and_pd(                                      \
                _mm256_cmp_pd(l0, l1, _CMP_EQ_OQ),                                   \
                _mm256_cmp_pd(l1, l2, _CMP_EQ_OQ));                                  \
            __m256i bits = _mm256_castpd_si256(_mm256_loadu_pd(h + i));              \
            FM_BARRIER_256I(bits);                                                   \
            const __m256i bad = _mm256_cmpeq_epi64(                                  \
                _mm256_and_si256(bits, exp_mask), exp_mask);                         \
            const __m256d raw_h = _mm256_castsi256_pd(bits);                         \
            const __m256d p = _mm256_min_pd(hi, _mm256_max_pd(lo, raw_h));           \
            const __m256d u = _mm256_sub_pd(one, p);                                 \
            const __m256d val = _mm256_add_pd(                                       \
                _mm256_add_pd(                                                       \
                    _mm256_mul_pd(_mm256_mul_pd(l0, u), u),                          \
                    _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(two, l1), p), u)),     \
                _mm256_mul_pd(_mm256_mul_pd(l2, p), p));                             \
            const __m256d res = _mm256_max_pd(floor, _mm256_blendv_pd(val, l0, flat)); \
            const __m256i sel = _mm256_andnot_si256(_mm256_castpd_si256(flat), bad); \
            const __m256i out_i = _mm256_blendv_epi8(                                \
                _mm256_castpd_si256(res), qnan_i, sel);                              \
            _mm256_storeu_pd(h + i, _mm256_castsi256_pd(out_i));                     \
        }                                                                            \
        return i;                                                                    \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_GL_FACTORS_AVX2)
    #undef FM_DEFINE_GL_FACTORS_AVX2
    #endif

    #if FM_NEON
    static inline size_t fm_gl_factors_neon(const float *gl, size_t n, double *h) {
        size_t i = 0;
        const float64x2_t lo = vdupq_n_f64(1e-5), hi = vdupq_n_f64(1.0 - 1e-5);
        const float64x2_t one = vdupq_n_f64(1.0), two = vdupq_n_f64(2.0);
        const float64x2_t floor = vdupq_n_f64(1e-300);
        const uint64x2_t exp_mask = vdupq_n_u64(UINT64_C(0x7ff0000000000000));
        const uint64x2_t qnan_u = vdupq_n_u64(UINT64_C(0x7ff8000000000000));
        for (; i + 4 <= n; i += 4) {
            const float32x4x3_t g = vld3q_f32(gl + 3 * i);
            for (int half = 0; half < 2; ++half) {
                const float64x2_t l0 = vcvt_f64_f32(
                    half ? vget_high_f32(g.val[0]) : vget_low_f32(g.val[0]));
                const float64x2_t l1 = vcvt_f64_f32(
                    half ? vget_high_f32(g.val[1]) : vget_low_f32(g.val[1]));
                const float64x2_t l2 = vcvt_f64_f32(
                    half ? vget_high_f32(g.val[2]) : vget_low_f32(g.val[2]));
                const uint64x2_t flat = vandq_u64(vceqq_f64(l0, l1), vceqq_f64(l1, l2));
                uint64x2_t bits = vreinterpretq_u64_f64(vld1q_f64(h + i + 2 * half));
                FM_BARRIER_NEON_U64(bits);
                const uint64x2_t bad = vceqq_u64(vandq_u64(bits, exp_mask), exp_mask);
                const float64x2_t raw_h = vreinterpretq_f64_u64(bits);
                const float64x2_t p = vminq_f64(vmaxq_f64(raw_h, lo), hi);
                const float64x2_t u = vsubq_f64(one, p);
                const float64x2_t val = vaddq_f64(
                    vaddq_f64(
                        vmulq_f64(vmulq_f64(l0, u), u),
                        vmulq_f64(vmulq_f64(vmulq_f64(two, l1), p), u)),
                    vmulq_f64(vmulq_f64(l2, p), p));
                const float64x2_t res = vmaxq_f64(vbslq_f64(flat, l0, val), floor);
                const uint64x2_t out_u = vbslq_u64(
                    vbicq_u64(bad, flat), qnan_u, vreinterpretq_u64_f64(res));
                vst1q_f64(h + i + 2 * half, vreinterpretq_f64_u64(out_u));
            }
        }
        return i;
    }
    #endif

    static inline void fm_gl_factors(const float *gl, size_t n, double *h) {
        size_t i = 0;
        #if FM_AVX512
        if (fm_avx512) i = fm_gl_factors_avx512(gl, n, h);
        #endif
        #if FM_AVX2
        if (fm_avx2 && i + 4 <= n)
            i += FM_CALL_AVX2_FMA(fm_gl_factors, gl + 3 * i, n - i, h + i);
        #elif FM_NEON
        i = fm_gl_factors_neon(gl, n, h);
        #endif
        for (; i < n; ++i) {
            const float f0 = gl[3 * i], f1 = gl[3 * i + 1], f2 = gl[3 * i + 2];
            const double l0 = (double)f0;
            if (f0 == f1 && f1 == f2) {
                h[i] = fmax(l0, 1e-300);
            } else if (fm_isfinite64(h[i])) {
                const double p = fmax(1e-5, fmin(h[i], 1.0 - 1e-5));
                const double u = 1.0 - p;
                const double val = l0 * u * u + 2.0 * (double)f1 * p * u + (double)f2 * p * p;
                const int tag = fm_nonfinite_tag(val);
                h[i] = (tag & 4) ? fm_qnan()
                    : (tag == 2 ? val : (tag == 1 ? 1e-300 : fmax(val, 1e-300)));
            } else {
                h[i] = fm_qnan();
            }
        }
    }

    // Sweep one unmasked likelihood row in FP64 for pooled frequency estimation
    #if FM_AVX512
    static inline FM_TARGET_AVX512 ptrdiff_t fm_gl_freq_avx512(
            const float *gl, ptrdiff_t n, double uu, double pu2, double pp,
            int count_obs, double *total, ptrdiff_t *obs) {
        const __m512d vuu = _mm512_set1_pd(uu), vpu2 = _mm512_set1_pd(pu2);
        const __m512d vpp = _mm512_set1_pd(pp), eps = _mm512_set1_pd(1e-300);
        const __m512d one = _mm512_set1_pd(1.0);
        __m512d sum = _mm512_setzero_pd(), cnt = _mm512_setzero_pd();
        ptrdiff_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 f0, f1, f2;
            FM_GL_LOAD8(gl + 3 * i, f0, f1, f2);
            const __mmask8 keep = (const __mmask8)~(
                _mm256_cmp_ps_mask(f0, f1, _CMP_EQ_OQ)
                & _mm256_cmp_ps_mask(f1, f2, _CMP_EQ_OQ));
            const __m512d w0 = _mm512_mul_pd(_mm512_cvtps_pd(f0), vuu);
            const __m512d w1 = _mm512_mul_pd(_mm512_cvtps_pd(f1), vpu2);
            const __m512d w2 = _mm512_mul_pd(_mm512_cvtps_pd(f2), vpp);
            const __m512d den = _mm512_max_pd(_mm512_add_pd(_mm512_add_pd(w0, w1), w2), eps);
            const __m512d num = _mm512_add_pd(w1, _mm512_add_pd(w2, w2));
            sum = _mm512_mask_add_pd(sum, keep, sum, _mm512_div_pd(num, den));
            if (count_obs) cnt = _mm512_mask_add_pd(cnt, keep, cnt, one);
        }
        double buf[8];
        _mm512_storeu_pd(buf, sum);
        *total += (buf[0] + buf[1]) + (buf[2] + buf[3]) + (buf[4] + buf[5]) + (buf[6] + buf[7]);
        if (count_obs) {
            _mm512_storeu_pd(buf, cnt);
            *obs += (ptrdiff_t)((buf[0] + buf[1]) + (buf[2] + buf[3])
                                + (buf[4] + buf[5]) + (buf[6] + buf[7]));
        }
        return i;
    }
    #endif

    #if FM_AVX2
    #define FM_DEFINE_GL_FREQ_AVX2(SFX, ATTR)                                            \
    static inline ATTR ptrdiff_t fm_gl_freq##SFX(                                        \
            const float *gl, ptrdiff_t n, double uu, double pu2, double pp,              \
            int count_obs, double *total, ptrdiff_t *obs) {                              \
        const __m256d vuu = _mm256_set1_pd(uu), vpu2 = _mm256_set1_pd(pu2);              \
        const __m256d vpp = _mm256_set1_pd(pp), eps = _mm256_set1_pd(1e-300);            \
        const __m256d one = _mm256_set1_pd(1.0);                                         \
        __m256d sum = _mm256_setzero_pd(), cnt = _mm256_setzero_pd();                    \
        ptrdiff_t i = 0;                                                                 \
        for (; i + 4 <= n; i += 4) {                                                     \
            __m128 f0, f1, f2;                                                           \
            FM_GL_LOAD4(gl + 3 * i, f0, f1, f2);                                         \
            const __m256d l0 = _mm256_cvtps_pd(f0);                                      \
            const __m256d l1 = _mm256_cvtps_pd(f1);                                      \
            const __m256d l2 = _mm256_cvtps_pd(f2);                                      \
            const __m256d flat = _mm256_and_pd(                                          \
                _mm256_cmp_pd(l0, l1, _CMP_EQ_OQ), _mm256_cmp_pd(l1, l2, _CMP_EQ_OQ));   \
            const __m256d w0 = _mm256_mul_pd(l0, vuu);                                   \
            const __m256d w1 = _mm256_mul_pd(l1, vpu2);                                  \
            const __m256d w2 = _mm256_mul_pd(l2, vpp);                                   \
            const __m256d den = _mm256_max_pd(                                           \
                _mm256_add_pd(_mm256_add_pd(w0, w1), w2), eps);                          \
            const __m256d num = _mm256_add_pd(w1, _mm256_add_pd(w2, w2));                \
            sum = _mm256_add_pd(sum, _mm256_andnot_pd(flat, _mm256_div_pd(num, den)));   \
            if (count_obs) cnt = _mm256_add_pd(cnt, _mm256_andnot_pd(flat, one));        \
        }                                                                                \
        double buf[4];                                                                   \
        _mm256_storeu_pd(buf, sum);                                                      \
        *total += (buf[0] + buf[1]) + (buf[2] + buf[3]);                                 \
        if (count_obs) {                                                                 \
            _mm256_storeu_pd(buf, cnt);                                                  \
            *obs += (ptrdiff_t)((buf[0] + buf[1]) + (buf[2] + buf[3]));                  \
        }                                                                                \
        return i;                                                                        \
    }
    FM_DEFINE_AVX2_FMA(FM_DEFINE_GL_FREQ_AVX2)
    #undef FM_DEFINE_GL_FREQ_AVX2
    #endif

    #if FM_NEON
    static inline ptrdiff_t fm_gl_freq_neon(
            const float *gl, ptrdiff_t n, double uu, double pu2, double pp,
            int count_obs, double *total, ptrdiff_t *obs) {
        const float64x2_t vuu = vdupq_n_f64(uu), vpu2 = vdupq_n_f64(pu2);
        const float64x2_t vpp = vdupq_n_f64(pp), eps = vdupq_n_f64(1e-300);
        const float64x2_t one = vdupq_n_f64(1.0), zero = vdupq_n_f64(0.0);
        float64x2_t sum = zero, cnt = zero;
        ptrdiff_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const float32x4x3_t g = vld3q_f32(gl + 3 * i);
            for (int half = 0; half < 2; ++half) {
                const float64x2_t l0 = vcvt_f64_f32(
                    half ? vget_high_f32(g.val[0]) : vget_low_f32(g.val[0]));
                const float64x2_t l1 = vcvt_f64_f32(
                    half ? vget_high_f32(g.val[1]) : vget_low_f32(g.val[1]));
                const float64x2_t l2 = vcvt_f64_f32(
                    half ? vget_high_f32(g.val[2]) : vget_low_f32(g.val[2]));
                const uint64x2_t flat = vandq_u64(vceqq_f64(l0, l1), vceqq_f64(l1, l2));
                const float64x2_t w0 = vmulq_f64(l0, vuu);
                const float64x2_t w1 = vmulq_f64(l1, vpu2);
                const float64x2_t w2 = vmulq_f64(l2, vpp);
                const float64x2_t den = vmaxnmq_f64(vaddq_f64(vaddq_f64(w0, w1), w2), eps);
                const float64x2_t num = vaddq_f64(w1, vaddq_f64(w2, w2));
                sum = vaddq_f64(sum, vbslq_f64(flat, zero, vdivq_f64(num, den)));
                if (count_obs) cnt = vaddq_f64(cnt, vbslq_f64(flat, zero, one));
            }
        }
        *total += vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1);
        if (count_obs) *obs += (ptrdiff_t)(vgetq_lane_f64(cnt, 0) + vgetq_lane_f64(cnt, 1));
        return i;
    }
    #endif

    static inline double fm_gl_freq_row(
            const float *gl, ptrdiff_t n, float empty, uint64_t *obs) {
        double p = 0.3;
        ptrdiff_t count = 0;
        for (int it = 0; it < 20; ++it) {
            const double u = 1.0 - p, uu = u * u, pu2 = 2.0 * p * u, pp = p * p;
            double total = 0.0;
            ptrdiff_t i = 0;
            #if FM_AVX512
            if (fm_avx512)
                i = fm_gl_freq_avx512(gl, n, uu, pu2, pp, it == 0, &total, &count);
            #endif
            #if FM_AVX2
            if (fm_avx2 && i + 4 <= n)
                i += FM_CALL_AVX2_FMA(
                    fm_gl_freq, gl + 3 * i, n - i, uu, pu2, pp, it == 0, &total, &count);
            #elif FM_NEON
            i = fm_gl_freq_neon(gl, n, uu, pu2, pp, it == 0, &total, &count);
            #endif
            for (; i < n; ++i) {
                const float f0 = gl[3 * i], f1 = gl[3 * i + 1], f2 = gl[3 * i + 2];
                if (f0 == f1 && f1 == f2) continue;
                if (it == 0) count += 1;
                const double w0 = (double)f0 * uu, w1 = (double)f1 * pu2, w2 = (double)f2 * pp;
                total += (w1 + 2.0 * w2) / fmax(w0 + w1 + w2, 1e-300);
            }
            if (it == 0 && obs != NULL) *obs = (uint64_t)count;
            if (count == 0) return (double)empty;
            const double p1 = fmax(1e-5, fmin(total / (2.0 * (double)count), 1.0 - 1e-5));
            if (fabs(p1 - p) <= 1e-8) return p1;
            p = p1;
        }
        return p;
    }

    // Specialize ZAL history depths 1..3 as serial slice kernels outside OpenMP
    #define FM_ZAL_SLICE_1(U, V, BEG, END, WT_DECL, WT_MUL, STEP)                       \
        const float *__restrict u0 = (U), *__restrict v0 = (V);                         \
        double a00 = acc[0], b0 = acc[9];                                               \
        for (size_t m = (BEG); m < (END); ++m) {                                        \
            WT_DECL                                                                     \
            for (size_t c = 0; c < (STEP); ++c) {                                       \
                const size_t j = m * (STEP) + c;                                        \
                const double x0 = (double)u0[j];                                        \
                const double w0 = WT_MUL x0;                                            \
                b0 -= w0 * x0;                                                          \
                a00 += w0 * (double)(u0[j] - v0[j]);                                    \
            }                                                                           \
        }                                                                               \
        acc[0] = a00; acc[9] = b0;

    #define FM_ZAL_LOOP_2(BEG, END, WT_DECL, WT_MUL, STEP, REF)                         \
        for (size_t m = (BEG); m < (END); ++m) {                                        \
            WT_DECL                                                                     \
            for (size_t c = 0; c < (STEP); ++c) {                                       \
                const size_t j = m * (STEP) + c;                                        \
                const double x0 = (double)u0[j], x1 = (double)u1[j];                    \
                const double d0 = (double)(u0[j] - v0[j]);                              \
                const double d1 = (double)(u1[j] - v1[j]);                              \
                const double w0 = WT_MUL x0, w1 = WT_MUL x1;                            \
                b0 -= w0 * (REF); b1 -= w1 * (REF);                                     \
                a00 += w0 * d0; a01 += w0 * d1;                                         \
                a10 += w1 * d0; a11 += w1 * d1;                                         \
            }                                                                           \
        }

    #define FM_ZAL_SLICE_2(U, V, J, BEG, END, WT_DECL, WT_MUL, STEP)                    \
        const float *__restrict u0 = (U), *__restrict u1 = (U) + (J);                   \
        const float *__restrict v0 = (V), *__restrict v1 = (V) + (J);                   \
        double a00 = acc[0], a01 = acc[1], a10 = acc[3], a11 = acc[4];                  \
        double b0 = acc[9], b1 = acc[10];                                               \
        if (sel == 0) {                                                                 \
            FM_ZAL_LOOP_2(BEG, END, WT_DECL, WT_MUL, STEP, x0)                          \
        } else {                                                                        \
            FM_ZAL_LOOP_2(BEG, END, WT_DECL, WT_MUL, STEP, x1)                          \
        }                                                                               \
        acc[0] = a00; acc[1] = a01; acc[3] = a10; acc[4] = a11;                         \
        acc[9] = b0; acc[10] = b1;

    #define FM_ZAL_LOOP_3(BEG, END, WT_DECL, WT_MUL, STEP, REF)                         \
        for (size_t m = (BEG); m < (END); ++m) {                                        \
            WT_DECL                                                                     \
            for (size_t c = 0; c < (STEP); ++c) {                                       \
                const size_t j = m * (STEP) + c;                                        \
                const double x0 = (double)u0[j], x1 = (double)u1[j], x2 = (double)u2[j]; \
                const double d0 = (double)(u0[j] - v0[j]);                              \
                const double d1 = (double)(u1[j] - v1[j]);                              \
                const double d2 = (double)(u2[j] - v2[j]);                              \
                const double w0 = WT_MUL x0, w1 = WT_MUL x1, w2 = WT_MUL x2;            \
                b0 -= w0 * (REF); b1 -= w1 * (REF); b2 -= w2 * (REF);                   \
                a00 += w0 * d0; a01 += w0 * d1; a02 += w0 * d2;                         \
                a10 += w1 * d0; a11 += w1 * d1; a12 += w1 * d2;                         \
                a20 += w2 * d0; a21 += w2 * d1; a22 += w2 * d2;                         \
            }                                                                           \
        }

    #define FM_ZAL_SLICE_3(U, V, J, BEG, END, WT_DECL, WT_MUL, STEP)                    \
        const float *__restrict u0 = (U), *__restrict u1 = (U) + (J);                   \
        const float *__restrict u2 = (U) + 2 * (J);                                     \
        const float *__restrict v0 = (V), *__restrict v1 = (V) + (J);                   \
        const float *__restrict v2 = (V) + 2 * (J);                                     \
        double a00 = acc[0], a01 = acc[1], a02 = acc[2];                                \
        double a10 = acc[3], a11 = acc[4], a12 = acc[5];                                \
        double a20 = acc[6], a21 = acc[7], a22 = acc[8];                                \
        double b0 = acc[9], b1 = acc[10], b2 = acc[11];                                 \
        if (sel == 0) {                                                                 \
            FM_ZAL_LOOP_3(BEG, END, WT_DECL, WT_MUL, STEP, x0)                          \
        } else if (sel == 1) {                                                          \
            FM_ZAL_LOOP_3(BEG, END, WT_DECL, WT_MUL, STEP, x1)                          \
        } else {                                                                        \
            FM_ZAL_LOOP_3(BEG, END, WT_DECL, WT_MUL, STEP, x2)                          \
        }                                                                               \
        acc[0] = a00; acc[1] = a01; acc[2] = a02;                                       \
        acc[3] = a10; acc[4] = a11; acc[5] = a12;                                       \
        acc[6] = a20; acc[7] = a21; acc[8] = a22;                                       \
        acc[9] = b0; acc[10] = b1; acc[11] = b2;

    #define FM_DEFINE_ZAL_SET(SFX, ATTR)                                                \
    static inline ATTR void fm_zal_slice##SFX(                                          \
            const float *u, const float *v, size_t stride,                              \
            size_t beg, size_t end, int depth, int sel, double *acc) {                  \
        if (depth == 1) {                                                               \
            FM_ZAL_SLICE_1(u, v, beg, end, , , 1)                                       \
        } else if (depth == 2) {                                                        \
            FM_ZAL_SLICE_2(u, v, stride, beg, end, , , 1)                               \
        } else {                                                                        \
            FM_ZAL_SLICE_3(u, v, stride, beg, end, , , 1)                               \
        }                                                                               \
    }                                                                                   \
    static inline ATTR void fm_zal_slice_w##SFX(                                        \
            const float *u, const float *v, size_t stride,                              \
            size_t beg, size_t end, int depth, int sel,                                 \
            const uint32_t *weights, size_t K, double *acc) {                           \
        if (depth == 1) {                                                               \
            FM_ZAL_SLICE_1(                                                             \
                u, v, beg, end,                                                         \
                const double wt = (double)weights[m]; if (wt == 0.0) continue;,         \
                wt *, K)                                                                \
        } else if (depth == 2) {                                                        \
            FM_ZAL_SLICE_2(                                                             \
                u, v, stride, beg, end,                                                 \
                const double wt = (double)weights[m]; if (wt == 0.0) continue;,         \
                wt *, K)                                                                \
        } else {                                                                        \
            FM_ZAL_SLICE_3(                                                             \
                u, v, stride, beg, end,                                                 \
                const double wt = (double)weights[m]; if (wt == 0.0) continue;,         \
                wt *, K)                                                                \
        }                                                                               \
    }

    FM_INSTANTIATE_X86_FMA(FM_DEFINE_ZAL_SET)
    #undef FM_DEFINE_ZAL_SET
    #undef FM_ZAL_SLICE_1
    #undef FM_ZAL_LOOP_2
    #undef FM_ZAL_SLICE_2
    #undef FM_ZAL_LOOP_3
    #undef FM_ZAL_SLICE_3

    static inline void fm_zal_span(size_t n, size_t tid, size_t nt, size_t *beg, size_t *end) {
        const size_t q = n / nt, r = n % nt;
        *beg = tid * q + (tid < r ? tid : r);
        *end = *beg + q + (tid < r ? 1 : 0);
    }

    static inline void fm_zal_run(
            const float *up, const float *vp, size_t jp,
            const float *uq, const float *vq, size_t jq,
            int depth, int sel, double *gram, double *rhs,
            const uint32_t *weights, size_t K) {
        double a00 = 0.0, a01 = 0.0, a02 = 0.0;
        double a10 = 0.0, a11 = 0.0, a12 = 0.0;
        double a20 = 0.0, a21 = 0.0, a22 = 0.0;
        double b0 = 0.0, b1 = 0.0, b2 = 0.0;
        const size_t np = weights != NULL ? jp / K : jp;
        #ifdef _OPENMP
        #pragma omp parallel reduction(+:a00,a01,a02,a10,a11,a12,a20,a21,a22,b0,b1,b2)
        #endif
        {
            #ifdef _OPENMP
            const size_t tid = (size_t)omp_get_thread_num();
            const size_t nt = (size_t)omp_get_num_threads();
            #else
            const size_t tid = 0, nt = 1;
            #endif
            size_t bp = 0, ep = 0, bq = 0, eq = 0;
            double acc[12] = {0.0};
            if (np > 0) {
                fm_zal_span(np, tid, nt, &bp, &ep);
                if (bp < ep) {
                    if (weights != NULL) {
                        FM_DISPATCH_X86_FMA_VOID(
                            fm_zal_slice_w, up, vp, jp, bp, ep, depth, sel, weights, K, acc);
                    } else {
                        FM_DISPATCH_X86_FMA_VOID(
                            fm_zal_slice, up, vp, jp, bp, ep, depth, sel, acc);
                    }
                }
            }
            if (jq > 0) {
                fm_zal_span(jq, tid, nt, &bq, &eq);
                if (bq < eq) {
                    FM_DISPATCH_X86_FMA_VOID(fm_zal_slice, uq, vq, jq, bq, eq, depth, sel, acc);
                }
            }
            a00 += acc[0]; a01 += acc[1]; a02 += acc[2];
            a10 += acc[3]; a11 += acc[4]; a12 += acc[5];
            a20 += acc[6]; a21 += acc[7]; a22 += acc[8];
            b0 += acc[9]; b1 += acc[10]; b2 += acc[11];
        }
        if (depth == 1) {
            gram[0] = a00; rhs[0] = b0;
        } else if (depth == 2) {
            gram[0] = a00; gram[1] = a01; gram[2] = a10; gram[3] = a11;
            rhs[0] = b0; rhs[1] = b1;
        } else {
            gram[0] = a00; gram[1] = a01; gram[2] = a02;
            gram[3] = a10; gram[4] = a11; gram[5] = a12;
            gram[6] = a20; gram[7] = a21; gram[8] = a22;
            rhs[0] = b0; rhs[1] = b1; rhs[2] = b2;
        }
    }
    """
    int fm_fixed_supported() noexcept nogil
    int fm_fixed_valid(const f64*, size_t) noexcept nogil
    void fm_fixed_row(const f64*, u8*, size_t, u8) noexcept nogil
    int fm_projection_space(u8) noexcept nogil
    int fm_projection_row(const u8*, const u8*, f64*, size_t, int) noexcept nogil
    int fm_align_projection_tokens(
        const u8*, const u8*, const u8*, size_t, const u8*, size_t, const u8*, size_t, int
    ) noexcept nogil
    int fm_align_projection_line(
        const u8*, const u8*, const u8*, const u8*, int, int
    ) noexcept nogil
    ctypedef struct fm_meta_span:
        uint32_t[3] off
        uint32_t[3] len
        size_t prefix
    int fm_parse_meta_line(const u8*, const u8*, int, fm_meta_span*) noexcept nogil
    void fm_write_annotated_row(
        const u8*, const fm_meta_span*, const f64*, u8*, size_t, int
    ) noexcept nogil
    uint64_t fm_gl_informative_count(const f32*, Py_ssize_t) noexcept nogil
    Py_ssize_t fm_freq(
        const u8*, u32*, const u8*, Py_ssize_t, uint64_t*, uint64_t*
    ) noexcept nogil
    void fm_touch_packed(const u8*, Py_ssize_t, Py_ssize_t) noexcept nogil
    int fm_likelihood_triplet_valid(f32, f32, f32, int) noexcept nogil
    void fm_store_likelihood(f32*, f32) noexcept nogil
    void fm_init_decimal_scale(f64*) noexcept nogil
    void fm_blas_threads_apple(int) noexcept nogil
    void fm_h_row(const f64*, const f64*, f64*, size_t, size_t) noexcept nogil
    int fm_call_factors(const u8*, size_t, size_t, const f64*, f64*) noexcept nogil
    void fm_gl_factors(const f32*, size_t, f64*) noexcept nogil
    f64 fm_gl_freq_row(const f32*, Py_ssize_t, f32, uint64_t*) noexcept nogil
    void fm_zal_run(
        const f32*, const f32*, size_t, const f32*, const f32*, size_t,
        int, int, f64*, f64*, const u32*, size_t
    ) noexcept nogil

# Cache packed allele sums, observed alleles and missing bits
cdef u8[256] _PACKED_SUM
cdef u8[256] _PACKED_ALLELES
cdef u8[256] _PACKED_MISS
for _b in range(256):
    _PACKED_SUM[_b] = 0
    _PACKED_ALLELES[_b] = 0
    _PACKED_MISS[_b] = 0
    for _i in range(4):
        _c = (_b >> (2 * _i)) & 3
        if _c == 1:
            _PACKED_MISS[_b] |= 1 << _i
        else:
            _PACKED_SUM[_b] += 2 if _c == 0 else 1 if _c == 2 else 0
            _PACKED_ALLELES[_b] += 2
del _b, _i, _c

# Cache decimal scales once for scientific-notation likelihoods
cdef f64[617] _DECIMAL_SCALE
fm_init_decimal_scale(_DECIMAL_SCALE)

cdef const f64 DEV_MIN = 1e-10

# Keep blocks divisible by four for packed byte offsets
cdef const Py_ssize_t LIKELIHOOD_SAMPLE_BLOCK = 4_096
cdef const size_t SHARED_SCRATCH_BYTES = 536_870_912


### Raise a native allocation error
cdef int _memoryError() except -1 nogil:
    with gil:
        raise MemoryError("Unable to allocate shared kernel workspace")


### Raise a native input validation error
cdef int _valueError(const char* msg) except -1 nogil:
    with gil:
        raise ValueError(msg.decode("ascii"))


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


### Clamp one likelihood probability away from zero
cdef inline f64 _clampD(f64 a) noexcept nogil:
    return fmax(DEV_MIN, a)


### Estimate one packed frequency and optionally count sample missingness
cdef inline f32 _packedFrequency(
        const u8* row, u32* missing,
        const Py_ssize_t N, const f32 empty, bint freq=True
    ) noexcept nogil:
    cdef:
        u8 byte, geno, bits
        Py_ssize_t i = 0
        uint64_t count = 0
        uint64_t alleles = 0

    i = fm_freq(row, missing, &_PACKED_MISS[0], N, &count, &alleles)

    # Sum four adjacent samples with compact byte tables
    while i + 4 <= N:
        byte = row[i >> 2]
        count += _PACKED_SUM[byte]
        alleles += _PACKED_ALLELES[byte]
        if missing is not NULL:
            bits = _PACKED_MISS[byte]
            if bits:
                missing[i] += bits & 1
                missing[i + 1] += (bits >> 1) & 1
                missing[i + 2] += (bits >> 2) & 1
                missing[i + 3] += (bits >> 3) & 1
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        if geno != 9:
            count += geno
            alleles += 2
        elif missing is not NULL:
            missing[i] += 1
        i += 1
    if not freq:
        return empty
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
        Py_ssize_t off = 0, i, blk_end
        int step
        uint64_t lo = 0, span = 0, base0, keep
        uint64_t count = 0
        uint64_t alleles = 0
        bint has_fold = (
            fold >= 0
            and folds > 0
            and fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span) != 0
        )
    base0 = fm_fold_base(<uint64_t>marker, 0, <uint64_t>N, seed)
    while off < N:
        step = <int>min(<Py_ssize_t>64, N - off)
        if has_fold:
            keep = fm_keep_mask64(base0 + <uint64_t>off, step, lo, span)
        else:
            keep = ~(<uint64_t>0) if step == 64 else ((<uint64_t>1 << step) - 1)
        blk_end = off + step
        i = off
        while i + 4 <= blk_end:
            if (keep & 15) == 15:
                byte = row[i >> 2]
                count += _PACKED_SUM[byte]
                alleles += _PACKED_ALLELES[byte]
            elif (keep & 15) != 0:
                byte = row[i >> 2]
                if keep & 1:
                    geno = recode[byte & 3]
                    if geno != 9:
                        count += geno
                        alleles += 2
                if keep & 2:
                    geno = recode[(byte >> 2) & 3]
                    if geno != 9:
                        count += geno
                        alleles += 2
                if keep & 4:
                    geno = recode[(byte >> 4) & 3]
                    if geno != 9:
                        count += geno
                        alleles += 2
                if keep & 8:
                    geno = recode[byte >> 6]
                    if geno != 9:
                        count += geno
                        alleles += 2
            keep >>= 4
            i += 4
        if i < blk_end:
            byte = row[i >> 2]
            while i < blk_end:
                if keep & 1:
                    geno = recode[byte & 3]
                    if geno != 9:
                        count += geno
                        alleles += 2
                byte >>= 2
                keep >>= 1
                i += 1
        off = blk_end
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
        int n_nan = 0, n_ninf = 0, n_pinf = 0
    for b in range(N >> 2):
        byte = row[b]
        geno = recode[byte & 3]
        if (not missing) or geno != 9:
            L += fm_packed_term(h[i], geno, &n_nan, &n_ninf, &n_pinf)
        geno = recode[(byte >> 2) & 3]
        if (not missing) or geno != 9:
            L += fm_packed_term(h[i + 1], geno, &n_nan, &n_ninf, &n_pinf)
        geno = recode[(byte >> 4) & 3]
        if (not missing) or geno != 9:
            L += fm_packed_term(h[i + 2], geno, &n_nan, &n_ninf, &n_pinf)
        geno = recode[byte >> 6]
        if (not missing) or geno != 9:
            L += fm_packed_term(h[i + 3], geno, &n_nan, &n_ninf, &n_pinf)
        i += 4
    if i < N:
        byte = row[N >> 2]
        while i < N:
            geno = recode[byte & 3]
            if (not missing) or geno != 9:
                L += fm_packed_term(h[i], geno, &n_nan, &n_ninf, &n_pinf)
            i += 1
            byte >>= 2
    if n_nan or n_ninf or n_pinf:
        return fm_nonfinite_value(n_nan, n_ninf, n_pinf)
    return L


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


### Initialize one random or supervised Q row
cdef inline void _begQ(f64* q, const u8 y, const Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 sumQ = 0.0
    if y > 0:
        _setQ(q, y - 1, K)
        return
    for k in range(K):
        q[k] = clampP(q[k])
        sumQ += q[k]
    for k in range(K):
        q[k] /= sumQ


### Score grouped binomial probabilities from exact native frequencies
cdef inline f64 _packedVector(
        const u8* row, f64* h, f64* v,
        const Py_ssize_t n, const bint missing
    ) noexcept nogil:
    cdef int bad = fm_call_factors(row, 0, n, h, v)
    if (bad & 2) or (not missing and (bad & 1)):
        return _packedLikelihood(row, h, n, missing)
    return fm_packed_products(row, 0, h, v, n, NULL)


### Score grouped probabilities outside the held-out fold
cdef inline f64 _packedVectorFoldRange(
        const u8* row, f64* h, u8* mask, f64* v,
        const Py_ssize_t marker,
        const Py_ssize_t n0, const Py_ssize_t n,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    if fm_call_factors(row, n0, n, h, v) & 2:
        return _packedLikelihoodFoldRange(row, h, marker, n0, n, N, fold, folds, seed)

    fm_fold_mask_scored(
        mask, v, NULL, NULL, n, <uint64_t>marker, <uint64_t>n0, <uint64_t>N,
        <uint64_t>fold, <uint64_t>folds, seed
    )
    return fm_packed_products(row, n0, h, v, n, mask)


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
        Py_ssize_t off = 0, s = n0, k, step
        f64 res = 0.0
        int n_nan = 0, n_ninf = 0, n_pinf = 0
    while off < n:
        byte = row[s >> 2] >> ((s & 3) << 1)
        step = min(4 - (s & 3), n - off)
        for k in range(step):
            geno = recode[byte & 3]
            if geno != 9 and not heldOut(marker, s + k, N, fold, folds, seed):
                res += fm_packed_term(h[off + k], geno, &n_nan, &n_ninf, &n_pinf)
            byte >>= 2
        off += step
        s += step
    if n_nan or n_ninf or n_pinf:
        return fm_nonfinite_value(n_nan, n_ninf, n_pinf)
    return res


### Score one packed sample span with optional clamping and fold masking
cdef inline f64 _scorePackedSpan(
        const u8* row, f64* h, u8* mask, f64* c,
        const Py_ssize_t marker, const Py_ssize_t i0, const Py_ssize_t n,
        const Py_ssize_t N, const bint vec, const bint missing, const bint clamp,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef Py_ssize_t i
    if clamp:
        for i in range(n):
            if fm_isfinite64(h[i]):
                h[i] = clampP(h[i])
    if fold >= 0 and folds > 0:
        if vec:
            return _packedVectorFoldRange(row, h, mask, c, marker, i0, n, N, fold, folds, seed)
        return _packedLikelihoodFoldRange(row, h, marker, i0, n, N, fold, folds, seed)
    if vec:
        return _packedVector(&row[i0 >> 2], h, c, n, missing)
    return _packedLikelihood(&row[i0 >> 2], h, n, missing)


### Score one likelihood sample span with optional fold masking
cdef inline f64 _scoreLikelihoodSpan(
        const f32* gl, f64* h, f64* v,
        const Py_ssize_t marker, const Py_ssize_t i0, const Py_ssize_t n,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    fm_gl_factors(gl, n, h)
    if fold >= 0 and folds > 0:
        fm_fold_mask_one_f64(
            h, n, <uint64_t>marker, <uint64_t>i0, <uint64_t>N,
            <uint64_t>fold, <uint64_t>folds, seed
        )
    return fm_log_products(h, v, 1, n, 8)


### Evaluate packed likelihood in sample blocks
cdef inline f64 _packedLoglikeBlocked(
        const u8* row, const f64* Q, const f64* p,
        f64* h, u8* mask, f64* log_c,
        const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t K, const Py_ssize_t blk,
        const bint vec, const bint missing, const bint clamp,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed,
        bint q_bad
    ) noexcept nogil:
    cdef:
        Py_ssize_t beg = 0, n
        f64 res = 0.0, val
        int tag, nf = 0
        bint check = q_bad or fm_any_nonfinite(p, <size_t>K) != 0
    while beg < N:
        n = min(blk, N - beg)
        fm_h_row(&Q[beg * K], p, h, n, K)
        if check:
            fm_fix_h_nonfinite(p, &Q[beg * K], h, 1, <int>n, <int>K)
        val = _scorePackedSpan(
            row, h, mask, log_c, marker, beg, n, N, vec, missing, clamp, fold, folds, seed
        )
        tag = fm_nonfinite_tag(val)
        if tag:
            nf |= tag
        else:
            res += val
        beg += blk
    if nf:
        return fm_nonfinite_mask(nf)
    return res


### Count missing or held-out packed entries
cdef inline void _countPackedRowFoldMissing(
        const u8* row, u32* missing,
        const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8 m4
        Py_ssize_t off = 0, i, blk_end
        int step
        uint64_t lo = 0, span = 0, base0, held
        bint has_fold = (
            fold >= 0
            and folds > 0
            and fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span) != 0
        )
    base0 = fm_fold_base(<uint64_t>marker, 0, <uint64_t>N, seed)
    while off < N:
        step = <int>min(<Py_ssize_t>64, N - off)
        held = fm_held_mask64(base0 + <uint64_t>off, step, lo, span) if has_fold else 0
        blk_end = off + step
        i = off
        while i + 4 <= blk_end:
            m4 = _PACKED_MISS[row[i >> 2]] | (<u8>held & 15)
            if m4:
                if m4 & 1:
                    missing[i] += 1
                if m4 & 2:
                    missing[i + 1] += 1
                if m4 & 4:
                    missing[i + 2] += 1
                if m4 & 8:
                    missing[i + 3] += 1
            held >>= 4
            i += 4
        if i < blk_end:
            m4 = _PACKED_MISS[row[i >> 2]] | (<u8>held & 15)
            while i < blk_end:
                if m4 & 1:
                    missing[i] += 1
                m4 >>= 1
                i += 1
        off = blk_end


### Check whether two byte ranges overlap in memory
cdef inline bint _rangesOverlap(
        const uintptr_t a, const size_t na, const uintptr_t b, const size_t nb
    ) noexcept nogil:
    return na > 0 and nb > 0 and a < b + nb and b < a + na


### Allocate reusable thread-private inspection scratch across chunked scans
def inspectScratch(Py_ssize_t N, bint likelihood=False):
    import numpy as np

    if N <= 0 or (<uint64_t>N) > (<uint64_t>1 << 60):
        return None
    cdef:
        Py_ssize_t stride = (N + 15) & ~15 if likelihood else (N + 31) & ~31
        size_t item = sizeof(f64) if likelihood else sizeof(u32)
        int n_thr
    try:
        n_thr = _sharedWorkers(omp.omp_get_max_threads(), stride, item, 1)
        return np.empty(n_thr * stride, dtype=np.float64 if likelihood else np.uint32)
    except (MemoryError, OverflowError):
        return None


### Inspect packed rows and optionally estimate frequencies
cdef int _inspectPackedRows(
        const u8[:, ::1] B, f32* f, f64[::1] q_nrm,
        const Py_ssize_t N, const f32 empty,
        const uintptr_t[::1] rows=None,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0, Py_ssize_t m0=0,
        u32[::1] scratch=None
    ) except -1 nogil:
    cdef:
        u32* missing
        u32* miss_all
        Py_ssize_t M = packedCount(B, rows)
        Py_ssize_t stride = (N + 31) & ~31
        Py_ssize_t i, j, blk, b, e
        int n_thr, n_act = 0, tid
        int* n_act_ptr = &n_act
        bint owned = True
        size_t mem = 0
    if N <= 0:
        if f is not NULL:
            for j in range(M):
                f[j] = empty
        return 0
    if M <= 0:
        if q_nrm is None or q_nrm.shape[0] < N:
            _valueError(b"Invalid sample count buffer")
        for i in range(N):
            q_nrm[i] = 0.0
        return 0
    n_thr = _sharedWorkers(M, stride, sizeof(u32), 1)
    if q_nrm is None or q_nrm.shape[0] < N:
        _valueError(b"Invalid sample count buffer")
    if rows is None and (B is None or B.shape[1] < (N + 3) // 4):
        _valueError(b"Packed genotype row width is too small")
    i = 0
    missing = NULL
    for i in prange(N, schedule="static"):
        q_nrm[i] = 2.0 * M
    if (
        scratch is not None
        and scratch.shape[0] >= <Py_ssize_t>n_thr * stride
        and not _rangesOverlap(
            <uintptr_t>&scratch[0], <size_t>scratch.shape[0] * sizeof(u32),
            <uintptr_t>&q_nrm[0], <size_t>N * sizeof(f64),
        )
        and (
            f is NULL
            or not _rangesOverlap(
                <uintptr_t>&scratch[0], <size_t>scratch.shape[0] * sizeof(u32),
                <uintptr_t>f, <size_t>M * sizeof(f32),
            )
        )
        and (
            rows is not None
            or not _rangesOverlap(
                <uintptr_t>&scratch[0], <size_t>scratch.shape[0] * sizeof(u32),
                <uintptr_t>&B[0, 0], <size_t>B.shape[0] * <size_t>B.shape[1],
            )
        )
    ):
        miss_all = &scratch[0]
        owned = False
    else:
        _workspaceSize(&mem, <size_t>n_thr, <size_t>stride, sizeof(u32))
        miss_all = <u32*>calloc(1, mem)
        if miss_all is NULL:
            _memoryError()
    with nogil, parallel(num_threads=n_thr):
        # Merge thread-local counts without entry-wise atomics
        tid = omp.omp_get_thread_num()
        if tid == 0:
            n_act_ptr[0] = omp.omp_get_num_threads()
        missing = &miss_all[tid * stride]
        if not owned:
            memset(missing, 0, <size_t>stride * sizeof(u32))
        for j in prange(M, schedule="static"):
            if fold >= 0 and folds > 0:
                _countPackedRowFoldMissing(
                    packedRow(B, rows, j), missing, m0 + j, N, fold, folds, seed
                )
            elif f is NULL:
                _packedFrequency(packedRow(B, rows, j), missing, N, empty, False)
            else:
                f[j] = _packedFrequency(packedRow(B, rows, j), missing, N, empty)
    for blk in prange((N + 255) // 256, schedule="static"):
        b = blk * 256
        e = min(b + 256, N)
        for tid in range(n_act_ptr[0]):
            for i in range(b, e):
                q_nrm[i] -= 2.0 * miss_all[tid * stride + i]
    if owned:
        free(miss_all)
    return 0


cdef extern from *:
    """
    static inline void fm_select_samples(
            const uint8_t *src, uint8_t *out, const uint32_t *idx, size_t n) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const uint32_t a = idx[i], b = idx[i + 1];
            const uint32_t c = idx[i + 2], d = idx[i + 3];
            out[i >> 2] = ((src[a >> 2] >> (2 * (a & 3))) & 3)
                | (((src[b >> 2] >> (2 * (b & 3))) & 3) << 2)
                | (((src[c >> 2] >> (2 * (c & 3))) & 3) << 4)
                | (((src[d >> 2] >> (2 * (d & 3))) & 3) << 6);
        }
        if (i < n) {
            // Pad unused calls as missing
            uint8_t v = 0x55;
            for (size_t j = 0; i + j < n; ++j) {
                const uint32_t a = idx[i + j];
                const uint8_t c = (src[a >> 2] >> (2 * (a & 3))) & 3;
                v = (v & ~(3U << (2 * j))) | (c << (2 * j));
            }
            out[i >> 2] = v;
        }
    }
    """
    void fm_select_samples(const u8*, u8*, const u32*, size_t) noexcept nogil


### Copy selected likelihood triplets from one marker row
cdef inline void _copyLikelihoodRow(
        const f32* row, f32* out, const u32* idx, const Py_ssize_t n
    ) noexcept nogil:
    cdef Py_ssize_t i
    for i in range(n):
        memcpy(&out[3 * i], &row[3 * <Py_ssize_t>idx[i]], 3 * sizeof(f32))


### Gather packed sample subsets into one or two output panels
cdef void _gatherPackedSamples(
        const u8[:, ::1] B, u8[:, ::1] A, u8[:, ::1] C,
        const u32[::1] s, const u32[::1] idx, const u32[::1] rest,
        const uintptr_t[::1] rows=None) except *:
    if (B is None and rows is None) or A is None or s is None or idx is None or (
        C is not None and rest is None
    ):
        raise ValueError("Missing packed sample gather inputs")
    cdef:
        Py_ssize_t i = 0, j = 0, n = idx.shape[0], m = s.shape[0]
        Py_ssize_t nr = 0 if C is None else rest.shape[0]
        Py_ssize_t M_in = packedCount(B, rows)
        Py_ssize_t N_cap = 4 * B.shape[1] if B is not None else 0
        const u8* row = NULL
    if m < 1 or n < 1 or A.shape[0] != m or (C is not None and (nr < 1 or C.shape[0] != m)):
        raise ValueError(
            "Invalid selection dimensions" if C is None else "Invalid split dimensions"
        )
    if A.shape[1] != (n + 3) // 4 or (C is not None and C.shape[1] != (nr + 3) // 4):
        raise ValueError("Invalid selection row width" if C is None else "Invalid split row widths")
    for j in range(m):
        if <Py_ssize_t>s[j] >= M_in:
            raise ValueError("Marker index is outside the genotype panel")
    if B is not None:
        for i in range(n):
            if <Py_ssize_t>idx[i] >= N_cap:
                raise ValueError("Sample index is outside the genotype panel")
        if C is not None:
            for i in range(nr):
                if <Py_ssize_t>rest[i] >= N_cap:
                    raise ValueError("Sample index is outside the genotype panel")
    for j in prange(m, nogil=True, schedule="static"):
        row = packedRow(B, rows, s[j])
        fm_select_samples(row, &A[j, 0], &idx[0], n)
        if C is not None:
            fm_select_samples(row, &C[j, 0], &rest[0], nr)


### Gather likelihood sample subsets into one or two output panels
cdef void _gatherLikelihoodSamples(
        const f32[:, :, ::1] L, f32[:, :, ::1] A, f32[:, :, ::1] C,
        const u32[::1] s, const u32[::1] idx, const u32[::1] rest) except *:
    if L is None or A is None or s is None or idx is None or (C is not None and rest is None):
        raise ValueError("Missing likelihood sample gather inputs")
    cdef:
        Py_ssize_t i = 0, j = 0, n = idx.shape[0], m = s.shape[0]
        Py_ssize_t nr = 0 if C is None else rest.shape[0]
        Py_ssize_t M_in = L.shape[0], N_in = L.shape[1]
        const f32* row = NULL
    if m < 1 or n < 1 or A.shape[0] != m or (C is not None and (nr < 1 or C.shape[0] != m)):
        raise ValueError(
            "Invalid selection dimensions" if C is None else "Invalid split dimensions"
        )
    if (L.shape[2] != 3 or A.shape[1] != n or A.shape[2] != 3
            or (C is not None and (C.shape[1] != nr or C.shape[2] != 3))):
        raise ValueError(
            "Invalid likelihood selection shape" if C is None else "Invalid likelihood split shape"
        )
    for j in range(m):
        if <Py_ssize_t>s[j] >= M_in:
            raise ValueError("Marker index is outside the likelihood panel")
    for i in range(n):
        if <Py_ssize_t>idx[i] >= N_in:
            raise ValueError("Sample index is outside the likelihood panel")
    if C is not None:
        for i in range(nr):
            if <Py_ssize_t>rest[i] >= N_in:
                raise ValueError("Sample index is outside the likelihood panel")
    for j in prange(m, nogil=True, schedule="static"):
        row = &L[s[j], 0, 0]
        _copyLikelihoodRow(row, &A[j, 0, 0], &idx[0], n)
        if C is not None:
            _copyLikelihoodRow(row, &C[j, 0, 0], &rest[0], nr)


### Gather selected markers and reordered samples into one packed panel
def selectSamples(
        const u8[:, ::1] B, u8[:, ::1] out,
        const u32[::1] s, const u32[::1] idx,
        const uintptr_t[::1] rows=None):
    _gatherPackedSamples(B, out, None, s, idx, None, rows)


### Gather selected markers and reordered samples into one likelihood panel
def selectLikelihoodSamples(
        const f32[:, :, ::1] L, f32[:, :, ::1] out,
        const u32[::1] s, const u32[::1] idx):
    _gatherLikelihoodSamples(L, out, None, s, idx, None)


### Split selected marker rows into two packed sample panels
def splitSamples(
        const u8[:, ::1] B, u8[:, ::1] A, u8[:, ::1] C,
        const u32[::1] s, const u32[::1] idx, const u32[::1] rest,
        const uintptr_t[::1] rows=None):
    _gatherPackedSamples(B, A, C, s, idx, rest, rows)


### Split likelihood triplets without an intermediate genotype tile
def splitLikelihoodSamples(
        const f32[:, :, ::1] L, f32[:, :, ::1] A, f32[:, :, ::1] C,
        const u32[::1] s, const u32[::1] idx, const u32[::1] rest):
    _gatherLikelihoodSamples(L, A, C, s, idx, rest)


### Count observed alleles in one packed pass
cpdef int countPackedRows(
        const u8[:, ::1] B, f64[::1] q_nrm,
        const Py_ssize_t N,
        const uintptr_t[::1] rows=None,
        u32[::1] scratch=None
    ) except -1 nogil:
    return _inspectPackedRows(B, NULL, q_nrm, N, 0.5, rows, -1, 1, 0, 0, scratch)


### Count observed alleles and estimate frequencies in one packed pass
cpdef int inspectPackedRows(
        const u8[:, ::1] B, f32[::1] f, f64[::1] q_nrm,
        const Py_ssize_t N, f32 empty=0.5,
        const uintptr_t[::1] rows=None,
        u32[::1] scratch=None
    ) except -1 nogil:
    cdef Py_ssize_t M = packedCount(B, rows)
    if f is not None and f.shape[0] < M:
        _valueError(b"Frequency buffer is smaller than the marker panel")
    return _inspectPackedRows(
        B, NULL if (f is None or M == 0) else &f[0],
        q_nrm, N, empty, rows, -1, 1, 0, 0, scratch
    )


### Count fold-observed alleles in one packed pass
cpdef int countPackedRowsFold(
        const u8[:, ::1] B, f64[::1] q_nrm, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed,
        const uintptr_t[::1] rows=None, Py_ssize_t m0=0,
        u32[::1] scratch=None
    ) except -1 nogil:
    return _inspectPackedRows(
        B, NULL, q_nrm, N, 0.5, rows, fold, folds, seed, m0, scratch
    )


### Copy and mask one reproducible packed marker row
cdef inline void _maskPackedRow(
        const u8* row, u8* out, const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        uint64_t lo = 0, span = 0, base, mask
        Py_ssize_t b = 0, i, nb
        int m, k, sh
        u8 byte
    if N <= 0:
        return
    nb = (N + 3) >> 2
    memcpy(out, row, <size_t>nb)
    if fold < 0 or folds <= 0 or not fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span):
        return
    base = fm_fold_base(<uint64_t>marker, 0, <uint64_t>N, seed)
    while b < N:
        m = <int>min(<Py_ssize_t>64, N - b)
        mask = fm_held_mask64(base + <uint64_t>b, m, lo, span)
        while mask:
            k = fm_ctz64(mask)
            mask &= mask - 1
            i = b + k
            sh = <int>((i & 3) << 1)
            byte = out[i >> 2]
            if ((byte >> sh) & 3) != 1:
                out[i >> 2] = (byte & <u8>(~<u8>(3 << sh))) | <u8>(1 << sh)
        b += 64


### Copy packed marker rows with the training fold mask
cpdef void maskFoldPacked(
        const u8[:, ::1] B, u8[:, ::1] out, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed,
        Py_ssize_t m0=0, const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef Py_ssize_t j, M = packedCount(B, rows), nb = (N + 3) // 4
    if (
        out is None or N <= 0 or out.shape[0] <= 0 or m0 < 0
        or m0 + out.shape[0] > M or out.shape[1] < nb
        or (rows is None and (B is None or B.shape[1] < nb))
    ):
        return
    for j in prange(out.shape[0], schedule="static"):
        _maskPackedRow(packedRow(B, rows, m0 + j), &out[j, 0], m0 + j, N, fold, folds, seed)


### Accumulate per-sample kept likelihood observations for one row
cdef inline void _countFoldRowL(
        const f32* gl, f64* count, Py_ssize_t N,
        uint64_t base, uint64_t lo, uint64_t span
    ) noexcept nogil:
    cdef:
        Py_ssize_t pos = 0, i
        int m
        uint64_t keep
    while pos < N:
        m = <int>min(<Py_ssize_t>64, N - pos)
        keep = fm_keep_mask64(base + <uint64_t>pos, m, lo, span)
        while keep:
            i = pos + fm_ctz64(keep)
            keep &= keep - 1
            if not flatLikelihood(gl[3 * i], gl[3 * i + 1], gl[3 * i + 2]):
                count[i] += 2.0
        pos += 64


### Count kept informative likelihood triplets for one row
cdef inline uint64_t _countFoldInfoL(
        const f32* gl, Py_ssize_t N, uint64_t base, uint64_t lo, uint64_t span
    ) noexcept nogil:
    cdef:
        Py_ssize_t pos = 0, i
        int m
        uint64_t keep, total = 0
    while pos < N:
        m = <int>min(<Py_ssize_t>64, N - pos)
        keep = fm_keep_mask64(base + <uint64_t>pos, m, lo, span)
        while keep:
            i = pos + fm_ctz64(keep)
            keep &= keep - 1
            if not flatLikelihood(gl[3 * i], gl[3 * i + 1], gl[3 * i + 2]):
                total += 1
        pos += 64
    return total


### Count kept observed calls for one packed row
cdef inline uint64_t _countFoldInfoB(
        const u8* row, Py_ssize_t N, uint64_t base, uint64_t lo, uint64_t span
    ) noexcept nogil:
    cdef:
        Py_ssize_t pos = 0, i
        int m
        uint64_t keep, total = 0
    while pos < N:
        m = <int>min(<Py_ssize_t>64, N - pos)
        keep = fm_keep_mask64(base + <uint64_t>pos, m, lo, span)
        while keep:
            i = pos + fm_ctz64(keep)
            keep &= keep - 1
            if decodePacked(row, i) != 9:
                total += 1
        pos += 64
    return total


### Count per-sample likelihood observations outside one fold
cpdef int countLikelihoodFold(
        const f32[:, :, ::1] L, f64[::1] q_nrm,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed,
        Py_ssize_t m0=0, f64[::1] scratch=None
    ) except -1 nogil:
    cdef:
        f64* count
        f64* count_all
        Py_ssize_t M, N, stride, i, j, blk, b, e
        int n_thr, n_act = 0, tid, valid
        int* n_act_ptr = &n_act
        bint owned = True
        uint64_t lo = 0, span = 0, base
        size_t mem = 0
    if L is None or L.shape[2] != 3:
        _valueError(b"Invalid likelihood panel dimensions")
    M = L.shape[0]
    N = L.shape[1]
    if N <= 0:
        return 0
    if q_nrm is None or q_nrm.shape[0] < N:
        _valueError(b"Invalid sample count buffer")
    if M <= 0:
        for i in range(N):
            q_nrm[i] = 0.0
        return 0
    stride = (N + 15) & ~15
    n_thr = _sharedWorkers(M, stride, sizeof(f64), 1)
    valid = (
        fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span)
        if fold >= 0 and folds > 0 else 0
    )
    if (
        scratch is not None
        and scratch.shape[0] >= <Py_ssize_t>n_thr * stride
        and not _rangesOverlap(
            <uintptr_t>&scratch[0], <size_t>scratch.shape[0] * sizeof(f64),
            <uintptr_t>&q_nrm[0], <size_t>N * sizeof(f64),
        )
        and not _rangesOverlap(
            <uintptr_t>&scratch[0], <size_t>scratch.shape[0] * sizeof(f64),
            <uintptr_t>&L[0, 0, 0], <size_t>M * <size_t>N * 3 * sizeof(f32),
        )
    ):
        count_all = &scratch[0]
        owned = False
    else:
        _workspaceSize(&mem, <size_t>n_thr, <size_t>stride, sizeof(f64))
        count_all = <f64*>calloc(1, mem)
        if count_all is NULL:
            _memoryError()
    count = NULL
    with nogil, parallel(num_threads=n_thr):
        tid = omp.omp_get_thread_num()
        if tid == 0:
            n_act_ptr[0] = omp.omp_get_num_threads()
        count = &count_all[tid * stride]
        if not owned:
            memset(count, 0, <size_t>stride * sizeof(f64))
        for j in prange(M, schedule="static"):
            if not valid:
                for i in range(N):
                    if not flatLikelihood(L[j, i, 0], L[j, i, 1], L[j, i, 2]):
                        count[i] += 2.0
            else:
                base = fm_fold_base(<uint64_t>(m0 + j), 0, <uint64_t>N, seed)
                _countFoldRowL(&L[j, 0, 0], count, N, base, lo, span)
    for blk in prange((N + 255) // 256, schedule="static"):
        b = blk * 256
        e = min(b + 256, N)
        for i in range(b, e):
            q_nrm[i] = 0.0
        for tid in range(n_act_ptr[0]):
            for i in range(b, e):
                q_nrm[i] += count_all[tid * stride + i]
    if owned:
        free(count_all)
    return 0


### Count informative entries for stopping
cpdef uint64_t informativeLikelihoodCount(
        const f32[:, :, ::1] L, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0, Py_ssize_t m0=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t j
        uint64_t count = 0
        uint64_t lo = 0, span = 0, base
        int valid = 0
    if N <= 0:
        return 0
    if fold >= 0 and folds > 0:
        valid = fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span)
    for j in prange(M, schedule="static"):
        if not valid:
            count += fm_gl_informative_count(&L[j, 0, 0], N)
        else:
            base = fm_fold_base(<uint64_t>(m0 + j), 0, <uint64_t>N, seed)
            count += _countFoldInfoL(&L[j, 0, 0], N, base, lo, span)
    return count


### Count non-missing genotypes in one packed marker row
cdef inline uint64_t _countPackedObs(const u8* row, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t i
        uint64_t cnt = 0, obs = 0, total
    i = fm_freq(row, NULL, _PACKED_MISS, N, &cnt, &obs)
    total = obs >> 1
    for i in range(i >> 2, N >> 2):
        total = total + (_PACKED_ALLELES[row[i]] >> 1)
    for i in range(N & ~3, N):
        if decodePacked(row, i) != 9:
            total = total + 1
    return total


### Count informative observations per marker row once for weighted bootstrap
cpdef void informativeMarkerCounts(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        u32[::1] counts, const Py_ssize_t N,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = counts.shape[0]
        Py_ssize_t j
    for j in prange(M, schedule="static"):
        if N <= 0:
            counts[j] = 0
        elif L is not None:
            counts[j] = <u32>fm_gl_informative_count(&L[j, 0, 0], N)
        else:
            counts[j] = <u32>_countPackedObs(packedRow(B, rows, j), N)


### Count weighted informative pairs without repeating marker rows
cpdef uint64_t informativeWeightedCount(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const u32[::1] markers, const u32[::1] weights,
        Py_ssize_t N, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t z, j
        uint64_t count = 0
        uint64_t wt, lo = 0, span = 0, base
        int valid = 0
    if N <= 0:
        return 0
    if fold >= 0 and folds > 0:
        valid = fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span)
    for z in prange(markers.shape[0], schedule="static"):
        wt = weights[z]
        if wt == 0:
            continue
        j = markers[z]
        if not valid:
            if L is not None:
                count += wt * fm_gl_informative_count(&L[j, 0, 0], N)
            else:
                count += wt * _countPackedObs(packedRow(B, rows, j), N)
            continue
        base = fm_fold_base(<uint64_t>j, 0, <uint64_t>N, seed)
        if L is not None:
            count += wt * _countFoldInfoL(&L[j, 0, 0], N, base, lo, span)
        else:
            count += wt * _countFoldInfoB(packedRow(B, rows, j), N, base, lo, span)
    return count


### Initialize one supervised likelihood-frequency row
cdef inline void _likelihoodLabelRow(
        const Py_ssize_t* l_idx, const u8* l_pop, const Py_ssize_t n_lab,
        const f32* gl, f64* p, f64* total, Py_ssize_t* count,
        const Py_ssize_t K
    ) noexcept nogil:
    cdef:
        Py_ssize_t i, m, it, k, active = 0
        f64 a, p1, d, u, l0, l1, l2, w0, w1, w2, den
    for k in range(K):
        count[k] = 0
    for m in range(n_lab):
        i = l_idx[m]
        if not flatLikelihood(gl[3 * i], gl[3 * i + 1], gl[3 * i + 2]):
            count[l_pop[m]] += 1
    for k in range(K):
        if count[k] > 0:
            p[k] = 0.3
            active += 1
        else:
            p[k] = clampP(p[k])
        total[k] = 0.0
    if active == 0:
        return
    it = 0
    while it < 20:
        # Update every represented label in one compact labeled scan
        for m in range(n_lab):
            i = l_idx[m]
            if flatLikelihood(gl[3 * i], gl[3 * i + 1], gl[3 * i + 2]):
                continue
            k = l_pop[m]
            a = p[k]
            u = 1.0 - a
            l0 = <f64>gl[3 * i]
            l1 = <f64>gl[3 * i + 1]
            l2 = <f64>gl[3 * i + 2]
            w0 = l0 * u * u
            w1 = 2.0 * l1 * a * u
            w2 = l2 * a * a
            den = fmax(w0 + w1 + w2, 1e-300)
            total[k] += (w1 + 2.0 * w2) / den
        d = 0.0
        for k in range(K):
            if count[k] > 0:
                p1 = clampP(total[k] / (2.0 * count[k]))
                d = fmax(d, fabs(p1 - p[k]))
                p[k] = p1
                total[k] = 0.0
        it += 1
        if d <= 1e-8:
            break


### Collect valid labeled sample indices and zero-based population ids
cdef int _collectLabels(
        const u8[::1] y, const Py_ssize_t N, const Py_ssize_t K,
        Py_ssize_t** idx_out, u8** pop_out, Py_ssize_t* n_out
    ) except -1 nogil:
    cdef:
        Py_ssize_t i, n_lab = 0
        Py_ssize_t* l_idx = NULL
        u8* l_pop = NULL
        size_t idx_mem = 0, pop_mem = 0
    for i in range(N):
        if 0 < y[i] <= K:
            n_lab += 1
    idx_out[0] = NULL
    pop_out[0] = NULL
    n_out[0] = n_lab
    if n_lab == 0:
        return 0
    _workspaceSize(&idx_mem, <size_t>n_lab, 1, sizeof(Py_ssize_t))
    _workspaceSize(&pop_mem, <size_t>n_lab, 1, sizeof(u8))
    l_idx = <Py_ssize_t*>malloc(idx_mem)
    l_pop = <u8*>malloc(pop_mem)
    if l_idx is NULL or l_pop is NULL:
        free(l_idx)
        free(l_pop)
        _memoryError()
    n_lab = 0
    for i in range(N):
        if 0 < y[i] <= K:
            l_idx[n_lab] = i
            l_pop[n_lab] = y[i] - 1
            n_lab += 1
    idx_out[0] = l_idx
    pop_out[0] = l_pop
    return 0


### Initialize supervised ancestral frequencies from genotype likelihoods
cpdef int initLikelihoodP(
        const f32[:, :, ::1] L, f64[:, ::1] P,
        const u8[::1] y
    ) except -1 nogil:
    cdef:
        Py_ssize_t* count
        Py_ssize_t* count_all
        Py_ssize_t* l_idx = NULL
        u8* l_pop = NULL
        f64* total
        f64* total_all
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t K = P.shape[1]
        Py_ssize_t stride = (K + 15) & ~15
        Py_ssize_t j, k, n_lab = 0
        int n_thr
        size_t count_mem = 0
        size_t total_mem = 0
    if M <= 0 or K <= 0:
        return 0
    n_thr = _sharedWorkers(M, stride, sizeof(f64) + sizeof(Py_ssize_t), 1)
    _workspaceSize(&count_mem, <size_t>n_thr, <size_t>stride, sizeof(Py_ssize_t))
    _workspaceSize(&total_mem, <size_t>n_thr, <size_t>stride, sizeof(f64))
    _collectLabels(y, N, K, &l_idx, &l_pop, &n_lab)
    if n_lab == 0:
        for j in prange(M, schedule="static"):
            for k in range(K):
                P[j, k] = clampP(P[j, k])
        return 0
    count_all = <Py_ssize_t*>calloc(1, count_mem)
    if count_all is NULL:
        free(l_idx)
        free(l_pop)
        _memoryError()
    total_all = <f64*>calloc(1, total_mem)
    if total_all is NULL:
        free(count_all)
        free(l_idx)
        free(l_pop)
        _memoryError()
    total = NULL
    count = NULL
    with nogil, parallel(num_threads=n_thr):
        count = &count_all[omp.omp_get_thread_num() * stride]
        total = &total_all[omp.omp_get_thread_num() * stride]
        for j in prange(M, schedule="guided", chunksize=64):
            _likelihoodLabelRow(
                l_idx, l_pop, n_lab, &L[j, 0, 0], &P[j, 0], total, count, K
            )
    free(total_all)
    free(count_all)
    free(l_idx)
    free(l_pop)
    return 0


### Initialize supervised Q
cpdef void initQ(f64[:, ::1] Q, const u8[::1] y) noexcept nogil:
    cdef Py_ssize_t N, K, i
    if Q is None or y is None:
        return
    N = Q.shape[0]
    K = Q.shape[1]
    if N <= 0 or K <= 0 or y.shape[0] < N:
        return
    for i in prange(N, schedule="static"):
        _begQ(&Q[i, 0], y[i], K)


### Restore fixed supervised Q rows
cpdef void superQ(f64[:, ::1] Q, const u8[::1] y) noexcept nogil:
    cdef Py_ssize_t N, K, i
    if Q is None or y is None:
        return
    N = Q.shape[0]
    K = Q.shape[1]
    if N <= 0 or K <= 0 or y.shape[0] < N:
        return
    for i in prange(N, schedule="static"):
        if y[i] > 0:
            _setQ(&Q[i, 0], y[i] - 1, K)


### Populate mapped sample-window pages without sharing faults between owners
cpdef void prefaultPacked(
        const u8[:, ::1] B, Py_ssize_t b, Py_ssize_t e,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t j
        Py_ssize_t M = packedCount(B, rows)
        Py_ssize_t lo, hi
    if b < 0 or b >= e or M <= 0:
        return
    lo = b // 4
    hi = (e - 1) // 4
    if rows is None:
        if B is None or B.shape[1] <= 0:
            return
        hi = min(hi, B.shape[1] - 1)
        if lo > hi:
            return
    for j in prange(M, schedule="static"):
        fm_touch_packed(packedRow(B, rows, j), lo, hi)


### Estimate packed marker allele frequencies
cpdef void estimateFreqPacked(
        const u8[:, ::1] B, f32[::1] f, const Py_ssize_t N,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        f32 empty=0.5,
        const uintptr_t[::1] rows=None, Py_ssize_t m0=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = packedCount(B, rows)
        Py_ssize_t j
    if (
        f is None or M <= 0 or N <= 0 or f.shape[0] < M
        or (rows is None and (B is None or B.shape[1] < (N + 3) // 4))
    ):
        return
    for j in prange(M, schedule="static"):
        if fold >= 0 and folds > 0:
            f[j] = _packedFrequencyFold(
                packedRow(B, rows, j), m0 + j, N, fold, folds, seed, empty
            )
        else:
            f[j] = _packedFrequency(packedRow(B, rows, j), NULL, N, empty)


### Initialize supervised P from packed genotypes
cpdef int initPPacked(
        const u8[:, ::1] B, f64[:, ::1] P,
        const u8[::1] y, const Py_ssize_t N,
        const uintptr_t[::1] rows=None
    ) except -1 nogil:
    cdef:
        u8[4] obs_lut = [2, 0, 2, 2]
        u8[4] alt_lut = [2, 0, 1, 0]
        uint64_t* obs
        uint64_t* alt
        uint64_t* buf_all
        Py_ssize_t* l_idx = NULL
        u8* l_pop = NULL
        const u8* row
        u8 byte, code
        Py_ssize_t M = packedCount(B, rows)
        Py_ssize_t K = P.shape[1]
        Py_ssize_t stride = (K + 15) & ~15
        Py_ssize_t m, j, k, n_lab = 0, start = 0, idx
        bint contig = False
        f64 a
        int n_thr
        size_t mem = 0
    if M <= 0 or K <= 0:
        return 0
    n_thr = _sharedWorkers(M, 2 * stride, sizeof(uint64_t), 1)
    _workspaceSize(&mem, <size_t>n_thr, <size_t>(2 * stride), sizeof(uint64_t))
    _collectLabels(y, N, K, &l_idx, &l_pop, &n_lab)
    if n_lab == 0:
        for j in prange(M, schedule="static"):
            for k in range(K):
                P[j, k] = clampP(P[j, k])
        return 0
    start = l_idx[0]
    contig = l_idx[n_lab - 1] - start + 1 == n_lab
    obs = NULL
    alt = NULL
    buf_all = <uint64_t*>calloc(1, mem)
    if buf_all is NULL:
        free(l_idx)
        free(l_pop)
        _memoryError()
    with nogil, parallel(num_threads=n_thr):
        obs = &buf_all[omp.omp_get_thread_num() * 2 * stride]
        alt = obs + stride
        for j in prange(M, schedule="static"):
            row = packedRow(B, rows, j)
            if contig:
                m = 0
                while m < n_lab and ((start + m) & 3):
                    idx = start + m
                    code = (row[idx >> 2] >> ((idx & 3) << 1)) & 3
                    k = l_pop[m]
                    obs[k] += obs_lut[code]
                    alt[k] += alt_lut[code]
                    m += 1
                while m + 4 <= n_lab:
                    byte = row[(start + m) >> 2]
                    code = byte & 3
                    k = l_pop[m]
                    obs[k] += obs_lut[code]
                    alt[k] += alt_lut[code]
                    code = (byte >> 2) & 3
                    k = l_pop[m + 1]
                    obs[k] += obs_lut[code]
                    alt[k] += alt_lut[code]
                    code = (byte >> 4) & 3
                    k = l_pop[m + 2]
                    obs[k] += obs_lut[code]
                    alt[k] += alt_lut[code]
                    code = byte >> 6
                    k = l_pop[m + 3]
                    obs[k] += obs_lut[code]
                    alt[k] += alt_lut[code]
                    m += 4
                while m < n_lab:
                    idx = start + m
                    code = (row[idx >> 2] >> ((idx & 3) << 1)) & 3
                    k = l_pop[m]
                    obs[k] += obs_lut[code]
                    alt[k] += alt_lut[code]
                    m += 1
            else:
                for m in range(n_lab):
                    idx = l_idx[m]
                    code = (row[idx >> 2] >> ((idx & 3) << 1)) & 3
                    k = l_pop[m]
                    obs[k] += obs_lut[code]
                    alt[k] += alt_lut[code]
            for k in range(K):
                a = <f64>alt[k] / <f64>obs[k] if obs[k] > 0 else P[j, k]
                P[j, k] = clampP(a)
                obs[k] = 0
                alt[k] = 0
    free(buf_all)
    free(l_idx)
    free(l_pop)
    return 0


### Score one packed GEMM tile with batched vector logarithms
cdef inline f64 _scorePackedTile(
        const u8[:, ::1] B, const uintptr_t[::1] rows,
        f64* h, f64* a, f64* c, const Py_ssize_t* m_idx, const f64* m_wt,
        const Py_ssize_t b, const int cnt, const Py_ssize_t i0, const int n,
        const Py_ssize_t N, const bint vec, const bint missing,
        const bint weighted, const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed, const Py_ssize_t m0
    ) noexcept nogil:
    cdef:
        fm_log_batch batch
        int j, i, bad, tag, nf = 0
        bint has_fold = fold >= 0 and folds > 0
        Py_ssize_t row_id, mark_id
        const u8* row
        f64* hj
        u8* mask = <u8*>a
        f64 r = 0.0, s, wt
    if not vec:
        for j in range(cnt):
            row_id = m_idx[j] if weighted else b + j
            mark_id = row_id if weighted else m0 + row_id
            hj = h + j * n
            s = _scorePackedSpan(
                packedRow(B, rows, row_id), hj, mask, c, mark_id, i0, n, N,
                False, missing, weighted, fold, folds, seed
            )
            tag = fm_nonfinite_tag(s)
            if tag:
                nf |= tag
            else:
                r += m_wt[j] * s if weighted else s
        if nf:
            return fm_nonfinite_mask(nf)
        return r
    fm_log_batch_init(&batch)
    for j in range(cnt):
        row_id = m_idx[j] if weighted else b + j
        mark_id = row_id if weighted else m0 + row_id
        hj = h + j * n
        row = packedRow(B, rows, row_id)
        wt = m_wt[j] if weighted else 1.0
        if weighted:
            for i in range(n):
                if fm_isfinite64(hj[i]):
                    hj[i] = clampP(hj[i])
        bad = fm_call_factors(row, i0, n, hj, c)
        if (bad & 2) or (not has_fold and not missing and (bad & 1)):
            if has_fold:
                s = _packedLikelihoodFoldRange(row, hj, mark_id, i0, n, N, fold, folds, seed)
            else:
                s = _packedLikelihood(&row[i0 >> 2], hj, n, missing)
            fm_log_batch_add(&batch, s if fm_nonfinite_tag(s) else wt * s)
            continue
        if has_fold:
            fm_fold_mask_scored(
                mask, c, NULL, NULL, n, <uint64_t>mark_id, <uint64_t>i0, <uint64_t>N,
                <uint64_t>fold, <uint64_t>folds, seed
            )
        fm_packed_batch_push(&batch, row, i0, hj, c, n, mask if has_fold else NULL, wt)
    return fm_log_batch_finish(&batch)


### Score one packed, likelihood, or weighted marker slab via blocked GEMM
cdef f64 _scoreGemmBlock(
        const u8[:, ::1] B, const f32[:, :, ::1] L, const uintptr_t[::1] rows,
        const f64[:, ::1] P, const f64* Q, const u32[::1] markers,
        const u32[::1] weights, f64* h, f64* a, f64* c, f64* p_blk,
        const Py_ssize_t b, const int jm, const Py_ssize_t N,
        const int K, const int bn, const bint vec, const bint missing,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed,
        Py_ssize_t m0, bint q_bad
    ) noexcept nogil:
    cdef:
        Py_ssize_t[64] m_idx
        f64[64] m_wt
        int cnt = jm, j, n, tag, nf = 0
        Py_ssize_t i0 = 0, row_id, mark_id
        const f64* p_src
        f64* hj
        f64 r = 0.0, s
        bint check
    if markers is not None:
        cnt = 0
        for j in range(jm):
            if weights[b + j] == 0:
                continue
            row_id = markers[b + j]
            m_idx[cnt] = row_id
            m_wt[cnt] = <f64>weights[b + j]
            memcpy(&p_blk[cnt * K], &P[row_id, 0], <size_t>K * sizeof(f64))
            cnt += 1
        if cnt == 0:
            return 0.0
        p_src = p_blk
    else:
        p_src = &P[b, 0]
    check = q_bad or fm_any_nonfinite(p_src, <size_t>cnt * <size_t>K) != 0
    while i0 < N:
        n = <int>min(<Py_ssize_t>bn, N - i0)
        blasGemm[f64](&_blas, b'N', b'T', cnt, n, K, p_src, K, &Q[i0 * K], K, 0.0, h, n)
        if check:
            fm_fix_h_nonfinite(p_src, &Q[i0 * K], h, cnt, n, K)
        if L is None:
            s = _scorePackedTile(
                B, rows, h, a, c, m_idx, m_wt, b, cnt, i0, n, N,
                vec, missing, markers is not None, fold, folds, seed, m0
            )
            tag = fm_nonfinite_tag(s)
            if tag:
                nf |= tag
            else:
                r += s
            i0 += bn
            continue
        if markers is None:
            for j in range(cnt):
                row_id = b + j
                mark_id = m0 + row_id
                hj = h + j * n
                fm_gl_factors(&L[row_id, i0, 0], n, hj)
                if fold >= 0 and folds > 0:
                    fm_fold_mask_one_f64(
                        hj, n, <uint64_t>mark_id, <uint64_t>i0, <uint64_t>N,
                        <uint64_t>fold, <uint64_t>folds, seed
                    )
            s = fm_log_products(h, a, cnt, n, 8)
            tag = fm_nonfinite_tag(s)
            if tag:
                nf |= tag
            else:
                r += s
            i0 += bn
            continue
        for j in range(cnt):
            row_id = m_idx[j]
            hj = h + j * n
            s = _scoreLikelihoodSpan(
                &L[row_id, i0, 0], hj, a, row_id, i0, n, N, fold, folds, seed
            )
            tag = fm_nonfinite_tag(s)
            if tag:
                nf |= tag
            else:
                r += m_wt[j] * s
        i0 += bn
    if nf:
        return fm_nonfinite_mask(nf)
    return r


### Score one sample tile across a sequential marker slab
cdef inline f64 _scoreSampleSlab(
        const u8[:, ::1] B, const uintptr_t[::1] rows,
        const f64[:, ::1] P, const f64* q_src, f64* h, f64* a, f64* c,
        const Py_ssize_t b0, const Py_ssize_t b1, const int bm,
        const Py_ssize_t i0, const int n, const Py_ssize_t N, const int K,
        const bint vec, const bint missing, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed, const Py_ssize_t m0,
        bint check_nf
    ) noexcept nogil:
    cdef:
        Py_ssize_t b = b0
        int jm, tag, nf = 0
        f64 r = 0.0, s
    while b < b1:
        jm = <int>min(<Py_ssize_t>bm, b1 - b)
        blasGemm[f64](&_blas, b'N', b'T', jm, n, K, &P[b, 0], K, q_src, K, 0.0, h, n)
        if check_nf:
            fm_fix_h_nonfinite(&P[b, 0], q_src, h, jm, n, K)
        s = _scorePackedTile(
            B, rows, h, a, c, NULL, NULL, b, jm, i0, n, N,
            vec, missing, False, fold, folds, seed, m0
        )
        tag = fm_nonfinite_tag(s)
        if tag:
            nf |= tag
        else:
            r += s
        b += bm
    if nf:
        return fm_nonfinite_mask(nf)
    return r


### Score full or weighted markers with blocked FP64 GEMM tiles
cdef f64 _loglikeGemm(
        const u8[:, ::1] B, const f32[:, :, ::1] L, const uintptr_t[::1] rows,
        const f64[:, ::1] P, const f64[:, ::1] Q, const Py_ssize_t M,
        const Py_ssize_t N, const bint vec, const bint missing,
        const u32[::1] markers, const u32[::1] weights,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed,
        Py_ssize_t m0=0
    ) except? -1:
    cdef:
        Py_ssize_t K = Q.shape[1], nb, ni_tiles, stride, a_len, j = 0, ti = 0
        Py_ssize_t s_idx = 0, b0 = 0, b1 = 0, i0 = 0
        Py_ssize_t row_bytes, slab_m = M, slabs = 1, work_units
        int bm = 64, bn = <int>min(N, 256), mode = 0, n_thr, tid, n = 0
        int tag = 0, n_nan = 0, n_ninf = 0, n_pinf = 0, s_nan = 0, s_ninf = 0, s_pinf = 0
        bint sample_tiled, q_bad = False, check_nf = False
        size_t mem = 0
        f64* buf = NULL
        f64* h = NULL
        f64* a = NULL
        f64* c = NULL
        f64* p_blk = NULL
        f64* acc = NULL
        f64 r = 0.0, val = 0.0
        object pool = _bindBlas()
    if M <= 0 or N <= 0:
        return 0.0
    nb = (M + bm - 1) // bm
    ni_tiles = (N + bn - 1) // bn
    sample_tiled = L is None and markers is None and M >= 2 * bm and N * K * 8 > (4 << 20)
    a_len = max(<Py_ssize_t>bn, <Py_ssize_t>bm * ((bn + 7) // 8)) if L is not None else 2 * bn
    stride = (
        <Py_ssize_t>bm * bn
        + a_len
        + (<Py_ssize_t>bm * K if markers is not None else 0)
        + 1
    )
    stride = (stride + 15) & ~15
    work_units = max(nb, ni_tiles) if sample_tiled else nb
    n_thr = _sharedWorkers(work_units, stride, sizeof(f64), 1) if _blas.parallel else 1
    if sample_tiled and ni_tiles < n_thr:
        sample_tiled = False
    if sample_tiled:
        row_bytes = (N + 3) // 4
        slab_m = max(
            <Py_ssize_t>(8 * bm),
            min(<Py_ssize_t>(64 * bm), ((64 << 20) // max(<Py_ssize_t>1, row_bytes) // bm) * bm),
        )
        slab_m = min(M, slab_m)
        slabs = (M + slab_m - 1) // slab_m
    _workspaceSize(&mem, <size_t>n_thr, <size_t>stride, sizeof(f64))
    buf = <f64*>malloc(mem)
    if buf is NULL:
        _memoryError()
    for tid in range(n_thr):
        buf[tid * stride + stride - 1] = 0.0
    with nogil:
        q_bad = fm_any_nonfinite_mt(&Q[0, 0], <size_t>N * <size_t>K, n_thr) != 0
        if sample_tiled:
            check_nf = q_bad or fm_any_nonfinite_mt(&P[0, 0], <size_t>M * <size_t>K, n_thr) != 0
    try:
        from fastmixture2.kernels import serialBlas
        with serialBlas(pool):
            with nogil, parallel(num_threads=n_thr):
                mode = fm_blas_serial()
                h = &buf[omp.omp_get_thread_num() * stride]
                a = h + bm * bn
                c = a if L is not None else a + bn
                p_blk = NULL if markers is None else a + a_len
                if sample_tiled:
                    acc = h + stride - 1
                    for s_idx in range(slabs):
                        b0 = s_idx * slab_m
                        b1 = min(b0 + slab_m, M)
                        for ti in prange(ni_tiles, schedule="static"):
                            i0 = ti * bn
                            n = <int>min(<Py_ssize_t>bn, N - i0)
                            val = _scoreSampleSlab(
                                B, rows, P, &Q[i0, 0], h, a, c, b0, b1, bm, i0, n, N,
                                <int>K, vec, missing, fold, folds, seed, m0, check_nf
                            )
                            tag = fm_nonfinite_tag(val)
                            if tag:
                                s_nan += (tag >> 2) & 1
                                s_ninf += tag & 1
                                s_pinf += (tag >> 1) & 1
                            else:
                                acc[0] += val
                        if s_idx + 1 < slabs:
                            fm_barrier()
                else:
                    for j in prange(nb, schedule="static"):
                        val = _scoreGemmBlock(
                            B, L, rows, P, &Q[0, 0], markers, weights, h, a, c, p_blk,
                            j * bm, <int>min(<Py_ssize_t>bm, M - j * bm), N,
                            <int>K, bn, vec, missing, fold, folds, seed, m0, q_bad
                        )
                        tag = fm_nonfinite_tag(val)
                        if tag:
                            n_nan += (tag >> 2) & 1
                            n_ninf += tag & 1
                            n_pinf += (tag >> 1) & 1
                        else:
                            r += val
                fm_blas_restore(mode)
        n_nan += s_nan
        n_ninf += s_ninf
        n_pinf += s_pinf
        if n_nan or n_ninf or n_pinf:
            return fm_nonfinite_value(n_nan, n_ninf, n_pinf)
        if sample_tiled:
            for tid in range(n_thr):
                r += buf[tid * stride + stride - 1]
    finally:
        free(buf)
    return r


### Evaluate the exact packed likelihood with bounded worker buffers
cpdef f64 loglikePacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        const f64[:, ::1] Q, const Py_ssize_t N,
        bint missing=False, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None, Py_ssize_t m0=0
    ) except? -1:
    cdef:
        f64* h = NULL
        u8* mask = NULL
        f64* log_c = NULL
        f64* h_all = NULL
        u8* mask_all = NULL
        f64* log_c_all = NULL
        Py_ssize_t M = packedCount(B, rows)
        Py_ssize_t K = 0
        Py_ssize_t blk = 0
        Py_ssize_t stride = 0
        Py_ssize_t j
        bint vec = False, need_mask = False, q_bad = False
        f64 r = 0.0, val = 0.0
        int n_thr, tag = 0, n_nan = 0, n_ninf = 0, n_pinf = 0
        size_t mem = 0, mask_mem = 0
    if M <= 0 or N <= 0:
        return 0.0
    if P is None or Q is None:
        raise ValueError("Missing packed likelihood model matrices")
    K = Q.shape[1]
    if (
        K < 1 or P.shape[0] < M or P.shape[1] != K or Q.shape[0] < N
        or (rows is None and (B is None or B.shape[1] < (N + 3) // 4))
    ):
        raise ValueError("Invalid packed likelihood dimensions")
    blk = min(N, LIKELIHOOD_SAMPLE_BLOCK)
    stride = (blk + 15) & ~15
    vec = N >= 64
    need_mask = vec and fold >= 0 and folds > 0
    if (K >= 4 or (K >= 2 and N >= 8192)) and M >= 16 and N >= 64:
        return _loglikeGemm(
            B, None, rows, P, Q, M, N, vec, missing, None, None, fold, folds, seed, m0
        )
    n_thr = _sharedWorkers(M, stride, sizeof(f64), 2 if vec else 1)
    _workspaceSize(&mem, <size_t>n_thr, <size_t>stride, sizeof(f64))
    if need_mask:
        _workspaceSize(&mask_mem, <size_t>n_thr, <size_t>stride, sizeof(u8))
    h_all = <f64*>malloc(mem)
    mask_all = <u8*>malloc(mask_mem) if need_mask else NULL
    log_c_all = <f64*>malloc(mem) if vec else NULL
    if h_all is NULL or (need_mask and mask_all is NULL) or (vec and log_c_all is NULL):
        free(h_all)
        free(mask_all)
        free(log_c_all)
        _memoryError()
    with nogil:
        q_bad = fm_any_nonfinite_mt(&Q[0, 0], <size_t>N * <size_t>K, n_thr) != 0
    with nogil, parallel(num_threads=n_thr):
        h = &h_all[omp.omp_get_thread_num() * stride]
        if need_mask:
            mask = &mask_all[omp.omp_get_thread_num() * stride]
        if vec:
            log_c = &log_c_all[omp.omp_get_thread_num() * stride]
        for j in prange(M, schedule="static"):
            val = _packedLoglikeBlocked(
                packedRow(B, rows, j), &Q[0, 0], &P[j, 0], h, mask,
                log_c, m0 + j, N, K, blk, vec, missing, False, fold, folds, seed, q_bad
            )
            tag = fm_nonfinite_tag(val)
            if tag:
                n_nan += (tag >> 2) & 1
                n_ninf += tag & 1
                n_pinf += (tag >> 1) & 1
            else:
                r += val
    free(h_all)
    free(mask_all)
    free(log_c_all)
    if n_nan or n_ninf or n_pinf:
        return fm_nonfinite_value(n_nan, n_ninf, n_pinf)
    return r


### Evaluate one called-genotype deviance term
cdef inline f64 _devianceTerm(f64 h, f64 d) noexcept nogil:
    cdef f64 r = 0.0
    if d > 0.0:
        r += d * log(_clampD(d / h))
    if d < 2.0:
        r += (2.0 - d) * log(_clampD((2.0 - d) / (2.0 - h)))
    return r


### Score one nearly saturated deviance group term-by-term
cdef inline f64 _devianceSaturated(const f64* h, const u8* g, int n) noexcept nogil:
    cdef:
        f64 r = 0.0
        int i
    for i in range(n):
        r += _devianceTerm(h[i], g[i])
    return r


### Accumulate negated vector logs from one batch buffer
cdef inline f64 _flushNegLogs(const f64* prods, f64* logs, int n) noexcept nogil:
    cdef:
        f64 s = 0.0
        int t
    fm_log_values(prods, logs, <size_t>n)
    for t in range(n):
        s -= logs[t]
    return s


### Queue one product into a 64-entry negated-log batch and flush when full
cdef inline f64 _pushNegLog(f64* prods, f64* logs, int* np_log, f64 val) noexcept nogil:
    cdef int k = np_log[0]
    prods[k] = val
    k += 1
    if k == 64:
        np_log[0] = 0
        return _flushNegLogs(prods, logs, 64)
    np_log[0] = k
    return 0.0


### Accumulate held-out deviance and count for one row
cdef struct _FoldDeviance:
    f64 dev
    Py_ssize_t count


### Accumulate held-out deviance across one packed marker row
cdef _FoldDeviance _devianceRow(
        const u8* row, const f64* p, const f64[:, ::1] Q,
        Py_ssize_t j, Py_ssize_t N, Py_ssize_t K,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed
    ) noexcept nogil:
    cdef:
        _FoldDeviance z = _FoldDeviance(0.0, 0)
        f64 h[16]
        u8 g[16]
        f64 prods[64]
        f64 logs[64]
        int n = 0, np_log = 0, m
        bint bad = False
        Py_ssize_t pos = 0, i
        uint64_t lo = 0, span = 0, base, mask
        u8 d
        f64 x, a, b, v = 1.0
    if N <= 0 or fold < 0 or folds <= 0 or not fm_fold_bounds(
        <uint64_t>fold, <uint64_t>folds, &lo, &span
    ):
        return z
    base = fm_fold_base(<uint64_t>j, 0, <uint64_t>N, seed)
    while pos < N:
        m = <int>min(<Py_ssize_t>64, N - pos)
        mask = fm_held_mask64(base + <uint64_t>pos, m, lo, span)
        while mask:
            i = pos + fm_ctz64(mask)
            mask &= mask - 1
            d = decodePacked(row, i)
            if d == 9:
                continue
            z.count += 1
            x = 2.0 * dotRow(p, &Q[i, 0], K)
            if not fm_isfinite64(x):
                bad = True
                continue

            # Keep the original arithmetic at extremes and keep grouped products normal
            if x < 2e-9 or x > 2.0 - 2e-9:
                z.dev += _devianceTerm(x, d)
                continue
            a = 0.5 * x
            b = 1.0 - a
            v *= b * b if d == 0 else 4.0 * a * b if d == 1 else a * a
            h[n], g[n] = x, d
            n += 1
            if n == 16:
                if v <= 0.5:
                    z.dev += _pushNegLog(prods, logs, &np_log, v)
                else:
                    z.dev += _devianceSaturated(h, g, n)
                v, n = 1.0, 0
        pos += 64
    if n != 0:
        if v <= 0.5:
            z.dev += _pushNegLog(prods, logs, &np_log, v)
        else:
            z.dev += _devianceSaturated(h, g, n)
    if np_log != 0:
        z.dev += _flushNegLogs(prods, logs, np_log)
    if bad:
        z.dev = fm_qnan()
    return z


### Evaluate one packed held-out fold
cpdef void devianceFoldPacked(
        const u8[:, ::1] B, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[::1] res,
        const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed,
        const uintptr_t[::1] rows=None, Py_ssize_t m0=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = packedCount(B, rows)
        Py_ssize_t K = 0
        Py_ssize_t j, count = 0
        int tag = 0, n_nan = 0, n_ninf = 0, n_pinf = 0
        f64 r = 0.0
        _FoldDeviance z
    if res is None or res.shape[0] < 2:
        return
    if P is None or Q is None or M <= 0 or N <= 0:
        res[0] = 0.0
        res[1] = 0.0
        return
    K = Q.shape[1]
    if (
        K <= 0 or P.shape[0] < M or P.shape[1] != K or Q.shape[0] < N
        or (rows is None and (B is None or B.shape[1] < (N + 3) // 4))
    ):
        res[0] = 0.0
        res[1] = 0.0
        return
    for j in prange(M, schedule="static"):
        z = _devianceRow(packedRow(B, rows, j), &P[j, 0], Q, m0 + j, N, K, fold, folds, seed)
        tag = fm_nonfinite_tag(z.dev)
        if tag:
            n_nan += (tag >> 2) & 1
            n_ninf += tag & 1
            n_pinf += (tag >> 1) & 1
        else:
            r += z.dev
        count += z.count
    res[0] = fm_nonfinite_value(n_nan, n_ninf, n_pinf) if (n_nan or n_ninf or n_pinf) else r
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
        const f32* up = NULL
        const f32* vp = NULL
        const u32* w = NULL
        Py_ssize_t n = UP.shape[0]
        Py_ssize_t K = 1
    if (
        n < 1 or n > 3 or j < 0 or j >= n or UQ.shape[1] == 0
        or VP.shape[0] != n or VP.shape[1] != UP.shape[1]
        or UQ.shape[0] != n or VQ.shape[0] != n or VQ.shape[1] != UQ.shape[1]
        or A.shape[0] < n or A.shape[1] != n or b.shape[0] < n
    ):
        return False
    up = &UQ[0, 0] if UP.shape[1] == 0 else &UP[0, 0]
    vp = &UQ[0, 0] if VP.shape[1] == 0 else &VP[0, 0]
    if weights is not None and UP.shape[1] > 0:
        if weights.shape[0] == 0 or UP.shape[1] % weights.shape[0] != 0:
            return False
        K = UP.shape[1] // weights.shape[0]
        w = &weights[0]
    with nogil:
        fm_zal_run(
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
    if I == 1:
        return a[0] * V[j]
    if I == 2:
        return a[0] * V[j] + a[1] * V[J + j]
    if I == 3:
        return a[0] * V[j] + a[1] * V[J + j] + a[2] * V[2 * J + j]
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
                x[j] = clampP(x[j] - _zalDot(&V[0, 0], &a[0], I, J, j))
        return
    for j in prange(J, schedule="static"):
        x[j] = clampP(x[j] - _zalDot(&V[0, 0], &a[0], I, J, j))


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
        q[j + k] = clampP(q[j + k] - _zalDot(V, a, I, J, j + k))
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
        int nonzero = 0
        int exp = 0
        int exp_sign = 1
        int nf = 0
        uint64_t frac = 0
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
        if c != 48:
            nonzero = 1
        x = 10.0 * x + <f64>(c - 48)
        digit = 1
        pos += 1
        c = <unsigned char>pos[0]
    if c == 46:
        pos += 1
        c = <unsigned char>pos[0]
        while 48 <= c <= 57:
            if c != 48:
                nonzero = 1
            if nf < 18:
                frac = 10 * frac + <uint64_t>(c - 48)
                nf += 1
            else:
                if nf == 18:
                    x += <f64>frac * _DECIMAL_SCALE[308 - 18]
                    place = 1e-19
                    nf = 19
                x += <f64>(c - 48) * place
                place *= 0.1
            digit = 1
            pos += 1
            c = <unsigned char>pos[0]
        if 0 < nf <= 18:
            x += <f64>frac * _DECIMAL_SCALE[308 - nf]
    if not digit or x > 1e300:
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
            if exp <= 325:
                exp = 10 * exp + <int>(c - 48)
                if exp > 325:
                    exp = 326
            pos += 1
            c = <unsigned char>pos[0]
        if exp > 308:
            if exp_sign > 0 and x != 0.0:
                return NULL
            if exp_sign < 0 and exp <= 325:
                x = x * _DECIMAL_SCALE[0] * _DECIMAL_SCALE[308 - (exp - 308)]
            else:
                x = 0.0
        else:
            x *= _DECIMAL_SCALE[308 + exp_sign * exp]
    if x > 1e300:
        return NULL
    if sign < 0.0 and nonzero:
        value[0] = -1.0
    else:
        value[0] = sign * x
    return pos


### Validate likelihood triplets and optionally canonicalize signed zeros
cdef inline bint _checkLikelihoods(f32* x, const Py_ssize_t n, const bint canonical) noexcept nogil:
    cdef:
        Py_ssize_t i, bad = 0
        f32 a, b, c
    for i in prange(n, schedule="static"):
        a = x[3 * i]
        b = x[3 * i + 1]
        c = x[3 * i + 2]
        if not fm_likelihood_triplet_valid(a, b, c, canonical):
            bad += 1
        elif canonical:
            fm_store_likelihood(&x[3 * i], a)
            fm_store_likelihood(&x[3 * i + 1], b)
            fm_store_likelihood(&x[3 * i + 2], c)
    return bad == 0


### Validate normalized likelihood triplets
cpdef bint validLikelihoods(const f32[:, :, ::1] L) noexcept nogil:
    cdef Py_ssize_t n = L.shape[0] * L.shape[1]
    if n == 0 or L.shape[2] != 3:
        return False
    return _checkLikelihoods(<f32*>&L[0, 0, 0], n, False)


### Validate likelihoods while canonicalizing signed zeros in place
cpdef bint canonicalLikelihoods(f32[:, :, ::1] L) noexcept nogil:
    cdef Py_ssize_t n = L.shape[0] * L.shape[1]
    if n == 0 or L.shape[2] != 3:
        return False
    return _checkLikelihoods(&L[0, 0, 0], n, True)


### Parse a Beagle marker into normalized triplets
cdef int _parseLikelihoodRow(
        f32* out, char* pos, Py_ssize_t size, Py_ssize_t N, u8* support, Py_ssize_t* info_out
    ) noexcept nogil:
    cdef:
        char* start = pos
        Py_ssize_t i, obs = 0
        f64 l0 = 0.0
        f64 l1 = 0.0
        f64 l2 = 0.0
        f64 total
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
            fm_isfinite64(l0) and fm_isfinite64(l1) and fm_isfinite64(l2)
            and fm_isfinite64(total) and l0 >= 0.0 and l1 >= 0.0
            and l2 >= 0.0 and total > 0.0
        ):
            return 2

        if total < 1e-300:
            l0 *= 1e300
            l1 *= 1e300
            l2 *= 1e300
            total = l0 + l1 + l2
        fm_store_likelihood(&out[3 * i], <f32>(l0 / total))
        fm_store_likelihood(&out[3 * i + 1], <f32>(l1 / total))
        fm_store_likelihood(&out[3 * i + 2], <f32>(l2 / total))
        if (support != NULL or info_out != NULL) and not flatLikelihood(
            out[3 * i], out[3 * i + 1], out[3 * i + 2]
        ):
            if support != NULL:
                support[i] = 1
            if info_out != NULL:
                obs += 1
    while pos[0] == 32 or pos[0] == 9 or pos[0] == 10 or pos[0] == 13:
        pos += 1
    if pos[0] != 0 or pos - start != size:
        return 1
    if info_out != NULL:
        info_out[0] = obs
    return 0


### Parse a single likelihood row
def parseLikelihoodLine(f32[:, ::1] out, bytes line not None, u8[::1] support=None):
    cdef:
        Py_ssize_t N = out.shape[0]
        u8* seen = NULL
    if out.shape[1] != 3:
        raise ValueError("Likelihood output must have three columns")
    if support is not None:
        if support.shape[0] != N:
            raise ValueError("Likelihood support does not match the sample count")
        if N:
            seen = &support[0]
    return _parseLikelihoodRow(&out[0, 0] if N else NULL, line, len(line), N, seen, NULL)


### Hold per-row likelihood parsing input and status
ctypedef struct _LikelihoodRow:
    char* text
    Py_ssize_t size
    Py_ssize_t info
    int bad


### Parse rows in parallel and return the first invalid marker, indexed from one
def parseLikelihoodBatch(
        f32[:, :, ::1] out, tuple lines not None, u8[::1] support=None,
        bint prefetch=False, Py_ssize_t[::1] info=None
    ):
    cdef:
        Py_ssize_t n = len(lines), N = out.shape[1], stride = (N + 127) & ~127
        Py_ssize_t i, j, total = 0
        int nt, t
        bint count = info is not None
        bytes line
        _LikelihoodRow* rows
        u8* seen = NULL
    if out.shape[2] != 3 or N < 1 or n > out.shape[0]:
        raise ValueError("Likelihood output dimensions do not match the batch")
    if support is not None and support.shape[0] != N:
        raise ValueError("Likelihood support does not match the sample count")
    if count and info.shape[0] < 1:
        raise ValueError("Likelihood informative count output is empty")
    if not n:
        return 0
    nt = _sharedWorkers(n, stride, sizeof(u8), 1) if n * N >= 8192 else 1
    if prefetch:
        nt = min(nt, max(1, omp.omp_get_max_threads() - 1))
    rows = <_LikelihoodRow*>malloc(n * sizeof(_LikelihoodRow))
    if rows == NULL:
        raise MemoryError()
    try:
        if support is not None:
            seen = <u8*>calloc(<size_t>nt * <size_t>stride, sizeof(u8))
            if seen == NULL:
                raise MemoryError()
        for i in range(n):
            line = lines[i]
            rows[i].text = line
            rows[i].size = len(line)
            rows[i].info = 0
        for i in prange(n, nogil=True, schedule="static", num_threads=nt, use_threads_if=nt > 1):
            rows[i].bad = _parseLikelihoodRow(
                &out[i, 0, 0], rows[i].text, rows[i].size, N,
                seen + omp.omp_get_thread_num() * stride if seen != NULL else NULL,
                &rows[i].info if count else NULL,
            )
        for i in range(n):
            if rows[i].bad:
                return i + 1
            total += rows[i].info
        if count:
            info[0] += total
        if seen != NULL:
            for t in range(nt):
                for j in range(N):
                    support[j] |= seen[t * stride + j]
        return 0
    finally:
        free(seen)
        free(rows)


### Return pooled allele frequency and observation count
cdef struct _FreqRow:
    f32 freq
    Py_ssize_t obs


### Estimate one pooled frequency from a likelihood row
cdef inline _FreqRow _likelihoodFreqRow(
        const f32* gl, const Py_ssize_t marker, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed, const f32 empty
    ) noexcept nogil:
    cdef:
        Py_ssize_t off, blk, i, it, count = 0
        int step, bit
        uint64_t obs_n = 0, lo = 0, span = 0, base0, keep, bits, obs_bits
        uint64_t[128] active
        bint has_fold
        f32 f0, f1, f2
        f64 p, p1, u, uu, pu2, pp, w0, w1, w2, den, total
    if fold < 0 or folds <= 0:
        p = fm_gl_freq_row(gl, N, empty, &obs_n)
        return _FreqRow(<f32>p, <Py_ssize_t>obs_n)
    has_fold = fm_fold_bounds(<uint64_t>fold, <uint64_t>folds, &lo, &span) != 0
    base0 = fm_fold_base(<uint64_t>marker, 0, <uint64_t>N, seed)
    p = 0.3
    it = 0
    while it < 20:
        # Fold counts and informative keep masks are fused into the first sweep
        total = 0.0
        u = 1.0 - p
        uu = u * u
        pu2 = 2.0 * p * u
        pp = p * p
        off = 0
        blk = 0
        while off < N:
            step = <int>min(<Py_ssize_t>64, N - off)
            if it == 0 or blk >= 128:
                if has_fold:
                    keep = fm_keep_mask64(base0 + <uint64_t>off, step, lo, span)
                else:
                    keep = ~(<uint64_t>0) if step == 64 else ((<uint64_t>1 << step) - 1)
                obs_bits = 0
                bits = keep
                while bits:
                    bit = fm_ctz64(bits)
                    bits &= bits - 1
                    i = off + bit
                    f0 = gl[3 * i]
                    f1 = gl[3 * i + 1]
                    f2 = gl[3 * i + 2]
                    if flatLikelihood(f0, f1, f2):
                        continue
                    if it == 0:
                        count += 1
                        obs_bits |= <uint64_t>1 << bit
                    w0 = <f64>f0 * uu
                    w1 = <f64>f1 * pu2
                    w2 = <f64>f2 * pp
                    den = fmax(w0 + w1 + w2, 1e-300)
                    total += (w1 + 2.0 * w2) / den
                if it == 0 and blk < 128:
                    active[blk] = obs_bits
            else:
                bits = active[blk]
                while bits:
                    bit = fm_ctz64(bits)
                    bits &= bits - 1
                    i = off + bit
                    w0 = <f64>gl[3 * i] * uu
                    w1 = <f64>gl[3 * i + 1] * pu2
                    w2 = <f64>gl[3 * i + 2] * pp
                    den = fmax(w0 + w1 + w2, 1e-300)
                    total += (w1 + 2.0 * w2) / den
            off += 64
            blk += 1
        if count == 0:
            return _FreqRow(empty, 0)
        p1 = clampP(total / (2.0 * count))
        if fabs(p1 - p) <= 1e-8:
            return _FreqRow(<f32>p1, count)
        p = p1
        it += 1
    return _FreqRow(<f32>p, count)


### Estimate pooled marker frequencies and return the informative entry count
cpdef uint64_t estimateLikelihoodFreq(
        const f32[:, :, ::1] L, f32[::1] f,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        f32 empty=0.5, Py_ssize_t m0=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = L.shape[0]
        Py_ssize_t N = L.shape[1]
        Py_ssize_t j
        uint64_t count = 0
        _FreqRow row
    for j in prange(M, schedule="guided", chunksize=64):
        row = _likelihoodFreqRow(&L[j, 0, 0], m0 + j, N, fold, folds, seed, empty)
        f[j] = row.freq
        count += <uint64_t>row.obs
    return count


### Score one likelihood row in bounded sample blocks
cdef inline f64 _likelihoodLogRow(
        const f32* gl, const f64* p, const f64* Q, f64* h, f64* v,
        const Py_ssize_t N, const Py_ssize_t K, const Py_ssize_t blk,
        const Py_ssize_t j, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed,
        bint q_bad
    ) noexcept nogil:
    cdef:
        Py_ssize_t b = 0, n
        f64 r = 0.0, val
        int tag, nf = 0
        bint check = q_bad or fm_any_nonfinite(p, <size_t>K) != 0
    while b < N:
        n = min(blk, N - b)
        fm_h_row(&Q[b * K], p, h, n, K)
        if check:
            fm_fix_h_nonfinite(p, &Q[b * K], h, 1, <int>n, <int>K)
        val = _scoreLikelihoodSpan(&gl[3 * b], h, v, j, b, n, N, fold, folds, seed)
        tag = fm_nonfinite_tag(val)
        if tag:
            nf |= tag
        else:
            r = r + val
        b += blk
    if nf:
        return fm_nonfinite_mask(nf)
    return r


### Evaluate the exact genotype-likelihood objective
cpdef f64 loglikeLikelihood(
        const f32[:, :, ::1] L, const f64[:, ::1] P,
        const f64[:, ::1] Q, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0, Py_ssize_t m0=0
    ) except? -1:
    cdef:
        Py_ssize_t M = 0
        Py_ssize_t N = 0
        Py_ssize_t K = 0
        Py_ssize_t blk = 0
        Py_ssize_t stride = 0
        Py_ssize_t j, b
        int n_thr, tag = 0, n_nan = 0, n_ninf = 0, n_pinf = 0
        bint q_bad = False
        size_t mem = 0
        f64* h_all = NULL
        f64* v_all = NULL
        f64* h = NULL
        f64* v = NULL
        f64 t, val = 0.0
        f64 r = 0.0
    if L is None or P is None or Q is None:
        raise ValueError("Missing likelihood objective inputs")
    M = L.shape[0]
    N = L.shape[1]
    K = Q.shape[1]
    if M <= 0 or N <= 0:
        return 0.0
    if L.shape[2] != 3 or K < 1 or P.shape[0] < M or P.shape[1] != K or Q.shape[0] < N:
        raise ValueError("Invalid likelihood objective dimensions")
    blk = min(N, LIKELIHOOD_SAMPLE_BLOCK)
    stride = (blk + 15) & ~15
    if (K >= 4 or (K >= 2 and N >= 8192)) and M >= 16 and N >= 64:
        return _loglikeGemm(
            None, L, None, P, Q, M, N, False, False, None, None, fold, folds, seed, m0
        )
    n_thr = _sharedWorkers(M, stride, sizeof(f64), 2)
    _workspaceSize(&mem, <size_t>n_thr, <size_t>stride, sizeof(f64))
    h_all = <f64*>malloc(mem)
    v_all = <f64*>malloc(mem)
    if h_all is NULL or v_all is NULL:
        free(h_all)
        free(v_all)
        _memoryError()
    with nogil:
        q_bad = fm_any_nonfinite_mt(&Q[0, 0], <size_t>N * <size_t>K, n_thr) != 0
    with nogil, parallel(num_threads=n_thr):
        h = &h_all[omp.omp_get_thread_num() * stride]
        v = &v_all[omp.omp_get_thread_num() * stride]

        # Bound accumulation error with private row and block sums
        for b in prange(0, M, 256, schedule="static"):
            t = 0.0
            for j in range(b, min(b + 256, M)):
                val = _likelihoodLogRow(
                    &L[j, 0, 0], &P[j, 0], &Q[0, 0], h, v, N, K, blk,
                    m0 + j, fold, folds, seed, q_bad
                )
                tag = fm_nonfinite_tag(val)
                if tag:
                    n_nan += (tag >> 2) & 1
                    n_ninf += tag & 1
                    n_pinf += (tag >> 1) & 1
                else:
                    t = t + val
            r += t
    free(h_all)
    free(v_all)
    if n_nan or n_ninf or n_pinf:
        return fm_nonfinite_value(n_nan, n_ninf, n_pinf)
    return r


### Accumulate held-out negative log-likelihood across one likelihood row
cdef _FoldDeviance _likelihoodDevianceRow(
        const f32* gl, const f64* p, const f64[:, ::1] Q,
        Py_ssize_t j, Py_ssize_t N, Py_ssize_t K,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed
    ) noexcept nogil:
    cdef:
        _FoldDeviance z = _FoldDeviance(0.0, 0)
        f64 prods[64]
        f64 logs[64]
        int terms = 0, np_log = 0, m, tag
        bint bad = False
        Py_ssize_t pos = 0, i
        uint64_t lo = 0, span = 0, base, mask
        f32 f0, f1, f2
        f64 h, u, raw, den, prod = 1.0
    if N <= 0 or fold < 0 or folds <= 0 or not fm_fold_bounds(
        <uint64_t>fold, <uint64_t>folds, &lo, &span
    ):
        return z
    base = fm_fold_base(<uint64_t>j, 0, <uint64_t>N, seed)
    while pos < N:
        m = <int>min(<Py_ssize_t>64, N - pos)
        mask = fm_held_mask64(base + <uint64_t>pos, m, lo, span)
        while mask:
            i = pos + fm_ctz64(mask)
            mask &= mask - 1
            f0 = gl[3 * i]
            f1 = gl[3 * i + 1]
            f2 = gl[3 * i + 2]
            if flatLikelihood(f0, f1, f2):
                continue
            z.count += 1
            h = dotRow(p, &Q[i, 0], K)
            if not fm_isfinite64(h):
                bad = True
                continue
            h = clampP(h)
            u = 1.0 - h
            raw = <f64>f0 * u * u + 2.0 * <f64>f1 * h * u + <f64>f2 * h * h
            tag = fm_nonfinite_tag(raw)
            if tag & 6:
                bad = True
                continue
            den = 1e-300 if tag == 1 else fmax(raw, 1e-300)
            if den < 1e-35:
                z.dev += _pushNegLog(prods, logs, &np_log, den)
            else:
                prod *= den
                terms += 1
                if terms == 8:
                    z.dev += _pushNegLog(prods, logs, &np_log, prod)
                    prod = 1.0
                    terms = 0
        pos += 64
    if terms != 0:
        z.dev += _pushNegLog(prods, logs, &np_log, prod)
    if np_log != 0:
        z.dev += _flushNegLogs(prods, logs, np_log)
    if bad:
        z.dev = fm_qnan()
    return z


### Evaluate held-out genotype-likelihood negative log likelihood
cpdef void likelihoodFold(
        const f32[:, :, ::1] L, const f64[:, ::1] P,
        const f64[:, ::1] Q, f64[::1] res,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed, Py_ssize_t m0=0
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = 0
        Py_ssize_t N = 0
        Py_ssize_t K = 0
        Py_ssize_t j, count = 0
        int bad = 0
        f64 r = 0.0
        _FoldDeviance z
    if res is None or res.shape[0] < 2:
        return
    if L is None or P is None or Q is None:
        res[0] = 0.0
        res[1] = 0.0
        return
    M = L.shape[0]
    N = L.shape[1]
    K = Q.shape[1]
    if (
        M <= 0 or N <= 0 or K <= 0 or L.shape[2] != 3
        or P.shape[0] < M or P.shape[1] != K or Q.shape[0] < N
    ):
        res[0] = 0.0
        res[1] = 0.0
        return
    for j in prange(M, schedule="static"):
        z = _likelihoodDevianceRow(&L[j, 0, 0], &P[j, 0], Q, m0 + j, N, K, fold, folds, seed)
        if not fm_isfinite64(z.dev):
            bad += 1
        else:
            r += z.dev
        count += z.count
    res[0] = fm_qnan() if bad else r
    res[1] = <f64>count


### Score one likelihood row with fixed stack buffers for weighted bootstrap
cdef inline f64 _weightedLikelihoodRow(
        const f32* gl, const f64* p, const f64* Q,
        const Py_ssize_t N, const Py_ssize_t K, const Py_ssize_t j,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed,
        bint q_bad
    ) noexcept nogil:
    cdef:
        f64[512] h
        f64[512] v
    return _likelihoodLogRow(gl, p, Q, h, v, N, K, 512, j, fold, folds, seed, q_bad)


### Score one genotype row with bounded vector buffers
cdef inline f64 _weightedCallRow(
        const u8* row, const f64* p, const f64* Q,
        const Py_ssize_t N, const Py_ssize_t K, const Py_ssize_t j,
        const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed,
        bint q_bad
    ) noexcept nogil:
    cdef:
        f64[512] h
        u8[512] mask
        f64[512] c
        bint vec = N >= 64
    return _packedLoglikeBlocked(
        row, Q, p, h, mask, c, j, N, K, 512, vec, True, True, fold, folds, seed, q_bad
    )


### Score weighted markers without repeating rows
cpdef f64 loglikeWeighted(
        const u8[:, ::1] B, const f32[:, :, ::1] L,
        const f64[:, ::1] P, const f64[:, ::1] Q,
        const u32[::1] markers, const u32[::1] weights,
        Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) except? -1:
    cdef:
        Py_ssize_t U = 0
        Py_ssize_t N = 0
        Py_ssize_t K = 0
        Py_ssize_t panel = 0
        Py_ssize_t z, j
        bint vec = False, q_bad = False
        int tag = 0, n_nan = 0, n_ninf = 0, n_pinf = 0
        f64 total = 0.0, val = 0.0
    if markers is None or weights is None or P is None or Q is None:
        raise ValueError("Missing weighted likelihood inputs")
    U = markers.shape[0]
    N = Q.shape[0]
    K = Q.shape[1]
    if weights.shape[0] != U:
        raise ValueError("Marker indices and weights must have matching lengths")
    if U <= 0 or N <= 0:
        return 0.0
    if K < 1 or P.shape[1] != K:
        raise ValueError("Invalid weighted likelihood dimensions")
    if L is not None:
        if L.shape[1] < N or L.shape[2] != 3:
            raise ValueError("Invalid weighted likelihood panel dimensions")
        panel = L.shape[0]
    else:
        if B is None and rows is None:
            raise ValueError("Missing weighted genotype panel")
        if rows is None and B.shape[1] < (N + 3) // 4:
            raise ValueError("Packed genotype row width is too small")
        panel = packedCount(B, rows)
    for z in range(U):
        if <Py_ssize_t>markers[z] >= panel or <Py_ssize_t>markers[z] >= P.shape[0]:
            raise ValueError("Weighted marker index is outside the panel")
    vec = N >= 64
    if (K >= 4 or (K >= 2 and N >= 8192)) and U >= 16 and N >= 64:
        return _loglikeGemm(
            B, L, rows, P, Q, U, N, vec, True, markers, weights, fold, folds, seed
        )
    with nogil:
        q_bad = fm_any_nonfinite_mt(&Q[0, 0], <size_t>N * <size_t>K, omp.omp_get_max_threads()) != 0
        for z in prange(U, schedule="static"):
            if weights[z] == 0:
                continue
            j = markers[z]
            if L is not None:
                val = _weightedLikelihoodRow(
                    &L[j, 0, 0], &P[j, 0], &Q[0, 0], N, K, j, fold, folds, seed, q_bad
                )
            else:
                val = _weightedCallRow(
                    packedRow(B, rows, j), &P[j, 0], &Q[0, 0], N, K, j, fold, folds, seed, q_bad
                )
            tag = fm_nonfinite_tag(val)
            if tag:
                n_nan += (tag >> 2) & 1
                n_ninf += tag & 1
                n_pinf += (tag >> 1) & 1
            else:
                total += <f64>weights[z] * val
    if n_nan or n_ninf or n_pinf:
        return fm_nonfinite_value(n_nan, n_ninf, n_pinf)
    return total


### Count metadata rows across Unicode blocks
def textRows(str text not None, Py_ssize_t[::1] state not None, int fields):
    if state.shape[0] != 3 or fields < 1:
        raise ValueError("Invalid text-row state")
    cdef:
        Py_ssize_t row = state[0], n = state[1]
        bint word = state[2]
        Py_UCS4 c
    for c in text:
        if c == 10:
            if n != fields:
                return -row - 1
            row += 1
            n = 0
            word = False
        elif Py_UNICODE_ISSPACE(c):
            word = False
        elif not word:
            n += 1
            word = True
    state[0], state[1], state[2] = row, n, word
    return 0


### Span one ASCII projection text line
ctypedef struct _ProjectionRow:
    const u8* b
    const u8* e


### Locate line spans inside one ASCII text block
cdef inline Py_ssize_t _scanProjectionRows(
        const u8* p, const u8* end, _ProjectionRow* out, Py_ssize_t cap,
        bint skip_blank=True, bint skip_comments=False
    ) noexcept nogil:
    cdef:
        Py_ssize_t n = 0
        const u8* e
    while p < end:
        e = <const u8*>memchr(p, 10, end - p)
        if e == NULL:
            e = end
        if skip_blank:
            while p < e and fm_projection_space(p[0]):
                p += 1
        if (not skip_blank) or (p < e and (not skip_comments or p[0] != 35)):
            if n == cap:
                return -1
            out[n].b = p
            out[n].e = e
            n += 1
        p = e + (e < end)
    return n


### Parse one bounded ASCII projection block into preallocated frequencies
def projectionBlock(str text not None, f64[:, ::1] P not None, bint info):
    cdef:
        Py_ssize_t K = P.shape[1], size = len(text), min_row, cap, n, i, bad = 0
        const u8* p
        _ProjectionRow* rows
    if not text.isascii() or K < 1:
        return -1
    p = PyUnicode_1BYTE_DATA(text)
    min_row = 2 * K + (6 if info else 0)
    cap = min(P.shape[0], size // min_row + 1)
    rows = <_ProjectionRow*>malloc(max(1, cap) * sizeof(_ProjectionRow))
    if rows == NULL:
        raise MemoryError()
    try:
        n = _scanProjectionRows(p, p + size, rows, cap, True, not info)
        if n <= 0:
            return n
        for i in prange(
            n, nogil=True, schedule="static", num_threads=min(n, omp.omp_get_max_threads()),
            use_threads_if=n * K >= 8192 and n > 1 and omp.omp_get_max_threads() > 1,
        ):
            bad += fm_projection_row(rows[i].b, rows[i].e, &P[i, 0], K, info)
        return -1 if bad else n
    finally:
        free(rows)


### Flip allele-swapped projection rows in place across worker threads
cdef inline void _flipProjectionRows(
        f64[:, ::1] P, const signed char* flags, Py_ssize_t M, Py_ssize_t K
    ) noexcept nogil:
    cdef Py_ssize_t i, k
    for i in prange(
        M, schedule="static", num_threads=min(M, omp.omp_get_max_threads()),
        use_threads_if=M * K >= 16384 and omp.omp_get_max_threads() > 1,
    ):
        if flags[i] & 1:
            for k in range(K):
                P[i, k] = 1.0 - P[i, k]


### Validate and flip annotated projection frequencies against raw BIM/meta text
def alignProjectionText(
        str text not None, str ref_text not None, f64[:, ::1] P not None,
        bint bim, bint allow_ambiguous):
    cdef:
        Py_ssize_t M = P.shape[0], K = P.shape[1], i
        Py_ssize_t flips = 0, n_amb = 0, bad = 0
        int res, allow = 1 if allow_ambiguous else 0, is_bim = 1 if bim else 0
        const u8* p
        _ProjectionRow* p_rows = NULL
        _ProjectionRow* r_rows = NULL
        signed char* flags = NULL
    if M == 0 or not text.isascii() or not ref_text.isascii() or K < 1:
        return None
    p_rows = <_ProjectionRow*>malloc(<size_t>M * sizeof(_ProjectionRow))
    r_rows = <_ProjectionRow*>malloc(<size_t>M * sizeof(_ProjectionRow))
    flags = <signed char*>malloc(<size_t>M)
    if p_rows == NULL or r_rows == NULL or flags == NULL:
        free(p_rows)
        free(r_rows)
        free(flags)
        raise MemoryError()
    try:
        p = PyUnicode_1BYTE_DATA(text)
        if _scanProjectionRows(p, p + len(text), p_rows, M) != M:
            return None
        p = PyUnicode_1BYTE_DATA(ref_text)
        if _scanProjectionRows(p, p + len(ref_text), r_rows, M, False) != M:
            return None
        for i in prange(
            M, nogil=True, schedule="static", num_threads=min(M, omp.omp_get_max_threads()),
            use_threads_if=M >= 1024 and omp.omp_get_max_threads() > 1,
        ):
            res = fm_align_projection_line(
                p_rows[i].b, p_rows[i].e, r_rows[i].b, r_rows[i].e, is_bim, allow
            )
            if res < 0:
                bad += 1
            else:
                flags[i] = <signed char>res
                flips += res & 1
                n_amb += (res >> 1) & 1
        if bad:
            return None
        if flips:
            with nogil:
                _flipProjectionRows(P, flags, M, K)
        return flips, n_amb
    finally:
        free(p_rows)
        free(r_rows)
        free(flags)


### Validate and flip annotated projection frequencies against pre-parsed metadata rows
def alignProjectionRows(
        str text not None, list rows not None, f64[:, ::1] P not None, bint allow_ambiguous):
    cdef:
        Py_ssize_t M = P.shape[0], K = P.shape[1], i
        Py_ssize_t flips = 0, n_amb = 0
        int res, allow = 1 if allow_ambiguous else 0
        const u8* p
        _ProjectionRow* p_rows = NULL
        signed char* flags = NULL
        object item, s_snp, s_a1, s_a2
    if M == 0 or len(rows) != M or not text.isascii() or K < 1:
        return None
    p_rows = <_ProjectionRow*>malloc(<size_t>M * sizeof(_ProjectionRow))
    flags = <signed char*>malloc(<size_t>M)
    if p_rows == NULL or flags == NULL:
        free(p_rows)
        free(flags)
        raise MemoryError()
    try:
        p = PyUnicode_1BYTE_DATA(text)
        if _scanProjectionRows(p, p + len(text), p_rows, M) != M:
            return None
        for i in range(M):
            item = rows[i]
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                return None
            s_snp, s_a1, s_a2 = item[0], item[1], item[2]
            if (
                not isinstance(s_snp, str) or not isinstance(s_a1, str)
                or not isinstance(s_a2, str) or not s_snp.isascii()
                or not s_a1.isascii() or not s_a2.isascii()
            ):
                return None
            res = fm_align_projection_tokens(
                p_rows[i].b, p_rows[i].e,
                PyUnicode_1BYTE_DATA(s_snp), len(s_snp),
                PyUnicode_1BYTE_DATA(s_a1), len(s_a1),
                PyUnicode_1BYTE_DATA(s_a2), len(s_a2),
                allow,
            )
            if res < 0:
                return None
            flags[i] = <signed char>res
            flips += res & 1
            n_amb += (res >> 1) & 1
        if flips:
            with nogil:
                _flipProjectionRows(P, flags, M, K)
        return flips, n_amb
    finally:
        free(p_rows)
        free(flags)


FIXED_TEXT = bool(fm_fixed_supported())


### Format nonnegative unit doubles with exact fixed precision
def fixedText(const f64[:, ::1] X not None, bint tab=False):
    cdef:
        Py_ssize_t M = X.shape[0], K = X.shape[1]
        Py_ssize_t size, i
        int nt
        u8 sep = 9 if tab else 32
        unicode text
        u8* out
    if not FIXED_TEXT or M < 1 or K < 1 or K > (64 << 20) // 13:
        return None
    if M > (64 << 20) // (13 * K):
        return None
    if not fm_fixed_valid(&X[0, 0], M * K):
        return None
    size = 13 * M * K
    text = PyUnicode_New(size, 127)
    out = <u8*>PyUnicode_1BYTE_DATA(text)
    nt = omp.omp_get_max_threads() if M * K >= 8192 else 1
    if nt > M:
        nt = <int>M
    for i in prange(M, nogil=True, schedule="static", num_threads=nt, use_threads_if=nt > 1):
        fm_fixed_row(&X[i, 0], out + i * 13 * K, K, sep)
    return text


### Format nonnegative unit doubles with raw FAM/BIM/meta prefixes
def fixedAnnotatedText(str ref_text not None, const f64[:, ::1] X not None, int mode):
    cdef:
        Py_ssize_t M = X.shape[0], K = X.shape[1], i, row_num, total = 0, lim = 64 << 20
        Py_ssize_t bad = 0
        int nt
        const u8* p
        _ProjectionRow* r_rows = NULL
        fm_meta_span* spans = NULL
        Py_ssize_t* offs = NULL
        unicode text
        u8* out
    if (
        not FIXED_TEXT or M < 1 or K < 1 or mode < 0 or mode > 2
        or not ref_text.isascii() or K > lim // 13
    ):
        return None
    row_num = 13 * K
    if M > lim // row_num:
        return None
    if not fm_fixed_valid(&X[0, 0], M * K):
        return None
    r_rows = <_ProjectionRow*>malloc(<size_t>M * sizeof(_ProjectionRow))
    spans = <fm_meta_span*>malloc(<size_t>M * sizeof(fm_meta_span))
    offs = <Py_ssize_t*>malloc(<size_t>M * sizeof(Py_ssize_t))
    if r_rows == NULL or spans == NULL or offs == NULL:
        free(r_rows)
        free(spans)
        free(offs)
        raise MemoryError()
    try:
        p = PyUnicode_1BYTE_DATA(ref_text)
        if _scanProjectionRows(p, p + len(ref_text), r_rows, M, False) != M:
            return None
        nt = omp.omp_get_max_threads() if M >= 1024 else 1
        if nt > M:
            nt = <int>M
        for i in prange(
            M, nogil=True, schedule="static", num_threads=nt, use_threads_if=nt > 1
        ):
            if fm_parse_meta_line(r_rows[i].b, r_rows[i].e, mode, &spans[i]) != 0:
                bad += 1
        if bad:
            return None
        for i in range(M):
            if (
                spans[i].prefix > <size_t>(lim - total)
                or row_num > lim - total - <Py_ssize_t>spans[i].prefix
            ):
                return None
            offs[i] = total
            total += <Py_ssize_t>spans[i].prefix + row_num
        text = PyUnicode_New(total, 127)
        out = <u8*>PyUnicode_1BYTE_DATA(text)
        nt = omp.omp_get_max_threads() if M * K >= 8192 or M >= 1024 else 1
        if nt > M:
            nt = <int>M
        for i in prange(
            M, nogil=True, schedule="static", num_threads=nt, use_threads_if=nt > 1
        ):
            fm_write_annotated_row(r_rows[i].b, &spans[i], &X[i, 0], out + offs[i], K, mode)
        return text
    finally:
        free(r_rows)
        free(spans)
        free(offs)
