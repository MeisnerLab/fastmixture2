# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Bounded CPU statistics, EM maps and quadratic programs."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cpython.pycapsule cimport PyCapsule_GetName, PyCapsule_GetPointer
from cython.parallel import parallel, prange
from libc.math cimport fabs, fmax, fmin
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t, uintptr_t
from fastmixture2.packed cimport packedRow, decodePacked, flatLikelihood, fm_simd_init, heldOut, packedCount
from fastmixture2.threads cimport fm_blas_init, fm_blas_restore, fm_blas_serial

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64
ctypedef void (*gemm32)(
    char*, char*, int*, int*, int*, f64*, f64*, int*, f64*, int*, f64*, f64*, int*
) noexcept nogil
ctypedef void (*gemm64)(
    char*, char*, int64_t*, int64_t*, int64_t*, f64*, f64*, int64_t*,
    f64*, int64_t*, f64*, f64*, int64_t*
) noexcept nogil

cdef gemm32 _blas32 = NULL
cdef gemm64 _blas64 = NULL
cdef object _blas_pool = None
cdef bint _blas_parallel = True

PACKED_SIMD = bool(fm_simd_init())

cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>
    #ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
    #endif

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
        const uintptr_t mask = ~(uintptr_t)(page - 1);
        for (ptrdiff_t j = b; j <= e && cap >= page; ++j) {
            const uintptr_t row = j == e ? 0
                : rows ? rows[j] : (uintptr_t)(data + j * stride);
            const uintptr_t x = j == e ? 0 : (row + lo) & mask;
            const uintptr_t y = j == e ? 0 : (row + hi + page - 1) & mask;
            if (last && j < e && x >= first && x <= last) {
                if (y > last) last = y;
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
        return 0;
        #endif
    }

    static inline void fm_sqp_barrier(void) {
        #pragma omp barrier
    }

    static inline void fm_sqp_decode(
            const uint8_t *row, ptrdiff_t start, int n,
            double *d, double *a) {
        static const double dt[4] = {2.0, 0.0, 1.0, 0.0};
        static const double at[4] = {0.0, 0.0, 1.0, 2.0};
        int i = 0;
        for (; i < n && ((start + i) & 3); ++i) {
            const uint8_t c = (row[(start + i) >> 2]
                    >> (((start + i) & 3) << 1)) & 3;
            d[i] = dt[c];
            a[i] = at[c];
        }
        for (; i + 4 <= n; i += 4) {
            const uint8_t b = row[(start + i) >> 2];
            d[i] = dt[b & 3];
            a[i] = at[b & 3];
            d[i + 1] = dt[(b >> 2) & 3];
            a[i + 1] = at[(b >> 2) & 3];
            d[i + 2] = dt[(b >> 4) & 3];
            a[i + 2] = at[(b >> 4) & 3];
            d[i + 3] = dt[b >> 6];
            a[i + 3] = at[b >> 6];
        }
        for (; i < n; ++i) {
            const uint8_t c = (row[(start + i) >> 2]
                    >> (((start + i) & 3) << 1)) & 3;
            d[i] = dt[c];
            a[i] = at[c];
        }
    }

    #if FM_AVX2 || FM_NEON
    static inline void fm_sqp_lane(
            int code, double *t, double *w, double *v, int scored) {
        const double d = code == 0 ? 2.0 : code == 2 ? 1.0 : 0.0;
        const double a = code == 3 ? 2.0 : code == 2 ? 1.0 : 0.0;
        double h = t[0], u = 1.0 - h;
        if (scored) v[0] = d + a > 0.0
                ? (d > 0.0 ? h : u) * (d > 1.0 ? h : u) : 1.0;
        h = fmin(fmax(h, 1e-10), 1.0 - 1e-10);
        u = 1.0 - h;
        const double inv = 1.0 / (h * u), ih = u * inv, ia = h * inv;
        const double s1 = d * ih, s0 = a * ia;
        t[0] = s1 - s0;
        w[0] = s1 * ih + s0 * ia;
    }

    #if FM_NEON
    static inline void fm_sqp_neon_pair(
            int code, double *t, double *w, double *v, int scored) {
        static const double tab[16][4] = {
            {2, 2, 0, 0}, {0, 2, 0, 0}, {1, 2, 1, 0}, {0, 2, 2, 0},
            {2, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 1, 0}, {0, 0, 2, 0},
            {2, 1, 0, 1}, {0, 1, 0, 1}, {1, 1, 1, 1}, {0, 1, 2, 1},
            {2, 0, 0, 2}, {0, 0, 0, 2}, {1, 0, 1, 2}, {0, 0, 2, 2}
        };
        const float64x2_t one = vdupq_n_f64(1.0), zero = vdupq_n_f64(0.0);
        const float64x2_t d = vld1q_f64(tab[code]), a = vld1q_f64(tab[code] + 2);
        float64x2_t h = vld1q_f64(t), u = vsubq_f64(one, h);
        if (scored) {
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
        vst1q_f64(t, vsubq_f64(s1, s0));
        vst1q_f64(w, vaddq_f64(vmulq_f64(s1, ih), vmulq_f64(s0, ia)));
    }
    #endif

    #if FM_AVX2 && !defined(__AVX2__)
    FM_TARGET_AVX2 __attribute__((always_inline))
    #endif
    static inline void fm_sqp_fused(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v, int scored) {
        int i = 0;
        for (; i < n && ((start + i) & 3); ++i)
            fm_sqp_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                        t + i, w + i, scored ? v + i : NULL, scored);
        #if FM_AVX2
        const __m128 td = _mm_setr_ps(2, 0, 1, 0), ta = _mm_setr_ps(0, 0, 1, 2);
        const __m128i sh = _mm_setr_epi32(0, 2, 4, 6), mask = _mm_set1_epi32(3);
        const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
        #endif
        for (; i + 4 <= n; i += 4) {
            #if FM_AVX2
            const __m128i c = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(row[(start + i) >> 2]), sh), mask);
            const __m256d d = _mm256_cvtps_pd(_mm_permutevar_ps(td, c));
            const __m256d a = _mm256_cvtps_pd(_mm_permutevar_ps(ta, c));
            __m256d h = _mm256_loadu_pd(t + i), u = _mm256_sub_pd(one, h);
            if (scored) {
                const __m256d x = _mm256_blendv_pd(u, h, _mm256_cmp_pd(d, zero, _CMP_GT_OQ));
                const __m256d y = _mm256_blendv_pd(u, h, _mm256_cmp_pd(d, one, _CMP_GT_OQ));
                const __m256d obs = _mm256_cmp_pd(_mm256_add_pd(d, a), zero, _CMP_GT_OQ);
                _mm256_storeu_pd(v + i, _mm256_blendv_pd(one, _mm256_mul_pd(x, y), obs));
            }
            h = _mm256_min_pd(_mm256_max_pd(h, _mm256_set1_pd(1e-10)),
                             _mm256_set1_pd(1.0 - 1e-10));
            u = _mm256_sub_pd(one, h);
            const __m256d inv = _mm256_div_pd(one, _mm256_mul_pd(h, u));
            const __m256d ih = _mm256_mul_pd(u, inv), ia = _mm256_mul_pd(h, inv);
            const __m256d s1 = _mm256_mul_pd(d, ih), s0 = _mm256_mul_pd(a, ia);
            _mm256_storeu_pd(t + i, _mm256_sub_pd(s1, s0));
            _mm256_storeu_pd(w + i, _mm256_add_pd(_mm256_mul_pd(s1, ih), _mm256_mul_pd(s0, ia)));
            #else
            const uint8_t b = row[(start + i) >> 2];
            fm_sqp_neon_pair(b & 15, t + i, w + i, scored ? v + i : NULL, scored);
            fm_sqp_neon_pair(b >> 4, t + i + 2, w + i + 2,
                             scored ? v + i + 2 : NULL, scored);
            #endif
        }
        for (; i < n; ++i)
            fm_sqp_lane((row[(start + i) >> 2] >> (((start + i) & 3) * 2)) & 3,
                        t + i, w + i, scored ? v + i : NULL, scored);
    }

    #if FM_AVX2 && !defined(__AVX2__)
    static FM_TARGET_AVX2 void fm_sqp_values_avx2(
            const uint8_t *row, ptrdiff_t start, int n, double *t, double *w) {
        fm_sqp_fused(row, start, n, t, w, NULL, 0);
    }

    static FM_TARGET_AVX2 void fm_sqp_scored_avx2(
            const uint8_t *row, ptrdiff_t start, int n, double *t, double *w, double *v) {
        fm_sqp_fused(row, start, n, t, w, v, 1);
    }
    #endif
    #endif

    // Bound scalar scratch even when Q tiles span more than 128 samples.
    static inline void fm_sqp_scalar(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v, int scored) {
        double d[128], a[128];
        for (int b = 0; b < n; b += 128) {
            const int size = n - b < 128 ? n - b : 128;
            fm_sqp_decode(row, start + b, size, d, a);
            #pragma omp simd
            for (int i = 0; i < size; ++i) {
                const int j = b + i;
                double h = t[j], u = 1.0 - h;
                if (scored) v[j] = d[i] + a[i] > 0.0
                        ? (d[i] > 0.0 ? h : u) * (d[i] > 1.0 ? h : u) : 1.0;
                h = fmin(fmax(h, 1e-10), 1.0 - 1e-10);
                u = 1.0 - h;
                const double inv = 1.0 / (h * u), ih = u * inv, ia = h * inv;
                const double s1 = d[i] * ih, s0 = a[i] * ia;
                t[j] = s1 - s0;
                w[j] = s1 * ih + s0 * ia;
            }
        }
    }

    static inline void fm_sqp_values(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w) {
        #if defined(__AVX2__) || FM_NEON
        fm_sqp_fused(row, start, n, t, w, NULL, 0);
        #else
        #if FM_AVX2
        if (fm_avx2) {
            fm_sqp_values_avx2(row, start, n, t, w);
            return;
        }
        #endif
        fm_sqp_scalar(row, start, n, t, w, NULL, 0);
        #endif
    }

    static inline void fm_sqp_values_scored(
            const uint8_t *row, ptrdiff_t start, int n,
            double *t, double *w, double *v) {
        #if defined(__AVX2__) || FM_NEON
        fm_sqp_fused(row, start, n, t, w, v, 1);
        #else
        #if FM_AVX2
        if (fm_avx2) {
            fm_sqp_scored_avx2(row, start, n, t, w, v);
            return;
        }
        #endif
        fm_sqp_scalar(row, start, n, t, w, v, 1);
        #endif
    }

    static inline double fm_sqp_log_products(
            double *x, double *out, size_t rows, size_t cols,
            size_t group) {
        size_t count = 0;
        double extra = 0.0;
        for (size_t row = 0; row < rows; ++row) {
            for (size_t i = 0; i < cols; i += group) {
                const size_t end = i + group < cols ? i + group : cols;
                double prod = 1.0;
                for (size_t j = i; j < end; ++j) prod *= x[row * cols + j];
                if (prod < 1e-280) {
                    for (size_t j = i; j < end; ++j)
                        extra += log(x[row * cols + j]);
                    prod = 1.0;
                }
                x[count++] = prod;
            }
        }
        #ifdef __APPLE__
        const int n = (int)count;
        vvlog(out, x, &n);
        #else
        #pragma omp simd
        for (size_t i = 0; i < count; ++i) out[i] = log(x[i]);
        #endif
        for (size_t i = 0; i < count; ++i) extra += out[i];
        return extra;
    }
    """
    void fm_sqp_values(const u8*, Py_ssize_t, int, f64*, f64*) noexcept nogil
    void fm_sqp_barrier() noexcept nogil
    void fm_sqp_values_scored(
        const u8*, Py_ssize_t, int, f64*, f64*, f64*
    ) noexcept nogil
    f64 fm_sqp_log_products(
        f64*, f64*, size_t, size_t, size_t
    ) noexcept nogil

# Cython requires anonymous enum constants for fixed-size stack arrays
cdef enum:
    K_MAX = 128
    QP_MAX = K_MAX + 2
    K_CHOLESKY = 64

# Expose the stack limit for Python validation
COMPILED_MAX_COMPONENTS = K_MAX
CHOLESKY_MIN_COMPONENTS = K_CHOLESKY

### Sweep one quadratic-program tableau pivot
cdef void _sweep(f64* tab, f64* tmp, int n, int piv, bint undo) noexcept nogil:
    cdef:
        int i, j
        f64[QP_MAX] v
        f64 p = tab[piv * n + piv]
        f64 inv, a
    if p == 0.0:
        return
    inv = 1.0 / p
    for i in range(n):
        tmp[i] = tab[i * n + piv]
        v[i] = inv * tmp[i]
        tab[i * n + piv] = 0.0
        tab[piv * n + i] = 0.0
    tmp[piv] = 1.0 if undo else -1.0
    v[piv] = inv * tmp[piv]

    # Use columns for small tableaux and contiguous rows otherwise
    if n <= 7:
        for i in range(n):
            a = v[i]
            for j in range(n):
                tab[j * n + i] -= a * tmp[j]
    else:
        for i in range(n):
            for j in range(n):
                tab[i * n + j] -= v[j] * tmp[i]


cdef extern from *:
    """
    #include <math.h>
    #include <float.h>

    static int fm_pc(int n, double *A, const double *dg, const int *fr) {
        for (int j = 0; j < n; ++j) {
            double *u = A + j * n;
            if (!isfinite(u[j]) || !(u[j] > dg[fr[j]] * 1e-12)) return 0;
            const double z = sqrt(u[j]), iz = 1.0 / z;
            u[j] = z;
            for (int k = j + 1; k < n; ++k) u[k] *= iz;
            for (int i = j + 1; i < n; ++i) {
                double *v = A + i * n;
                const double a = u[i];
                #pragma omp simd
                for (int k = i; k < n; ++k) v[k] -= a * u[k];
            }
        }
        return 1;
    }

    static void fm_ps(int n, const double *A, double *b) {
        for (int i = 0; i < n; ++i) {
            const double *u = A + i * n;
            const double z = b[i] /= u[i];
            #pragma omp simd
            for (int k = i + 1; k < n; ++k) b[k] -= u[k] * z;
        }
        for (int i = n - 1; i >= 0; --i) {
            const double *u = A + i * n;
            double z = b[i];
            for (int k = i + 1; k < n; ++k) z -= u[k] * b[k];
            b[i] = z / u[i];
        }
    }

    static int fm_pdqp(const double *T, const double *x, double *out, int n, int eq) {
        double A[128 * 128], b[128], v[128], d[128], dg[128];
        int st[128], fr[128];
        const int ld = n + eq + 1;
        const double tgt = eq ? T[n * ld + ld - 1] : 0.0;
        if (!isfinite(tgt)) return -1;
        for (int i = 0; i < n; ++i) {
            dg[i] = T[i * ld + i];
            if (!isfinite(dg[i]) || !(dg[i] > 0.0)
                    || !isfinite(x[i]) || x[i] < 0.0 || x[i] > 1.0) return -1;
            st[i] = 0;
            d[i] = 0.0;
        }
        for (int it = 0; it < 8; ++it) {
            int nf = 0;
            double sb = 0.0, nu = 0.0;
            for (int i = 0; i < n; ++i) {
                if (!st[i]) fr[nf++] = i;
                else {
                    d[i] = st[i] < 0 ? -x[i] : 1.0 - x[i];
                    sb += d[i];
                }
            }
            if (!nf && eq) return -2;
            for (int a = 0; a < nf; ++a) {
                const int ia = fr[a];
                double z = T[ia * ld + ld - 1];
                for (int i = 0; i < n; ++i)
                    if (st[i]) z -= T[ia * ld + i] * d[i];
                b[a] = z;
                for (int j = a; j < nf; ++j) A[a * nf + j] = T[ia * ld + fr[j]];
            }
            if (nf) {
                if (!fm_pc(nf, A, dg, fr)) return -1;
                fm_ps(nf, A, b);
                if (eq) {
                    for (int a = 0; a < nf; ++a) v[a] = 1.0;
                    fm_ps(nf, A, v);
                    double su = 0.0, sv = 0.0;
                    for (int a = 0; a < nf; ++a) su += b[a], sv += v[a];
                    if (!isfinite(sv) || !(sv > 0.0)) return -1;
                    nu = (su + sb - tgt) / sv;
                }
                for (int a = 0; a < nf; ++a) {
                    d[fr[a]] = b[a] - (eq ? nu * v[a] : 0.0);
                    if (!isfinite(d[fr[a]])) return -1;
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
                    double mu = nu - T[i * ld + ld - 1];
                    double z = fabs(nu) + fabs(T[i * ld + ld - 1]);
                    for (int j = 0; j < n; ++j) {
                        const double a = T[i * ld + j] * d[j];
                        mu += a;
                        z += fabs(a);
                    }
                    if (!isfinite(mu) || !isfinite(z)) return -1;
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
                        double mu = nu - T[i * ld + ld - 1];
                        double z = fabs(nu) + fabs(T[i * ld + ld - 1]);
                        for (int j = 0; j < n; ++j) {
                            const double a = T[i * ld + j] * d[j];
                            mu += a;
                            z += fabs(a);
                        }
                        if (!isfinite(mu) || !isfinite(z)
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
    int fm_pdqp(const f64*, const f64*, f64*, int, int) noexcept nogil
    size_t fm_sqp_page() noexcept nogil
    size_t fm_sqp_prefetch(const u8*, const uintptr_t*, size_t, Py_ssize_t, Py_ssize_t,
                         size_t, size_t, size_t, size_t) noexcept nogil

cdef size_t _page = fm_sqp_page()
PREFETCH = bool(_page)


### Request sample-window pages within one combined range budget
cpdef Py_ssize_t prefetch(
        const u8[:, ::1] B, const f32[:, :, ::1] L, bint gl,
        Py_ssize_t N, Py_ssize_t b, Py_ssize_t e,
        Py_ssize_t lo, Py_ssize_t hi, Py_ssize_t limit,
        const uintptr_t[::1] rows=None
    ) except -1 nogil:
    cdef Py_ssize_t M = L.shape[0] if gl else packedCount(B, rows)
    if not 0 <= b <= e <= M or not 0 <= lo <= hi <= N or limit < 0:
        raise ValueError("Invalid prefetch bounds")
    if b == e or lo == hi:
        return 0
    if gl:
        return fm_sqp_prefetch(<const u8*>&L[0, 0, 0], NULL, 12 * <size_t>N,
                               b, e, 12 * <size_t>lo, 12 * <size_t>hi, limit, _page)
    return fm_sqp_prefetch(NULL if rows is not None else &B[0, 0],
                           &rows[0] if rows is not None else NULL,
                           (N + 3) // 4, b, e, lo // 4, (hi + 3) // 4, limit, _page)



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

    if n >= K_CHOLESKY and fm_pdqp(tab, x, dlt, n, c) == 1:
        return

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


### Preserve the native team when a shared OpenMP BLAS setter changes it
def _blasSetter(fn):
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
    global _blas32, _blas64, _blas_pool, _blas_parallel
    cdef object cap, info
    if _blas_pool is None:
        import ctypes
        import scipy
        from scipy.linalg import cython_blas
        from threadpoolctl import ThreadpoolController

        cap = cython_blas.__pyx_capi__["dgemm"]
        info = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]
        if info.get("cython blas ilp64", False):
            _blas64 = <gemm64>PyCapsule_GetPointer(cap, PyCapsule_GetName(cap))
        else:
            _blas32 = <gemm32>PyCapsule_GetPointer(cap, PyCapsule_GetName(cap))
        _blas_pool = ThreadpoolController()

        # Limit inner BLAS while retaining a shared OpenMP outer team
        for p in _blas_pool.lib_controllers:
            if p.internal_api == "openblas" and p.threading_layer == "openmp":
                fn = getattr(p.dynlib, "omp_get_max_threads", None)
                if (fn is not None and ctypes.cast(fn, ctypes.c_void_p).value
                        == <uintptr_t>omp.omp_get_max_threads):
                    p.set_num_threads = _blasSetter(p.set_num_threads)

        # Older Accelerate versions cannot disable inner BLAS teams
        _blas_parallel = fm_blas_init() != 0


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
        int tiles = (<Py_ssize_t>N + ti - 1) // ti
        Py_ssize_t width = 2 * 64 * 64 + 64 * kp + 64 * (kp + K) + 64 * K
    if not fixed:
        tiles = max(tiles, (<Py_ssize_t>M + 63) // 64)
        width = max(width, 2 * 64 * 128 + 128 * kp + 64 * (kp + K) + 64 * K)
    if score and fixed:
        width += 64 * 64 * 17 // 16
    if limit < width * 8:
        raise ValueError("BLAS workspace limit cannot hold one tile")
    nt = min(nt, max(1, tiles), limit // (width * 8))
    _bindBlas()
    return _blas_pool, np.empty((nt, width))


### Multiply row-major tiles through the portable Fortran BLAS binding
cdef inline void _gemm(
        char ta, char tb, int m, int n, int k,
        const f64* a, int lda, const f64* b, int ldb,
        f64 beta, f64* c, int ldc
    ) noexcept nogil:
    cdef:
        f64 one = 1.0
        int64_t m64 = m, n64 = n, k64 = k
        int64_t la64 = lda, lb64 = ldb, lc64 = ldc
    if _blas32 != NULL:
        _blas32(
            &tb, &ta, &n, &m, &k, &one, <f64*>b, &ldb,
            <f64*>a, &lda, &beta, c, &ldc
        )
    else:
        _blas64(
            &tb, &ta, &n64, &m64, &k64, &one, <f64*>b, &lb64,
            <f64*>a, &la64, &beta, c, &lc64
        )


### Convert one frequency tile to score and signed curvature
cdef inline void _tileValues(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        f64* t, f64* w, int j0, int i0, int jm, int ni,
        bint gl, Py_ssize_t m0, Py_ssize_t n0,
        Py_ssize_t samples, Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        int j, i, idx, b
        u8 d
        f64 h, u, s1, s0, l0, l1, l2, a, den, z, inv, ih, ia
    if not gl and fold < 0:
        for j in range(jm):
            for b in range(0, ni, 128):
                idx = j * ni + b
                fm_sqp_values(
                    packedRow(G, rows, j0 + j), n0 + i0 + b,
                    min(128, ni - b), t + idx, w + idx
                )
        return
    for j in range(jm):
        for i in range(ni):
            idx = j * ni + i
            if fold >= 0 and heldOut(m0 + j0 + j, n0 + i0 + i, samples, fold, folds, seed):
                t[idx] = w[idx] = 0.0
                continue
            if gl:
                l0 = L[j0 + j, n0 + i0 + i, 0]
                l1 = L[j0 + j, n0 + i0 + i, 1]
                l2 = L[j0 + j, n0 + i0 + i, 2]
                if flatLikelihood(<f32>l0, <f32>l1, <f32>l2):
                    t[idx] = w[idx] = 0.0
                    continue
                h = fmin(fmax(t[idx], 1e-5), 1.0 - 1e-5)
                u = 1.0 - h
                a = l0 - 2.0 * l1 + l2
                den = fmax(l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300)
                z = (2.0 * (l1 - l0) + 2.0 * a * h) / den
                t[idx] = z
                w[idx] = z * z - 2.0 * a / den
            else:
                d = decodePacked(packedRow(G, rows, j0 + j), n0 + i0 + i)
                if d == 9:
                    t[idx] = w[idx] = 0.0
                    continue
                h = fmin(fmax(t[idx], 1e-10), 1.0 - 1e-10)
                u = 1.0 - h

                # Share one reciprocal across both allele terms
                inv = 1.0 / (h * u)
                ih, ia = u * inv, h * inv
                s1, s0 = <f64>d * ih, (2.0 - <f64>d) * ia
                t[idx] = s1 - s0
                w[idx] = s1 * ih + s0 * ia


### Reuse the score kernel on selected rows and weight Q statistics
cdef inline void _tileValuesWeighted(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        f64* t, f64* w, int j0, int i0, int jm, int ni,
        bint gl, Py_ssize_t n0, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const u32* markers, const u32* weights, bint q_side,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef int j, i, off
    cdef f64 wt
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


### Score a called-genotype tile while forming its Q statistics
cdef inline f64 _tileValuesScored(
        const u8[:, ::1] G, f64* t, f64* w, f64* v, f64* logs,
        int j0, int i0, int jm, int ni,
        Py_ssize_t m0, Py_ssize_t n0, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        int j, i, idx, row, b
        u8 d
        f64 h, u, s1, s0, inv, ih, ia
    if fold < 0:
        for j in range(jm):
            for b in range(0, ni, 128):
                idx = j * ni + b
                fm_sqp_values_scored(
                    packedRow(G, rows, j0 + j), n0 + i0 + b,
                    min(128, ni - b), t + idx, w + idx, v + idx
                )
        return fm_sqp_log_products(v, logs, jm, ni, 16)
    for j in range(jm):
        row = j0 + j
        for i in range(ni):
            idx = j * ni + i
            if heldOut(m0 + row, n0 + i0 + i, samples, fold, folds, seed):
                t[idx] = w[idx] = 0.0
                v[idx] = 1.0
                continue
            d = decodePacked(packedRow(G, rows, row), n0 + i0 + i)
            if d == 9:
                t[idx] = w[idx] = 0.0
                v[idx] = 1.0
                continue
            h = t[idx]
            u = 1.0 - h
            v[idx] = (h if d > 0 else u) * (h if d > 1 else u)
            h = fmin(fmax(h, 1e-10), 1.0 - 1e-10)
            u = 1.0 - h
            inv = 1.0 / (h * u)
            ih, ia = u * inv, h * inv
            s1, s0 = <f64>d * ih, (2.0 - <f64>d) * ia
            t[idx] = s1 - s0
            w[idx] = s1 * ih + s0 * ia
    return fm_sqp_log_products(v, logs, jm, ni, 16)


### Gather one bounded marker tile without reading zero-weight rows
cdef inline void _gatherP(
        const f64[:, ::1] P, f64* p, const u32* markers,
        const u32* weights, int j0, int n, int K, Py_ssize_t m0
    ) noexcept nogil:
    cdef int j, k
    cdef Py_ssize_t row
    for j in range(n):
        row = markers[j0 + j] - m0
        if weights[j0 + j] == 0:
            for k in range(K):
                p[j * K + k] = 0.0
            continue
        for k in range(K):
            p[j * K + k] = P[row, k]


### Pack unique outer products for the Hessian contraction
cdef inline void _outer(const f64* x, f64* z, int n, int K) noexcept nogil:
    cdef int i, k, l, c, kp = K * (K + 1) // 2
    for i in range(n):
        c = 0
        for k in range(K):
            for l in range(k, K):
                z[i * kp + c] = x[i * K + k] * x[i * K + l]
                c += 1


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
        Py_ssize_t limit=64 << 20
    ):
    cdef:
        int M = P.shape[0], N = Q.shape[0], K = Q.shape[1], kp = K * (K + 1) // 2
        int tj = 64, ti = 128
        int nt = min(work.shape[0], omp.omp_get_max_threads())
        int tiles, owner, source, nr, pre, mode = 0
        int ns = 1, nb, nm = 0, bi, nw, want, sp = 0, ja, batch = 1, producers
        Py_ssize_t width, size, window = 0, cap = 0, nxt = 0, i1 = 0
        bint wide = False, hint = False
        f64[:, ::1] scratch = None
        f64[:, :, ::1] hh = None
        f64[:, :, ::1] gg = None
        f64* t = NULL
        f64* w = NULL
        f64* z = NULL
        f64* hp = NULL
        f64* gp = NULL
        f64* pb = NULL
        f64* v = NULL
        f64* logs = NULL
        f64[::1] parts = None
        f64[:, ::1] prod = None
        const f64* zz = NULL
        f64 ll, val, total = 0.0
        const f64* p = NULL
        const u32* ms = NULL
        const u32* ws = NULL
        Py_ssize_t pos
        bint ordered = True
        int blk, beg, end, j0, i0, jm, ni, idx, row, k, l, c, count, jb, ib
    if score and (gl or not q_side or markers is not None or weights is not None):
        raise ValueError("Scored updates require unweighted genotype Q statistics")
    if _blas32 == NULL and _blas64 == NULL:
        raise RuntimeError("Create the BLAS workspace before updating statistics")
    if not 1 <= K <= K_MAX or nt < 1:
        raise ValueError("Invalid BLAS workspace")
    if (markers is None) != (weights is None):
        raise ValueError("Marker indices and weights must be paired")
    if markers is not None:
        if markers.shape[0] != weights.shape[0] or markers.shape[0] > M:
            raise ValueError("Marker indices and weights must have matching lengths")
        for pos in range(markers.shape[0]):
            if markers[pos] < m0 or markers[pos] - m0 >= M:
                raise ValueError("Weighted marker index is outside the P shard")
            if pos and markers[pos] <= markers[pos - 1]:
                ordered = False
        if not ordered and len(set(markers)) != markers.shape[0]:
            raise ValueError("Weighted marker indices must be unique")
        M = markers.shape[0]
        if M == 0:
            return 0.0 if score else None
        ms, ws = &markers[0], &weights[0]
    if q_side:
        ti = _sampleTile(N, nt)

    # Wider Q tiles retain enough tasks through bounded marker splits
    if split and q_side and ms == NULL and nt > 1 and _blas_parallel and M >= 64 and N >= 64:
        want = max(1, (2 * nt + 7) // 8)
        bi = max(64, min(1024, ((N // want + 7) // 8) * 8))
        nb, nm = (N + bi - 1) // bi, (M + 63) // 64
        ns = max(1, min(8, nm, (2 * nt + nb - 1) // nb))
        nw = 2 * 64 * bi + 64 * kp
        if score:
            nw += 64 * bi + 64 * ((bi + 15) // 16)
        size = (work.shape[0] * work.shape[1] + min(nt, nb * ns) * <Py_ssize_t>nw
                + ns * <Py_ssize_t>N * (kp + K) + nb * ns) * 8
        if size <= 64 << 20:
            import numpy as np
            try:
                scratch = np.empty((min(nt, nb * ns), nw))
                hh = np.empty((ns, N, kp))
                gg = np.empty((ns, N, K))
            except MemoryError:
                scratch, hh, gg = None, None, None
            else:
                work = scratch
                nt = work.shape[0]
                ti = bi
                wide = True
        if not wide:
            ns = 1
    owner = ti if q_side else tj
    source = tj if q_side else ti
    tiles = ((<Py_ssize_t>N if q_side else <Py_ssize_t>M) + owner - 1) // owner * ns
    if tiles == 0:
        return 0.0 if score else None
    nt = min(nt, tiles) if _blas_parallel else 1
    width = 2 * tj * ti + source * kp
    if not wide:
        width += owner * (kp + K) + tj * K
    if score:
        width += tj * ti + tj * ((ti + 15) // 16)
        import numpy as np
        parts = np.empty(tiles)
    if work.shape[1] < width:
        raise ValueError("BLAS workspace is smaller than one tile")

    # Cache reused products within the worker memory budget
    nr = P.shape[0] if q_side else N
    if not wide and tiles > 1 and (not q_side or (K >= 16 and ms == NULL)) and (
            8 * (nr * <Py_ssize_t>kp + work.shape[0] * work.shape[1]) <= limit
        ):
        import numpy as np
        try:
            prod = np.empty((nr, kp))
        except MemoryError:
            pass
    if q_side and ahead > 0 and ms == NULL and _page:
        # One producer prepares the samples in each worker wave
        batch = max(1, nt // ns)
        producers = ns * (((<Py_ssize_t>N + ti - 1) // ti + batch - 1) // batch)
        cap = ahead // (2 * producers)
        size = min(N, batch * ti)
        size = 12 * size if gl else (size + 3) // 4
        window = max(64, (cap // (size + 2 * _page) // 64) * 64)
    with nogil, parallel(num_threads=nt):
        mode = fm_blas_serial()
        if prod is not None:
            for pre in prange(nr, schedule="static"):
                _outer(&P[pre, 0] if q_side else &Q[pre, 0], &prod[pre, 0], 1, K)

            # prange has no implicit barrier inside a parallel region
            fm_sqp_barrier()
        t = &work[omp.omp_get_thread_num(), 0]
        w = t + tj * ti
        z = w + tj * ti
        if not wide:
            pb = z + source * kp + owner * (kp + K)
        if score:
            v = z + source * kp if wide else pb + tj * K
            logs = v + tj * ti
        for blk in prange(tiles, schedule="dynamic", chunksize=1):
            ll = 0.0
            beg = (blk // ns) * owner
            end = min(beg + owner, N if q_side else M)
            count = end - beg
            if wide:
                sp = blk % ns
                hp = &hh[sp, beg, 0]
                gp = &gg[sp, beg, 0]
            else:
                hp = z + source * kp
                gp = hp + owner * kp
            for idx in range(count * kp):
                hp[idx] = 0.0
            for idx in range(count * K):
                gp[idx] = 0.0
            if q_side:
                i0 = beg
                ni = count
                ja = (nm * sp // ns) * tj if wide else 0
                jb = min(M, (nm * (sp + 1) // ns) * tj) if wide else M
                hint = window > 0 and (i0 // owner) % batch == 0
                if hint:
                    i1 = n0 + min(N, i0 + batch * owner)
                    nxt = ja
                    prefetch(G, L, gl, samples, ja, min(ja + window, jb),
                             n0 + i0, i1, cap, rows)
                for j0 in range(ja, jb, 64):
                    if hint and j0 == nxt:
                        prefetch(G, L, gl, samples, min(j0 + window, jb), min(j0 + 2 * window, jb),
                                 n0 + i0, i1, cap, rows)
                        nxt = j0 + window
                    jm = min(tj, jb - j0)
                    if ms == NULL:
                        p = &P[j0, 0]
                    else:
                        _gatherP(P, pb, ms, ws, j0, jm, K, m0)
                        p = pb
                    _gemm('N', 'T', jm, ni, K, p, K, &Q[i0, 0], K, 0.0, t, ni)
                    if score:
                        ll = ll + _tileValuesScored(
                            G, t, w, v, logs, j0, i0, jm, ni,
                            m0, n0, samples, fold, folds, seed, rows
                        )
                    elif ms == NULL:
                        _tileValues(
                            G, L, t, w, j0, i0, jm, ni, gl,
                            m0, n0, samples, fold, folds, seed, rows
                        )
                    else:
                        _tileValuesWeighted(
                            G, L, t, w, j0, i0, jm, ni, gl,
                            n0, samples, fold, folds, seed, ms, ws, True, rows
                        )
                    if prod is None:
                        _outer(p, z, jm, K)
                        zz = z
                    else:
                        zz = &prod[j0, 0]
                    _gemm('T', 'N', ni, K, jm, t, ni, p, K, 1.0, gp, K)
                    _gemm('T', 'N', ni, kp, jm, w, ni, zz, kp, 1.0, hp, kp)
            else:
                j0 = beg
                jm = count
                if ms == NULL:
                    p = &P[j0, 0]
                else:
                    _gatherP(P, pb, ms, ws, j0, jm, K, m0)
                    p = pb
                for ib in range((<Py_ssize_t>N + ti - 1) // ti):
                    i0 = ib * ti
                    ni = min(ti, N - i0)
                    _gemm('N', 'T', jm, ni, K, p, K, &Q[i0, 0], K, 0.0, t, ni)
                    if ms == NULL:
                        _tileValues(
                            G, L, t, w, j0, i0, jm, ni, gl,
                            m0, n0, samples, fold, folds, seed, rows
                        )
                    else:
                        _tileValuesWeighted(
                            G, L, t, w, j0, i0, jm, ni, gl,
                            n0, samples, fold, folds, seed, ms, ws, False, rows
                        )
                    if prod is None:
                        _outer(&Q[i0, 0], z, ni, K)
                        zz = z
                    else:
                        zz = &prod[i0, 0]
                    _gemm('N', 'N', jm, K, ni, t, ni, &Q[i0, 0], K, 1.0, gp, K)
                    _gemm('N', 'N', jm, kp, ni, w, ni, zz, kp, 1.0, hp, kp)
            if score:
                parts[blk] = ll
            if wide:
                continue
            for idx in range(count):
                row = beg + idx if q_side or ms == NULL else ms[beg + idx] - m0
                if not q_side and ws != NULL and ws[beg + idx] == 0:
                    continue
                c = 0
                for k in range(K):
                    grad[row, k] = gp[idx * K + k]
                    for l in range(k, K):
                        hess[row, k, l] = hp[idx * kp + c]
                        hess[row, l, k] = hp[idx * kp + c]
                        c = c + 1
                if q_side:
                    _solveQRow(Q, out, hess, grad, basis, row, K, not gl)
                    if gl:
                        _trustSimplexRow(&Q[row, 0], &out[row, 0], K, radius, 1e-5)
                else:
                    _solvePRow(P, out, hess, grad, row, K)
                    if gl:
                        _trustRow(&P[row, 0], &out[row, 0], K, radius)
                        for k in range(K):
                            out[row, k] = fmin(fmax(out[row, k], 1e-5), 1.0 - 1e-5)
        if wide:
            fm_sqp_barrier()
            for row in prange(N, schedule="static"):
                for k in range(K):
                    val = gg[0, row, k]
                    for sp in range(1, ns):
                        val = val + gg[sp, row, k]
                    grad[row, k] = val
                c = 0
                for k in range(K):
                    for l in range(k, K):
                        val = hh[0, row, c]
                        for sp in range(1, ns):
                            val = val + hh[sp, row, c]
                        hess[row, k, l] = hess[row, l, k] = val
                        c = c + 1
                _solveQRow(Q, out, hess, grad, basis, row, K, not gl)
                if gl:
                    _trustSimplexRow(&Q[row, 0], &out[row, 0], K, radius, 1e-5)
        fm_blas_restore(mode)
    if score:
        for blk in range(tiles):
            total += parts[blk]
        return total


cdef extern from *:
    """
    // Retain the low bits of each Q sum under fast-math.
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
        return (1.0 - sum) + c;
    }

    // Avoid cancellation in one minus a frequency near one.
    static inline void fm_em_complement(
            const double *p, const double *q, const double *qc, int k,
            int n, const double *h, double *u) {
        for (int i = 0; i < n; ++i) {
            double v = 1.0 - h[i];
            if (v < 1e-3) {
                v = qc[i];
                for (int j = 0; j < k; ++j) v += (1.0 - p[j]) * q[i * k + j];
            }
            u[i] = v;
        }
    }

    #if FM_AVX2
    static inline FM_TARGET_AVX2 int fm_em_values_avx2(
            int n, double *s, double *a, double *b, double *bias, double w, const double *u) {
        const __m256d wt = _mm256_set1_pd(w);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const __m256d h = _mm256_loadu_pd(s + i);
            const __m256d v = _mm256_loadu_pd(u + i);
            const __m256d inv = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(h, v));
            const __m256d x = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(a + i), v), inv);
            const __m256d y = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(b + i), h), inv);
            _mm256_storeu_pd(a + i, x);
            _mm256_storeu_pd(b + i, y);
            _mm256_storeu_pd(s + i, _mm256_mul_pd(wt, _mm256_sub_pd(x, y)));
            _mm256_storeu_pd(bias + i, _mm256_add_pd(_mm256_loadu_pd(bias + i), _mm256_mul_pd(wt, y)));
        }
        return i;
    }
    #endif
    #if FM_NEON
    static inline int fm_em_values_neon(
            int n, double *s, double *a, double *b, double *bias, double w, const double *u) {
        const float64x2_t wt = vdupq_n_f64(w);
        int i = 0;
        for (; i + 2 <= n; i += 2) {
            const float64x2_t h = vld1q_f64(s + i);
            const float64x2_t x = vdivq_f64(vld1q_f64(a + i), h);
            const float64x2_t y = vdivq_f64(vld1q_f64(b + i), vld1q_f64(u + i));
            vst1q_f64(a + i, x);
            vst1q_f64(b + i, y);
            vst1q_f64(s + i, vmulq_f64(wt, vsubq_f64(x, y)));
            vst1q_f64(bias + i, vaddq_f64(vld1q_f64(bias + i), vmulq_f64(wt, y)));
        }
        return i;
    }
    #endif

    // Decode dosage and its complement before vector float64 reciprocals.
    static inline void fm_em_values(
            const uint8_t *row, ptrdiff_t start, int n,
            double *s, double *a, double *b, double *bias, double w, const double *u) {
        fm_sqp_decode(row, start, n, a, b);
        int i = 0;
        #if FM_AVX2
        if (fm_avx2) i = fm_em_values_avx2(n, s, a, b, bias, w, u);
        #elif FM_NEON
        i = fm_em_values_neon(n, s, a, b, bias, w, u);
        #endif
        for (; i < n; ++i) {
            const double h = s[i];
            a[i] /= h;
            b[i] /= u[i];
            s[i] = w * (a[i] - b[i]);
            bias[i] += w * b[i];
        }
    }

    // Preserve the native posterior ratios at the current frequency.
    static inline void fm_em_gl_ratio(const float *gl, double h, double u, double *a, double *b) {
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

    static inline void fm_em_gl_values(
            const float *gl, int n, double *s, double *a,
            double *b, double *bias, double w, const double *u) {
        for (int i = 0; i < n; ++i) {
            const float *x = gl + 3 * i;
            if (x[0] == x[1] && x[1] == x[2]) {
                a[i] = b[i] = s[i] = 0.0;
            } else {
                const double h = fmin(fmax(s[i], 1e-5), 1.0 - 1e-5);
                fm_em_gl_ratio(x, h, h == s[i] ? u[i] : 1.0 - h, a + i, b + i);
                s[i] = w * (a[i] - b[i]);
                bias[i] += w * b[i];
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
    void fm_em_gl_ratio(const f32*, f64, f64, f64*, f64*) noexcept nogil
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
        Py_ssize_t width = 3 * 128 * 128 + (1 if fixed else 3) * 128 * K + 128
        Py_ssize_t span = N * (K + 1)
        bint private
    if not 1 <= K <= K_MAX or M <= 0 or N <= 0 or nt < 1:
        raise ValueError("Invalid EM workspace dimensions")
    _bindBlas()
    if not _blas_parallel:
        return None
    private = M >= 128 * nt and 8 * (nt * (width + span) + N) <= limit
    if not private:
        nt = min(nt, max(0, (limit - 16 * N) // (8 * width)))
        if nt == 0:
            return None
    sums = np.empty((nt, span)) if private else np.empty((1, N))
    return _blas_pool, np.empty((nt, width)), sums, np.empty(N)


### Pack selected factors while ignoring zero marker counts
cdef inline const f64* _emBasis(
        const f64[:, ::1] P, int j0, int jm, f64* buf,
        const u32[::1] markers, const u32[::1] weights
    ) noexcept nogil:
    cdef int j, k, row, K = P.shape[1]
    if markers is None and weights is None:
        return &P[j0, 0]
    for j in range(jm):
        row = j0 + j if markers is None else markers[j0 + j]
        for k in range(K):
            buf[j * K + k] = (
                0.0 if weights is not None and weights[j0 + j] == 0 else P[row, k]
            )
    return buf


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
        int j, i, marker
        u32 w = 1
        bint gl = L is not None
        f64 h, v, a = 0.0, b = 0.0
        f64* aa
        f64* bb
        f64* ss
        u8 d
    for j in range(jm):
        marker = j0 + j if markers is None else markers[j0 + j]
        w = 1 if weights is None else weights[j0 + j]
        aa, bb, ss = ab + j * ni, ab + (jm + j) * ni, s + j * ni
        if w == 0:
            for i in range(ni):
                aa[i] = bb[i] = ss[i] = 0.0
            continue
        fm_em_complement(p + j * K, q, qc, K, ni, ss, u)
        if fold < 0:
            if gl:
                fm_em_gl_values(&L[marker, i0, 0], ni, ss, aa, bb, bias, w, u)
            else:
                fm_em_values(packedRow(G, rows, marker), i0, ni, ss, aa, bb, bias, w, u)
        else:
            for i in range(ni):
                if heldOut(marker, i0 + i, N, fold, folds, seed):
                    aa[i] = bb[i] = ss[i] = 0.0
                    continue
                h = ss[i]
                if gl:
                    if flatLikelihood(
                            L[marker, i0 + i, 0], L[marker, i0 + i, 1],
                            L[marker, i0 + i, 2]
                        ):
                        aa[i] = bb[i] = ss[i] = 0.0
                        continue
                    v = min(max(h, 1e-5), 1.0 - 1e-5)
                    fm_em_gl_ratio(
                        &L[marker, i0 + i, 0], v, u[i] if h == v else 1.0 - v, &a, &b
                    )
                else:
                    d = decodePacked(packedRow(G, rows, marker), i0 + i)
                    if d == 9:
                        aa[i] = bb[i] = ss[i] = 0.0
                        continue
                    a, b = d / h, (2.0 - d) / u[i]
                aa[i], bb[i], ss[i] = a, b, w * (a - b)
                bias[i] += w * b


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
    _gemm('N', 'T', jm, ni, K, p, K, &Q[i0, 0], K, 0.0, h, ni)
    _emValues(
        G, L, j0, i0, jm, ni, Q.shape[0], h, ab, bias, p, &Q[i0, 0],
        qc, K, u, markers, weights, fold, folds, seed, rows
    )
    _gemm('T', 'N', ni, K, jm, h, ni, p, K, 1.0, qt, K)
    if not fixed:
        _gemm('N', 'N', 2 * jm, K, ni, ab, ni, &Q[i0, 0], K, beta, stat, K)


### Finish selected P rows from their two posterior sums
cdef inline void _emP(
        const f64[:, ::1] P, f64[:, ::1] out, int j0, int jm,
        const f64* stat, int span, const u32[::1] markers, const u32[::1] weights
    ) noexcept nogil:
    cdef int j, k, row, K = P.shape[1]
    cdef f64 p, a, b, den
    for j in range(jm):
        if weights is not None and weights[j0 + j] == 0:
            continue
        row = j0 + j if markers is None else markers[j0 + j]
        for k in range(K):
            p = P[row, k]
            a, b = stat[j * K + k], stat[(span + j) * K + k]
            den = p * a + (1.0 - p) * b
            out[row, k] = min(max(p * a / den, 1e-5), 1.0 - 1e-5) if den > 0.0 else p


### Apply bounded simultaneous EM with sample or marker ownership
def updateEm(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        const f64[:, ::1] P, f64[:, ::1] out, const f64[:, ::1] Q, f64[:, ::1] T,
        f64[:, ::1] work, f64[:, ::1] sums, f64[::1] qc, const u32[::1] markers=None,
        const u32[::1] weights=None, Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0, const uintptr_t[::1] rows=None
    ):
    cdef:
        int M = P.shape[0] if markers is None else markers.shape[0]
        int N = Q.shape[0], K = Q.shape[1]
        int tj = 128, ti = 128, off = 3 * 128 * 128
        int nt = min(work.shape[0], omp.omp_get_max_threads(), N)
        int tid = 0, threads = 0, mode = 0, blk = 0, nb = 0, j0 = 0, i0 = 0
        int blocks = (M + tj - 1) // tj
        int team[1]
        int jm = 0, ni = 0, beg = 0, end = 0, j = 0, k = 0, t = 0
        bint fixed = out is None, sample = sums.shape[1] == N
        const f64* p = NULL
        f64* h = NULL
        f64* ab = NULL
        f64* stat = NULL
        f64* qt = NULL
        f64* bias = NULL
        f64* buf = NULL
        f64* u = NULL
        f64 beta = 0.0
    if _blas32 == NULL and _blas64 == NULL:
        raise RuntimeError("Create the EM workspace before updating")
    if nt < 1 or work.shape[1] < off + (1 if fixed else 3) * tj * K + ti:
        raise ValueError("Invalid EM workspace")
    with nogil, parallel(num_threads=nt):
        mode = fm_blas_serial()
        tid = omp.omp_get_thread_num()
        threads = omp.omp_get_num_threads()
        if tid == 0:
            team[0] = threads
        h = &work[tid, 0]
        ab = h + tj * ti
        stat = ab + 2 * tj * ti
        buf = stat if fixed else stat + 2 * tj * K
        u = buf + tj * K
        beg, end = N * tid // threads, N * (tid + 1) // threads
        for i0 in range(beg, end):
            qc[i0] = fm_em_qc(&Q[i0, 0], K)
        fm_sqp_barrier()
        if sample:
            beg, end = N * tid // threads, N * (tid + 1) // threads
            bias = &sums[0, 0]
            for i0 in range(beg, end):
                bias[i0] = 0.0
            for blk in range((M + tj - 1) // tj):
                j0 = blk * tj
                jm = min(tj, M - j0)
                p = _emBasis(P, j0, jm, buf, markers, weights)
                beta = 0.0
                for nb in range((end - beg + ti - 1) // ti):
                    i0 = beg + nb * ti
                    ni = min(ti, end - i0)
                    _emTile(
                        G, L, p, Q, j0, i0, jm, ni, h, ab, bias + i0, &T[i0, 0],
                        stat, fixed, beta, &qc[i0], u, markers, weights, fold, folds, seed, rows
                    )
                    beta = 1.0
                if not fixed:
                    fm_sqp_barrier()
                    for j in range(jm * tid // threads, jm * (tid + 1) // threads):
                        for k in range(K):
                            for t in range(1, threads):
                                work[0, off + j * K + k] += work[t, off + j * K + k]
                                work[0, off + (jm + j) * K + k] += work[t, off + (jm + j) * K + k]
                        _emP(P, out, j0 + j, 1, &work[0, off + j * K], jm, markers, weights)
                fm_sqp_barrier()
            for i0 in range(beg, end):
                for k in range(K):
                    T[i0, k] += bias[i0]
        else:
            qt = &sums[tid, 0]
            bias = qt + N * K
            for nb in range(N * (K + 1)):
                qt[nb] = 0.0
            for blk in range(blocks * tid // threads, blocks * (tid + 1) // threads):
                j0 = blk * tj
                jm = min(tj, M - j0)
                p = _emBasis(P, j0, jm, buf, markers, weights)
                beta = 0.0
                for nb in range((N + ti - 1) // ti):
                    i0 = nb * ti
                    ni = min(ti, N - i0)
                    _emTile(
                        G, L, p, Q, j0, i0, jm, ni, h, ab, bias + i0, qt + i0 * K,
                        stat, fixed, beta, &qc[i0], u, markers, weights, fold, folds, seed, rows
                    )
                    beta = 1.0
                if not fixed:
                    _emP(P, out, j0, jm, stat, jm, markers, weights)
        fm_blas_restore(mode)
    if not sample:
        with nogil:
            for i0 in prange(N, schedule='static'):
                for k in range(K):
                    for t in range(team[0]):
                        T[i0, k] += sums[t, i0 * K + k] + sums[t, N * K + i0]
