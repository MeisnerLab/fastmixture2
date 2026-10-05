# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Bounded SQP statistics and quadratic-program kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cpython.pycapsule cimport PyCapsule_GetName, PyCapsule_GetPointer
from cython.parallel import parallel, prange
from libc.math cimport fabs, fmax, fmin
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t, uintptr_t
from fastmixture2.packed cimport decodeCode, decodePacked, flatLikelihood, heldOut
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

cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>
    #ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
    #endif

    static inline double fm_sqp_log_products(
            double *x, double *out, size_t rows, size_t cols,
            size_t group, const uint32_t *weights) {
        const size_t groups = (cols + group - 1) / group;
        size_t count = 0;
        double extra = 0.0;
        for (size_t row = 0; row < rows; ++row) {
            const double wt = weights == NULL ? 1.0 : (double)weights[row];
            for (size_t i = 0; i < cols; i += group) {
                const size_t end = i + group < cols ? i + group : cols;
                double prod = 1.0;
                for (size_t j = i; j < end; ++j) prod *= x[row * cols + j];
                if (prod < 1e-280) {
                    for (size_t j = i; j < end; ++j)
                        extra += wt * log(x[row * cols + j]);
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
        if (weights == NULL) {
            for (size_t i = 0; i < count; ++i) extra += out[i];
        } else {
            for (size_t row = 0; row < rows; ++row) {
                double s = 0.0;
                for (size_t i = 0; i < groups; ++i) s += out[row * groups + i];
                extra += (double)weights[row] * s;
            }
        }
        return extra;
    }
    """
    f64 fm_sqp_log_products(
        f64*, f64*, size_t, size_t, size_t, const u32*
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


### Accumulate reference genotype score statistics
cdef inline void _statistics(
        const f64* q, const f64* p, f64* grad,
        f64* hess, int K, f64 geno
    ) noexcept nogil:
    cdef:
        int k, l
        f64 prob = 0.0
        f64 s1, s0, s, w
    for k in range(K):
        prob += q[k] * p[k]
    prob = fmax(fmin(prob, 1.0 - 1e-10), 1e-10)
    s1 = geno / prob
    s0 = (2.0 - geno) / (1.0 - prob)
    s = s1 - s0
    w = s1 / prob + s0 / (1.0 - prob)

    # Drop normal terms since feasible Q steps sum to zero
    for k in range(K):
        grad[k] += s * p[k]
        for l in range(k, K):
            hess[k * K + l] += w * p[k] * p[l]


### Accumulate one genotype-likelihood SQP block
cdef inline void _likelihoodStatistics(
        const f32* gl, const f64* p, const f64* q,
        const f64* x, f64* grad, f64* hess, int K
    ) noexcept nogil:
    cdef:
        int k, l
        f32 g0 = gl[0]
        f32 g1 = gl[1]
        f64 h = 0.0
        f64 u, l0, l1, l2, a, den, s, w
    if flatLikelihood(g0, g1, gl[2]):
        return
    for k in range(K):
        h += p[k] * q[k]
    h = fmin(fmax(h, 1e-5), 1.0 - 1e-5)
    u = 1.0 - h
    l0 = <f64>g0
    l1 = <f64>g1
    l2 = <f64>gl[2]
    a = l0 - 2.0 * l1 + l2
    den = fmax(l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300)
    s = (2.0 * (l1 - l0) + 2.0 * a * h) / den
    w = s * s - 2.0 * a / den
    for k in range(K):
        grad[k] += s * x[k]
        for l in range(k, K):
            hess[k * K + l] += w * x[k] * x[l]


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


### Update Q from one decoded genotype sample shard
cpdef void updateQ(
        const u8[:, ::1] G, const f64[:, ::1] Q, f64[:, ::1] out,
        const f64[:, ::1] P, f64[:, :, ::1] hess,
        f64[:, ::1] grad, const f64[:, ::1] basis,
        const Py_ssize_t n0
    ) noexcept nogil:
    cdef:
        const u8* g
        int M = G.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l, blk, beg, end
        f64 d
    for blk in prange((<Py_ssize_t>N + 15) // 16, schedule="static"):
        beg = blk * 16
        end = min(beg + 16, N)

        # Accumulate only the upper Hessian triangle for each sample
        for i in range(beg, end):
            for k in range(K):
                grad[i, k] = 0.0
                for l in range(k, K):
                    hess[i, k, l] = 0.0
        for j in range(M):
            g = &G[j, n0]
            for i in range(beg, end):
                d = <f64>g[i]
                if d == 9.0:
                    continue
                _statistics(&Q[i, 0], &P[j, 0], &grad[i, 0], &hess[i, 0, 0], K, d)
        for i in range(beg, end):
            for k in range(K):
                for l in range(k):
                    hess[i, k, l] = hess[i, l, k]
            _solveQRow(Q, out, hess, grad, basis, i, K)


### Update P from one decoded genotype block
cpdef void updateP(
        const u8[:, ::1] G, const f64[:, ::1] Q, const f64[:, ::1] P,
        f64[:, ::1] out, f64[:, :, ::1] hess, f64[:, ::1] grad
    ) noexcept nogil:
    cdef:
        int M = G.shape[0]
        int N = G.shape[1]
        int K = P.shape[1]
        int i, j, k, l
        f64 d
    for j in prange(M, schedule="static"):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        for i in range(N):
            d = <f64>G[j, i]
            if d == 9.0:
                continue
            _statistics(&P[j, 0], &Q[i, 0], &grad[j, 0], &hess[j, 0, 0], K, d)
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)


### Update Q from exact genotype-likelihood SQP curvature
cpdef void updateLikelihoodQ(
        const f32[:, :, ::1] G, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, f64 radius,
        Py_ssize_t samples=0, Py_ssize_t n0=0,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0
    ) noexcept nogil:
    cdef:
        int M = G.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        Py_ssize_t N_all = samples if samples > 0 else G.shape[1]
        int i, j, k, l
    for i in prange(N, schedule="static"):
        # Store one Hessian triangle, then mirror it before the solve
        for k in range(K):
            grad[i, k] = 0.0
            for l in range(k, K):
                hess[i, k, l] = 0.0
        for j in range(M):
            if fold >= 0 and heldOut(j, n0 + i, N_all, fold, folds, seed):
                continue
            _likelihoodStatistics(
                &G[j, n0 + i, 0], &P[j, 0], &Q[i, 0], &P[j, 0],
                &grad[i, 0], &hess[i, 0, 0], K
            )
        for k in range(K):
            for l in range(k):
                hess[i, k, l] = hess[i, l, k]
        _solveQRow(Q, out, hess, grad, basis, i, K, False)
        _trustSimplexRow(&Q[i, 0], &out[i, 0], K, radius, 1e-5)


### Update P from exact genotype-likelihood SQP curvature
cpdef void updateLikelihoodP(
        const f32[:, :, ::1] G, const f64[:, ::1] Q,
        const f64[:, ::1] P, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad, f64 radius,
        Py_ssize_t m0=0, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
    ) noexcept nogil:
    cdef:
        int M = G.shape[0]
        int N = G.shape[1]
        int K = P.shape[1]
        int i, j, k, l
    for j in prange(M, schedule="guided", chunksize=64):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        for i in range(N):
            if fold >= 0 and heldOut(m0 + j, i, N, fold, folds, seed):
                continue
            _likelihoodStatistics(
                &G[j, i, 0], &P[j, 0], &Q[i, 0], &Q[i, 0],
                &grad[j, 0], &hess[j, 0, 0], K
            )
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)

        # Limit curvature steps before the final box projection
        _trustRow(&P[j, 0], &out[j, 0], K, radius)
        for k in range(K):
            out[j, k] = fmin(fmax(out[j, k], 1e-5), 1.0 - 1e-5)


### Accumulate one fold-masked packed P row
cdef inline void _packedPFoldStatistics(
        const f64[:, ::1] Q, const u8* row, const f64* p,
        f64* hess, f64* grad, const Py_ssize_t marker,
        const Py_ssize_t N, const int K, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        u8 byte, geno
        Py_ssize_t i = 0
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = decodeCode(byte & 3)
        if geno != 9 and not heldOut(marker, i, N, fold, folds, seed):
            _statistics(p, &Q[i, 0], grad, hess, K, <f64>geno)
        geno = decodeCode((byte >> 2) & 3)
        if geno != 9 and not heldOut(marker, i + 1, N, fold, folds, seed):
            _statistics(p, &Q[i + 1, 0], grad, hess, K, <f64>geno)
        geno = decodeCode((byte >> 4) & 3)
        if geno != 9 and not heldOut(marker, i + 2, N, fold, folds, seed):
            _statistics(p, &Q[i + 2, 0], grad, hess, K, <f64>geno)
        geno = decodeCode(byte >> 6)
        if geno != 9 and not heldOut(marker, i + 3, N, fold, folds, seed):
            _statistics(p, &Q[i + 3, 0], grad, hess, K, <f64>geno)
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        if geno != 9 and not heldOut(marker, i, N, fold, folds, seed):
            _statistics(p, &Q[i, 0], grad, hess, K, <f64>geno)
        i += 1


### Update Q from fold-masked packed genotypes
cpdef void updateQPackedFold(
        const u8[:, ::1] B, const f64[:, ::1] Q,
        f64[:, ::1] out, const f64[:, ::1] P,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const f64[:, ::1] basis, const Py_ssize_t samples,
        const Py_ssize_t n0,
        const Py_ssize_t fold, const Py_ssize_t folds,
        const uint64_t seed
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int N = Q.shape[0]
        int K = Q.shape[1]
        int i, j, k, l
        Py_ssize_t s
        f64 d
    for i in prange(N, schedule="static"):
        for k in range(K):
            grad[i, k] = 0.0
            for l in range(k, K):
                hess[i, k, l] = 0.0
        s = n0 + i
        for j in range(M):
            if heldOut(j, s, samples, fold, folds, seed):
                continue
            d = <f64>decodePacked(&B[j, 0], s)
            if d == 9.0:
                continue
            _statistics(&Q[i, 0], &P[j, 0], &grad[i, 0], &hess[i, 0, 0], K, d)
        for k in range(K):
            for l in range(k):
                hess[i, k, l] = hess[i, l, k]
        _solveQRow(Q, out, hess, grad, basis, i, K)


### Update P from fold-masked packed genotypes
cpdef void updatePPackedFold(
        const u8[:, ::1] B, const f64[:, ::1] Q,
        const f64[:, ::1] P, f64[:, ::1] out,
        f64[:, :, ::1] hess, f64[:, ::1] grad,
        const Py_ssize_t N, const Py_ssize_t m0,
        const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    cdef:
        int M = B.shape[0]
        int K = P.shape[1]
        int j, k, l
    for j in prange(M, schedule="static"):
        for k in range(K):
            grad[j, k] = 0.0
            for l in range(k, K):
                hess[j, k, l] = 0.0
        _packedPFoldStatistics(
            Q, &B[j, 0], &P[j, 0], &hess[j, 0, 0],
            &grad[j, 0], m0 + j, N, K, fold, folds, seed
        )
        for k in range(K):
            for l in range(k):
                hess[j, k, l] = hess[j, l, k]
        _solvePRow(P, out, hess, grad, j, K)


### Preserve the native team when a shared OpenMP BLAS setter changes it
def _blasSetter(fn):
    def setThreads(n):
        nt = omp.omp_get_max_threads()
        try:
            return fn(n)
        finally:
            omp.omp_set_num_threads(nt)
    return setThreads


### Bind SciPy BLAS lazily and bound the tile scratch across workers
def blasWorkspace(
        int K, int M, int N, bint fixed=False,
        Py_ssize_t limit=64 << 20, bint score=False
    ):
    global _blas32, _blas64, _blas_pool, _blas_parallel
    import numpy as np

    if not 2 <= K <= K_MAX or N <= 0 or M < 0:
        raise ValueError("Invalid BLAS workspace dimensions")
    cdef:
        int kp = K * (K + 1) // 2
        int nt = max(1, omp.omp_get_max_threads())
        int ti = min(64, max(8, ((<Py_ssize_t>N + nt - 1) // nt + 7) // 8 * 8))
        int tiles = (<Py_ssize_t>N + ti - 1) // ti
        Py_ssize_t width = 2 * 64 * 64 + 64 * kp + 64 * (kp + K) + 64 * K
        object cap, info
    if not fixed:
        tiles = max(tiles, (<Py_ssize_t>M + 63) // 64)
        width = max(width, 2 * 64 * 128 + 128 * kp + 64 * (kp + K) + 64 * K)
    if score:
        width += 64 * (64 if fixed else 128) * 9 // 8
    if limit < width * 8:
        raise ValueError("BLAS workspace limit cannot hold one tile")
    nt = min(nt, max(1, tiles), limit // (width * 8))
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
        bint packed, bint gl, Py_ssize_t m0, Py_ssize_t n0,
        Py_ssize_t samples, Py_ssize_t fold, Py_ssize_t folds, uint64_t seed
    ) noexcept nogil:
    cdef:
        int j, i, idx
        u8 d
        f64 h, u, s1, s0, l0, l1, l2, a, den, z, inv, ih, ia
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
                if packed:
                    d = decodePacked(&G[j0 + j, 0], n0 + i0 + i)
                else:
                    d = G[j0 + j, n0 + i0 + i]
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
        bint packed, bint gl, Py_ssize_t n0, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const u32* markers, const u32* weights, bint q_side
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
            packed, gl, 0, n0, samples, fold, folds, seed
        )
        if q_side:
            for i in range(ni):
                t[off + i] *= wt
                w[off + i] *= wt


### Score the input tile while forming its exact statistics
cdef inline f64 _tileValuesScored(
        const u8[:, ::1] G, const f32[:, :, ::1] L,
        f64* t, f64* w, f64* v, f64* logs,
        int j0, int i0, int jm, int ni, bint packed, bint gl,
        Py_ssize_t m0, Py_ssize_t n0, Py_ssize_t samples,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed,
        const u32* markers, const u32* weights, bint q_side
    ) noexcept nogil:
    cdef:
        int j, i, idx, off
        Py_ssize_t row, marker
        u8 d
        f64 h, u, s1, s0, l0, l1, l2, a, den, z, inv, ih, ia, wt
        const u32* ws = NULL
    if weights != NULL:
        ws = weights + j0
    for j in range(jm):
        off = j * ni
        row = j0 + j if markers == NULL else markers[j0 + j]
        marker = m0 + row if markers == NULL else row
        wt = 1.0 if weights == NULL else <f64>weights[j0 + j]
        for i in range(ni):
            idx = off + i
            if wt == 0.0 or (fold >= 0 and heldOut(
                    marker, n0 + i0 + i, samples, fold, folds, seed)):
                t[idx] = w[idx] = 0.0
                v[idx] = 1.0
                continue
            if gl:
                l0 = L[row, n0 + i0 + i, 0]
                l1 = L[row, n0 + i0 + i, 1]
                l2 = L[row, n0 + i0 + i, 2]
                if flatLikelihood(<f32>l0, <f32>l1, <f32>l2):
                    t[idx] = w[idx] = 0.0
                    v[idx] = fmax(l0, 1e-300)
                    continue
                h = fmin(fmax(t[idx], 1e-5), 1.0 - 1e-5)
                u = 1.0 - h
                a = l0 - 2.0 * l1 + l2
                den = fmax(l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300)
                z = (2.0 * (l1 - l0) + 2.0 * a * h) / den
                v[idx] = den
                t[idx] = z
                w[idx] = z * z - 2.0 * a / den
            else:
                d = decodePacked(&G[row, 0], n0 + i0 + i) if packed else G[row, n0 + i0 + i]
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
        if q_side and weights != NULL:
            for i in range(ni):
                t[off + i] *= wt
                w[off + i] *= wt
    return fm_sqp_log_products(v, logs, jm, ni, 8 if gl else 16, ws)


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
        f64[:, ::1] work, bint q_side, bint packed, bint gl,
        Py_ssize_t samples, Py_ssize_t n0=0, Py_ssize_t m0=0,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0, f64 radius=0.02,
        const u32[::1] markers=None, const u32[::1] weights=None, bint score=False
    ):
    cdef:
        int M = P.shape[0], N = Q.shape[0], K = Q.shape[1], kp = K * (K + 1) // 2
        int tj = 64, ti = 128
        int nt = min(work.shape[0], omp.omp_get_max_threads())
        int tiles, owner, source, mode
        Py_ssize_t width
        f64* t = NULL
        f64* w = NULL
        f64* z = NULL
        f64* hp = NULL
        f64* gp = NULL
        f64* pb = NULL
        f64* v = NULL
        f64* logs = NULL
        f64[::1] parts = None
        f64 ll, total = 0.0
        const f64* p = NULL
        const u32* ms = NULL
        const u32* ws = NULL
        Py_ssize_t pos
        bint ordered = True
        int blk, beg, end, j0, i0, jm, ni, idx, row, k, l, c, count, jb, ib
    if _blas32 == NULL and _blas64 == NULL:
        raise RuntimeError("Create the BLAS workspace before updating statistics")
    if not 2 <= K <= K_MAX or nt < 1:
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
        ti = min(64, max(8, ((<Py_ssize_t>N + nt - 1) // nt + 7) // 8 * 8))
    owner = ti if q_side else tj
    source = tj if q_side else ti
    tiles = ((<Py_ssize_t>N if q_side else <Py_ssize_t>M) + owner - 1) // owner
    if tiles == 0:
        return 0.0 if score else None
    nt = min(nt, tiles) if _blas_parallel else 1
    width = 2 * tj * ti + source * kp + owner * (kp + K) + tj * K
    if score:
        width += tj * ti + tj * ((ti + 7) // 8)
        import numpy as np
        parts = np.empty(tiles)
    if work.shape[1] < width:
        raise ValueError("BLAS workspace is smaller than one tile")
    with nogil, parallel(num_threads=nt):
        mode = fm_blas_serial()
        t = &work[omp.omp_get_thread_num(), 0]
        w = t + tj * ti
        z = w + tj * ti
        hp = z + source * kp
        gp = hp + owner * kp
        pb = gp + owner * K
        if score:
            v = pb + tj * K
            logs = v + tj * ti
        for blk in prange(tiles, schedule="dynamic", chunksize=1):
            ll = 0.0
            beg = blk * owner
            end = min(beg + owner, N if q_side else M)
            count = end - beg
            for idx in range(count * kp):
                hp[idx] = 0.0
            for idx in range(count * K):
                gp[idx] = 0.0
            if q_side:
                i0 = beg
                ni = count
                for jb in range((<Py_ssize_t>M + tj - 1) // tj):
                    j0 = jb * tj
                    jm = min(tj, M - j0)
                    if ms == NULL:
                        p = &P[j0, 0]
                    else:
                        _gatherP(P, pb, ms, ws, j0, jm, K, m0)
                        p = pb
                    _gemm('N', 'T', jm, ni, K, p, K, &Q[i0, 0], K, 0.0, t, ni)
                    if score:
                        ll = ll + _tileValuesScored(
                            G, L, t, w, v, logs, j0, i0, jm, ni, packed, gl,
                            m0, n0, samples, fold, folds, seed, ms, ws, True
                        )
                    elif ms == NULL:
                        _tileValues(
                            G, L, t, w, j0, i0, jm, ni, packed, gl,
                            m0, n0, samples, fold, folds, seed
                        )
                    else:
                        _tileValuesWeighted(
                            G, L, t, w, j0, i0, jm, ni, packed, gl,
                            n0, samples, fold, folds, seed, ms, ws, True
                        )
                    _outer(p, z, jm, K)
                    _gemm('T', 'N', ni, K, jm, t, ni, p, K, 1.0, gp, K)
                    _gemm('T', 'N', ni, kp, jm, w, ni, z, kp, 1.0, hp, kp)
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
                    if score:
                        ll = ll + _tileValuesScored(
                            G, L, t, w, v, logs, j0, i0, jm, ni, packed, gl,
                            m0, n0, samples, fold, folds, seed, ms, ws, False
                        )
                    elif ms == NULL:
                        _tileValues(
                            G, L, t, w, j0, i0, jm, ni, packed, gl,
                            m0, n0, samples, fold, folds, seed
                        )
                    else:
                        _tileValuesWeighted(
                            G, L, t, w, j0, i0, jm, ni, packed, gl,
                            n0, samples, fold, folds, seed, ms, ws, False
                        )
                    _outer(&Q[i0, 0], z, ni, K)
                    _gemm('N', 'N', jm, K, ni, t, ni, &Q[i0, 0], K, 1.0, gp, K)
                    _gemm('N', 'N', jm, kp, ni, w, ni, z, kp, 1.0, hp, kp)
            if score:
                parts[blk] = ll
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
        fm_blas_restore(mode)
    if score:
        for blk in range(tiles):
            total += parts[blk]
        return total
