# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Randomized-SVD genotype and projection kernels."""

__author__ = "Jonas Meisner"

cimport openmp as omp
from cpython.pycapsule cimport PyCapsule_GetName, PyCapsule_GetPointer
from cython.parallel import parallel, prange
from libc.math cimport fmaxf, fminf, sqrt
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t, uintptr_t
from fastmixture2.packed cimport (
    packedRow,
    decodePacked, flatLikelihood, fm_packed_center, fm_packed_center64, fm_simd_init, heldOut
)

from fastmixture2.threads cimport fm_blas_init, fm_blas_restore, fm_blas_serial

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

ctypedef fused real:
    f32
    f64

PACKED_SIMD = bool(fm_simd_init())

cdef const f32 PRO_MIN = 1e-5
cdef const f32 PRO_MAX = 1.0 - 1e-5


### Clamp one float32 probability
cdef inline f32 _clampP(f32 a) noexcept nogil:
    return fmaxf(PRO_MIN, fminf(a, PRO_MAX))


### Decode and center one packed marker row
cdef inline void _fillPackedRow(
        const u8* row, f32* out, const Py_ssize_t N, const f32 center
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t i = fm_packed_center(row, out, N, center)
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = recode[byte & 3]
        out[i] = <f32>geno - center if geno != 9 else 0.0
        geno = recode[(byte >> 2) & 3]
        out[i + 1] = <f32>geno - center if geno != 9 else 0.0
        geno = recode[(byte >> 4) & 3]
        out[i + 2] = <f32>geno - center if geno != 9 else 0.0
        geno = recode[byte >> 6]
        out[i + 3] = <f32>geno - center if geno != 9 else 0.0
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        out[i] = <f32>geno - center if geno != 9 else 0.0
        i += 1


### Decode and center one fold-masked packed row
cdef inline void _fillPackedRowFold(
        const u8* row, f32* out, const Py_ssize_t marker,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed, const f32 center
    ) noexcept nogil:
    cdef:
        u8[4] recode = [2, 9, 1, 0]
        u8 byte, geno
        Py_ssize_t i = 0
    while i + 4 <= N:
        byte = row[i >> 2]
        geno = recode[byte & 3]
        out[i] = (
            <f32>geno - center
            if geno != 9 and not heldOut(marker, i, N, fold, folds, seed)
            else 0.0
        )
        geno = recode[(byte >> 2) & 3]
        out[i + 1] = (
            <f32>geno - center
            if geno != 9
            and not heldOut(marker, i + 1, N, fold, folds, seed)
            else 0.0
        )
        geno = recode[(byte >> 4) & 3]
        out[i + 2] = (
            <f32>geno - center
            if geno != 9
            and not heldOut(marker, i + 2, N, fold, folds, seed)
            else 0.0
        )
        geno = recode[byte >> 6]
        out[i + 3] = (
            <f32>geno - center
            if geno != 9
            and not heldOut(marker, i + 3, N, fold, folds, seed)
            else 0.0
        )
        i += 4
    while i < N:
        geno = decodePacked(row, i)
        out[i] = (
            <f32>geno - center
            if geno != 9 and not heldOut(marker, i, N, fold, folds, seed)
            else 0.0
        )
        i += 1


### Center one genotype-likelihood marker row
cdef inline void _fillLikelihoodRow(
        const f32* gl, real* out, const Py_ssize_t marker,
        const Py_ssize_t N, const Py_ssize_t fold,
        const Py_ssize_t folds, const uint64_t seed, const f32 p
    ) noexcept nogil:
    cdef:
        Py_ssize_t i
        bint flat
        f32 u = 1.0 - p
        f32 l0, l1, l2, w0, w1, w2, den
    for i in range(N):
        if fold >= 0 and heldOut(marker, i, N, fold, folds, seed):
            # Held-out entries contribute zero to the centered matrix
            out[i] = 0.0
            continue
        l0 = gl[3 * i]
        l1 = gl[3 * i + 1]
        l2 = gl[3 * i + 2]
        flat = flatLikelihood(l0, l1, l2)
        if flat:
            out[i] = 0.0
            continue
        w0 = l0 * u * u
        w1 = 2.0 * l1 * p * u
        w2 = l2 * p * p
        den = fmaxf(w0 + w1 + w2, 1e-30)

        # Preserve float32 rounding before widening
        out[i] = <f32>((w1 + 2.0 * w2) / den - 2.0 * p)


### Clip and normalize one ancestry row
cdef inline void _nrmQ(f32* q, const Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f32 sumQ = 0.0
        f32 a, b
    for k in range(K):
        a = q[k]
        b = _clampP(a)
        sumQ += b
        q[k] = b
    for k in range(K):
        q[k] = q[k] / sumQ


### Load one centered packed genotype tile
cpdef void plinkChunkPacked(
        const u8[:, ::1] B, f32[:, ::1] X,
        const f32[::1] f, const Py_ssize_t N, const Py_ssize_t m,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t j, marker
        f32 center
    for j in prange(M, schedule="static"):
        marker = m + j
        center = 2.0 * f[marker]
        if fold >= 0:
            _fillPackedRowFold(
                packedRow(B, rows, marker), &X[j, 0], marker, N,
                fold, folds, seed, center
            )
        else:
            _fillPackedRow(packedRow(B, rows, marker), &X[j, 0], N, center)


### Widen centered genotypes directly into a float64 tile
cpdef void plinkChunkPacked64(
        const u8[:, ::1] B, f64[:, ::1] X,
        const f32[::1] f, const Py_ssize_t N, const Py_ssize_t m,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t j, marker
        f32 center
    for j in prange(X.shape[0], schedule="static"):
        marker = m + j
        center = 2.0 * f[marker]
        fm_packed_center64(packedRow(B, rows, marker), &X[j, 0], N, center)


### Load one indexed centered packed tile
cpdef void plinkChunkPackedIndexed(
        const u8[:, ::1] B, f32[:, ::1] X,
        const u32[::1] markers, const f32[::1] f,
        const Py_ssize_t N, const Py_ssize_t m, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0,
        const uintptr_t[::1] rows=None
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t j, marker
        f32 center
    for j in prange(M, schedule="static"):
        marker = markers[m + j]
        center = 2.0 * f[marker]
        if fold >= 0:
            _fillPackedRowFold(
                packedRow(B, rows, marker), &X[j, 0], marker, N,
                fold, folds, seed, center
            )
        else:
            _fillPackedRow(packedRow(B, rows, marker), &X[j, 0], N, center)


### Share posterior centering across output precisions
cdef inline void _likelihoodChunk(
        const f32[:, :, ::1] L, real[:, ::1] X,
        const f32[::1] f, const Py_ssize_t m,
        Py_ssize_t fold, Py_ssize_t folds, uint64_t seed
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t N = X.shape[1]
        Py_ssize_t j, marker
        f32 p
    for j in prange(M, schedule="static"):
        marker = m + j
        p = f[marker]
        _fillLikelihoodRow(&L[marker, 0, 0], &X[j, 0], marker, N, fold, folds, seed, p)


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
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t N = X.shape[1]
        Py_ssize_t j, marker
        f32 p
    for j in prange(M, schedule="static"):
        marker = markers[m + j]
        p = f[marker]
        _fillLikelihoodRow(&L[marker, 0, 0], &X[j, 0], marker, N, fold, folds, seed, p)


### Compute Q root-mean-square error
cpdef f32 rmseQ(const f32[:, ::1] A, const f32[:, ::1] B) noexcept nogil:
    cdef:
        const f32* a = &A[0, 0]
        const f32* b = &B[0, 0]
        Py_ssize_t N = A.shape[0]
        Py_ssize_t K = A.shape[1]
        Py_ssize_t i
        f64 r = 0.0
        f64 d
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
        f32 a
    for j in prange(M, schedule="static"):
        p = &P[j, 0]
        for k in range(K):
            a = p[k]
            p[k] = _clampP(a)


ctypedef void (*sg32)(
    char*, char*, int*, int*, int*, f32*, f32*, int*, f32*, int*, f32*, f32*, int*
) noexcept nogil
ctypedef void (*sg64)(
    char*, char*, int64_t*, int64_t*, int64_t*, f32*, f32*, int64_t*,
    f32*, int64_t*, f32*, f32*, int64_t*
) noexcept nogil
ctypedef void (*dg32)(
    char*, char*, int*, int*, int*, f64*, f64*, int*, f64*, int*, f64*, f64*, int*
) noexcept nogil
ctypedef void (*dg64)(
    char*, char*, int64_t*, int64_t*, int64_t*, f64*, f64*, int64_t*,
    f64*, int64_t*, f64*, f64*, int64_t*
) noexcept nogil

cdef sg32 _sg32 = NULL
cdef sg64 _sg64 = NULL
cdef dg32 _dg32 = NULL
cdef dg64 _dg64 = NULL
cdef object _pool = None
cdef bint _parallel = True


### Bind both precisions through the runtime SciPy BLAS ABI
cdef void _bindProducts() except *:
    global _sg32, _sg64, _dg32, _dg64, _pool, _parallel
    cdef object s, d
    if _pool is None:
        import scipy
        from scipy.linalg import cython_blas
        from fastmixture2 import sqp

        s = cython_blas.__pyx_capi__["sgemm"]
        d = cython_blas.__pyx_capi__["dgemm"]
        if scipy.show_config(mode="dicts")["Build Dependencies"]["blas"].get(
                "cython blas ilp64", False
            ):
            _sg64 = <sg64>PyCapsule_GetPointer(s, PyCapsule_GetName(s))
            _dg64 = <dg64>PyCapsule_GetPointer(d, PyCapsule_GetName(d))
        else:
            _sg32 = <sg32>PyCapsule_GetPointer(s, PyCapsule_GetName(s))
            _dg32 = <dg32>PyCapsule_GetPointer(d, PyCapsule_GetName(d))
        _pool = sqp.blasPool()
        _parallel = fm_blas_init() != 0


### Use cache tiles only when the whole worker team needs less scratch
def packedWorkspace(int M, int N, int K, bint double, Py_ssize_t dense,
        Py_ssize_t limit, bint both=False):
    import numpy as np

    if M < 1 or N < 1 or K < 1:
        raise ValueError("Invalid packed product dimensions")
    cdef:
        int tj = min(M, 128 if double else 64)
        int ti = min(N, 1024)
        int nt = min(omp.omp_get_max_threads(), 1 + (M - 1) // tj)
        Py_ssize_t width = <Py_ssize_t>tj * ti + (<Py_ssize_t>N * K if both else 0)
        Py_ssize_t size = width * nt * (8 if double else 4)
    if size >= dense or size > limit:
        return None
    _bindProducts()
    if not _parallel:
        nt = 1
    return np.empty((nt, width), dtype=np.float64 if double else np.float32)


### Multiply row-major cache tiles with serial inner BLAS
cdef inline void _product(
        char ta, int m, int n, int k, const real* a, int la,
        const real* b, int lb, real beta, real* c, int lc
    ) noexcept nogil:
    cdef:
        char no = 'N'
        real one = 1.0
        int64_t mm = m, nn = n, kk = k, aa = la, bb = lb, cc = lc
    if real is f32:
        if _sg32 != NULL:
            _sg32(&no, &ta, &n, &m, &k, &one, <f32*>b, &lb, <f32*>a, &la, &beta, c, &lc)
        else:
            _sg64(&no, &ta, &nn, &mm, &kk, &one, <f32*>b, &bb, <f32*>a, &aa, &beta, c, &cc)
    else:
        if _dg32 != NULL:
            _dg32(&no, &ta, &n, &m, &k, &one, <f64*>b, &lb, <f64*>a, &la, &beta, c, &lc)
        else:
            _dg64(&no, &ta, &nn, &mm, &kk, &one, <f64*>b, &bb, <f64*>a, &aa, &beta, c, &cc)


### Decode each marker directly into its worker's cache tile
cdef inline void _decodeTile(
        const u8[:, ::1] B, const f32[::1] f, const u32[::1] idx,
        const uintptr_t[::1] rows, real* x, int j0, int jm, int i0, int ni
    ) noexcept nogil:
    cdef:
        int j, marker
        f32 center
    for j in range(jm):
        marker = j0 + j if idx is None else idx[j0 + j]
        center = 2.0 * f[marker]
        if real is f32:
            _fillPackedRow(packedRow(B, rows, marker) + (i0 >> 2), x + j * ni, ni, center)
        else:
            fm_packed_center64(packedRow(B, rows, marker) + (i0 >> 2), x + j * ni, ni, center)


### Form X Q, X' A or both without a dense marker panel
cdef inline void _packedTile(
        const u8[:, ::1] B, const f32[::1] f, real[:, ::1] A,
        const real[:, ::1] Q, const u32[::1] idx, const uintptr_t[::1] rows,
        real* x, real* h, int j0, int jm, int ti, int stage
    ) noexcept nogil:
    cdef:
        int i0 = 0, ni, N = Q.shape[0], K = Q.shape[1]
        real beta = 0.0
    if stage > 0:
        while i0 < N:
            ni = min(ti, N - i0)
            _decodeTile[real](B, f, idx, rows, x, j0, jm, i0, ni)
            _product[real](b'N', jm, K, ni, x, ni, &Q[i0, 0], K, beta, &A[j0, 0], K)
            beta = 1.0
            i0 += ti
    if stage < 2:
        i0 = 0
        while i0 < N:
            ni = min(ti, N - i0)
            _decodeTile[real](B, f, idx, rows, x, j0, jm, i0, ni)
            _product[real](b'T', ni, K, jm, x, ni, &A[j0, 0], K, 1.0, h + i0 * K, K)
            i0 += ti


### Compute sample products (0), both products (1), or marker products (2)
cdef void _packedProducts(
        const u8[:, ::1] B, const f32[::1] f, real[:, ::1] A,
        const real[:, ::1] Q, real[:, ::1] H, real[:, ::1] work, int stage,
        const u32[::1] idx=None, const uintptr_t[::1] rows=None
    ):
    cdef:
        int M = A.shape[0], N = Q.shape[0], K = A.shape[1]
        int tj = min(M, 64 if real is f32 else 128), ti = min(N, 1024)
        int nt = min(work.shape[0], omp.omp_get_max_threads())
        int j0 = 0, jm = 0, t = 0, mode = 0
        int[1] used = [1]
        Py_ssize_t i = 0, z = <Py_ssize_t>N * K, offset = tj * ti
        real* x = NULL
        real* h = NULL
        real* dst = NULL
        real total = 0.0
    if (_pool is None or M < 1 or N < 1 or nt < 1 or K < 1 or Q.shape[1] != K
            or stage < 0 or stage > 2 or (idx is not None and idx.shape[0] != M)
            or work.shape[1] < offset + (z if stage < 2 else 0)):
        raise ValueError("Invalid packed product workspace")
    if stage < 2:
        if H is None or H.shape[0] != N or H.shape[1] != K:
            raise ValueError("Invalid packed product output")
    with _pool.limit(limits=1, user_api="blas"):
        with nogil, parallel(num_threads=nt):
            if omp.omp_get_thread_num() == 0:
                used[0] = omp.omp_get_num_threads()
            mode = fm_blas_serial()
            x = &work[omp.omp_get_thread_num(), 0]
            h = x + offset
            if stage < 2:
                for i in range(z):
                    h[i] = 0.0
            for t in prange(1 + (M - 1) // tj, schedule="static"):
                j0 = t * tj
                jm = min(tj, M - j0)
                _packedTile[real](B, f, A, Q, idx, rows, x, h, j0, jm, ti, stage)
            fm_blas_restore(mode)
    if stage < 2:
        # Thread limits may shrink the first OpenMP team
        dst = &H[0, 0]
        for i in prange(z, nogil=True, schedule="static", num_threads=nt):
            total = 0.0
            for t in range(used[0]):
                total = total + work[t, offset + i]
            dst[i] = total


### Share packed products across both precisions
def packedProducts(B, f, A, Q, H, work, int stage, idx=None, rows=None):
    if A.dtype.char == "f":
        _packedProducts[f32](B, f, A, Q, H, work, stage, idx, rows)
    else:
        _packedProducts[f64](B, f, A, Q, H, work, stage, idx, rows)
