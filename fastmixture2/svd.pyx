# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Randomized-SVD genotype and projection kernels."""

__author__ = "Jonas Meisner"

from cython.parallel import prange
from libc.math cimport fmaxf, fminf, sqrt
from libc.stdint cimport uint8_t, uint32_t, uint64_t, uintptr_t
from fastmixture2.packed cimport (
    packedRow,
    decodePacked, flatLikelihood, fm_packed_center, fm_packed_center64, fm_simd_init, heldOut
)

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
