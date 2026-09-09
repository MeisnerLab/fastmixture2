# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Randomized-SVD genotype and projection kernels."""

__author__ = "Jonas Meisner"

from cython.parallel import prange
from libc.math cimport fmaxf, fminf, sqrt
from libc.stdint cimport uint8_t, uint32_t, uint64_t
from fastmixture2.packed cimport decodePacked, flatLikelihood, heldOut

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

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
        u8 byte, code, geno
        Py_ssize_t i = 0
        Py_ssize_t b, bit
    for b in range((N + 3) >> 2):
        byte = row[b]
        bit = 0
        while bit < 4:
            code = byte & 3
            geno = recode[code]
            out[i] = <f32>geno - center if geno != 9 else 0.0
            i += 1
            if i == N:
                return
            byte >>= 2
            bit += 1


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
        const f32* gl, f32* out, const Py_ssize_t marker,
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
        l0 = gl[2 * i]
        l1 = gl[2 * i + 1]
        flat = flatLikelihood(l0, l1)
        if flat:
            out[i] = 0.0
            continue
        l2 = fmaxf(1.0 - l0 - l1, 0.0)
        w0 = l0 * u * u
        w1 = 2.0 * l1 * p * u
        w2 = l2 * p * p
        den = fmaxf(w0 + w1 + w2, 1e-30)
        out[i] = (w1 + 2.0 * w2) / den - 2.0 * p


### Decode and center one called-genotype marker row
cdef inline void _fillDecodedRow(
        const u8* geno, f32* out, const Py_ssize_t N, const f32 center
    ) noexcept nogil:
    cdef:
        Py_ssize_t i
        f32 val
    for i in range(N):
        val = <f32>geno[i] - center
        out[i] = val if geno[i] != 9 else 0.0


### Project one ancestry row onto the simplex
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
        q[k] /= sumQ


### Load one centered genotype tile
cpdef void plinkChunk(
        const u8[:, ::1] G, f32[:, ::1] X,
        const f32[::1] f, const Py_ssize_t m
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t N = X.shape[1]
        Py_ssize_t j, marker
    for j in prange(M, schedule="static"):
        marker = m + j
        _fillDecodedRow(&G[marker, 0], &X[j, 0], N, 2.0 * f[marker])


### Load one centered packed genotype tile
cpdef void plinkChunkPacked(
        const u8[:, ::1] B, f32[:, ::1] X,
        const f32[::1] f, const Py_ssize_t N, const Py_ssize_t m,
        Py_ssize_t fold=-1, Py_ssize_t folds=1, uint64_t seed=0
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
                &B[marker, 0], &X[j, 0], marker, N,
                fold, folds, seed, center
            )
        else:
            _fillPackedRow(&B[marker, 0], &X[j, 0], N, center)


### Load one indexed centered genotype tile
cpdef void plinkChunkIndexed(
        const u8[:, ::1] G, f32[:, ::1] X,
        const u32[::1] markers, const f32[::1] f,
        const Py_ssize_t m
    ) noexcept nogil:
    cdef:
        Py_ssize_t M = X.shape[0]
        Py_ssize_t N = X.shape[1]
        Py_ssize_t j, marker
    for j in prange(M, schedule="static"):
        marker = markers[m + j]
        _fillDecodedRow(&G[marker, 0], &X[j, 0], N, 2.0 * f[marker])


### Load one indexed centered packed tile
cpdef void plinkChunkPackedIndexed(
        const u8[:, ::1] B, f32[:, ::1] X,
        const u32[::1] markers, const f32[::1] f,
        const Py_ssize_t N, const Py_ssize_t m, Py_ssize_t fold=-1,
        Py_ssize_t folds=1, uint64_t seed=0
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
                &B[marker, 0], &X[j, 0], marker, N,
                fold, folds, seed, center
            )
        else:
            _fillPackedRow(&B[marker, 0], &X[j, 0], N, center)


### Center posterior dosages for one likelihood tile
cpdef void likelihoodChunk(
        const f32[:, :, ::1] L, f32[:, ::1] X,
        const f32[::1] f, const Py_ssize_t m,
        Py_ssize_t fold=-1, Py_ssize_t folds=1,
        uint64_t seed=0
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


### Project Q rows onto the simplex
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


### Add one vector outer product to a float32 matrix
cpdef void addOuter(f32[:, ::1] A, const f32[::1] a, const f32[::1] b) noexcept nogil:
    cdef:
        Py_ssize_t M = A.shape[0]
        Py_ssize_t K = A.shape[1]
        Py_ssize_t j, k
        f32 u
    for j in prange(M, schedule="static"):
        u = a[j]
        for k in range(K):
            A[j, k] += u * b[k]
