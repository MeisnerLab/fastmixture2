"""Packed-genotype and likelihood kernel dispatch."""

__author__ = "Jonas Meisner"

import threading
from contextlib import contextmanager, nullcontext

import numpy as np

from fastmixture2 import defaults, plink
from fastmixture2 import em as _em
from fastmixture2 import shared as _shared

_BLAS_SERIAL = threading.local()


### Wrap one marker-major PLINK two-bit matrix
def packedGenotypes(B, N, mapped=False):
    if isinstance(B, dict):
        mapped = True
    else:
        raw = B
        if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8:
            mapped = False
        B = np.asarray(raw, dtype=np.uint8)
        if B.ndim != 2:
            raise ValueError("Packed genotype matrix must be two-dimensional")
        if not B.flags.c_contiguous:
            B = np.ascontiguousarray(B)
            mapped = False
    shape, _, _ = plink.layout(B)
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)):
        raise ValueError("Packed genotype sample count must be an integer")
    N = int(N)
    if shape[0] == 0 or N <= 0:
        raise ValueError("Packed genotype dimensions must be positive")
    if shape[1] != (N + 3) // 4:
        raise ValueError("Packed row width does not match the sample count")
    return {"data": B, "samples": N, "mapped": bool(mapped)}


### Retain the direct buffer path for a single packed file
def nativeData(G):
    X = G["data"]
    return None if isinstance(X, dict) else X


### Share native row addresses while retaining their owning mappings
def packedRows(G):
    X = G["data"]
    return X["rows"] if isinstance(X, dict) else None


### Validate and wrap marker-major likelihood triplets
def likelihoodData(L, mapped=False, check=True):
    raw = L
    if not isinstance(raw, np.ndarray) or raw.dtype != np.float32:
        mapped = False
    L = np.asarray(raw)
    if L.dtype != np.float32 or L.ndim != 3 or L.shape[2] != 3:
        raise ValueError("Likelihood storage must have shape (M, N, 3)")
    if L.shape[0] == 0 or L.shape[1] == 0:
        raise ValueError("Likelihood dimensions must be positive")
    if not L.flags.c_contiguous:
        L = np.ascontiguousarray(L)
        mapped = False
    if check:
        if L.flags.writeable:
            valid = _shared.canonicalLikelihoods(L)
        else:
            valid = _shared.validLikelihoods(L)
            if not valid:
                L = L.copy()
                mapped = False
                valid = _shared.canonicalLikelihoods(L)
        if not valid:
            raise ValueError("Likelihood values must be finite normalized probabilities")
    return {"data": L, "samples": L.shape[1], "likelihoods": True, "mapped": bool(mapped)}


### Identify the genotype-likelihood representation
def isLikelihood(G):
    return isinstance(G, dict) and G.get("likelihoods", False)


### Identify the packed genotype representation
def isPacked(G):
    return isinstance(G, dict) and not isLikelihood(G) and "samples" in G and "data" in G


### Return marker and sample counts for either layout
def genotypeShape(G):
    return plink.layout(G["data"])[0][0], G["samples"]


### Identify memory-mapped storage
def isMemoryMapped(G):
    return isinstance(G, dict) and G.get("mapped", False)


### Identify a lazy entry-masked CV view
def isFoldMasked(G):
    return isinstance(G, dict) and "fold" in G


### Validate optional CV fold metadata
def _validateFold(G, label):
    keys = ("fold", "folds", "fold_seed")
    present = tuple(key in G for key in keys)
    if not any(present):
        return
    if not all(present):
        raise ValueError(f"{label} fold metadata is incomplete")
    f, n, s = (G[key] for key in keys)
    if (
        any(
            not isinstance(x, (int, np.integer)) or isinstance(x, (bool, np.bool_))
            for x in (f, n, s)
        )
        or n < 2
        or n > np.iinfo(np.int32).max
        or f < 0
        or f >= n
        or s < 0
        or s > np.iinfo(np.uint64).max
    ):
        raise ValueError(f"{label} fold metadata is invalid")


### Validate packed-genotype or likelihood storage
def validateStorage(G, likelihood=None, label="Optimizer"):
    gl = bool(isLikelihood(G))
    if not (gl or isPacked(G)):
        raise ValueError(f"{label} requires packed genotype or likelihood storage")
    if likelihood is not None and gl != likelihood:
        kind = "likelihood" if likelihood else "packed genotype"
        raise ValueError(f"{label} requires {kind} storage")

    X, N = G.get("data"), G.get("samples")
    if gl:
        if (
            not isinstance(X, np.ndarray)
            or X.dtype != np.float32
            or X.ndim != 3
            or X.shape[2] != 3
            or not X.flags.c_contiguous
            or not isinstance(N, (int, np.integer))
            or isinstance(N, (bool, np.bool_))
            or N != X.shape[1]
        ):
            raise ValueError(
                f"{label} likelihood storage must be contiguous float32 with shape (M, N, 3)"
            )
        M = X.shape[0]
    else:
        if not isinstance(X, (np.ndarray, dict)):
            raise ValueError(f"{label} requires packed genotype rows")
        shape, dt, _ = plink.layout(X)
        if (
            dt != np.uint8
            or len(shape) != 2
            or (isinstance(X, np.ndarray) and not X.flags.c_contiguous)
            or not isinstance(N, (int, np.integer))
            or isinstance(N, (bool, np.bool_))
            or N < 1
            or shape[1] != (N + 3) // 4
        ):
            raise ValueError(f"{label} packed genotype storage does not match its sample count")
        M = shape[0]
    M, N = int(M), int(N)
    if M < 1 or N < 1:
        raise ValueError(f"{label} input dimensions must be positive")
    if M > np.iinfo(np.int32).max or N > np.iinfo(np.int32).max:
        raise ValueError(f"{label} dimensions exceed the signed 32-bit kernel limit")
    _validateFold(G, label)
    return M, N, gl


### Validate P box bounds and Q simplex rows
def _validateFactors(P, Q, label="Optimizer"):
    if P is not None:
        lo, hi = float(np.min(P)), float(np.max(P))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo < 1e-5 or hi > 1.0 - 1e-5:
            raise ValueError(f"{label} P estimates are outside their bounds")
    lo, hi = float(np.min(Q)), float(np.max(Q))
    rows = np.sum(Q, axis=1)
    np.subtract(rows, 1.0, out=rows)
    np.abs(rows, out=rows)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo < 0.0 or hi > 1.0 or np.max(rows) > 1e-10:
        raise ValueError(f"{label} Q estimates are outside the simplex")


### Validate optimizer arrays and labels
def validateOptimizerState(
    G, P, Q, q_nrm, y, fixed=False, likelihood=False, label="Optimizer", write=True
):
    M, N, _ = validateStorage(G, likelihood, label)
    for X, name in ((P, "P"), (Q, "Q")):
        if (
            not isinstance(X, np.ndarray)
            or X.dtype != np.float64
            or X.ndim != 2
            or not X.flags.c_contiguous
        ):
            raise ValueError(f"{label} {name} must be a contiguous float64 matrix")
    K = defaults.validateK(Q.shape[1])
    if P.shape != (M, K) or Q.shape != (N, K):
        raise ValueError(f"{label} P/Q dimensions do not match the genotype matrix")
    if write and (not Q.flags.writeable or (not fixed and not P.flags.writeable)):
        raise ValueError(f"{label} output arrays must be writable")
    if np.shares_memory(P, Q):
        raise ValueError(f"{label} P and Q arrays must not overlap")
    _validateFactors(P, Q, label)
    msg = f"{label} genotype counts must be finite float64 values within (0, 2M]"
    if write and q_nrm is None:
        raise ValueError(msg)
    if q_nrm is not None:
        if (
            not isinstance(q_nrm, np.ndarray)
            or q_nrm.dtype != np.float64
            or q_nrm.shape != (N,)
            or not q_nrm.flags.c_contiguous
        ):
            raise ValueError(msg)
        lo, hi = float(np.min(q_nrm)), float(np.max(q_nrm))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0.0 or hi > 2.0 * M:
            raise ValueError(msg)
    if y is not None:
        if isinstance(y, np.ndarray) and y.ndim == 2 and y.dtype == np.float64:
            if (
                not y.flags.c_contiguous
                or y.shape[1] != K
                or not 0 < y.shape[0] < N
                or np.shares_memory(y, Q)
                or np.shares_memory(y, P)
                or not np.all(np.isfinite(y))
                or np.min(y) < 0.0
                or np.max(y) > 1.0
                or np.max(np.abs(y.sum(axis=1) - 1.0)) > 1e-10
            ):
                raise ValueError(f"{label} frozen Q rows must be independent valid float64 rows")
        elif (
            not isinstance(y, np.ndarray)
            or y.dtype != np.uint8
            or y.shape != (N,)
            or not y.flags.c_contiguous
            or np.max(y) > K
        ):
            raise ValueError(
                f"{label} supervision must be contiguous uint8 labels from 0 through K"
            )
    return M, N, K


### Count informative entries unless the supplied counts are exact
def stoppingCount(G, q_nrm, host_fold_nrm=False):
    if isLikelihood(G) and not host_fold_nrm:
        cacheable = not isFoldMasked(G) and not G["data"].flags.writeable
        if cacheable and "informative" in G:
            return G["informative"]
        release = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
        mask = _mask(G)
        with _stream(G):
            if release:
                total = 0
                for b, _, _, L, _ in _mappedSlabs(G, G["data"].shape[0]):
                    total += _shared.informativeLikelihoodCount(L, *mask, m0=b)
                val = float(total)
            else:
                val = float(_shared.informativeLikelihoodCount(G["data"], *mask))
        if cacheable:
            G["informative"] = val
        return val
    return float(np.sum(q_nrm) / 2.0)


### Precompute per-marker informative observation counts once for bootstrap loops
def informativeCounts(G):
    gl = isLikelihood(G)
    M, N = genotypeShape(G)
    counts = np.empty(M, dtype=np.uint32)
    release = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    with _stream(G):
        if release:
            for b, e, B, L, rows in _mappedSlabs(G, M):
                _shared.informativeMarkerCounts(B, L, counts[b:e], N, rows=rows)
        else:
            _shared.informativeMarkerCounts(
                None if gl else nativeData(G),
                G["data"] if gl else None,
                counts,
                N,
                rows=packedRows(G),
            )
    return counts


### Reduce one weighted bootstrap scan over in-memory or streamed marker slabs
def _reduceWeighted(G, markers, weights, fn, total=0.0):
    gl = isLikelihood(G)
    B = None if gl else nativeData(G)
    L = G["data"] if gl else None
    rows = packedRows(G)
    mask = _mask(G)
    M = genotypeShape(G)[0]
    release = (
        isMemoryMapped(G)
        and len(markers) > 0
        and plink.mappedExceedsRam(G["data"], np=np)
        and bool(np.all(markers[:-1] <= markers[1:]))
        and int(markers[0]) >= 0
        and int(markers[-1]) < M
    )
    with _stream(G):
        if release:
            step = plink.mappedSlabRows(G["data"], max_rows=max(defaults.SQP_MARKER_CHUNK, 65_536))
            for b in range(0, M, step):
                e = min(b + step, M)
                lo, hi = np.searchsorted(markers, (b, e))
                if lo < hi:
                    total += fn(B, L, markers[lo:hi], weights[lo:hi], mask, rows)
                plink.mappedRelease(G["data"], b, e, np, checked=True)
            return total
        return fn(B, L, markers, weights, mask, rows)


### Count informative bootstrap pairs with their marker multiplicities
def stoppingCountWeighted(G, markers, weights):
    N = G["samples"]
    return float(
        _reduceWeighted(
            G,
            markers,
            weights,
            lambda B, L, u, w, mask, rows: _shared.informativeWeightedCount(
                B, L, u, w, N, *mask, rows=rows
            ),
            0,
        )
    )


### Require an exact gain above scoring noise
def scoreImproves(L1, L):
    if not np.isfinite(L1):
        return False
    if not np.isfinite(L):
        return L == float("-inf")
    tol = 64.0 * np.finfo(np.float64).eps * max(1.0, abs(L), abs(L1))
    return L1 - L > tol


### Write one mapped fold in bounded marker blocks
def _maskFoldFile(G, f, n, s, out):
    from fastmixture2.utils import _fadviseDrop

    (M, L), dt, size = plink.layout(G["data"])
    N = G["samples"]
    c = min(M, max(1, (16 << 20) // L))
    X, rows = nativeData(G), packedRows(G)
    B = np.empty((c, L), dtype=dt)
    q_nrm, t = np.zeros(N), np.empty(N)
    scratch = _shared.inspectScratch(N)
    release = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    ram = plink._hostRamBytes()
    drop = ram > 0 and size > ram // 2
    dropped = 0
    out.seek(0)
    with _stream(G):
        for b in range(0, M, c):
            e = min(b + c, M)
            x = B[: e - b]
            _shared.maskFoldPacked(X, x, N, f, n, s, b, rows=rows)
            _shared.countPackedRows(x, t, N, scratch=scratch)
            q_nrm += t
            x.tofile(out)
            if release:
                plink.mappedRelease(G["data"], b, e, np, checked=True)
            if drop:
                out.flush()
                dropped = _fadviseDrop(out.fileno(), e * L, dropped)
        out.flush()
        if drop:
            _fadviseDrop(out.fileno(), size, dropped, final=True)
    B = np.memmap(out, dtype=dt, mode="r", shape=(M, L))
    return packedGenotypes(B, N, mapped=True), q_nrm


### Validate fold parameters shared by copied and lazy CV views
def _checkFold(f, n, s=0):
    if any(
        isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in (f, n, s)
    ):
        raise ValueError("CV fold parameters must be integers")
    f, n, s = int(f), int(n), int(s)
    if n < 2 or n > np.iinfo(np.int32).max:
        raise ValueError("Entry-masked CV requires at least two folds within the 32-bit limit")
    if f < 0 or f >= n:
        raise ValueError("CV fold index is outside [0, folds)")
    if s < 0 or s > np.iinfo(np.uint64).max:
        raise ValueError("CV fold seed must fit in an unsigned 64-bit integer")
    return f, n, s


### Mask one reproducible fold of observed entries
def maskFold(G, f, n, s, lazy=False, out=None):
    f, n, s = _checkFold(f, n, s)
    if out is not None:
        if isLikelihood(G) or isFoldMasked(G):
            raise ValueError("File-backed fold masking requires unmasked packed genotypes")
        return _maskFoldFile(G, f, n, s, out)

    N = genotypeShape(G)[1]
    q_nrm = np.empty(N)
    if isLikelihood(G) or isMemoryMapped(G) or lazy:
        # Apply the mask inside native kernels when no training copy is available
        X = foldView(G, f, n, s)
        gl = isLikelihood(G)
        release = isMemoryMapped(X) and plink.mappedExceedsRam(X["data"], np=np)
        with _stream(X):
            if release:
                q_nrm.fill(0.0)
                tmp = np.empty(N)
                scratch = _shared.inspectScratch(N, gl)
                for b, _, B, L, rows in _mappedSlabs(X, genotypeShape(X)[0]):
                    if gl:
                        _shared.countLikelihoodFold(L, tmp, f, n, s, m0=b, scratch=scratch)
                    else:
                        _shared.countPackedRowsFold(
                            B, tmp, N, f, n, s, rows=rows, m0=b, scratch=scratch
                        )
                    q_nrm += tmp
            elif gl:
                _shared.countLikelihoodFold(G["data"], q_nrm, f, n, s)
            else:
                _shared.countPackedRowsFold(nativeData(X), q_nrm, N, f, n, s, rows=packedRows(X))
        return X, q_nrm
    X = G["data"]
    B = np.empty_like(X)
    _shared.maskFoldPacked(X, B, N, f, n, s)
    _shared.countPackedRows(B, q_nrm, N)
    return packedGenotypes(B, N), q_nrm


### Create a fold view without copying data or counting entries
def foldView(G, f, n, s):
    if not (isPacked(G) or isLikelihood(G)):
        raise ValueError("Lazy CV folds require packed genotypes or likelihoods")
    f, n, s = _checkFold(f, n, s)
    if isLikelihood(G):
        X = likelihoodData(G["data"], mapped=isMemoryMapped(G), check=False)
    else:
        X = packedGenotypes(G["data"], G["samples"], mapped=isMemoryMapped(G))
    X.update(fold=f, folds=n, fold_seed=s)
    return X


### Return CV fold parameters or the unmasked sentinel
def _mask(G):
    return (G["fold"], G["folds"], G["fold_seed"]) if isFoldMasked(G) else (-1, 1, 0)


### Hint sequential streaming when input rows are memory-mapped
def _stream(G):
    return plink.mappedStream(G["data"], np) if isMemoryMapped(G) else nullcontext()


### Yield bounded marker slices and release pages when a mapping exceeds RAM
def _mappedSlabs(G, M):
    gl = isLikelihood(G)
    B = None if gl else nativeData(G)
    L = G["data"] if gl else None
    rows = None if gl else packedRows(G)
    step = plink.mappedSlabRows(G["data"], max_rows=max(defaults.SQP_MARKER_CHUNK, 65_536))
    for b in range(0, M, step):
        e = min(b + step, M)
        yield (
            b,
            e,
            None if B is None else B[b:e],
            None if L is None else L[b:e],
            None if rows is None else rows[b:e],
        )
        plink.mappedRelease(G["data"], b, e, np, checked=True)


### Limit BLAS threads to one once across nested OpenMP calls
@contextmanager
def serialBlas(pool):
    if pool is None:
        yield
        return
    depth = getattr(_BLAS_SERIAL, "depth", 0)
    if depth > 0:
        _BLAS_SERIAL.depth = depth + 1
        try:
            yield
        finally:
            _BLAS_SERIAL.depth = depth
        return
    with pool.limit(limits=1, user_api="blas"):
        _BLAS_SERIAL.depth = 1
        try:
            yield
        finally:
            _BLAS_SERIAL.depth = 0


### Use narrow FP64 products when they beat the small-K SIMD map
def _blasEM(G, P, P1, Q, T, s=None, w=None, em=None):
    M = P.shape[0] if s is None else len(s)
    N, K = Q.shape
    if K < (8 if P1 is None else 5) or min(M, N) < 64 or M * N < 1 << 20:
        return False
    from fastmixture2 import sqp

    fixed = P1 is None
    limit = defaults.SQP_BLAS_WORKSPACE_BYTES
    if em is None:
        state = sqp.emWorkspace(K, M, N, fixed, limit)
    else:
        nt = min(_shared.getThreads(), N)
        key = (K, N, fixed, nt, M >= 128 * nt, limit)
        if em.get("key") != key:
            em.pop("state", None)
            em.pop("key", None)
            em["state"] = sqp.emWorkspace(K, M, N, fixed, limit)
            em["key"] = key
        state = em["state"]
    if state is None:
        return False
    pool, work, sums, qc = state
    gl = isLikelihood(G)
    with serialBlas(pool):
        sqp.updateEm(
            None if gl else nativeData(G),
            G["data"] if gl else None,
            P,
            P1,
            Q,
            T,
            work,
            sums,
            qc,
            s,
            w,
            *_mask(G),
            rows=None if gl else packedRows(G),
        )
    return True


### Dispatch one EM map across BLAS, tiled, and marker-owned kernels
def _dispatchEM(G, P, P1, Q, T, s=None, w=None, em=None):
    gl = isLikelihood(G)
    tiled = G["samples"] >= defaults.EM_TILED_MIN_SAMPLES
    mask = _mask(G)
    mapped_over = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    masked = isFoldMasked(G)
    release = mapped_over and not masked and s is None
    release_w = mapped_over and (
        (masked and s is None)
        or (
            s is not None
            and len(s) > 0
            and bool(np.all(s[:-1] <= s[1:]))
            and int(s[0]) >= 0
            and int(s[-1]) < P.shape[0]
        )
    )

    # Run the native EM fallback on one panel or slab
    def fallback(B, L, p, p1, u, wt, fold_mask, rows):
        if gl:
            fn = _em.tiledLikelihood if tiled else _em.accelLikelihood
            return fn(L, p, p1, Q, T, u, wt, *fold_mask)
        fn = _em.tiledPacked if tiled else _em.accelPacked
        return fn(B, p, p1, Q, T, G["samples"], u, wt, *fold_mask, rows=rows)

    with _stream(G):
        if release:
            if em is None:
                em = {}
            stride = (G["samples"] + 3) // 4
            for b, e, B, L, rows in _mappedSlabs(G, P.shape[0]):
                slab_g = (
                    likelihoodData(L, check=False)
                    if gl
                    else {
                        "data": B
                        if rows is None
                        else {
                            "rows": rows,
                            "shape": (e - b, stride),
                            "dtype": np.dtype(np.uint8),
                            "size": (e - b) * stride,
                        },
                        "samples": G["samples"],
                        "mapped": False,
                    }
                )
                p1 = None if P1 is None else P1[b:e]
                if not _blasEM(slab_g, P[b:e], p1, Q, T, em=em):
                    fallback(B, L, P[b:e], p1, None, None, (-1, 1, 0), rows)
            return
        if release_w:
            if em is None:
                em = {}
            M = P.shape[0]
            step = plink.mappedSlabRows(G["data"], max_rows=max(defaults.SQP_MARKER_CHUNK, 65_536))
            raw = None if gl else nativeData(G)
            rows = None if gl else packedRows(G)
            for b in range(0, M, step):
                e = min(b + step, M)
                if s is None:
                    u = np.arange(b, e, dtype=np.uint32)
                    wt = None
                else:
                    lo, hi = np.searchsorted(s, (b, e))
                    if lo == hi:
                        plink.mappedRelease(G["data"], b, e, np, checked=True)
                        continue
                    u = s[lo:hi]
                    wt = None if w is None else w[lo:hi]
                if not _blasEM(G, P, P1, Q, T, u, wt, em=em):
                    fallback(raw, G["data"], P, P1, u, wt, mask, rows)
                plink.mappedRelease(G["data"], b, e, np, checked=True)
            return
        if _blasEM(G, P, P1, Q, T, s, w, em=em):
            return
        return fallback(
            None if gl else nativeData(G),
            G["data"] if gl else None,
            P,
            P1,
            s,
            w,
            mask,
            None if gl else packedRows(G),
        )


### Dispatch one full-data EM P update
def accelP(G, P, P1, Q, T, em=None):
    return _dispatchEM(G, P, P1, Q, T, em=em)


### Dispatch a weighted marker-bootstrap EM update
def batchW(G, P, P1, Q, T, s, w, em=None):
    return _dispatchEM(G, P, P1, Q, T, s, w, em=em)


### Dispatch one full-data fixed-P Q scan
def stepQ(G, P, Q, T, em=None):
    return _dispatchEM(G, P, None, Q, T, em=em)


### Dispatch a weighted fixed-P bootstrap Q scan
def stepBatchW(G, P, Q, T, s, w, em=None):
    return _dispatchEM(G, P, None, Q, T, s, w, em=em)


### Estimate marker frequencies with a fallback for empty markers
def estimateFreq(G, f, empty=0.5):
    if not isFoldMasked(G) and "freq" in G:
        np.copyto(f, G["freq"])
        if empty != -1.0:
            np.copyto(f, empty, where=f == -1.0)
        return
    gl = isLikelihood(G)
    release = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    mask = _mask(G)
    with _stream(G):
        if release:
            total = 0
            for b, e, B, L, rows in _mappedSlabs(G, f.shape[0]):
                if gl:
                    total += _shared.estimateLikelihoodFreq(L, f[b:e], *mask, empty, m0=b)
                else:
                    _shared.estimateFreqPacked(
                        B, f[b:e], G["samples"], *mask, empty, rows=rows, m0=b
                    )
            if gl and not isFoldMasked(G) and not G["data"].flags.writeable:
                G["informative"] = float(total)
            return
        if gl:
            count = _shared.estimateLikelihoodFreq(G["data"], f, *mask, empty)
            if not isFoldMasked(G) and not G["data"].flags.writeable:
                G["informative"] = float(count)
            return
        _shared.estimateFreqPacked(nativeData(G), f, G["samples"], *mask, empty, rows=packedRows(G))


### Initialize supervised P from fixed labels
def initP(G, P, y):
    gl = isLikelihood(G)
    release = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    with _stream(G):
        if release:
            for b, e, B, L, rows in _mappedSlabs(G, P.shape[0]):
                if gl:
                    _shared.initLikelihoodP(L, P[b:e], y)
                else:
                    _shared.initPPacked(B, P[b:e], y, G["samples"], rows=rows)
            return 0
        if gl:
            return _shared.initLikelihoodP(G["data"], P, y)
        return _shared.initPPacked(nativeData(G), P, y, G["samples"], rows=packedRows(G))


### Score distinct bootstrap markers with their multiplicities
def loglikeWeighted(G, P, Q, markers, weights):
    return _reduceWeighted(
        G,
        markers,
        weights,
        lambda B, L, u, w, mask, rows: _shared.loglikeWeighted(B, L, P, Q, u, w, *mask, rows=rows),
    )


### Evaluate the matching full-data likelihood
def loglike(G, P, Q):
    return _loglikeCore(G, P, Q, False)


### Evaluate likelihood while skipping missing genotypes
def loglikeMissing(G, P, Q):
    return _loglikeCore(G, P, Q, True)


### Dispatch packed or likelihood scoring under optional mapping hints
def _loglikeCore(G, P, Q, missing):
    gl = isLikelihood(G)
    release = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    mask = _mask(G)
    with _stream(G):
        if release:
            total = 0.0
            for b, e, B, L, rows in _mappedSlabs(G, P.shape[0]):
                if gl:
                    total += _shared.loglikeLikelihood(L, P[b:e], Q, *mask, m0=b)
                else:
                    total += _shared.loglikePacked(
                        B, P[b:e], Q, G["samples"], missing, *mask, rows=rows, m0=b
                    )
            return total
        if gl:
            return _shared.loglikeLikelihood(G["data"], P, Q, *mask)
        return _shared.loglikePacked(
            nativeData(G), P, Q, G["samples"], missing, *mask, rows=packedRows(G)
        )


### Return held-out CV deviance and observation count
def devianceFold(G, P, Q, f, n, s):
    r = np.empty(2)
    gl = isLikelihood(G)
    release = isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    with _stream(G):
        if release:
            dev, count = 0.0, 0
            for b, e, B, L, rows in _mappedSlabs(G, P.shape[0]):
                if gl:
                    _shared.likelihoodFold(L, P[b:e], Q, r, f, n, s, m0=b)
                else:
                    _shared.devianceFoldPacked(
                        B, P[b:e], Q, r, G["samples"], f, n, s, rows=rows, m0=b
                    )
                dev += r[0]
                count += int(r[1])
            return dev, count
        if gl:
            _shared.likelihoodFold(G["data"], P, Q, r, f, n, s)
        else:
            _shared.devianceFoldPacked(
                nativeData(G), P, Q, r, G["samples"], f, n, s, rows=packedRows(G)
            )
    return r[0], int(r[1])


### Restore ancestry labels or a frozen tail of fitted Q rows
def superQ(Q, y):
    if y.ndim == 2:
        np.copyto(Q[-y.shape[0] :], y)
    else:
        _shared.superQ(Q, y)


# Re-export layout-independent native helpers
accelQ = _em.accelQ
blend = _shared.blend
extrapolateP = _em.extrapolateP
extrapolateQ = _em.extrapolateQ
extrapolateW = _em.extrapolateW
acceptRows = _em.acceptRows
jumpP = _em.jumpP
jumpQ = _em.jumpQ
initQ = _shared.initQ
zalCorrectP = _shared.zalCorrectP
zalCorrectQ = _shared.zalCorrectQ
zalProducts = _shared.zalProducts
zalInsert = _shared.zalInsert
