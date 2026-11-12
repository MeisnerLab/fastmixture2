"""Packed-genotype and likelihood kernel dispatch."""

__author__ = "Jonas Meisner"

import numpy as np

from fastmixture2 import defaults, plink
from fastmixture2 import em as _em
from fastmixture2 import shared as _shared


### Wrap one marker-major PLINK two-bit matrix
def packedGenotypes(B, N, mapped=False):
    if isinstance(B, dict):
        mapped = True
    else:
        B = np.asarray(B, dtype=np.uint8)
        if B.ndim != 2 or not B.flags.c_contiguous:
            B = np.ascontiguousarray(B)
    shape, _, _ = plink.layout(B)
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
    L = np.asarray(L)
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
    lo, hi = float(np.min(P)), float(np.max(P))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo < 1e-5 or hi > 1.0 - 1e-5:
        raise ValueError(f"{label} P estimates are outside their bounds")
    lo, hi = float(np.min(Q)), float(np.max(Q))
    rows = np.sum(Q, axis=1)
    np.subtract(rows, 1.0, out=rows)
    np.abs(rows, out=rows)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo < 0.0 or hi > 1.0 or np.max(rows) > 1e-10:
        raise ValueError(f"{label} Q estimates are outside the simplex")
    if (
        not isinstance(q_nrm, np.ndarray)
        or q_nrm.dtype != np.float64
        or q_nrm.shape != (N,)
        or not q_nrm.flags.c_contiguous
    ):
        raise ValueError(f"{label} genotype counts must be finite float64 values within (0, 2M]")
    lo, hi = float(np.min(q_nrm)), float(np.max(q_nrm))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0.0 or hi > 2.0 * M:
        raise ValueError(f"{label} genotype counts must be finite float64 values within (0, 2M]")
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


### Count informative entries separately from EM denominators
def stoppingCount(G, q_nrm):
    if isLikelihood(G):
        return float(_shared.informativeLikelihoodCount(G["data"], *_mask(G)))
    return float(np.sum(q_nrm) / 2.0)


### Count informative bootstrap pairs with their marker multiplicities
def stoppingCountWeighted(G, markers, weights):
    gl = isLikelihood(G)
    B = None if gl else nativeData(G)
    return float(
        _shared.informativeWeightedCount(
            B,
            G["data"] if gl else None,
            markers,
            weights,
            G["samples"],
            *_mask(G),
            rows=packedRows(G),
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


### Mask one reproducible fold of observed entries
def maskFold(G, f, n, s, lazy=False):
    f, n = int(f), int(n)
    if n < 2:
        raise ValueError("Entry-masked CV requires at least two folds")
    if f < 0 or f >= n:
        raise ValueError("CV fold index is outside [0, folds)")

    N = genotypeShape(G)[1]
    q_nrm = np.empty(N)
    if isLikelihood(G) or isMemoryMapped(G) or lazy:
        # Likelihood and mapped BED folds remain zero-copy inside native kernels
        X = foldView(G, f, n, s)
        if isLikelihood(G):
            _shared.countLikelihoodFold(G["data"], q_nrm, f, n, s)
        else:
            _shared.countPackedRowsFold(nativeData(X), q_nrm, N, f, n, s, rows=packedRows(X))
        return X, q_nrm
    B = G["data"].copy()
    _shared.maskFoldPacked(B, N, f, n, s)
    _shared.countPackedRows(B, q_nrm, N)
    return packedGenotypes(B, N), q_nrm


### Create a fold view without copying data or counting entries
def foldView(G, f, n, s):
    if not (isPacked(G) or isLikelihood(G)):
        raise ValueError("Lazy CV folds require packed genotypes or likelihoods")
    if n < 2:
        raise ValueError("Entry-masked CV requires at least two folds")
    if f < 0 or f >= n:
        raise ValueError("CV fold index is outside [0, folds)")
    if isLikelihood(G):
        X = likelihoodData(G["data"], mapped=isMemoryMapped(G), check=False)
    else:
        X = packedGenotypes(G["data"], G["samples"], mapped=isMemoryMapped(G))
    X.update(fold=f, folds=n, fold_seed=int(s))
    return X


### Return CV fold parameters or the unmasked sentinel
def _mask(G):
    return (G["fold"], G["folds"], G["fold_seed"]) if isFoldMasked(G) else (-1, 1, 0)


### Dispatch EM with bounded sample tiles
def _tiledEM(G, P, P1, Q, T, s=None, w=None):
    if isLikelihood(G):
        return _em.tiledLikelihood(G["data"], P, P1, Q, T, s, w, *_mask(G))
    return _em.tiledPacked(
        nativeData(G), P, P1, Q, T, G["samples"], s, w, *_mask(G), rows=packedRows(G)
    )


### Use narrow FP64 products when they beat the small-K SIMD map
def _blasEM(G, P, P1, Q, T, s=None, w=None):
    M = P.shape[0] if s is None else len(s)
    N, K = Q.shape
    if K < (8 if P1 is None else 5) or min(M, N) < 64 or M * N < 1 << 20:
        return False
    from fastmixture2 import sqp

    state = sqp.emWorkspace(K, M, N, P1 is None, defaults.SQP_BLAS_WORKSPACE_BYTES)
    if state is None:
        return False
    pool, work, sums, qc = state
    gl = isLikelihood(G)
    with pool.limit(limits=1, user_api="blas"):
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


### Dispatch one full-data EM P update
def accelP(G, *a):
    if _blasEM(G, *a):
        return
    if G["samples"] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, *a)
    if isLikelihood(G):
        return _em.accelLikelihood(G["data"], *a, *_mask(G))
    return _em.accelPacked(nativeData(G), *a, G["samples"], *_mask(G), rows=packedRows(G))


### Dispatch a weighted marker-bootstrap EM update
def batchW(G, *a):
    if _blasEM(G, *a):
        return
    if G["samples"] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, *a)
    if isLikelihood(G):
        return _em.batchLikelihoodW(G["data"], *a, *_mask(G))
    return _em.batchPackedW(nativeData(G), *a, G["samples"], *_mask(G), rows=packedRows(G))


### Dispatch one full-data fixed-P Q scan
def stepQ(G, *a):
    if _blasEM(G, a[0], None, *a[1:]):
        return
    if G["samples"] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, a[0], None, *a[1:])
    if isLikelihood(G):
        return _em.stepQLikelihood(G["data"], *a, *_mask(G))
    return _em.stepQPacked(nativeData(G), *a, G["samples"], *_mask(G), rows=packedRows(G))


### Dispatch a weighted fixed-P bootstrap Q scan
def stepBatchW(G, *a):
    if _blasEM(G, a[0], None, *a[1:]):
        return
    if G["samples"] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, a[0], None, *a[1:])
    if isLikelihood(G):
        return _em.stepBatchQLikelihoodW(G["data"], *a, *_mask(G))
    return _em.stepBatchQPackedW(nativeData(G), *a, G["samples"], *_mask(G), rows=packedRows(G))


### Estimate marker frequencies with a fallback for empty markers
def estimateFreq(G, f, empty=0.5):
    if not isFoldMasked(G) and "freq" in G:
        np.copyto(f, G["freq"])
        if empty != -1.0:
            np.copyto(f, empty, where=f == -1.0)
        return
    if isLikelihood(G):
        return _shared.estimateLikelihoodFreq(G["data"], f, *_mask(G), empty)
    return _shared.estimateFreqPacked(
        nativeData(G), f, G["samples"], *_mask(G), empty, rows=packedRows(G)
    )


### Initialize supervised P from fixed labels
def initP(G, P, y):
    if isLikelihood(G):
        return _shared.initLikelihoodP(G["data"], P, y)
    return _shared.initPPacked(nativeData(G), P, y, G["samples"], rows=packedRows(G))


### Score distinct bootstrap markers with their multiplicities
def loglikeWeighted(G, P, Q, markers, weights):
    gl = isLikelihood(G)
    B = None if gl else nativeData(G)
    return _shared.loglikeWeighted(
        B, G["data"] if gl else None, P, Q, markers, weights, *_mask(G), rows=packedRows(G)
    )


### Evaluate the matching full-data likelihood
def loglike(G, P, Q):
    if isLikelihood(G):
        return _shared.loglikeLikelihood(G["data"], P, Q, *_mask(G))
    return _shared.loglikePacked(
        nativeData(G), P, Q, G["samples"], False, *_mask(G), rows=packedRows(G)
    )


### Evaluate likelihood while skipping missing genotypes
def loglikeMissing(G, P, Q):
    if isLikelihood(G):
        return _shared.loglikeLikelihood(G["data"], P, Q, *_mask(G))
    return _shared.loglikePacked(
        nativeData(G), P, Q, G["samples"], True, *_mask(G), rows=packedRows(G)
    )


### Return held-out CV deviance and observation count
def devianceFold(G, P, Q, f, n, s):
    r = np.empty(2)
    if isLikelihood(G):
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
