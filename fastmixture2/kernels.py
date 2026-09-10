"""Genotype storage and decoded/packed kernel dispatch."""

__author__ = "Jonas Meisner"

import numpy as np

from fastmixture2 import defaults
from fastmixture2 import em as _em
from fastmixture2 import shared as _shared


### Wrap one marker-major PLINK two-bit matrix
def packedGenotypes(B, N, mapped=False):
    B = np.asarray(B, dtype=np.uint8)
    if B.ndim != 2 or not B.flags.c_contiguous:
        B = np.ascontiguousarray(B)
    N = int(N)
    if B.shape[0] == 0 or N <= 0:
        raise ValueError("Packed genotype dimensions must be positive")
    if B.shape[1] != (N + 3) // 4:
        raise ValueError("Packed row width does not match the sample count")
    return {"data": B, "samples": N, "mapped": bool(mapped)}


### Validate and wrap one marker-major three-likelihood matrix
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
    if isPacked(G) or isLikelihood(G):
        return G["data"].shape[0], G["samples"]
    return G.shape


### Identify one memory-mapped storage wrapper
def isMemoryMapped(G):
    return (isPacked(G) or isLikelihood(G)) and G.get("mapped", False)


### Select bounded Q workspaces for large stored panels
def preferStreamedQ(G):
    return (isPacked(G) or isLikelihood(G)) and (
        isMemoryMapped(G) or G["samples"] >= defaults.SQP_STREAM_MIN_SAMPLES
    )


### Identify a lazy entry-masked CV view
def isFoldMasked(G):
    return (isPacked(G) or isLikelihood(G)) and "fold" in G


### Validate one optional entry-fold description
def _validateFold(G, label):
    if not isinstance(G, dict):
        return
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


### Validate decoded, packed, or likelihood storage
def validateStorage(G, likelihood=None, packed_only=False, label="Optimizer"):
    gl = bool(isLikelihood(G))
    pack = isPacked(G)
    if packed_only and not (gl or pack):
        raise ValueError(f"{label} requires packed genotype or likelihood storage")
    if likelihood is not None and gl != likelihood:
        kind = "likelihood" if likelihood else ("packed genotype" if packed_only else "genotype")
        raise ValueError(f"{label} requires {kind} storage")

    if gl:
        X, N = G.get("data"), G.get("samples")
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
    elif pack:
        X, N = G.get("data"), G.get("samples")
        if (
            not isinstance(X, np.ndarray)
            or X.dtype != np.uint8
            or X.ndim != 2
            or not X.flags.c_contiguous
            or not isinstance(N, (int, np.integer))
            or isinstance(N, (bool, np.bool_))
            or N < 1
            or X.shape[1] != (N + 3) // 4
        ):
            raise ValueError(f"{label} packed genotype storage does not match its sample count")
        M = X.shape[0]
    else:
        if (
            not isinstance(G, np.ndarray)
            or G.dtype != np.uint8
            or G.ndim != 2
            or not G.flags.c_contiguous
        ):
            raise ValueError(f"{label} called genotypes must be a contiguous uint8 matrix")
        M, N = G.shape
    M, N = int(M), int(N)
    if M < 1 or N < 1:
        raise ValueError(f"{label} input dimensions must be positive")
    if M > np.iinfo(np.int32).max or N > np.iinfo(np.int32).max:
        raise ValueError(f"{label} dimensions exceed the signed 32-bit kernel limit")
    _validateFold(G, label)
    return M, N, gl


### Validate one caller-owned optimizer state
def validateOptimizerState(
    G,
    P,
    Q,
    q_nrm,
    y,
    fixed=False,
    likelihood=False,
    packed_only=False,
    max_components=None,
    label="Optimizer",
):
    M, N, _ = validateStorage(G, likelihood, packed_only, label)
    for X, name in ((P, "P"), (Q, "Q")):
        if (
            not isinstance(X, np.ndarray)
            or X.dtype != np.float64
            or X.ndim != 2
            or not X.flags.c_contiguous
        ):
            raise ValueError(f"{label} {name} must be a contiguous float64 matrix")
    K = Q.shape[1]
    if K < 2 or P.shape != (M, K) or Q.shape != (N, K):
        raise ValueError(f"{label} P/Q dimensions do not match the genotype matrix")
    if max_components is not None and K > max_components:
        raise ValueError(f"{label} currently supports K=2..{max_components}")
    if not Q.flags.writeable or (not fixed and not P.flags.writeable):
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
        if (
            not isinstance(y, np.ndarray)
            or y.dtype != np.uint8
            or y.shape != (N,)
            or not y.flags.c_contiguous
            or K > np.iinfo(np.uint8).max
            or np.max(y) > K
        ):
            raise ValueError(
                f"{label} supervision must be contiguous uint8 labels from 0 through K"
            )
    return M, N, K


### Count entries that can change the objective, independently of EM denominators
def stoppingCount(G, q_nrm):
    if isLikelihood(G):
        return float(_shared.informativeLikelihoodCount(G["data"], *_mask(G)))
    return float(np.sum(q_nrm) / 2.0)


### Require one exact gain above floating-point scoring noise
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

    M, N = genotypeShape(G)
    q_nrm = np.empty(N)
    if isLikelihood(G) or (isPacked(G) and (isMemoryMapped(G) or lazy)):
        # Likelihood and mapped BED folds remain zero-copy inside native kernels
        X = foldView(G, f, n, s)
        if isLikelihood(G):
            _shared.countLikelihoodFold(G["data"], q_nrm, f, n, s)
        else:
            _shared.countPackedRowsFold(X["data"], q_nrm, N, f, n, s)
        return X, q_nrm
    if isPacked(G):
        B = G["data"].copy()
        _shared.maskFoldPacked(B, N, f, n, s)
        _shared.countPackedRows(B, q_nrm, N)
        return packedGenotypes(B, N), q_nrm
    X = G.copy()
    _shared.maskFold(X, f, n, s)
    _shared.countObserved(X, q_nrm)
    return X, q_nrm


### Construct one zero-copy fold view without counting entries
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


### Return packed fold parameters or the unmasked sentinel
def _mask(G):
    return (G["fold"], G["folds"], G["fold_seed"]) if isFoldMasked(G) else (-1, 1, 0)


### Dispatch one sample-owned EM map with bounded per-worker storage
def _tiledEM(G, P, P1, Q, T, s=None, w=None):
    if isLikelihood(G):
        return _em.tiledLikelihood(G["data"], P, P1, Q, T, s, w, *_mask(G))
    if isPacked(G):
        return _em.tiledPacked(G["data"], P, P1, Q, T, G["samples"], s, w, *_mask(G))
    return _em.tiledDecoded(G, P, P1, Q, T, s, w)


### Dispatch one full-data EM P update
def accelP(G, *a):
    if genotypeShape(G)[1] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, *a)
    if isLikelihood(G):
        return _em.accelLikelihood(G["data"], *a, *_mask(G))
    if not isPacked(G):
        return _em.accelP(G, *a)
    f, n, s = _mask(G)
    return _em.accelPacked(G["data"], *a, G["samples"], f, n, s)


### Dispatch one marker-mini-batch EM P update
def batchP(G, *a):
    if genotypeShape(G)[1] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, *a)
    if isLikelihood(G):
        return _em.batchLikelihood(G["data"], *a, *_mask(G))
    if not isPacked(G):
        return _em.batchP(G, *a)
    f, n, s = _mask(G)
    return _em.batchPacked(G["data"], *a, G["samples"], f, n, s)


### Dispatch one multiplicity-weighted marker-bootstrap EM update
def batchW(G, *a):
    if genotypeShape(G)[1] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, *a)
    if isLikelihood(G):
        return _em.batchLikelihoodW(G["data"], *a, *_mask(G))
    if not isPacked(G):
        return _em.batchW(G, *a)
    f, n, s = _mask(G)
    return _em.batchPackedW(G["data"], *a, G["samples"], f, n, s)


### Dispatch one full-data fixed-P Q scan
def stepQ(G, *a):
    if genotypeShape(G)[1] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, a[0], None, *a[1:])
    if isLikelihood(G):
        return _em.stepQLikelihood(G["data"], *a, *_mask(G))
    if not isPacked(G):
        return _em.stepQ(G, *a)
    f, n, s = _mask(G)
    return _em.stepQPacked(G["data"], *a, G["samples"], f, n, s)


### Dispatch one marker-mini-batch fixed-P Q scan
def stepBatchQ(G, *a):
    if genotypeShape(G)[1] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, a[0], None, *a[1:])
    if isLikelihood(G):
        return _em.stepBatchQLikelihood(G["data"], *a, *_mask(G))
    if not isPacked(G):
        return _em.stepBatchQ(G, *a)
    f, n, s = _mask(G)
    return _em.stepBatchQPacked(G["data"], *a, G["samples"], f, n, s)


### Dispatch one multiplicity-weighted fixed-P bootstrap Q scan
def stepBatchW(G, *a):
    if genotypeShape(G)[1] >= defaults.EM_TILED_MIN_SAMPLES:
        return _tiledEM(G, a[0], None, *a[1:])
    if isLikelihood(G):
        return _em.stepBatchQLikelihoodW(G["data"], *a, *_mask(G))
    if not isPacked(G):
        return _em.stepBatchQW(G, *a)
    f, n, s = _mask(G)
    return _em.stepBatchQPackedW(G["data"], *a, G["samples"], f, n, s)


### Estimate marker frequencies with one configurable empty-marker value
def estimateFreq(G, f, empty=0.5):
    if (isPacked(G) or isLikelihood(G)) and not isFoldMasked(G) and "freq" in G:
        np.copyto(f, G["freq"])
        if empty != -1.0:
            np.copyto(f, empty, where=f == -1.0)
        return
    if isLikelihood(G):
        x, n, s = _mask(G)
        return _shared.estimateLikelihoodFreq(G["data"], f, x, n, s, empty)
    if not isPacked(G):
        return _shared.estimateFreq(G, f, empty)
    x, n, s = _mask(G)
    return _shared.estimateFreqPacked(G["data"], f, G["samples"], x, n, s, empty)


### Initialize supervised P from fixed labels
def initP(G, P, y):
    if isLikelihood(G):
        return _shared.initLikelihoodP(G["data"], P, y)
    if isPacked(G):
        return _shared.initPPacked(G["data"], P, y, G["samples"])
    return _shared.initP(G, P, y)


### Score distinct bootstrap markers with their multiplicities
def loglikeWeighted(G, P, Q, markers, weights):
    gl = isLikelihood(G)
    B = None if gl else G["data"] if isPacked(G) else G
    return _shared.loglikeWeighted(
        B, G["data"] if gl else None, P, Q, markers, weights, isPacked(G), *_mask(G)
    )


### Evaluate the full-data binomial likelihood
def loglike(G, P, Q):
    if isLikelihood(G):
        return _shared.loglikeLikelihood(G["data"], P, Q, *_mask(G))
    if not isPacked(G):
        return _shared.loglike(G, P, Q)
    f, n, s = _mask(G)
    return _shared.loglikePacked(G["data"], P, Q, G["samples"], False, f, n, s)


### Evaluate likelihood while skipping missing genotypes
def loglikeMissing(G, P, Q):
    if isLikelihood(G):
        return _shared.loglikeLikelihood(G["data"], P, Q, *_mask(G))
    if not isPacked(G):
        return _shared.loglike(G, P, Q, True)
    f, n, s = _mask(G)
    return _shared.loglikePacked(G["data"], P, Q, G["samples"], True, f, n, s)


### Return held-out CV deviance and observation count
def devianceFold(G, P, Q, f, n, s):
    r = np.empty(2)
    if isLikelihood(G):
        _shared.likelihoodFold(G["data"], P, Q, r, f, n, s)
    elif isPacked(G):
        _shared.devianceFoldPacked(G["data"], P, Q, r, G["samples"], f, n, s)
    else:
        _shared.devianceFold(G, P, Q, r, f, n, s)
    return r[0], int(r[1])


# Re-export layout-independent native helpers
accelQ = _em.accelQ
blend = _shared.blend
extrapolateP = _em.extrapolateP
extrapolateQ = _em.extrapolateQ
jumpB = _em.jumpB
jumpW = _em.jumpW
extrapolateW = _em.extrapolateW
acceptRows = _em.acceptRows
jumpP = _em.jumpP
jumpQ = _em.jumpQ
initQ = _shared.initQ
superQ = _shared.superQ
zalCorrectP = _shared.zalCorrectP
zalCorrectQ = _shared.zalCorrectQ
zalProducts = _shared.zalProducts
