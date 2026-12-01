"""Safeguarded ancestry optimization and bootstrap refits."""

__author__ = "Jonas Meisner"

import sys
from contextlib import nullcontext
from functools import partial
from time import perf_counter as time

import numpy as np

from fastmixture2 import defaults, kernels, plink, shared, sqp
from fastmixture2.kernels import genotypeShape, isLikelihood, scoreImproves


### Show transient status only on interactive terminals
def printPending(name):
    if sys.stdout.isatty():
        print(name, end="", flush=True)


### Print elapsed time at the shared tab stop
def printTiming(name, sec, replace=False):
    col = len(name.expandtabs(8))
    tabs = "\t" * max(1, 6 - col // 8)
    lead = "\r" if replace and sys.stdout.isatty() else ""
    print(f"{lead}{name}{tabs}({sec:.1f}s)", flush=True)


### Print optimizer progress
def printProgress(it, L, sec):
    printTiming(f"({it})\tLog-like: {L:.6f}", sec)


### Append a runtime detail to the log
def logInfo(run, val):
    out = run.get("log")
    if out is not None:
        out(val)


### Report the shared optimizer and precision policy
def startRun(run, L, fixed, mixed=False, cuda=False):
    mode = "Q" if fixed else "Q and P"
    stat = (
        "adaptive float32 SQP statistics with float64 refinement"
        if mixed
        else "float64 SQP statistics"
    )
    logInfo(run, f"Optimizer: bounded SQP/ZAL | {mode} | EM/QN rescue")
    logInfo(run, f"Initial log-likelihood: {L:.17g}")
    logInfo(run, f"Precision: {stat} | float64 EM/QN and likelihood checks")
    if not run.get("quiet", False):
        print(f"Initial log-likelihood: {L:.6f}")
        print()
        print(f"Estimating {mode} using bounded SQP/ZAL on {'CUDA' if cuda else 'CPU'}.")


### Report optimizer termination
def printStatus(status):
    if status == "converged":
        print("Converged.")
    elif status == "iteration limit":
        print("Iteration limit reached.")
    elif status == "subset handoff":
        print("Continuing with all markers.")
    elif status == "numerical failure":
        print("Numerical failure. Returning the best accepted estimate.")
    else:
        print("Optimization stalled. Returning the best accepted estimate.")


### Log and return the optimizer result
def finishRun(run, L, n, conv, status, sec):
    logInfo(run, f"Optimizer elapsed: {sec:.1f} s")
    if not run.get("quiet", False):
        printStatus(status)
        print(f"Final log-likelihood: {L:.6f}")
    return {
        "like": L,
        "iter": n,
        "conv": bool(conv and status == "converged"),
        "status": status,
        "elapsed": sec,
    }


### Form one EM or fixed-P Q update on all or weighted markers
def _emMap(G, P, P_out, Q, Q_out, T, y=None, u=None, w=None, em=None):
    kw = {} if em is None else {"em": em}
    if u is not None:
        if P_out is None:
            kernels.stepBatchW(G, P, Q, T, u, w, **kw)
        else:
            kernels.batchW(G, P, P_out, Q, T, u, w, **kw)
    elif P_out is None:
        kernels.stepQ(G, P, Q, T, **kw)
    else:
        kernels.accelP(G, P, P_out, Q, T, **kw)
    kernels.accelQ(Q, Q_out, T)
    if y is not None:
        kernels.superQ(Q_out, y)


### Form two simultaneous EM maps or fixed-P Q updates
def _emMaps(G, P0, Q0, T, P1, P2, Q1, Q2, y=None):
    # Preserve supervision between the two EM maps
    em = {}
    _emMap(G, P0, P1, Q0, Q1, T, y, em=em)
    _emMap(G, P0 if P1 is None else P1, None if P1 is None else P2, Q1, Q2, T, y, em=em)


### Apply separate scalar QN extrapolations after two EM maps
def quasi(G, P0, Q0, T, P1, P2, Q1, Q2, y=None):
    _emMaps(G, P0, Q0, T, P1, P2, Q1, Q2, y)
    if P1 is not None:
        kernels.jumpP(P0, P1, P2)
    kernels.jumpQ(Q0, Q1, Q2)
    if y is not None:
        kernels.superQ(Q0, y)


### Draw marker multiplicities within chromosome segments
def bootWeights(M, h, rng, chrom=None, out=None):
    if M <= 0 or not 1 <= h <= M:
        raise ValueError("Bootstrap block length must be within 1..M")
    if out is None:
        out = np.zeros(M, dtype=np.uint32)
    elif out.shape != (M,) or out.dtype != np.uint32:
        raise ValueError("Bootstrap weight workspace must be uint32 with length M")
    else:
        out.fill(0)

    seg = ((0, M),) if chrom is None else tuple(chrom)
    end = 0
    for a, z in seg:
        if a != end or not a < z <= M:
            raise ValueError("Bootstrap chromosome segments do not cover 0..M")
        end = z
    if end != M:
        raise ValueError("Bootstrap chromosome segments do not cover 0..M")

    if h == 1:
        cap = 1_000_000
        for a, z in seg:
            n = z - a
            for b in range(0, n, cap):
                e = min(b + cap, n)
                j = rng.integers(0, n, size=e - b, dtype=np.int64)
                if 8 * (e - b) >= n and n <= 4_000_000:
                    c = np.bincount(j)
                    out[a : a + len(c)] += c.astype(np.uint32)
                else:
                    np.add.at(out[a:z], j, np.uint32(1))
        u = np.flatnonzero(out).astype(np.uint32)
        return u, out[u]

    # Accumulate interval differences in the weight buffer
    sub = np.uint32(0xFFFFFFFF)
    cap = 1_000_000
    for a, z in seg:
        span = z - a
        w = min(h, span)
        hi = span - w + 1
        n = (span + w - 1) // w
        for b in range(0, n, cap):
            e = min(b + cap, n)
            x = a + np.arange(b, e, dtype=np.int64) * w
            d = np.minimum(w, z - x)
            j0 = rng.integers(0, hi, size=e - b, dtype=np.int64)
            if 8 * (e - b) >= span and span <= 4_000_000:
                c = np.bincount(j0)
                out[a : a + len(c)] += c.astype(np.uint32)
                x0 = j0 + d
                x0 = x0[x0 < M - a]
                if x0.size:
                    c = np.bincount(x0)
                    out[a : a + len(c)] -= c.astype(np.uint32)
            else:
                j = a + j0
                np.add.at(out, j, np.uint32(1))
                x = j + d
                x = x[x < M]
                np.add.at(out, x, sub)
    np.cumsum(out, dtype=np.uint32, out=out)
    u = np.flatnonzero(out).astype(np.uint32)
    return u, out[u]


### Accept an improved weighted bootstrap candidate into P and Q
def _acceptBootstrap(P, Q, P1, P2, Q1, Q2, u, S, first, fixed, L1):
    if not fixed:
        kernels.acceptRows(P, P1 if first else P2, u)
    np.copyto(Q, Q1 if first else Q2)
    S["status"] = "accepted"
    return L1


### Safeguard bootstrap refits with the weighted likelihood
def _bootstrapEmStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, L, S, fixed=False):
    sqp_ok = bool(S.pop("_sqp_ok", False))
    S["status"] = "stalled optimization"
    if T is None:
        T = S.get("T")
        if T is None:
            T = np.zeros_like(Q)
            S["T"] = T
    em = S.setdefault("em", {})
    _emMap(G, P, None if fixed else P1, Q, Q1, T, y, u, w, em=em)
    L1 = kernels.loglikeWeighted(G, P if fixed else P1, Q1, u, w)
    if not np.isfinite(L1):
        S["status"] = "numerical failure"
        return L
    _emMap(G, P if fixed else P1, None if fixed else P2, Q1, Q2, T, y, u, w, em=em)
    L2 = kernels.loglikeWeighted(G, P if fixed else P2, Q2, u, w)

    # Keep the first EM map if the second is worse or non-finite
    first = True
    if np.isfinite(L2) and L2 >= L1:
        if not fixed:
            kernels.extrapolateW(P, P1, P2, u, w)
        kernels.extrapolateQ(Q, Q1, Q2)
        if y is not None:
            kernels.superQ(Q1, y)
        L3 = kernels.loglikeWeighted(G, P if fixed else P1, Q1, u, w)
        first = scoreImproves(L3, max(L, L2))
        L1 = L3 if first else L2
    if scoreImproves(L1, L):
        return _acceptBootstrap(P, Q, P1, P2, Q1, Q2, u, S, first, fixed, L1)
    if sqp_ok and np.isfinite(L1):
        S["status"] = "fixed_point"
    return L


### Safeguard weighted SQP/ZAL with base maps and an EM rescue
def _bootstrapStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, S, Z, L, fixed=False):
    sqpMap(G, P, Q, P1, Q1, S, y, u, w)
    L1 = kernels.loglikeWeighted(G, P if fixed else P1, Q1, u, w)
    first = True
    if np.isfinite(L1) and L1 >= L:
        sqpMap(G, P if fixed else P1, Q1, P2, Q2, S, y, u, w)
        L2 = kernels.loglikeWeighted(G, P if fixed else P2, Q2, u, w)
        if np.isfinite(L2) and L2 >= L1:
            E = P[:0] if fixed else P
            ok = _zalExtrapolate(E, Q, E if fixed else P1, E if fixed else P2, Q1, Q2, Z, y, Z["w"])
            L3 = kernels.loglikeWeighted(G, P if fixed else P1, Q1, u, w) if ok else -np.inf
            first = scoreImproves(L3, max(L, L2))
            L1 = L3 if first else L2
            if not first:
                zalRestart(Z)
        else:
            zalRestart(Z)
        if scoreImproves(L1, L):
            return _acceptBootstrap(P, Q, P1, P2, Q1, Q2, u, S, first, fixed, L1)
    S["_sqp_ok"] = bool(np.isfinite(L1) and not scoreImproves(L, L1))
    zalRestart(Z)
    try:
        return _bootstrapEmStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, L, S, fixed)
    finally:
        S.pop("_sqp_ok", None)


### Validate the refit budget and optional mean likelihood tolerance
def _bootSettings(run):
    n = run.get("boot_iter", defaults.BOOT_ITERATIONS)
    tol = run.get("boot_tole")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("Bootstrap refit iterations must be positive")
    if tol is not None and (isinstance(tol, (bool, np.bool_)) or not np.isfinite(tol) or tol < 0.0):
        raise ValueError("Bootstrap likelihood tolerance must be finite and non-negative")
    return n, tol


### Build an O(U) weighted informative-entry counter once before bootstrap replicates
def _bootCounter(G):
    counts = kernels.informativeCounts(G)

    # Sum precomputed per-marker observation counts weighted by replicate multiplicity
    def count(u, w):
        return float(np.dot(w.astype(np.float64), counts[u]))

    return count


### Validate moving-block bootstrap inputs and configuration
def _validateBoot(G, P, Q, y, run, label="Optimizer"):
    _bootSettings(run)
    fixed = run.get("fixed", False)
    kernels.validateOptimizerState(
        G, P, Q, None, y, fixed=fixed, likelihood=isLikelihood(G), label=label, write=False
    )
    if kernels.isFoldMasked(G):
        raise ValueError("Bootstrap and CV cannot be combined")
    if run["boot"] < 2:
        raise ValueError("Bootstrap uncertainty requires at least two replicates")
    return fixed


### Estimate Q standard errors from moving-block refits
def bootRun(G, P0, Q0, y, rng, run):
    if run.get("gpu", False):
        from fastmixture2 import gpu

        return gpu.bootRun(G, P0, Q0, y, rng, run)
    fixed = _validateBoot(G, P0, Q0, y, run)
    M = genotypeShape(G)[0]
    if fixed:
        P = P0
        P1 = P2 = None
    else:
        P, P1, P2 = np.empty_like(P0), np.empty_like(P0), np.empty_like(P0)
    Q, Q1, Q2 = np.empty_like(Q0), np.empty_like(Q0), np.empty_like(Q0)
    T = None
    avg, var = np.zeros_like(Q0), np.zeros_like(Q0)
    E = P0[:0] if fixed else P0
    S = sqpState(
        E, Q0, fixed=fixed, mapped=kernels.isMemoryMapped(G), stats=False, markers=P0.shape[0]
    )
    S["split"] = P0.shape[0] > defaults.INITIALIZATION_MARKERS
    Z = zalState(E, Q0)
    Z["w"] = None if fixed else np.empty(M, dtype=np.uint32)

    # Restore the full-data estimate before each weighted refit
    def reset(u, w):
        np.copyto(Q, Q0)
        if y is not None:
            kernels.superQ(Q, y)
        if not fixed:
            kernels.acceptRows(P, P0, u)
        zalRestart(Z)
        S["status"] = "accepted"
        return kernels.loglikeWeighted(G, P, Q, u, w)

    # Apply one safeguarded CPU refit
    def step(L, u, w):
        return _bootstrapStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, S, Z, L, fixed)

    run = dict(run)
    if run.get("boot_tole") is not None:
        run["boot_count"] = _bootCounter(G)
    run["boot_status"] = lambda: S.get("status", "accepted")
    with kernels.serialBlas(S["blas"][0]):
        return bootLoop(M, (Q, Q1, Q2, avg, var), rng, run, reset, step, w0=Z["w"])


### Refit sampled blocks and accumulate Q variance
def bootLoop(M, S, rng, run, reset, step, lib=np, backend="CPU", *, w0=None):
    Q, Q1, Q2, avg, var = S
    B, h = run["boot"], run["block"]
    n_it, tol = _bootSettings(run)

    if w0 is None:
        w0 = np.empty(M, dtype=np.uint32)
    chrom = run.get("chrom")
    counts = {}
    tty = sys.stdout.isatty()

    print(f"\nBootstrap uncertainty using {B} replicates.", flush=True)
    print(f"Block length: {h} SNPs | Refit iteration limit: {n_it} | Backend: {backend}.")
    if tol is not None:
        print(f"Refit likelihood tolerance: {tol:g} per informative entry.")
    if tty:
        print(f"Bootstrap replicates: 0/{B}", end="", flush=True)
    ts = time()
    for r in range(1, B + 1):
        u, w = bootWeights(M, h, rng, chrom, w0)
        L = reset(u, w)
        if not np.isfinite(L):
            raise ValueError("Bootstrap initial weighted likelihood must be finite")
        d = tol * run["boot_count"](u, w) if tol is not None else None
        status = "short refit" if tol is None else "iteration limit"
        for i in range(1, n_it + 1):
            L1 = step(L, u, w)
            if tty:
                print(
                    f"\rBootstrap replicate: {r}/{B} | Refit: {i}/{n_it} | Log-like: {L1:.6f}",
                    end="",
                    flush=True,
                )
            term = run["boot_status"]() if "boot_status" in run else "accepted"
            if term in ("numerical failure", "stalled optimization"):
                status = term
                break
            if d is not None and L1 - L <= d:
                status = "converged"
                break
            if term == "fixed_point":
                status = "short refit"
                break
            if L1 == L:
                status = "stalled optimization"
                break
            L = L1
        counts[status] = counts.get(status, 0) + 1

        # Update Q variance without retaining replicates
        lib.subtract(Q, avg, out=Q1)
        lib.multiply(Q1, 1.0 / r, out=Q2)
        lib.add(avg, Q2, out=avg)
        lib.subtract(Q, avg, out=Q2)
        lib.multiply(Q1, Q2, out=Q1)
        lib.add(var, Q1, out=var)
        if tty:
            print(f"\rBootstrap replicates: {r}/{B}" + " " * 64, end="", flush=True)

    var *= 1.0 / (B - 1)
    lib.maximum(var, 0.0, out=var)
    lib.sqrt(var, out=var)
    if lib is not np:
        var = lib.asnumpy(var)
    sec = time() - ts
    printTiming("Bootstrap complete.", sec, replace=True)
    layout = (
        "one ordered marker stream"
        if chrom is None
        else f"{len(chrom)} chromosome{'s' if len(chrom) != 1 else ''}"
    )
    logInfo(
        run,
        f"Bootstrap uncertainty: {sec:.1f} s | {B} replicates | blocks of {h} SNPs | "
        f"{layout} | up to {n_it} SQP/ZAL refit iterations | {backend}",
    )
    term = ", ".join(f"{k.capitalize()}={v}" for k, v in counts.items())
    print(f"Bootstrap refit status: {term}.")
    logInfo(run, f"Bootstrap refit status: {term}")
    return var


### Allocate bounded float32 ZAL history
def zalState(P, Q, depth=defaults.ZAL_DEPTH, lib=np):
    if not 1 <= depth <= 3:
        raise ValueError("ZAL history depth must be within 1..3")
    return {
        "d": depth,
        "n": 0,
        "i": 0,
        "up": lib.empty((depth, *P.shape), dtype=lib.float32),
        "vp": lib.empty((depth, *P.shape), dtype=lib.float32),
        "uq": lib.empty((depth, *Q.shape), dtype=lib.float32),
        "vq": lib.empty((depth, *Q.shape), dtype=lib.float32),
    }


### Discard the accumulated ZAL secants
def zalRestart(S):
    S["n"] = 0
    S["i"] = 0


### Accumulate the bounded ZAL Gram system
def _zalProducts(UP, VP, UQ, VQ, j, w=None):
    n = UP.shape[0]
    A = np.empty((n, n))
    b = np.empty(n)
    if not kernels.zalProducts(UP, VP, UQ, VQ, A, b, j, w):
        raise ValueError("ZAL products require history depth <= 3")
    return A, b


### Apply one bounded multisecant correction
def _zalCorrect(X, V, a, nrm=False, w=None):
    x = X.reshape(-1)
    if x.size == 0:
        return
    V = V.reshape(V.shape[0], -1)
    a = np.asarray(a, dtype=V.dtype)
    if nrm:
        kernels.zalCorrectQ(V, X, a)
    else:
        kernels.zalCorrectP(V, a, x, w)


### Solve the small regularized ZAL system
def _zalSolve(A, b):
    n = b.size
    z = max(float(np.trace(A)) / n, np.finfo(float).tiny)
    A.flat[:: n + 1] += defaults.ZAL_RIDGE * abs(z)
    try:
        a = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(a)) or np.max(np.abs(a)) > defaults.ZAL_MAX_COEFFICIENT:
        return None
    return np.asarray(a, dtype=np.float32)


### Form one out-of-place ZAL proposal
def _zalExtrapolate(P, Q, P1, P2, Q1, Q2, S, y=None, w=None):
    # Store the newest secants in the history ring
    i = S["i"]
    if P.size:
        kernels.zalInsert(P, P1, P2, S["up"][i], S["vp"][i], w)
    kernels.zalInsert(Q, Q1, Q2, S["uq"][i], S["vq"][i])
    S["i"] = (i + 1) % S["d"]
    S["n"] = min(S["n"] + 1, S["d"])

    n = S["n"]
    UP = S["up"][:n].reshape(n, -1)
    VP = S["vp"][:n].reshape(n, -1)
    UQ = S["uq"][:n].reshape(n, -1)
    VQ = S["vq"][:n].reshape(n, -1)
    A, b = _zalProducts(UP, VP, UQ, VQ, i, w)

    a = _zalSolve(A, b)
    if a is None:
        zalRestart(S)
        return False

    _zalCorrect(P1, S["vp"][:n], a, w=w)
    _zalCorrect(Q1, S["vq"][:n], a, nrm=True)
    if y is not None:
        kernels.superQ(Q1, y)
    return True


### Construct the symmetric simplex reflector without an SVD
def simplexBasis(K):
    v = np.ones(K)
    v[0] += np.sqrt(K)
    B = np.outer(v, v)
    B *= -2.0 / np.dot(v, v)
    B.flat[:: K + 1] += 1.0
    return B


### Allocate bounded SQP workspaces
def sqpState(
    P,
    Q,
    m_chunk=defaults.SQP_MARKER_CHUNK,
    n_chunk=None,
    fixed=False,
    score=False,
    mapped=False,
    stats=True,
    markers=0,
):
    K = defaults.validateK(Q.shape[1])
    m_chunk = defaults.sqpMarkerChunk(P.shape[0], K, m_chunk)
    n_chunk = defaults.sqpSampleChunk(Q.shape[0], K, n_chunk, mapped=mapped)

    # Omit P curvature buffers in projection mode and dead scratch in optimizer runs
    S = {
        "m": m_chunk,
        "n": n_chunk,
        "blas": sqp.blasWorkspace(
            K,
            max(m_chunk, markers),
            n_chunk,
            fixed,
            defaults.SQP_MARKER_WORKSPACE_BYTES,
            score=score,
        ),
        "B": simplexBasis(K),
        "hp": None if fixed or not stats else np.empty((m_chunk, K, K)),
        "gp": None if fixed or not stats else np.empty((m_chunk, K)),
        "hq": None if not stats else np.empty((n_chunk, K, K)),
        "gq": None if not stats else np.empty((n_chunk, K)),
        "cache": {},
    }
    if score:
        # Cached Q is consumed before P statistics are reused
        h = S["hp"]
        S["q"] = (
            h.reshape(-1)[: Q.size].reshape(Q.shape)
            if h is not None and h.size >= Q.size
            else np.empty_like(Q)
        )
    return S


### Resolve native SQP storage arguments shared across Q, P, and paired updates
def _sqpArgs(G, S, K):
    gl = isLikelihood(G)
    f, n, s = kernels._mask(G)
    B = kernels.nativeData(G)
    kw = {
        "fold": f,
        "folds": n,
        "seed": s,
        "radius": defaults.LIKELIHOOD_TRUST_RADIUS,
        "limit": (
            defaults.SQP_MARKER_WORKSPACE_BYTES
            if K >= 64
            else min(
                defaults.SQP_MARKER_WORKSPACE_BYTES,
                S["blas"][1].nbytes + defaults.SQP_BLAS_WORKSPACE_BYTES,
            )
            if S["blas"][1].nbytes >= defaults.SQP_BLAS_WORKSPACE_BYTES // 2
            else defaults.SQP_BLAS_WORKSPACE_BYTES
        ),
        "mixed": S.get("mixed", False),
    }
    return gl, B, None if gl else B, B if gl else None, kernels.packedRows(G), kw


### Copy a precomputed Q map when the scored inputs still match
def _reuseScoredQ(G, P, Q, Q_out, S, mask, allow=True):
    src = S.pop("src", None)
    if allow and src is not None and src[0] is G and src[1] is P and src[2] is Q and src[3] == mask:
        np.copyto(Q_out, S["q"])
        return True
    return False


### Return the active unlabeled sample span and optional compact index list
def _freeSamples(y, N, allow_idx=False):
    if y is None:
        return 0, N, None
    if y.ndim == 2:
        return 0, N - y.shape[0], None
    free = np.flatnonzero(y == 0)
    if free.size == 0:
        return 0, 0, None
    start, stop = int(free[0]), int(free[-1]) + 1
    if allow_idx and free.size * 4 < 3 * (stop - start):
        return start, stop, np.ascontiguousarray(free, dtype=np.int32)
    return start, stop, None


### Prepare or reuse fixed-P float32/float64 marker caches across Q shards
def _prepareMarkerCache(P, S, K, mixed, cache_p):
    if not cache_p:
        return None, None, None
    if mixed:
        if S.get("fixed_p") and S.get("p32_src") is P:
            p32, pprod32 = S["p32"]
        else:
            p32, pprod32 = sqp.prepareCache32(
                P, defaults.SQP_MARKER_WORKSPACE_BYTES, outer=True, out=S.get("p32")
            )
            if p32 is not None:
                S["p32"] = p32, pprod32
                S["p32_src"] = P if S.get("fixed_p") else None
        return p32, pprod32, None
    if K >= 16:
        if S.get("fixed_p") and S.get("p64_src") is P:
            pprod64 = S["pprod64"]
        else:
            pprod64 = sqp.prepareProd64(
                P, defaults.SQP_MARKER_WORKSPACE_BYTES, out=S.get("pprod64")
            )
            if pprod64 is not None:
                S["pprod64"] = pprod64
                S["p64_src"] = P if S.get("fixed_p") else None
        return None, None, pprod64
    return None, None, None


### Update Q in sequential marker slabs using shared accumulators
def _updateSlabQ(
    g,
    L,
    P,
    Q,
    Q_out,
    pair,
    S,
    gl,
    N,
    rows,
    kw,
    release=False,
    n0=0,
    owner=None,
    score=False,
    p32=None,
    pprod32=None,
    pprod64=None,
    q_idx=None,
):
    return sqp.updateSlabQ(
        g,
        L,
        P,
        Q,
        Q_out,
        pair[0],
        pair[1],
        S["B"],
        S["blas"][1],
        gl,
        N,
        rows=rows,
        release=release,
        n0=n0,
        owner=owner,
        cache=S.get("cache"),
        score=score,
        p32=p32,
        pprod32=pprod32,
        pprod64=pprod64,
        q_idx=q_idx,
        **{**kw, "limit": defaults.SQP_MARKER_WORKSPACE_BYTES},
    )


### Use sequential marker slabs for mapped inputs or large in-memory called panels
def _preferSlab(G, Q, gl):
    if G.get("mapped", False):
        return True
    return not gl and Q.shape[0] >= 4096 and plink.layout(G["data"])[2] >= 64 << 20


### Compute the memory-aware byte budget for sequential slab Q accumulators
def _pairBudget(G, P, Q, fixed=False, credit=0):
    data = G["data"]
    over_ram = G.get("mapped", False) and plink.mappedExceedsRam(data, np=np)
    work = (
        (4 + defaults.ZAL_DEPTH) * Q.nbytes
        + (0 if fixed else (3 + defaults.ZAL_DEPTH) * P.nbytes)
        + defaults.SQP_MARKER_WORKSPACE_BYTES
    )
    avail = plink.availableHostRamBytes()
    if avail is not None and credit > 0:
        avail += credit
    return defaults.sqpPairWorkspaceBytes(
        plink._hostRamBytes(), plink.layout(data)[2], work, over_ram, avail_ram=avail
    )


### Resolve a phase-stable pair-statistics budget without mid-run resizing
def _statePairLimit(S, G, P, Q, fixed=False):
    if "pair_limit" in S:
        lim = S["pair_limit"]
        base = defaults.SQP_PAIR_WORKSPACE_BYTES
        return min(lim, base) if base < (1 << 30) else lim
    pair = S.get("pair")
    credit = pair[0].nbytes + pair[1].nbytes if isinstance(pair, tuple) else 0
    return _pairBudget(G, P, Q, fixed, credit=credit)


### Allocate or reuse sequential slab Q accumulators within the pair budget
def _slabAccumulators(S, stop, K, limit=None):
    kp = K * (K + 1) // 2
    if stop <= 0:
        return None
    row = max(1, 8 * (kp + K))
    base = defaults.SQP_PAIR_WORKSPACE_BYTES
    budget = base if limit is None else limit
    batch = min(stop, budget // row)
    if batch < 1:
        return None
    pair = S.get("pair", False)
    if pair is False or (pair is not None and pair[0].shape != (batch, kp)):
        S["pair"] = None
        pair = None
        try:
            pair = np.empty((batch, kp)), np.empty((batch, K))
        except MemoryError:
            fallback = min(stop, base // row)
            if 1 <= fallback < batch:
                try:
                    pair = np.empty((fallback, kp)), np.empty((fallback, K))
                except MemoryError:
                    pair = None
                else:
                    S["pair_limit"] = min(S.get("pair_limit", budget), fallback * row)
            else:
                pair = None
        S["pair"] = pair
    return pair


### Apply bounded SQP updates in Q/P order
def sqpMap(G, P, Q, P_out, Q_out, S, y=None, markers=None, weights=None, score=False):
    gl, B, g, L, rows, kw = _sqpArgs(G, S, Q.shape[1])
    if score and (gl or y is not None or markers is not None or weights is not None):
        raise ValueError("Scored Q updates require unweighted genotypes and unlabeled samples")
    T = S["blas"]
    with kernels.serialBlas(T[0]):
        N, K = Q.shape
        allow_idx = not gl and not score and kw["fold"] < 0 and markers is None and weights is None
        q_start, q_stop, q_idx = _freeSamples(y, N, allow_idx=allow_idx)
        n_free = q_stop - q_start if q_idx is None else q_idx.shape[0]

        # Update Q in sample shards before updating P in marker shards
        mask = (kw["fold"], kw["folds"], kw["seed"])
        reuse = _reuseScoredQ(
            G, P, Q, Q_out, S, mask, not score and y is None and markers is None and weights is None
        )
        ll = 0.0
        if not reuse and n_free == 0:
            np.copyto(Q_out, Q)
            reuse = True
        c = S["n"]
        split = S.get("split", True)
        over_ram = G.get("mapped", False) and plink.mappedExceedsRam(G["data"], np=np)
        pair = None
        if (
            not reuse
            and S.get("slab_q", False)
            and markers is None
            and weights is None
            and (
                (G.get("mapped", False) and (n_free > c or over_ram))
                or (not G.get("mapped", False) and _preferSlab(G, Q, gl))
            )
        ):
            pair = _slabAccumulators(
                S, n_free, K, _statePairLimit(S, G, P, Q, S.get("fixed_p", False))
            )
        slab_q = pair is not None and (not score or pair[0].shape[0] == n_free)
        if slab_q:
            release = over_ram
            batch = pair[0].shape[0]
            p32, pprod32, pprod64 = _prepareMarkerCache(
                P, S, K, kw["mixed"], bool(S.get("fixed_p"))
            )
            q_src = np.ascontiguousarray(Q[q_idx]) if q_idx is not None else Q
            q_dst = np.empty_like(q_src) if q_idx is not None else Q_out
            lo, hi = (0, n_free) if q_idx is not None else (q_start, q_stop)
            nb = max(1, (hi - lo + batch - 1) // batch)
            base, rem = divmod(hi - lo, nb)
            with plink.mappedStream(G["data"], np) if G.get("mapped", False) else nullcontext():
                b = lo
                for bi in range(nb):
                    m = base + (1 if bi < rem else 0)
                    e = b + m
                    z = _updateSlabQ(
                        g,
                        L,
                        P,
                        q_src[b:e],
                        q_dst[b:e],
                        (pair[0][:m], pair[1][:m]),
                        S,
                        gl,
                        N,
                        rows,
                        kw,
                        release=release,
                        n0=0 if q_idx is not None else b,
                        owner=G["data"],
                        score=score,
                        p32=p32,
                        pprod32=pprod32,
                        pprod64=pprod64,
                        q_idx=None if q_idx is None else q_idx[b:e],
                    )
                    if score:
                        ll += z
                    b = e
            if q_idx is not None:
                Q_out[q_idx] = q_dst
        elif not reuse:
            hint = q_idx is None and n_free > c
            mapped = (
                G.get("mapped", False)
                and markers is None
                and weights is None
                and plink.isReadonlyMapped(G["data"], np)
            )
            ahead = (
                defaults.CPU_READAHEAD_BYTES
                if q_idx is None
                and mapped
                and (split or (gl and B.nbytes >= 1 << 30))
                and sqp.PREFETCH
                else 0
            )
            touch = hint and not gl and mapped and not ahead
            cache_p = markers is None and (
                n_free > c or (n_free > 64 and (S.get("fixed_p") or P.shape[0] > 64))
            )
            p32, pprod32, pprod64 = _prepareMarkerCache(P, S, K, kw["mixed"], cache_p)
            q_src = np.ascontiguousarray(Q[q_idx]) if q_idx is not None else Q
            q_dst = np.empty_like(q_src) if q_idx is not None else Q_out
            lo, hi = (0, n_free) if q_idx is not None else (q_start, q_stop)
            if hint:
                plink.mappedAdvice(G["data"], np, "MADV_RANDOM")
            try:
                for b in range(lo, hi, c):
                    e = min(b + c, hi)
                    if q_idx is None and y is not None and y.ndim == 1:
                        # Trim fixed rows at shard boundaries
                        u = y[b:e]
                        if np.all(u):
                            continue
                        if u[0] or u[-1]:
                            v = u == 0
                            b, e = b + v.argmax(), e - v[::-1].argmax()
                    q = e - b
                    if touch:
                        shared.prefaultPacked(g, b, e, rows=rows)
                    z = sqp.updateBlas(
                        g,
                        L,
                        P,
                        q_src[b:e],
                        q_dst[b:e],
                        None if S["hq"] is None else S["hq"][:q],
                        None if S["gq"] is None else S["gq"][:q],
                        S["B"],
                        T[1],
                        True,
                        gl,
                        N,
                        n0=0 if q_idx is not None else b,
                        markers=markers,
                        weights=weights,
                        score=score,
                        rows=rows,
                        split=split,
                        ahead=ahead,
                        p32=p32,
                        pprod32=pprod32,
                        pprod64=pprod64,
                        cache=S.get("cache"),
                        q_idx=None if q_idx is None else q_idx[b:e],
                        **kw,
                    )
                    if score:
                        ll += z
            finally:
                if hint:
                    plink.mappedAdvice(G["data"], np, "MADV_NORMAL")
            if q_idx is not None:
                Q_out[q_idx] = q_dst
        if y is not None:
            kernels.superQ(Q_out, y)
        if P_out is not None:
            _sqpPMarkers(G, P, Q_out, P_out, S, markers, weights)
    return ll if score else None


### Update P in marker shards inside an active serial-BLAS scope
def _sqpPMarkers(G, P, Q, P_out, S, markers=None, weights=None, stream=True):
    S.pop("src", None)
    gl, _, g, L, rows, kw = _sqpArgs(G, S, Q.shape[1])
    N = Q.shape[0]
    work = S["blas"][1]
    c = S["m"]
    mapped = kernels.isMemoryMapped(G)
    release = mapped and plink.mappedExceedsRam(G["data"], np=np)
    if release:
        c = min(c, plink.mappedSlabRows(G["data"], max_rows=c))
    if markers is not None:
        if weights is None:
            raise ValueError("Marker indices and weights must be paired")
        if len(markers) != len(weights):
            raise ValueError("Marker indices and weights must have matching lengths")
        if len(markers) > 1 and not bool(np.all(markers[:-1] < markers[1:])):
            order = np.argsort(markers, kind="stable")
            markers = np.ascontiguousarray(markers[order])
            weights = np.ascontiguousarray(weights[order])
            if bool(np.any(markers[:-1] == markers[1:])):
                raise ValueError("Weighted marker indices must be unique")
        if len(markers) > 0 and (int(markers[0]) < 0 or int(markers[-1]) >= P.shape[0]):
            raise ValueError("Weighted marker index is outside the P shard")
    nm = P.shape[0] if markers is None else len(markers)
    cache = S.get("cache")
    if kw["mixed"] and nm > 64:
        q_in = (cache.get("sq32"), cache.get("sqp32")) if cache is not None else S.get("q32")
        q32, qprod32 = sqp.prepareCache32(
            Q, defaults.SQP_MARKER_WORKSPACE_BYTES, outer=True, out=q_in
        )
        if q32 is not None:
            if cache is not None:
                cache["sq32"] = q32.base if isinstance(q32.base, np.ndarray) else np.asarray(q32)
                if qprod32 is not None:
                    cache["sqp32"] = (
                        qprod32.base
                        if isinstance(qprod32.base, np.ndarray)
                        else np.asarray(qprod32)
                    )
                else:
                    cache.pop("sqp32", None)
            else:
                S["q32"] = q32, qprod32
    else:
        q32 = qprod32 = None
    if not kw["mixed"] and nm > 64:
        q64_in = cache.get("sq64") if cache is not None else S.get("qprod64")
        qprod64 = sqp.prepareProd64(Q, defaults.SQP_MARKER_WORKSPACE_BYTES, out=q64_in)
        if qprod64 is not None:
            if cache is not None:
                cache["sq64"] = (
                    qprod64.base if isinstance(qprod64.base, np.ndarray) else np.asarray(qprod64)
                )
            else:
                S["qprod64"] = qprod64
    else:
        qprod64 = None
    with plink.mappedStream(G["data"], np) if mapped and stream else nullcontext():
        for b in range(0, P.shape[0], c):
            e = min(b + c, P.shape[0])
            m = e - b
            u, w = markers, weights
            if markers is not None:
                a, z = np.searchsorted(markers, (b, e))
                if a == z:
                    if release:
                        plink.mappedRelease(G["data"], b, e, np, checked=True)
                    continue
                u, w = markers[a:z], weights[a:z]
            sqp.updateBlas(
                g if g is None or markers is not None else g[b:e],
                L[b:e] if gl and markers is None else L,
                P[b:e],
                Q,
                P_out[b:e],
                None if S["hp"] is None else S["hp"][:m],
                None if S["gp"] is None else S["gp"][:m],
                S["B"],
                work,
                False,
                gl,
                N,
                m0=b,
                markers=u,
                weights=w,
                rows=rows if markers is not None or rows is None else rows[b:e],
                q32=q32,
                qprod32=qprod32,
                qprod64=qprod64,
                cache=S.get("cache"),
                **kw,
            )
            if release:
                plink.mappedRelease(G["data"], b, e, np, checked=True)


### Apply bounded SQP marker updates in marker shards
def _sqpP(G, P, Q, P_out, S, markers=None, weights=None):
    with kernels.serialBlas(S["blas"][0]):
        _sqpPMarkers(G, P, Q, P_out, S, markers, weights)


### Fuse mapped or large-panel P1 and Q2 updates across sequential marker slabs
def _sqpPair(G, P, Q, P1, P2, Q1, Q2, S, y=None):
    gl = isLikelihood(G)
    if P1 is None or P.shape[0] == 0 or not _preferSlab(G, Q, gl):
        return False
    N, K = Q.shape
    gl, _, g, L, rows, kw = _sqpArgs(G, S, K)
    q_start, q_stop, q_idx = _freeSamples(y, N, allow_idx=not gl and kw["fold"] < 0)
    n_free = q_stop - q_start if q_idx is None else q_idx.shape[0]
    if n_free == 0:
        return False
    pair = _slabAccumulators(S, n_free, K, _statePairLimit(S, G, P, Q, False))
    if pair is None or pair[0].shape[0] != n_free:
        return False
    mask = (kw["fold"], kw["folds"], kw["seed"])
    reuse = _reuseScoredQ(G, P, Q, Q1, S, mask, y is None)
    T = S["blas"]
    mapped = G.get("mapped", False)
    release = mapped and plink.mappedExceedsRam(G["data"], np=np)
    with kernels.serialBlas(T[0]), plink.mappedStream(G["data"], np) if mapped else nullcontext():
        if not reuse:
            q_src = np.ascontiguousarray(Q[q_idx]) if q_idx is not None else Q[q_start:q_stop]
            q_dst = np.empty_like(q_src) if q_idx is not None else Q1[q_start:q_stop]
            _updateSlabQ(
                g,
                L,
                P,
                q_src,
                q_dst,
                pair,
                S,
                gl,
                N,
                rows,
                kw,
                release=release,
                n0=0 if q_idx is not None else q_start,
                owner=G["data"],
                q_idx=q_idx,
            )
            if q_idx is not None:
                Q1[q_idx] = q_dst
            if y is not None:
                kernels.superQ(Q1, y)
        q2_dst = np.empty((n_free, K)) if q_idx is not None else Q2[q_start:q_stop]
        sqp.updatePairBlas(
            g,
            L,
            P,
            Q1,
            P1,
            q2_dst,
            pair[0],
            pair[1],
            S["B"],
            T[1],
            gl,
            N,
            rows=rows,
            release=release,
            owner=G["data"],
            cache=S.get("cache"),
            n0=0 if q_idx is not None else q_start,
            q_idx=q_idx,
            **{**kw, "limit": defaults.SQP_MARKER_WORKSPACE_BYTES},
        )
        if q_idx is not None:
            Q2[q_idx] = q2_dst
        if y is not None:
            kernels.superQ(Q2, y)
        _sqpPMarkers(G, P1, Q2, P2, S, stream=False)
    return True


### Score a candidate while preparing its next Q update
def _sqpScore(G, P, Q, S):
    L = sqpMap(G, P, Q, None, S["q"], S, score=True)
    S["src"] = G, P, Q, kernels._mask(G)
    return L


### Apply two SQP maps and one ZAL proposal
def sqpZal(G, P, Q, P1, P2, Q1, Q2, S, Z, y=None):
    if not _sqpPair(G, P, Q, P1, P2, Q1, Q2, S, y):
        sqpMap(G, P, Q, P1, Q1, S, y)
        sqpMap(G, P if P1 is None else P1, Q1, P2, Q2, S, y)
    if "base" in S:
        a, b = S["base"]
        if a is not None:
            np.copyto(a, P1)
        np.copyto(b, Q1)
        S["base_src"] = G, P, Q, y, kernels._mask(G)

    # Fixed-P fits keep only Q secants
    if P1 is None:
        E = Z["up"][0]
        return _zalExtrapolate(E, Q, E, E, Q1, Q2, Z, y)
    return _zalExtrapolate(P, Q, P1, P2, Q1, Q2, Z, y)


### Select the matching exact likelihood kernel
def _loglike(G, q_nrm):
    M = genotypeShape(G)[0]
    return kernels.loglikeMissing if np.min(q_nrm) < 2.0 * float(M) else kernels.loglike


### Compare ZAL with the second base map using the exact objective
def _zalScore(G, P, P1, P2, Q1, Q2, Z, like, L, ok, tol=0.0):
    L1 = like(G, P if P1 is None else P1, Q1) if ok else float("-inf")
    first = scoreImproves(L1, L)
    if first and L1 - L > tol:
        return L1, True

    # A small accelerated gain must not hide base-map progress
    L2 = like(G, P if P2 is None else P2, Q2)
    if not first or scoreImproves(L2, L1):
        zalRestart(Z)
        return L2, False
    return L1, True


### Form and score a safeguarded SQP/ZAL proposal
def _sqpCandidate(G, P, Q, P1, P2, Q1, Q2, S, Z, like, L, y=None, tol=0.0):
    ok = sqpZal(G, P, Q, P1, P2, Q1, Q2, S, Z, y)
    return _zalScore(G, P, P1, P2, Q1, Q2, Z, like, L, ok, tol)


### Select adaptive float32 CPU SQP statistics when supported
def _cpuMixed(G, P, Q, n_it, off, subset):
    return (
        not off
        and Q.shape[1] >= 2
        and P.shape[0] * Q.shape[0] >= 1 << 20
        and (subset or n_it > defaults.GPU_SQP_EXACT_POLISH_ITERATIONS)
    )


### Discard mixed Q statistics and secants before switching to float64
def _exactSqp(S, Z, run, it):
    S.pop("src", None)
    S.pop("base_src", None)
    S.pop("mixed", None)
    S.pop("p32", None)
    S.pop("p32_src", None)
    S.pop("q32", None)
    cache = S.get("cache")
    if cache:
        for key in (
            "single",
            "uq32",
            "uqp32",
            "up32",
            "upp32",
            "sp32",
            "spp32",
            "sq32",
            "sqp32",
            "qsub32",
        ):
            cache.pop(key, None)
    zalRestart(Z)
    logInfo(run, f"Iteration {it}: switching to float64 SQP statistics")


### Swap the accepted proposal buffers into the active P and Q slots
def _swapAccepted(P, P1, P2, Q, Q1, Q2, first, fixed):
    if first:
        if not fixed:
            P, P1 = P1, P
        Q, Q1 = Q1, Q
    else:
        if not fixed:
            P, P2 = P2, P
        Q, Q2 = Q2, Q
    return P, P1, P2, Q, Q1, Q2


### Form and score a safeguarded EM/QN proposal
def _emCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y, tol=0.0):
    fixed = P1 is None
    _emMaps(G, P, Q, T, P1, P2, Q1, Q2, y)
    if not fixed:
        kernels.extrapolateP(P, P1, P2)
    kernels.extrapolateQ(Q, Q1, Q2)
    if y is not None:
        kernels.superQ(Q1, y)
    L1 = like(G, P if fixed else P1, Q1)
    first = scoreImproves(L1, L)

    # Check the second EM map before accepting a small accelerated gain
    if not first or L1 - L <= tol:
        L2 = like(G, P if fixed else P2, Q2)
        if not first or (np.isfinite(L2) and L2 > L1):
            return L2, False
    return L1, first


### Backtrack likelihood SQP before falling back to EM
def _likelihoodBacktrack(G, P, Q, P1, P2, Q1, Q2, S, like, L, y, fixed, ready=False):
    src = S.pop("base_src", None)
    if (
        not ready
        and src is not None
        and src[0] is G
        and src[1] is P
        and src[2] is Q
        and src[3] is y
        and src[4] == kernels._mask(G)
    ):
        a, b = S["base"]
        if not fixed:
            np.copyto(P1, a)
        np.copyto(Q1, b)
    elif not ready:
        sqpMap(G, P, Q, P1, Q1, S, y)

    # Require an exact gain above scoring noise
    L1 = like(G, P if fixed else P1, Q1)
    if scoreImproves(L1, L):
        return L1, True

    # Halve the joint step until it becomes monotone
    for z in range(1, defaults.LIKELIHOOD_BACKTRACK_STEPS + 1):
        step = 0.5**z
        if not fixed:
            kernels.blend(P, P1, P2, step)
        kernels.blend(Q, Q1, Q2, step)
        if y is not None:
            kernels.superQ(Q2, y)
        L1 = like(G, P if fixed else P2, Q2)
        if scoreImproves(L1, L):
            return L1, False
    return L1, False


### Safeguard two sequential likelihood maps and one ZAL proposal
def _likelihoodSqpCandidate(G, P, Q, P1, P2, Q1, Q2, S, like, L, y=None, fixed=False):
    Z = S["Z"]
    S.pop("base_src", None)
    if not S.get("mixed", False) and "base" not in S and S.get("allow_base", False):
        # Allocate exact GL backtracking scratch only after mixed iterations finish
        if Q.nbytes + (0 if fixed else P.nbytes) <= defaults.SQP_BLAS_WORKSPACE_BYTES:
            S["base"] = None if fixed else np.empty_like(P), np.empty_like(Q)
        S["allow_base"] = False
    ok = sqpZal(G, P, Q, P1, P2, Q1, Q2, S, Z, y)
    L1, first = _zalScore(G, P, P1, P2, Q1, Q2, Z, like, L, ok, S["tol"])
    if S.get("mixed", False) or scoreImproves(L1, L):
        return L1, first

    # A rejected ZAL solve leaves the first map intact
    return _likelihoodBacktrack(G, P, Q, P1, P2, Q1, Q2, S, like, L, y, fixed, ready=not ok)


### Run safeguarded joint or fixed-P SQP/ZAL optimization
def _optimizeRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False, gl=False):
    kernels.validateOptimizerState(G, P, Q, q_nrm, y, fixed, likelihood=gl)
    if y is not None:
        if y.ndim == 2:
            kernels.superQ(Q, y)
            L0 = None
        else:
            mask = y > 0
            if np.any(mask):
                before = Q[mask].copy()
                kernels.superQ(Q, y)
                if not np.array_equal(Q[mask], before):
                    L0 = None
    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    nrm = kernels.stoppingCount(G, q_nrm, run.get("host_fold_nrm", False))
    tol = tole * nrm
    like = kernels.loglike if gl else _loglike(G, q_nrm)
    R_P, R_Q = P, Q
    E = P[:0] if fixed else P
    P1, P2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
    Q1, Q2 = np.empty_like(Q), np.empty_like(Q)
    T = None

    mapped = kernels.isMemoryMapped(G)
    slab = _preferSlab(G, Q, gl)
    K = Q.shape[1]
    kp = K * (K + 1) // 2
    n_chunk = defaults.sqpSampleChunk(Q.shape[0], K, run.get("n_chunk"), mapped=mapped)
    over_ram = mapped and plink.mappedExceedsRam(G["data"], np=np)
    prefer_slab = (mapped and (over_ram or Q.shape[0] > n_chunk)) or (not mapped and slab)
    pair_limit = _pairBudget(G, P, Q, fixed) if slab else None
    slab_score = not prefer_slab or (
        (over_ram or not mapped) and K <= 16 and pair_limit // max(1, 8 * (kp + K)) >= Q.shape[0]
    )
    S = sqpState(
        E,
        Q,
        run.get("m_chunk", defaults.SQP_MARKER_CHUNK),
        run.get("n_chunk"),
        fixed=fixed,
        mapped=mapped,
        score=(
            not gl
            and y is None
            and slab_score
            and K < 64
            and Q.nbytes <= defaults.SQP_MARKER_WORKSPACE_BYTES
        ),
        stats=False,
        markers=P.shape[0],
    )
    S["split"] = not subset and P.shape[0] > defaults.INITIALIZATION_MARKERS
    if fixed:
        S["fixed_p"] = True
    if slab:
        S["slab_q"] = True
        S["pair_limit"] = pair_limit
    mixed = _cpuMixed(G, P, Q, n_it, off, subset)
    n_tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
    n_exact = 0 if subset else (n_tail if mixed else (0 if gl else 1))
    n_mixed = n_it - n_exact if mixed else 0
    if mixed:
        S["mixed"] = True
    Z = zalState(E, Q)
    if gl:
        S["Z"] = Z
        S["tol"] = tol
        S["allow_base"] = True
    score = partial(_sqpScore, S=S) if "q" in S else like
    with kernels.serialBlas(S["blas"][0]):
        L = like(G, P, Q) if L0 is None else float(L0)
        if not np.isfinite(L):
            return finishRun(run, L, off, False, "numerical failure", 0.0)
        save = run.get("save")
        last = -1
        if save is not None:
            save(P, Q, L, off)
            last = off

        quiet = run.get("quiet", False)
        startRun(run, L, fixed, mixed=mixed)
        ts = time()
        lap = ts
        last_save = ts
        conv = False
        it = 0
        exact = 0
        status = "iteration limit"
        win = 1 if K == 1 else defaults.LIKELIHOOD_CONVERGENCE_WINDOW
        win_tol = win * tole * nrm
        win_n, win_L = 0, L

        # Evaluate one safeguarded SQP/ZAL step under the current precision
        def candidate():
            if gl:
                return _likelihoodSqpCandidate(G, P, Q, P1, P2, Q1, Q2, S, like, L, y, fixed)
            use = score if it < (n_mixed if mixed else n_it) else like
            return _sqpCandidate(G, P, Q, P1, P2, Q1, Q2, S, Z, use, L, y, tol)

        for it in range(1, n_it + 1):
            if mixed and it > n_mixed:
                _exactSqp(S, Z, run, off + it)
                mixed = False
            rescued = False
            fixed_point = False
            L1, first = candidate()
            if not scoreImproves(L1, L):
                if subset:
                    status = "subset handoff"
                    break
                if mixed:
                    _exactSqp(S, Z, run, off + it)
                    mixed = False
                    L1, first = candidate()
                if not scoreImproves(L1, L):
                    # Try the scalar EM/QN map before declaring a quadratic stall
                    sqp_ok = np.isfinite(L1) and not scoreImproves(L, L1)
                    rescued = True
                    S.pop("src", None)
                    S.pop("base_src", None)
                    zalRestart(Z)
                    if T is None:
                        T = np.zeros_like(Q)
                    L1, first = _emCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y, tol)
                    if sqp_ok and np.isfinite(L1) and not scoreImproves(L1, L):
                        L1 = L
                        fixed_point = True
            if not np.isfinite(L1) or (L1 < L and scoreImproves(L, L1)):
                status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
                break

            dL = max(0.0, L1 - L)

            # Keep accepted buffers on scoring roundoff
            if L1 >= L and not fixed_point:
                P, P1, P2, Q, Q1, Q2 = _swapAccepted(P, P1, P2, Q, Q1, Q2, first, fixed)
                L = L1

            exact += not mixed
            if subset and dL <= tol:
                status = "subset handoff"
                break

            if gl:
                if mixed:
                    # Confirm small gains with float64 statistics before convergence
                    win_n = 0
                    if dL <= tol:
                        n_mixed = it
                else:
                    # Confirm a quiet window with an independent plain EM map
                    if win_n == 0:
                        win_L = L - dL
                    win_n += 1
                    if win_n == win:
                        if L - win_L <= win_tol:
                            S.pop("base_src", None)
                            if T is None:
                                T = np.zeros_like(Q)
                            _emMap(G, P, None if fixed else P1, Q, Q1, T, y)
                            L1 = like(G, P if fixed else P1, Q1)
                            if scoreImproves(L1, L) and L1 - L > tol:
                                P, P1, P2, Q, Q1, Q2 = _swapAccepted(
                                    P, P1, P2, Q, Q1, Q2, True, fixed
                                )
                                L = L1
                                zalRestart(Z)
                                logInfo(run, f"Iteration {off + it}: accepted final EM improvement")
                            elif not np.isfinite(L1):
                                status = "numerical failure"
                                break
                            else:
                                conv = True
                                status = "converged"
                        win_n = 0
            elif not rescued and exact >= n_exact and dL <= tol:
                # Check a small SQP gain against the EM/QN map
                S.pop("src", None)
                if T is None:
                    T = np.zeros_like(Q)
                L1, first = _emCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y, tol)
                if scoreImproves(L1, L):
                    P, P1, P2, Q, Q1, Q2 = _swapAccepted(P, P1, P2, Q, Q1, Q2, first, fixed)
                    dL += L1 - L
                    L = L1
                    zalRestart(Z)
                    logInfo(run, f"Iteration {off + it}: accepted final EM/QN improvement")
                elif not np.isfinite(L1):
                    status = "numerical failure"
                    break

            n = off + it
            if save is not None and (
                n % defaults.CHECKPOINT_INTERVAL == 0
                or (
                    defaults.CHECKPOINT_SECONDS > 0
                    and time() - last_save >= defaults.CHECKPOINT_SECONDS
                )
            ):
                save(P, Q, L, n)
                last = n
                last_save = time()
            if not quiet and (it == 1 or it % check == 0):
                now = time()
                printProgress(n, L, now - lap)
                lap = now
            if gl:
                if conv:
                    break
            elif dL <= tol:
                if mixed:
                    n_mixed = it
                elif exact >= n_exact or fixed_point:
                    conv = True
                    status = "converged"
                    break

    # Copy accepted P/Q back to the caller
    if not fixed and P is not R_P:
        np.copyto(R_P, P)
    if Q is not R_Q:
        np.copyto(R_Q, Q)
    n = off + it
    if save is not None and n != last:
        save(R_P, R_Q, L, n)
    sec = time() - ts
    return finishRun(run, L, n, conv, status, sec)


### Run joint or fixed-P SQP/ZAL optimization
def sqpRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    return _optimizeRun(G, P, Q, q_nrm, y, run, L0=L0, fixed=fixed, subset=subset, gl=False)


### Run safeguarded SQP/ZAL likelihood optimization
def likelihoodRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    return _optimizeRun(G, P, Q, q_nrm, y, run, L0=L0, fixed=fixed, subset=subset, gl=True)


### Run joint or fixed-frequency ancestry optimization
def hybridRun(G, P, Q, q_nrm, y, run, fixed=False, subset=False):
    gl = isLikelihood(G)
    L0 = run.get("L0")
    if run.get("gpu"):
        from fastmixture2 import gpu

        fit = gpu.likelihoodRun if gl else gpu.sqpRun
    else:
        fit = likelihoodRun if gl else sqpRun
    kw = {"L0": L0, "fixed": fixed}
    if subset or run.get("subset", False):
        kw["subset"] = True
    return fit(G, P, Q, q_nrm, y, run, **kw)


### Run paired restart rounds with independent parents
def restartRun(G, P, Q, q_nrm, rng, run, res, n):
    from fastmixture2 import utils

    M, K = P.shape
    N = Q.shape[0]
    if n <= 0 or K == 1 or run["iter"] <= 0 or not np.isfinite(res["like"]):
        return res
    m = defaults.initializationMarkerCount(M)
    limit = defaults.SVD_WORKSPACE_BYTES
    project = utils._projectP
    if run.get("gpu"):
        from fastmixture2 import gpu

        limit = defaults.GPU_SVD_WORKSPACE_BYTES
        project = gpu.projectP
    opt = {key: run[key] for key in ("iter", "tole", "check", "gpu", "scratch") if key in run}
    if (log := run.get("scratch_log", run.get("log"))) is not None:
        opt["scratch_log"] = log
    opt["quiet"] = True
    keep = [(P, Q, res["like"])] * (2 if K >= 3 else 1)
    best, best_state, choice = res, None, "original fit"
    quiet = run.get("quiet", False)
    ts = time()
    if not quiet:
        unit = "round" if n == 1 else "rounds"
        print(f"\nTrying {n} restart {unit}.")
    f = None
    if m < M:
        cached = G.get("freq")
        if cached is not None and cached.shape == (M,):
            f = np.array(cached, dtype=np.float32, order="C", copy=True)
        elif isLikelihood(G) and run.get("gpu") and N >= defaults.GPU_SVD_MIN_SAMPLES:
            f = gpu._estimateFrequencies(G, limit)
            utils._retainFrequencies(G, f)
        else:
            f = np.empty(M, dtype=np.float32)
            kernels.estimateFreq(G, f, empty=-1.0)
            utils._retainFrequencies(G, f)
        utils.prepareFrequencies(f, strict=False)
    sub_opt = {**opt, "subset": True}
    for i in range(1, n + 1):
        lap = time()
        L0, cur = best["like"], None

        # Share each marker plan between the two tracks
        s = utils.sampleMarkers(M, m, rng)
        j = rng.permutation(K)
        if np.all(j == np.arange(K)):
            j = np.roll(j, 1)
        for t in range(len(keep)):
            step = time()
            name = "merge/split" if t else "Q permutation"
            draw = (
                np.random.default_rng([run["seed"], K, i, 0x4D53 if t else 0x4652])
                if "seed" in run
                else rng
            )
            p, q, L = keep[t]
            p = p[s]
            order = None
            if t:
                q = q.copy()
                utils._mergeSplit(p, q, draw, i - 1)
            else:
                q = np.ascontiguousarray(q[:, j])
                held = np.sort(draw.choice(N, N // 2, replace=False))
                free = np.ones(N, dtype=bool)
                free[held] = False
                order = np.r_[np.flatnonzero(free), held]
                del free, held
            if m < M or not t:
                sub = utils._refineSubset(
                    G, p, q, s, sub_opt, hybridRun, limit, order=order, rng=draw if t else None
                )
                order = None
                if sub is None:
                    msg = f"Restart {i}/{n}: {name} | skipped (sample without subset genotypes)"
                    logInfo(run, msg)
                    del p, q
                    continue
            if m < M:
                ps = p
                p = project(G, f, q)
                p[s] = ps
                del ps
            cur = hybridRun(G, p, q, q_nrm, None, opt)
            ok = scoreImproves(cur["like"], L)
            if ok:
                keep[t] = p, q, cur["like"]
            top = scoreImproves(cur["like"], best["like"])
            if top:
                best, best_state, choice = cur, (p, q), f"restart {i} ({name})"
                save = run.get("save")
                if save is not None:
                    save(p, q, cur["like"], cur["iter"])
            sec = time() - step
            tag = "best" if top else "kept" if ok else "discarded"
            msg = (
                f"Restart {i}/{n}: {name} | log-likelihood {cur['like']:.17g} | "
                f"{cur['iter']} iterations | {cur['status']} | {tag}"
            )
            logInfo(run, f"{msg} | {sec:.1f} s")
            del p, q
        sec = time() - lap
        tag = "skipped" if cur is None else "improved" if best["like"] > L0 else "unchanged"
        logInfo(
            run,
            f"Restart {i}/{n} summary: best log-likelihood "
            f"{best['like']:.17g} | {tag} | {sec:.1f} s",
        )
        if not quiet:
            msg = f"Restart {i}/{n}: {best['like']:.6f} ({tag})"
            printTiming(msg, sec)
    if best_state is not None:
        np.copyto(P, best_state[0])
        np.copyto(Q, best_state[1])
    sec = time() - ts
    logInfo(run, f"Restart selection: {choice} | {sec:.1f} s")
    if not quiet:
        print(f"Best full-data log-likelihood: {best['like']:.6f} | {choice}.")
    return {**best, "elapsed": res.get("elapsed", 0.0) + sec}
