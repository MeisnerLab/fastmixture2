"""Safeguarded ancestry optimization and bootstrap refits."""

__author__ = "Jonas Meisner"

from functools import partial
from time import perf_counter as time

import numpy as np

from fastmixture2 import defaults, kernels, plink, shared, sqp
from fastmixture2.kernels import genotypeShape, isLikelihood, scoreImproves


### Print elapsed time at the shared tab stop
def printTiming(name, sec, replace=False):
    col = len(name.expandtabs(8))
    tabs = "\t" * max(1, 6 - col // 8)
    lead = "\r" if replace else ""
    print(f"{lead}{name}{tabs}({sec:.1f}s)", flush=True)


### Print optimizer progress
def printProgress(it, L, sec):
    printTiming(f"({it})\tLog-like: {L:.6f}", sec)


### Report initialization stages and throttle repeated counters
def initializationProgress(log):
    phase, lap = None, 0.0

    def report(name, n=None, total=None):
        nonlocal phase, lap
        now = time()
        if name == phase and n is not None and n < total and now - lap < 5.0:
            return
        phase, lap = name, now
        text = f"{name}..." if n is None else f"{name}: {n}/{total}"
        print(text, flush=True)
        log(text)

    return report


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


### Form two simultaneous EM maps or fixed-P Q updates
def _emMaps(G, P0, Q0, T, P1, P2, Q1, Q2, y=None):
    fixed = P1 is None
    scan = kernels.stepQ if fixed else kernels.accelP

    # Preserve supervision between the two EM maps
    for p, q, po, qo in ((P0, Q0, P1, Q1), (P1, Q1, P2, Q2)):
        if fixed:
            scan(G, P0, q, T)
        else:
            scan(G, p, po, q, T)
        kernels.accelQ(q, qo, T)
        if y is not None:
            kernels.superQ(qo, y)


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

    # Accumulate interval differences in the weight buffer
    sub = np.uint32(0xFFFFFFFF)
    cap = 1_000_000
    for a, z in seg:
        w = min(h, z - a)
        hi = z - a - w + 1
        n = (z - a + w - 1) // w
        for b in range(0, n, cap):
            e = min(b + cap, n)
            x = a + np.arange(b, e, dtype=np.int64) * w
            d = np.minimum(w, z - x)
            j = a + rng.integers(0, hi, size=e - b, dtype=np.int64)
            np.add.at(out, j, np.uint32(1))
            x = j + d
            x = x[x < M]
            np.add.at(out, x, sub)
    np.cumsum(out, dtype=np.uint32, out=out)
    u = np.flatnonzero(out).astype(np.uint32)
    return u, out[u]


### Safeguard bootstrap refits with the weighted likelihood
def _bootstrapEmStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, L, S, fixed=False):
    S["status"] = "stalled optimization"
    if fixed:
        kernels.stepBatchW(G, P, Q, T, u, w)
    else:
        kernels.batchW(G, P, P1, Q, T, u, w)
    kernels.accelQ(Q, Q1, T)
    if y is not None:
        kernels.superQ(Q1, y)
    L1 = kernels.loglikeWeighted(G, P if fixed else P1, Q1, u, w)
    if not np.isfinite(L1):
        S["status"] = "numerical failure"
        return L
    if fixed:
        kernels.stepBatchW(G, P, Q1, T, u, w)
    else:
        kernels.batchW(G, P1, P2, Q1, T, u, w)
    kernels.accelQ(Q1, Q2, T)
    if y is not None:
        kernels.superQ(Q2, y)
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
        if not fixed:
            kernels.acceptRows(P, P1 if first else P2, u)
        np.copyto(Q, Q1 if first else Q2)
        S["status"] = "accepted"
        return L1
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
            if not fixed:
                kernels.acceptRows(P, P1 if first else P2, u)
            np.copyto(Q, Q1 if first else Q2)
            S["status"] = "accepted"
            return L1
    zalRestart(Z)
    return _bootstrapEmStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, L, S, fixed)


### Validate the refit budget and optional mean likelihood tolerance
def _bootSettings(run):
    n = run.get("boot_iter", defaults.BOOT_ITERATIONS)
    tol = run.get("boot_tole")
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("Bootstrap refit iterations must be positive")
    if tol is not None and (not np.isfinite(tol) or tol < 0.0):
        raise ValueError("Bootstrap likelihood tolerance must be finite and non-negative")
    return n, tol


### Estimate Q standard errors from moving-block refits
def bootRun(G, P0, Q0, y, rng, run):
    _bootSettings(run)
    if run.get("gpu", False):
        from fastmixture2 import gpu

        return gpu.bootRun(G, P0, Q0, y, rng, run)
    M, N = genotypeShape(G)
    fixed = run.get("fixed", False)
    kernels.validateOptimizerState(
        G, P0, Q0, np.full(N, 2.0 * M), y, fixed=fixed, likelihood=isLikelihood(G), write=False
    )
    if kernels.isFoldMasked(G):
        raise ValueError("Bootstrap and CV cannot be combined")
    if run["boot"] < 2:
        raise ValueError("Bootstrap uncertainty requires at least two replicates")
    if fixed:
        P = P0
        P1 = P2 = None
    else:
        P, P1, P2 = np.empty_like(P0), np.empty_like(P0), np.empty_like(P0)
    Q, Q1, Q2 = np.empty_like(Q0), np.empty_like(Q0), np.empty_like(Q0)
    T = np.zeros_like(Q0)
    avg, var = np.zeros_like(Q0), np.zeros_like(Q0)
    S = sqpState(P0, Q0, fixed=fixed)
    Z = zalState(P0[:0] if fixed else P0, Q0)
    Z["w"] = np.zeros(M, dtype=np.uint32)

    ### Restore the full-data estimate before each weighted refit
    def reset(u, w):
        np.copyto(Q, Q0)
        if not fixed:
            np.copyto(P, P0)
        Z["w"].fill(0)
        Z["w"][u] = w
        zalRestart(Z)
        S["status"] = "accepted"
        return kernels.loglikeWeighted(G, P, Q, u, w)

    ### Apply one safeguarded CPU refit
    def step(L, u, w):
        return _bootstrapStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, S, Z, L, fixed)

    run = dict(run)
    run["boot_count"] = lambda u, w: kernels.stoppingCountWeighted(G, u, w)
    run["boot_status"] = lambda: S.get("status", "accepted")
    return bootLoop(M, (Q, Q1, Q2, avg, var), rng, run, reset, step)


### Refit sampled blocks and accumulate Q variance
def bootLoop(M, S, rng, run, reset, step, lib=np, backend="CPU"):
    Q, Q1, Q2, avg, var = S
    B, h = run["boot"], run["block"]
    n_it, tol = _bootSettings(run)

    # Reuse one genome-length weight buffer
    w0 = np.empty(M, dtype=np.uint32)
    chrom = run.get("chrom")
    counts = {}

    print(f"\nBootstrap uncertainty using {B} replicates.")
    print(f"Block length: {h} SNPs | Refit iteration limit: {n_it} | Backend: {backend}.")
    if tol is not None:
        print(f"Refit likelihood tolerance: {tol:g} per informative entry.")
    print(f"Bootstrap replicates: 0/{B}", end="", flush=True)
    ts = time()
    for r in range(1, B + 1):
        u, w = bootWeights(M, h, rng, chrom, w0)
        L = reset(u, w)
        if not np.isfinite(L):
            raise ValueError("Bootstrap initial weighted likelihood must be finite")
        nrm = run["boot_count"](u, w) if tol is not None else 0.0
        status = "short refit" if tol is None else "iteration limit"
        for i in range(1, n_it + 1):
            L1 = step(L, u, w)
            print(
                f"\rBootstrap replicate: {r}/{B} | Refit: {i}/{n_it} | Log-like: {L1:.6f}",
                end="",
                flush=True,
            )
            term = run["boot_status"]() if "boot_status" in run else "accepted"
            if term in ("numerical failure", "stalled optimization"):
                status = term
                break
            if tol is not None and L1 - L <= tol * nrm:
                status = "converged"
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
    A, b = _zalProducts(UP, VP, UQ, VQ, min(i, n - 1), w)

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
def sqpState(P, Q, m_chunk=defaults.SQP_MARKER_CHUNK, n_chunk=None, fixed=False, score=False):
    K = defaults.validateK(Q.shape[1])
    m_chunk = defaults.sqpMarkerChunk(P.shape[0], K, m_chunk)
    n_chunk = defaults.sqpSampleChunk(Q.shape[0], K, n_chunk)

    # Omit P curvature buffers in projection mode
    S = {
        "m": m_chunk,
        "n": n_chunk,
        "blas": sqp.blasWorkspace(
            K, m_chunk, n_chunk, fixed, defaults.SQP_MARKER_WORKSPACE_BYTES, score=score
        ),
        "B": simplexBasis(K),
        "hp": None if fixed else np.empty((m_chunk, K, K)),
        "gp": None if fixed else np.empty((m_chunk, K)),
        "hq": np.empty((n_chunk, K, K)),
        "gq": np.empty((n_chunk, K)),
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


### Apply bounded SQP updates in Q/P order
def sqpMap(G, P, Q, P_out, Q_out, S, y=None, markers=None, weights=None, score=False):
    gl = isLikelihood(G)
    if score and (gl or y is not None or markers is not None or weights is not None):
        raise ValueError("Scored Q updates require unweighted genotypes and unlabeled samples")
    T = S["blas"]
    with T[0].limit(limits=1, user_api="blas"):
        f, n, s = kernels._mask(G)
        N = Q.shape[0]
        stop = N - y.shape[0] if y is not None and y.ndim == 2 else N
        B = kernels.nativeData(G)
        rows = kernels.packedRows(G)
        r = defaults.LIKELIHOOD_TRUST_RADIUS
        g = None if gl else B
        L = B if gl else None

        # Update Q in sample shards before updating P in marker shards
        src = S.pop("src", None)
        reuse = (
            not score
            and y is None
            and markers is None
            and weights is None
            and src is not None
            and src[0] is G
            and src[1] is P
            and src[2] is Q
            and src[3] == (f, n, s)
        )
        ll = 0.0
        if reuse:
            np.copyto(Q_out, S["q"])
        c = S["n"]
        split = S.get("split", True)
        hint = not reuse and N > c
        mapped = (
            not reuse
            and G.get("mapped", False)
            and markers is None
            and weights is None
            and (
                not B.flags.writeable
                if rows is None
                else all(not x.flags.writeable for x in G["data"]["parts"])
            )
        )
        ahead = defaults.CPU_READAHEAD_BYTES if mapped and split and sqp.PREFETCH else 0
        touch = hint and not gl and mapped and not ahead
        if hint:
            plink.mappedAdvice(G["data"], np, "MADV_RANDOM")
        try:
            for b in range(0, 0 if reuse else stop, c):
                e = min(b + c, stop)
                if y is not None and y.ndim == 1:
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
                    Q[b:e],
                    Q_out[b:e],
                    S["hq"][:q],
                    S["gq"][:q],
                    S["B"],
                    T[1],
                    True,
                    gl,
                    N,
                    n0=b,
                    fold=f,
                    folds=n,
                    seed=s,
                    radius=r,
                    markers=markers,
                    weights=weights,
                    score=score,
                    rows=rows,
                    split=split,
                    ahead=ahead,
                )
                if score:
                    ll += z
        finally:
            if hint:
                plink.mappedAdvice(G["data"], np, "MADV_NORMAL")
        if y is not None:
            kernels.superQ(Q_out, y)
        if P_out is None:
            return ll if score else None

        # Cache large outer-product tiles within the marker budget
        limit = (
            defaults.SQP_MARKER_WORKSPACE_BYTES
            if Q.shape[1] >= 64
            else defaults.SQP_BLAS_WORKSPACE_BYTES
        )
        c = S["m"]
        for b in range(0, P.shape[0], c):
            e = min(b + c, P.shape[0])
            m = e - b
            u, w = markers, weights
            if markers is not None:
                a, z = np.searchsorted(markers, (b, e))
                if a == z:
                    continue
                u, w = markers[a:z], weights[a:z]
            sqp.updateBlas(
                g if gl or markers is not None or rows is not None else g[b:e],
                L[b:e] if gl and markers is None else L,
                P[b:e],
                Q_out,
                P_out[b:e],
                S["hp"][:m],
                S["gp"][:m],
                S["B"],
                T[1],
                False,
                gl,
                N,
                m0=b,
                fold=f,
                folds=n,
                seed=s,
                radius=r,
                markers=u,
                weights=w,
                rows=rows if markers is not None or rows is None else rows[b:e],
                limit=limit,
            )
        return ll if score else None


### Score a candidate while preparing its next Q update
def _sqpScore(G, P, Q, S):
    L = sqpMap(G, P, Q, None, S["q"], S, score=True)
    S["src"] = G, P, Q, kernels._mask(G)
    return L


### Apply two SQP maps and one ZAL proposal
def sqpZal(G, P, Q, P1, P2, Q1, Q2, S, Z, y=None):
    sqpMap(G, P, Q, P1, Q1, S, y)
    if "base" in S:
        a, b = S["base"]
        if a is not None:
            np.copyto(a, P1)
        np.copyto(b, Q1)
        S["base_src"] = G, P, Q, y, kernels._mask(G)
    sqpMap(G, P if P1 is None else P1, Q1, P2, Q2, S, y)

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


### Run joint or fixed-P SQP/ZAL optimization
def sqpRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    kernels.validateOptimizerState(G, P, Q, q_nrm, y, fixed)
    if y is not None and y.ndim == 2:
        kernels.superQ(Q, y)
        L0 = None
    n_it, tole, check = run["iter"], run["tole"], run["check"]
    nrm = kernels.stoppingCount(G, q_nrm)
    like = _loglike(G, q_nrm)
    R_P, R_Q = P, Q
    E = P[:0] if fixed else P
    P1, P2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
    Q1, Q2 = np.empty_like(Q), np.empty_like(Q)
    off = run.get("off", 0)
    S = sqpState(
        E,
        Q,
        run.get("m_chunk", defaults.SQP_MARKER_CHUNK),
        run.get("n_chunk"),
        fixed=fixed,
        score=(
            y is None
            and Q.shape[1] < sqp.CHOLESKY_MIN_COMPONENTS
            and Q.nbytes <= defaults.SQP_MARKER_WORKSPACE_BYTES
        ),
    )
    S["split"] = not subset and P.shape[0] > defaults.INITIALIZATION_MARKERS
    score = partial(_sqpScore, S=S) if "q" in S else like
    Z = zalState(E, Q)
    L = like(G, P, Q) if L0 is None else L0
    if not np.isfinite(L):
        return finishRun(run, L, off, False, "numerical failure", 0.0)
    save = run.get("save")
    last = -1
    if save is not None:
        save(P, Q, L, off)
        last = off
    conv = False
    quiet = run.get("quiet", False)
    startRun(run, L, fixed)
    ts = time()
    lap = ts
    T = None
    it = 0
    status = "iteration limit"
    for it in range(1, n_it + 1):
        rescued = False
        L1, first = _sqpCandidate(G, P, Q, P1, P2, Q1, Q2, S, Z, score, L, y, tole * nrm)

        if subset and not scoreImproves(L1, L):
            status = "subset handoff"
            break

        if not scoreImproves(L1, L):
            # Try the scalar EM/QN map before declaring a quadratic stall
            rescued = True
            S.pop("src", None)
            zalRestart(Z)
            if T is None:
                T = np.zeros_like(Q)
            L1, first = _emCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y, tole * nrm)
        if not np.isfinite(L1) or (L1 < L and scoreImproves(L, L1)):
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = max(0.0, L1 - L)

        # Keep accepted buffers on scoring roundoff
        if L1 >= L:
            if first:
                if not fixed:
                    P, P1 = P1, P
                Q, Q1 = Q1, Q
            else:
                if not fixed:
                    P, P2 = P2, P
                Q, Q2 = Q2, Q
            L = L1

        if subset and dL <= tole * nrm:
            status = "subset handoff"
            break

        # Check a small SQP gain against the EM/QN map
        if not rescued and dL <= tole * nrm:
            S.pop("src", None)
            if T is None:
                T = np.zeros_like(Q)
            L1, first = _emCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y, tole * nrm)
            if scoreImproves(L1, L):
                if first:
                    if not fixed:
                        P, P1 = P1, P
                    Q, Q1 = Q1, Q
                else:
                    if not fixed:
                        P, P2 = P2, P
                    Q, Q2 = Q2, Q
                dL += L1 - L
                L = L1
                zalRestart(Z)
                logInfo(run, f"Iteration {off + it}: accepted final EM/QN improvement")
            elif not np.isfinite(L1):
                status = "numerical failure"
                break
        n = off + it
        if save is not None and n % defaults.CHECKPOINT_INTERVAL == 0:
            save(P, Q, L, n)
            last = n
        if it == 1 or it % check == 0:
            now = time()
            if not quiet:
                printProgress(n, L, now - lap)
            elif "phase" in run and run.get("progress") is not None:
                run["progress"](run["phase"], it, n_it)
            lap = now
        if dL <= tole * nrm:
            conv = True
            status = "converged"
            break

    # Copy accepted P/Q back to the caller
    if not fixed and P is not R_P:
        R_P[:] = P
    if Q is not R_Q:
        R_Q[:] = Q
    n = off + it
    if save is not None and n != last:
        save(R_P, R_Q, L, n)
    sec = time() - ts
    return finishRun(run, L, n, conv, status, sec)


### Form and score a safeguarded EM/QN proposal
def _emCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y, tol=0.0):
    fixed = P1 is None
    if fixed and y is not None and y.ndim == 1:
        y = None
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
    ok = sqpZal(G, P, Q, P1, P2, Q1, Q2, S, Z, y)
    L1, first = _zalScore(G, P, P1, P2, Q1, Q2, Z, like, L, ok, S["tol"])
    if scoreImproves(L1, L):
        return L1, first

    # A rejected ZAL solve leaves the first map intact
    return _likelihoodBacktrack(G, P, Q, P1, P2, Q1, Q2, S, like, L, y, fixed, ready=not ok)


### Run safeguarded SQP/ZAL likelihood optimization
def likelihoodRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False, subset=False):
    kernels.validateOptimizerState(G, P, Q, q_nrm, y, fixed, likelihood=True)
    if y is not None and y.ndim == 2:
        kernels.superQ(Q, y)
        L0 = None
    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    nrm = kernels.stoppingCount(G, q_nrm)
    like = kernels.loglike
    R_P, R_Q = P, Q
    P1, P2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
    Q1, Q2 = np.empty_like(Q), np.empty_like(Q)
    T = None

    S = sqpState(
        P, Q, run.get("m_chunk", defaults.SQP_MARKER_CHUNK), run.get("n_chunk"), fixed=fixed
    )
    S["split"] = not subset and P.shape[0] > defaults.INITIALIZATION_MARKERS
    S["Z"] = zalState(P[:0] if fixed else P, Q)
    S["tol"] = tole * nrm

    # Retain the first map for backtracking within the workspace budget
    if Q.nbytes + (0 if fixed else P.nbytes) <= defaults.SQP_BLAS_WORKSPACE_BYTES:
        S["base"] = None if fixed else np.empty_like(P), np.empty_like(Q)
    L = like(G, P, Q) if L0 is None else float(L0)
    if not np.isfinite(L):
        return finishRun(run, L, off, False, "numerical failure", 0.0)
    save = run.get("save")
    last = -1
    if save is not None:
        save(P, Q, L, off)
        last = off

    quiet = run.get("quiet", False)
    startRun(run, L, fixed)
    ts = time()
    lap = ts
    conv = False
    it = 0
    status = "iteration limit"
    win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
    win_n, win_L = 0, L
    for it in range(1, n_it + 1):
        L1, first = _likelihoodSqpCandidate(G, P, Q, P1, P2, Q1, Q2, S, like, L, y, fixed)
        if subset and not scoreImproves(L1, L):
            status = "subset handoff"
            break

        if not scoreImproves(L1, L):
            S.pop("base_src", None)
            zalRestart(S["Z"])
            if T is None:
                T = np.zeros_like(Q)
            L1, first = _emCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y, tole * nrm)
        if not np.isfinite(L1) or (L1 < L and scoreImproves(L, L1)):
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = max(0.0, L1 - L)

        # Keep accepted buffers on scoring roundoff
        if L1 >= L:
            if first:
                if not fixed:
                    P, P1 = P1, P
                Q, Q1 = Q1, Q
            else:
                if not fixed:
                    P, P2 = P2, P
                Q, Q2 = Q2, Q
            L = L1

        if subset and dL <= tole * nrm:
            status = "subset handoff"
            break

        # Confirm a quiet window with an independent plain EM map
        if win_n == 0:
            win_L = L - dL
        win_n += 1
        if win_n == win:
            if L - win_L <= win * tole * nrm:
                S.pop("base_src", None)
                if T is None:
                    T = np.zeros_like(Q)
                if fixed:
                    kernels.stepQ(G, P, Q, T)
                else:
                    kernels.accelP(G, P, P1, Q, T)
                kernels.accelQ(Q, Q1, T)
                if y is not None:
                    kernels.superQ(Q1, y)
                L1 = like(G, P if fixed else P1, Q1)
                if scoreImproves(L1, L) and L1 - L > tole * nrm:
                    if not fixed:
                        P, P1 = P1, P
                    Q, Q1 = Q1, Q
                    L = L1
                    zalRestart(S["Z"])
                    logInfo(run, f"Iteration {off + it}: accepted final EM improvement")
                elif not np.isfinite(L1):
                    status = "numerical failure"
                    break
                else:
                    conv = True
                    status = "converged"
            win_n = 0
        n = off + it
        if save is not None and n % defaults.CHECKPOINT_INTERVAL == 0:
            save(P, Q, L, n)
            last = n
        if it % check == 0:
            now = time()
            if not quiet:
                printProgress(n, L, now - lap)
            elif "phase" in run and run.get("progress") is not None:
                run["progress"](run["phase"], it, n_it)
            lap = now

        if conv:
            break

    if not fixed and P is not R_P:
        R_P[:] = P
    if Q is not R_Q:
        R_Q[:] = Q
    n = off + it
    if save is not None and n != last:
        save(R_P, R_Q, L, n)
    sec = time() - ts
    return finishRun(run, L, n, conv, status, sec)


### Run joint or fixed-frequency ancestry optimization
def hybridRun(G, P, Q, q_nrm, y, run, fixed=False):
    gl = isLikelihood(G)
    L0 = run.get("L0")
    if run.get("gpu"):
        from fastmixture2 import gpu

        fit = gpu.likelihoodRun if gl else gpu.sqpRun
    else:
        fit = likelihoodRun if gl else sqpRun
    return fit(G, P, Q, q_nrm, y, run, L0=L0, fixed=fixed)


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
    best, win, choice = res, None, "original fit"
    quiet = run.get("quiet", False)
    ts = time()
    if not quiet:
        width = len(f"Restart {n}/{n}: {res['like']:.6f} (unchanged)")
        print(f"\nTrying {n} restart rounds.")
    f = None
    if m < M:
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(G, f, empty=-1.0)
        utils.prepareFrequencies(f, strict=False)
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
                sub = utils._refineSubset(G, p, q, s, opt, hybridRun, limit, order=order)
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
                best, win, choice = cur, t, f"restart {i} ({name})"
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
            f"Restart {i}/{n} summary: best log-likelihood {best['like']:.17g} | {tag} | {sec:.1f} s",
        )
        if not quiet:
            msg = f"Restart {i}/{n}: {best['like']:.6f} ({tag})"
            printTiming(msg.ljust(width), sec)
    if win is not None:
        np.copyto(P, keep[win][0])
        np.copyto(Q, keep[win][1])
    sec = time() - ts
    logInfo(run, f"Restart selection: {choice} | {sec:.1f} s")
    if not quiet:
        print(f"Best full-data log-likelihood: {best['like']:.6f} | {choice}.")
    return {**best, "elapsed": res["elapsed"] + sec}
