"""Safeguarded ancestry optimization and bootstrap refits."""

__author__ = "Jonas Meisner"

from time import perf_counter as time

import numpy as np

from fastmixture2 import defaults, kernels, sqp
from fastmixture2.kernels import (
    genotypeShape,
    isFoldMasked,
    isLikelihood,
    isPacked,
    preferStreamedQ,
    scoreImproves,
)


### Print elapsed time at the shared tab stop
def printTiming(name, sec, replace=False):
    col = len(name.expandtabs(8))
    tabs = "\t" * max(1, 6 - col // 8)
    lead = "\r" if replace else ""
    print(f"{lead}{name}{tabs}({sec:,.1f}s)", flush=True)


### Print optimizer progress
def printProgress(it, L, sec):
    printTiming(f"({it:,})\tLog-like: {L:,.1f}", sec)


### Append a runtime detail to the log
def logInfo(run, val):
    out = run.get("log")
    if out is not None:
        out(val)


### Report optimizer termination
def printStatus(status):
    if status == "converged":
        print("Converged!")
    elif status == "iteration limit":
        print("Iteration limit reached.")
    elif status == "numerical failure":
        print("Numerical failure. Returning the best accepted estimate.")
    else:
        print("Optimization stalled. Returning the best accepted estimate.")


### Log and return the optimizer result
def finishRun(run, L, n, conv, status, sec):
    logInfo(run, f"Optimizer status: {status}")
    logInfo(run, f"Optimizer iterations: {n:,}")
    logInfo(run, f"Optimizer elapsed: {sec:,.1f} s")
    if not run.get("quiet", False):
        printStatus(status)
        print(f"Final log-likelihood: {L:,.1f}")
    return {
        "like": L,
        "iter": n,
        "conv": bool(conv and status == "converged"),
        "status": status,
        "elapsed": sec,
    }


### Apply two full EM maps and one QN jump
def quasi(G, P0, Q0, T, P1, P2, Q1, Q2, y):
    M = genotypeShape(G)[0]

    # First EM map
    kernels.accelP(G, P0, P1, Q0, T)
    kernels.accelQ(Q0, Q1, T, M)
    if y is not None:
        kernels.superQ(Q1, y)

    # Second EM map
    kernels.accelP(G, P1, P2, Q1, T)
    kernels.accelQ(Q1, Q2, T, M)
    if y is not None:
        kernels.superQ(Q2, y)

    # QN jump
    kernels.jumpP(P0, P1, P2)
    kernels.jumpQ(Q0, Q1, Q2)
    if y is not None:
        kernels.superQ(Q0, y)


### Apply one QN jump to a shuffled marker batch
def batQuasi(G, P0, Q0, T, P1, P2, Q1, Q2, s, y):
    M = s.shape[0]

    # First marker-batch EM map
    kernels.batchP(G, P0, P1, Q0, T, s)
    kernels.accelQ(Q0, Q1, T, M)
    if y is not None:
        kernels.superQ(Q1, y)

    # Second marker-batch EM map
    kernels.batchP(G, P1, P2, Q1, T, s)
    kernels.accelQ(Q1, Q2, T, M)
    if y is not None:
        kernels.superQ(Q2, y)

    # QN jump
    kernels.jumpB(P0, P1, P2, s)
    kernels.jumpQ(Q0, Q1, Q2)
    if y is not None:
        kernels.superQ(Q0, y)


### Apply one full-data QN map with fixed P
def qQuasi(G, P, Q, T, Q1, Q2):
    M = genotypeShape(G)[0]

    # First fixed-P EM map
    kernels.stepQ(G, P, Q, T)
    kernels.accelQ(Q, Q1, T, M)

    # Second fixed-P EM map and QN jump
    kernels.stepQ(G, P, Q1, T)
    kernels.accelQ(Q1, Q2, T, M)
    kernels.jumpQ(Q, Q1, Q2)


### Apply one marker-batch QN map with fixed P
def qBatQuasi(G, P, Q, T, Q1, Q2, s):
    M = s.shape[0]

    # First marker-batch EM map
    kernels.stepBatchQ(G, P, Q, T, s)
    kernels.accelQ(Q, Q1, T, M)

    # Second marker-batch EM map and QN jump
    kernels.stepBatchQ(G, P, Q1, T, s)
    kernels.accelQ(Q1, Q2, T, M)
    kernels.jumpQ(Q, Q1, Q2)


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
def _bootstrapStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, M, L, fixed=False):
    if fixed:
        kernels.stepBatchW(G, P, Q, T, u, w)
    else:
        kernels.batchW(G, P, P1, Q, T, u, w)
    kernels.accelQ(Q, Q1, T, M)
    if y is not None:
        kernels.superQ(Q1, y)
    L1 = kernels.loglikeWeighted(G, P if fixed else P1, Q1, u, w)
    if not np.isfinite(L1):
        return L
    if fixed:
        kernels.stepBatchW(G, P, Q1, T, u, w)
    else:
        kernels.batchW(G, P1, P2, Q1, T, u, w)
    kernels.accelQ(Q1, Q2, T, M)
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
        return L1
    return L


### Estimate Q standard errors from moving-block refits
def bootRun(G, P0, Q0, y, rng, run):
    M = genotypeShape(G)[0]
    B, h = run["boot"], run["block"]
    if B < 2:
        raise ValueError("Bootstrap uncertainty requires at least two replicates")
    fixed = run.get("fixed", False)
    if fixed:
        P = P0
        P1 = P2 = None
    else:
        P, P1, P2 = np.empty_like(P0), np.empty_like(P0), np.empty_like(P0)
    Q, Q1, Q2 = np.empty_like(Q0), np.empty_like(Q0), np.empty_like(Q0)
    T = np.zeros_like(Q0)
    avg, var = np.zeros_like(Q0), np.zeros_like(Q0)

    # Reuse one genome-length weight buffer
    w_buf = np.empty(M, dtype=np.uint32)
    chrom = run.get("chrom")

    print(f"\nBootstrap uncertainty using {B:,} replicates.")
    print(
        f"Block length: {h:,} SNPs | Warm refit iterations: "
        f"{run.get('boot_iter', defaults.BOOT_ITERATIONS):,} | Backend: CPU."
    )
    print(f"Bootstrap replicates: 0/{B:,}", end="", flush=True)
    ts = time()
    for r in range(1, B + 1):
        u, w = bootWeights(M, h, rng, chrom, w_buf)
        np.copyto(Q, Q0)
        if not fixed:
            np.copyto(P, P0)
        L = kernels.loglikeWeighted(G, P, Q, u, w)
        if not np.isfinite(L):
            raise ValueError("Bootstrap initial weighted likelihood must be finite")
        for _ in range(run.get("boot_iter", defaults.BOOT_ITERATIONS)):
            L = _bootstrapStep(G, P, Q, T, P1, P2, Q1, Q2, u, w, y, M, L, fixed)

        # Update Q variance without retaining replicates
        np.subtract(Q, avg, out=Q1)
        np.multiply(Q1, 1.0 / r, out=Q2)
        np.add(avg, Q2, out=avg)
        np.subtract(Q, avg, out=Q2)
        np.multiply(Q1, Q2, out=Q1)
        np.add(var, Q1, out=var)
        if r % defaults.BOOT_PROGRESS == 0 or r == B:
            print(f"\rBootstrap replicates: {r:,}/{B:,}", end="", flush=True)

    sec = time() - ts
    printTiming("Bootstrap complete.", sec, replace=True)
    layout = "one ordered marker stream" if chrom is None else f"{len(chrom):,} chromosomes"
    logInfo(
        run,
        f"Bootstrap uncertainty: {sec:,.1f} s | {B:,} replicates | {h:,} SNP blocks | "
        f"{layout} | {run.get('boot_iter', defaults.BOOT_ITERATIONS):,} warm refit iterations | CPU",
    )
    var *= 1.0 / (B - 1)
    np.maximum(var, 0.0, out=var)
    np.sqrt(var, out=var)
    return var


### Allocate one bounded float32 ZAL multisecant state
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
def _zalProducts(UP, VP, UQ, VQ, j):
    n = UP.shape[0]
    A = np.empty((n, n))
    b = np.empty(n)
    if not kernels.zalProducts(UP, VP, UQ, VQ, A, b, j):
        raise ValueError("ZAL products require history depth <= 3")
    return A, b


### Apply one bounded multisecant correction
def _zalCorrect(X, V, a, nrm=False):
    x = X.reshape(-1)
    if x.size == 0:
        return
    V = V.reshape(V.shape[0], -1)
    a = np.asarray(a, dtype=V.dtype)
    if nrm:
        kernels.zalCorrectQ(V, X, a)
    else:
        kernels.zalCorrectP(V, a, x)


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
def _zalExtrapolate(P, Q, P1, P2, Q1, Q2, S, y=None):
    # Store the newest secants in the history ring
    i = S["i"]
    np.subtract(P1, P, out=S["up"][i])
    np.subtract(P2, P1, out=S["vp"][i])
    np.subtract(Q1, Q, out=S["uq"][i])
    np.subtract(Q2, Q1, out=S["vq"][i])
    S["i"] = (i + 1) % S["d"]
    S["n"] = min(S["n"] + 1, S["d"])

    n = S["n"]
    UP = S["up"][:n].reshape(n, -1)
    VP = S["vp"][:n].reshape(n, -1)
    UQ = S["uq"][:n].reshape(n, -1)
    VQ = S["vq"][:n].reshape(n, -1)
    A, b = _zalProducts(UP, VP, UQ, VQ, min(i, n - 1))

    a = _zalSolve(A, b)
    if a is None:
        zalRestart(S)
        return False

    _zalCorrect(P1, S["vp"][:n], a)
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
    n_chunk=defaults.SQP_SAMPLE_CHUNK,
    stream_q=False,
    p32=False,
    q32=False,
    fixed=False,
):
    K = Q.shape[1]
    if K > defaults.SQP_MAX_COMPONENTS:
        raise ValueError(f"SQP currently supports K <= {defaults.SQP_MAX_COMPONENTS}")
    m_chunk = defaults.sqpMarkerChunk(P.shape[0], K, m_chunk, p32)

    # Bound Q statistics when their full workspace would be excessive
    if stream_q:
        b = (K * K + K) * (12 if q32 else 8)
        N = max(1, defaults.SQP_STREAM_WORKSPACE_BYTES // b)
        n_chunk = min(Q.shape[0], N)
    else:
        n_chunk = min(Q.shape[0], n_chunk)

    # The trailing K - 1 vectors span the simplex tangent space
    B = simplexBasis(K)

    # Omit P curvature buffers in projection mode
    S = {
        "m": m_chunk,
        "n": n_chunk,
        "stream": stream_q,
        "B": B,
        "hp": None if fixed else np.empty((m_chunk, K, K)),
        "gp": None if fixed else np.empty((m_chunk, K)),
        "hq": np.empty((n_chunk, K, K)),
        "gq": np.empty((n_chunk, K)),
    }
    if p32 and not fixed:
        S.update(
            {
                "hp32": np.empty((m_chunk, K, K), dtype=np.float32),
                "gp32": np.empty((m_chunk, K), dtype=np.float32),
            }
        )
    if q32:
        S.update(
            {
                "hq32": np.empty((n_chunk, K, K), dtype=np.float32),
                "gq32": np.empty((n_chunk, K), dtype=np.float32),
            }
        )
    return S


### Apply marker-major Q updates in sample shards
def _sqpQStreamPacked(G, P, Q, Q_out, S, q32=False, q_block=defaults.CPU_SQP_MARKER_BLOCK):
    B, N = G["data"], G["samples"]
    f, n, s = (G["fold"], G["folds"], G["fold_seed"]) if isFoldMasked(G) else (-1, 1, 0)
    c = S["n"]
    for b in range(0, Q.shape[0], c):
        e = min(b + c, Q.shape[0])
        q = e - b
        if q32:
            sqp.updateQStreamPackedFP32(
                B,
                S["hq32"][:q],
                S["gq32"][:q],
                Q[b:e],
                Q_out[b:e],
                P,
                S["hq"][:q],
                S["gq"][:q],
                S["B"],
                b,
                q_block,
            )
        else:
            sqp.updateQStreamPacked(
                B, Q[b:e], Q_out[b:e], P, S["hq"][:q], S["gq"][:q], S["B"], N, b, f, n, s
            )


### Apply one bounded sequential Q/P quadratic map
def sqpMap(
    G,
    P,
    Q,
    P_out,
    Q_out,
    S,
    y=None,
    p32=False,
    p_block=defaults.CPU_SQP_SAMPLE_BLOCK,
    q32=False,
    q_block=defaults.CPU_SQP_MARKER_BLOCK,
):
    pack = isPacked(G)
    if pack:
        B, N = G["data"], G["samples"]
        mask = isFoldMasked(G)
        if mask:
            f, n, s = G["fold"], G["folds"], G["fold_seed"]
    if (p32 or q32) and (not pack or mask):
        raise ValueError("Mixed CPU SQP requires unmasked packed genotypes")
    if (p32 and p_block < 1) or (q32 and q_block < 1):
        raise ValueError("Mixed CPU SQP requires positive statistic blocks")

    # Update Q in sample shards before updating P in marker shards
    if pack and S["stream"]:
        _sqpQStreamPacked(G, P, Q, Q_out, S, q32, q_block)
    else:
        c = S["n"]
        for b in range(0, Q.shape[0], c):
            e = min(b + c, Q.shape[0])
            q = e - b
            if pack:
                if mask:
                    sqp.updateQPackedFold(
                        B, Q[b:e], Q_out[b:e], P, S["hq"][:q], S["gq"][:q], S["B"], N, b, f, n, s
                    )
                elif q32:
                    sqp.updateQPackedFP32(
                        B,
                        S["hq32"][:q],
                        S["gq32"][:q],
                        Q[b:e],
                        Q_out[b:e],
                        P,
                        S["hq"][:q],
                        S["gq"][:q],
                        S["B"],
                        b,
                        q_block,
                    )
                else:
                    sqp.updateQPacked(
                        B, Q[b:e], Q_out[b:e], P, S["hq"][:q], S["gq"][:q], S["B"], N, b
                    )
            else:
                sqp.updateQ(G, Q[b:e], Q_out[b:e], P, S["hq"][:q], S["gq"][:q], S["B"], b)
    if y is not None:
        kernels.superQ(Q_out, y)
    if P_out is None:
        return

    c = S["m"]
    for b in range(0, P.shape[0], c):
        e = min(b + c, P.shape[0])
        m = e - b
        if pack:
            if p32:
                sqp.updatePPackedFP32(
                    B[b:e],
                    S["hp32"][:m],
                    S["gp32"][:m],
                    Q_out,
                    P[b:e],
                    P_out[b:e],
                    S["hp"][:m],
                    S["gp"][:m],
                    N,
                    p_block,
                )
            elif mask:
                sqp.updatePPackedFold(
                    B[b:e], Q_out, P[b:e], P_out[b:e], S["hp"][:m], S["gp"][:m], N, b, f, n, s
                )
            else:
                sqp.updatePPacked(B[b:e], Q_out, P[b:e], P_out[b:e], S["hp"][:m], S["gp"][:m], N)
        else:
            sqp.updateP(G[b:e], Q_out, P[b:e], P_out[b:e], S["hp"][:m], S["gp"][:m])


### Apply two SQP maps and one ZAL proposal
def sqpZal(
    G,
    P,
    Q,
    P1,
    P2,
    Q1,
    Q2,
    S,
    Z,
    y=None,
    p32=False,
    p_block=defaults.CPU_SQP_SAMPLE_BLOCK,
    q32=False,
    q_block=defaults.CPU_SQP_MARKER_BLOCK,
):
    # First SQP map
    sqpMap(G, P, Q, P1, Q1, S, y, p32, p_block, q32, q_block)

    # Second SQP map
    sqpMap(G, P if P1 is None else P1, Q1, P2, Q2, S, y, p32, p_block, q32, q_block)

    # ZAL extrapolation
    if P1 is None:
        E = Z["up"][0]
        return _zalExtrapolate(E, Q, E, E, Q1, Q2, Z)
    return _zalExtrapolate(P, Q, P1, P2, Q1, Q2, Z, y)


### Select the matching exact likelihood kernel
def _loglike(G, q_nrm):
    M = genotypeShape(G)[0]
    return kernels.loglikeMissing if np.min(q_nrm) < 2.0 * float(M) else kernels.loglike


### Form and exactly score one safeguarded proposal
def _sqpCandidate(
    G,
    P,
    Q,
    P1,
    P2,
    Q1,
    Q2,
    S,
    Z,
    like,
    L,
    fixed,
    y=None,
    p32=False,
    p_block=defaults.CPU_SQP_SAMPLE_BLOCK,
    q32=False,
    q_block=defaults.CPU_SQP_MARKER_BLOCK,
):
    ok = sqpZal(G, P, Q, P1, P2, Q1, Q2, S, Z, y, p32, p_block, q32, q_block)
    A, B = (P, Q1) if fixed else (P1, Q1)
    L1 = like(G, A, B) if ok else float("-inf")

    # Fall back to SQP if ZAL gives no safe gain
    if not ok or not scoreImproves(L1, L):
        A, B = (P, Q2) if fixed else (P2, Q2)
        L1 = like(G, A, B)
        zalRestart(Z)
    return A, B, L1


### Run joint or fixed-P SQP/ZAL optimization
def sqpRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False):
    kernels.validateOptimizerState(G, P, Q, q_nrm, y, fixed)
    n_it, tole, check = run["iter"], run["tole"], run["check"]
    nrm = kernels.stoppingCount(G, q_nrm)
    like = _loglike(G, q_nrm)
    R_P, R_Q = P, Q
    E = np.empty((0, Q.shape[1]), dtype=Q.dtype)
    P1, P2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
    Q1, Q2 = np.empty_like(Q), np.empty_like(Q)
    n_mixed = defaults.sqpApproximateIterations(Q.shape[1])
    n_tail = defaults.SQP_EXACT_POLISH_ITERATIONS
    off = run.get("off", 0)

    # Use approximate statistics for large unmasked packed fits
    if (
        off
        or not isPacked(G)
        or isFoldMasked(G)
        or (fixed and Q.shape[1] > 16)
        or np.prod(genotypeShape(G), dtype=np.int64) < defaults.FULL_MAP_CROSSOVER
    ):
        n_mixed = 0
    n_mixed = min(n_mixed, max(0, n_it - n_tail))
    apx = n_mixed > 0
    stream_q = preferStreamedQ(G)
    p32 = apx and not fixed
    q32 = apx and Q.shape[1] <= 16 and (stream_q or fixed)

    # Require an exact tail before accepting mixed-precision convergence
    n_exact = n_tail if apx else 1
    S = sqpState(
        E if fixed else P,
        Q,
        run.get("m_chunk", defaults.SQP_MARKER_CHUNK),
        run.get("n_chunk", defaults.SQP_SAMPLE_CHUNK),
        stream_q=stream_q,
        p32=p32,
        q32=q32,
        fixed=fixed,
    )
    Z = zalState(E if fixed else P, Q)
    L = like(G, P, Q) if L0 is None else L0
    if not np.isfinite(L):
        return finishRun(run, L, off, False, "numerical failure", 0.0)
    save = run.get("save")
    last = -1
    if save is not None:
        save(P, Q, L, off)
        last = off
    conv = False
    mode = "Q" if fixed else "Q and P"
    quiet = run.get("quiet", False)
    logInfo(run, f"Optimizer: bounded SQP/ZAL | {mode} | depth {Z['d']:,}")
    logInfo(run, f"Initial log-likelihood: {L:,.1f}")
    if n_mixed:
        mixed = "Q" if fixed else "P/Q" if q32 else "P"
        logInfo(run, f"Precision: float32 {mixed} statistics <= {n_mixed:,} iterations")
    if not quiet:
        print(f"Initial log-like: {L:,.1f}")
        print()
        print(f"Estimating {mode} using bounded SQP/ZAL.")
    ts = time()
    lap = ts
    exact = 0
    T = None
    it = 0
    status = "iteration limit"
    for it in range(1, n_it + 1):
        apx = it <= n_mixed
        rescued = False
        A1, B1, L1 = _sqpCandidate(
            G, P, Q, P1, P2, Q1, Q2, S, Z, like, L, fixed, y, p32=apx and not fixed, q32=apx and q32
        )

        # Retry a stalled or unsafe mixed-precision map with exact statistics
        if apx and not scoreImproves(L1, L):
            zalRestart(Z)
            A1, B1, L1 = _sqpCandidate(G, P, Q, P1, P2, Q1, Q2, S, Z, like, L, fixed, y)
            apx = False
            n_mixed = it - 1

        # Check the base SQP map before accepting a small ZAL gain
        if B1 is Q1 and scoreImproves(L1, L) and L1 - L <= tole * nrm:
            A2 = P if fixed else P2
            L2 = like(G, A2, Q2)
            if scoreImproves(L2, L1):
                A1, B1, L1 = A2, Q2, L2
                zalRestart(Z)
        if not scoreImproves(L1, L):

            # Try the scalar EM/QN map before declaring a quadratic stall
            rescued = True
            if T is None:
                T = np.zeros_like(Q)
            if fixed:
                L1, first = _likelihoodQCandidate(G, P, Q, Q1, Q2, T, like, L)
                A1, B1 = P, Q1 if first else Q2
            else:
                L1, first = _likelihoodCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y)
                A1, B1 = (P1, Q1) if first else (P2, Q2)
        if not np.isfinite(L1) or L1 < L:
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = L1 - L

        # Rotate accepted and scratch buffers
        A0, B0 = P, Q
        P, Q = A1, B1
        if B1 is Q1:
            Q1 = B0
            if not fixed:
                P1 = A0
        else:
            Q2 = B0
            if not fixed:
                P2 = A0
        L = L1
        exact = 0 if apx else exact + 1

        # Confirm a small SQP gain against the independent EM/QN map.
        if not apx and not rescued and exact >= n_exact and dL <= tole * nrm:
            if T is None:
                T = np.zeros_like(Q)
            if fixed:
                L1, first = _likelihoodQCandidate(G, P, Q, Q1, Q2, T, like, L)
            else:
                L1, first = _likelihoodCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y)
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
                logInfo(run, f"Iteration {off + it:,}: accepted final EM/QN improvement")
        n = off + it
        if save is not None and n % defaults.CHECKPOINT_INTERVAL == 0:
            save(P, Q, L, n)
            last = n
        if it == 1 or it % check == 0:
            now = time()
            if not quiet:
                printProgress(n, L, now - lap)
            lap = now
        below = dL <= tole * nrm

        # Switch to float64 when mixed gains become small
        if apx and below:
            n_mixed = it
            zalRestart(Z)
            logInfo(run, f"Iteration {n:,}: switching to float64 SQP statistics (small gain)")
        if not apx and exact >= n_exact and below:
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


### Form and score one safeguarded scalar EM/QN proposal
def _likelihoodCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y):
    M = genotypeShape(G)[0]
    kernels.accelP(G, P, P1, Q, T)
    kernels.accelQ(Q, Q1, T, M)
    if y is not None:
        kernels.superQ(Q1, y)
    kernels.accelP(G, P1, P2, Q1, T)
    kernels.accelQ(Q1, Q2, T, M)
    if y is not None:
        kernels.superQ(Q2, y)

    kernels.extrapolateP(P, P1, P2)
    kernels.extrapolateQ(Q, Q1, Q2)
    if y is not None:
        kernels.superQ(Q1, y)
    L1 = like(G, P1, Q1)
    first = scoreImproves(L1, L)
    if not first:
        L1 = like(G, P2, Q2)
    return L1, first


### Form and score one safeguarded fixed-P scalar proposal
def _likelihoodQCandidate(G, P, Q, Q1, Q2, T, like, L):
    M = genotypeShape(G)[0]
    kernels.stepQ(G, P, Q, T)
    kernels.accelQ(Q, Q1, T, M)
    kernels.stepQ(G, P, Q1, T)
    kernels.accelQ(Q1, Q2, T, M)
    kernels.extrapolateQ(Q, Q1, Q2)
    L1 = like(G, P, Q1)
    first = scoreImproves(L1, L)
    if not first:
        L1 = like(G, P, Q2)
    return L1, first


### Form and exactly safeguard one CPU observed-information proposal
def _likelihoodObservedCandidate(G, P, Q, P1, P2, Q1, Q2, S, like, L, y=None, fixed=False):
    gl = G["data"]
    r = defaults.LIKELIHOOD_TRUST_RADIUS
    mask = isFoldMasked(G)
    f, n_fold, seed = (G["fold"], G["folds"], G["fold_seed"]) if mask else (-1, 1, 0)

    # Form both parameter blocks from the same accepted state
    c = S["n"]
    stream = S["stream"]
    q_map = sqp.updateLikelihoodQStream if stream else sqp.updateLikelihoodQ
    for b in range(0, Q.shape[0], c):
        e = min(b + c, Q.shape[0])
        n = e - b

        # Keep the source contiguous; b selects the Q shard
        q_map(
            gl if stream else gl[:, b:e],
            Q[b:e],
            Q1[b:e],
            P,
            S["hq"][:n],
            S["gq"][:n],
            S["B"],
            r,
            Q.shape[0],
            b,
            f,
            n_fold,
            seed,
        )
    if y is not None:
        kernels.superQ(Q1, y)
    if not fixed:
        c = S["m"]
        for b in range(0, P.shape[0], c):
            e = min(b + c, P.shape[0])
            m = e - b
            sqp.updateLikelihoodP(
                gl[b:e], Q, P[b:e], P1[b:e], S["hp"][:m], S["gp"][:m], r, b, f, n_fold, seed
            )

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


### Run safeguarded observed-information likelihood optimization
def likelihoodRun(G, P, Q, q_nrm, y, run, L0=None, fixed=False):
    kernels.validateOptimizerState(G, P, Q, q_nrm, y, fixed, likelihood=True)
    n_it, tole, check = run["iter"], run["tole"], run["check"]
    off = run.get("off", 0)
    nrm = kernels.stoppingCount(G, q_nrm)
    like = kernels.loglike
    R_P, R_Q = P, Q
    P1, P2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
    Q1, Q2 = np.empty_like(Q), np.empty_like(Q)
    T = None

    # Larger K retains the stack-safe scalar EM/QN optimizer
    S = (
        None
        if Q.shape[1] > defaults.SQP_MAX_COMPONENTS
        else sqpState(
            P,
            Q,
            run.get("m_chunk", defaults.SQP_MARKER_CHUNK),
            run.get("n_chunk", defaults.SQP_SAMPLE_CHUNK),
            stream_q=Q.shape[0] >= defaults.LIKELIHOOD_STREAM_MIN_SAMPLES,
            fixed=fixed,
        )
    )
    L = like(G, P, Q) if L0 is None else float(L0)
    if not np.isfinite(L):
        return finishRun(run, L, off, False, "numerical failure", 0.0)
    save = run.get("save")
    last = -1
    if save is not None:
        save(P, Q, L, off)
        last = off

    method = (
        "observed-information trust steps | scalar-QN fallback"
        if S is not None
        else "likelihood EM/scalar QN"
    )
    if fixed:
        method = f"fixed-P {method}"
    quiet = run.get("quiet", False)
    logInfo(run, f"Optimizer: {method}")
    logInfo(run, f"Initial log-likelihood: {L:,.1f}")
    if not quiet:
        print(f"Initial log-like: {L:,.1f}")
        print()
        target = "Q" if fixed else "Q and P"
        print(f"Estimating {target} from genotype likelihoods.")
    ts = time()
    lap = ts
    conv = False
    done = 0
    status = "iteration limit"
    win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
    win_n, win_L = 0, L
    for it in range(1, n_it + 1):
        done = it
        if S is None:
            if T is None:
                T = np.zeros_like(Q)
            if fixed:
                L1, first = _likelihoodQCandidate(G, P, Q, Q1, Q2, T, like, L)
            else:
                L1, first = _likelihoodCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y)
        else:
            L1, first = _likelihoodObservedCandidate(G, P, Q, P1, P2, Q1, Q2, S, like, L, y, fixed)
            if not scoreImproves(L1, L):
                if T is None:
                    T = np.zeros_like(Q)
                if fixed:
                    L1, first = _likelihoodQCandidate(G, P, Q, Q1, Q2, T, like, L)
                else:
                    L1, first = _likelihoodCandidate(G, P, Q, P1, P2, Q1, Q2, T, like, L, y)
        if not np.isfinite(L1) or L1 < L:
            status = "numerical failure" if not np.isfinite(L1) else "stalled optimization"
            break

        dL = L1 - L

        # Rotate accepted and proposal buffers without allocating
        q0 = Q
        if first:
            if not fixed:
                P, P1 = P1, P
            Q, Q1 = Q1, q0
        else:
            if not fixed:
                P, P2 = P2, P
            Q, Q2 = Q2, q0
        L = L1
        n = off + it
        if save is not None and n % defaults.CHECKPOINT_INTERVAL == 0:
            save(P, Q, L, n)
            last = n
        if it % check == 0:
            now = time()
            if not quiet:
                printProgress(n, L, now - lap)
            lap = now

        # Average convergence over a window of accepted exact scores
        if win_n == 0:
            win_L = L - dL
        win_n += 1
        if win_n == win:
            if L - win_L <= win * tole * nrm:
                conv = True
                status = "converged"
                break
            win_n = 0

    if not fixed and P is not R_P:
        R_P[:] = P
    if Q is not R_Q:
        R_Q[:] = Q
    n = off + done
    if save is not None and n != last:
        save(R_P, R_Q, L, n)
    sec = time() - ts
    return finishRun(run, L, n, conv, status, sec)


### Run joint or fixed-frequency ancestry optimization
def hybridRun(G, P, Q, q_nrm, y, rng, run, fixed=False):
    M = genotypeShape(G)[0]
    resumed = bool(run.get("off", 0))
    gl = isLikelihood(G)
    warm = gl or defaults.useBatchWarm(M, Q.shape[0], fixed)
    W = (
        0
        if resumed or run.get("gpu") or not warm
        else run.get("hybrid_warm_iterations", defaults.hybridWarmIterations(gl))
    )
    m0 = run.get("hybrid_min_block_markers", defaults.HYBRID_MIN_BLOCK_MARKERS)
    B = defaults.hybridBatches(M, run.get("batches", defaults.HYBRID_BATCHES), m0)
    like = _loglike(G, q_nrm)
    L = None
    quiet = run.get("quiet", False)
    if W > 0 and B > 1:
        P1, P2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
        Q1, Q2 = np.empty_like(Q), np.empty_like(Q)
        T = np.zeros_like(Q)

        # Keep P/Q for rollback if warm-up fails
        P0 = None if fixed else P.copy()
        Q0 = Q.copy()

        # Reuse indices for one marker window
        c = (M + B - 1) // B
        s = np.arange(c, dtype=np.uint32)
        order = np.arange(B, dtype=np.uint32)
        L = like(G, P, Q)
        unit = "epoch" if W == 1 else "epochs"
        desc = f"Mini-batch QN warm-up ({W:,} {unit})"
        logInfo(run, f"Warm-up: {B:,} marker windows | {W:,} {unit}")
        if not quiet:
            print(f"{desc}.", end="", flush=True)
        ts = time()
        off = 0
        for w in range(1, W + 1):
            lap = time()
            rng.shuffle(order)
            for z in order:
                b = int(z)
                i, j = b * M // B, (b + 1) * M // B
                s += np.uint32((i - off) % (1 << 32))
                off = i
                x = s[: j - i]
                if fixed:
                    qBatQuasi(G, P, Q, T, Q1, Q2, x)
                else:
                    batQuasi(G, P, Q, T, P1, P2, Q1, Q2, x, y)
            logInfo(run, f"Warm epoch {w:,}: {time() - lap:,.1f} s")

        # Accept the complete warm phase only after one exact full-data score
        L1 = like(G, P, Q)
        sec = time() - ts
        if not quiet:
            printTiming(f"{desc}.", sec, replace=True)
        if not np.isfinite(L1) or L1 < L:
            if not fixed:
                P[:] = P0
            Q[:] = Q0
            logInfo(run, "Warm-up result: rejected | checkpoint restored")
            if not quiet:
                print("Warm-up rejected. Restored the initial estimate.")
        else:
            L = L1
            logInfo(run, f"Warm-up result: accepted | log-likelihood {L:,.1f}")
        del P1, P2, Q1, Q2, T, P0, Q0, s, order

    # Reuse the accepted warm-up score
    L0 = L if L is not None else run.get("L0")
    if run.get("gpu"):
        from fastmixture2 import gpu

        if gl:
            return gpu.likelihoodRun(G, P, Q, q_nrm, y, run, L0=L0, rng=rng, fixed=fixed)
        return gpu.sqpRun(G, P, Q, q_nrm, y, run, L0=L0, rng=rng, fixed=fixed)
    if gl:
        return likelihoodRun(G, P, Q, q_nrm, y, run, L0=L0, fixed=fixed)
    return sqpRun(G, P, Q, q_nrm, y, run, L0=L0, fixed=fixed)
