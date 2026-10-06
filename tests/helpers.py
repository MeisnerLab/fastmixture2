"""Deterministic input fixtures and shared numerical checks."""

__author__ = "Jonas Meisner"

import gzip
import sys
import unittest

import numpy as np

from fastmixture2 import defaults, functions, gpu, kernels, sqp
from fastmixture2.kernels import isFoldMasked, packedGenotypes


### Apply BLAS likelihood Q statistics with explicit shard metadata
def blasLikelihoodQ(L, Q, out, P, hess, grad, B, radius, samples=0, n0=0, fold=-1, folds=1, seed=0):
    pool, work = sqp.blasWorkspace(Q.shape[1], P.shape[0], Q.shape[0], fixed=True)
    G = np.empty((0, 0), dtype=np.uint8)
    with pool.limit(limits=1, user_api="blas"):
        sqp.updateBlas(
            G,
            L,
            P,
            Q,
            out,
            hess,
            grad,
            B,
            work,
            True,
            True,
            samples or L.shape[1],
            n0=n0,
            fold=fold,
            folds=folds,
            seed=seed,
            radius=radius,
        )


### Apply independent native statistics for BLAS regression checks
def nativeSqpMap(G, P, Q, P_out, Q_out, S, y=None, score=False):
    ll = kernels.loglikeMissing(G, P, Q) if score else None
    gl = kernels.isLikelihood(G)
    kernels.validateStorage(G)
    data = G["data"]
    f, n, seed = kernels._mask(G)
    N = Q.shape[0]
    r = defaults.LIKELIHOOD_TRUST_RADIUS
    for b in range(0, N, S["n"]):
        e = min(b + S["n"], N)
        h, g = S["hq"][: e - b], S["gq"][: e - b]
        if gl:
            sqp.updateLikelihoodQ(data, Q[b:e], Q_out[b:e], P, h, g, S["B"], r, N, b, f, n, seed)
        else:
            sqp.updateQPackedFold(data, Q[b:e], Q_out[b:e], P, h, g, S["B"], N, b, f, n, seed)
    if y is not None:
        kernels.superQ(Q_out, y)
    if P_out is None:
        return ll
    for b in range(0, P.shape[0], S["m"]):
        e = min(b + S["m"], P.shape[0])
        h, g = S["hp"][: e - b], S["gp"][: e - b]
        if gl:
            sqp.updateLikelihoodP(data[b:e], Q_out, P[b:e], P_out[b:e], h, g, r, b, f, n, seed)
        else:
            sqp.updatePPackedFold(data[b:e], Q_out, P[b:e], P_out[b:e], h, g, N, b, f, n, seed)
    return ll


### Build a deterministic optimizer fixture
def makeFixture():
    rng = np.random.default_rng(19)
    M, N, K = 240, 40, 3
    p_true = rng.uniform(0.1, 0.9, (M, K))
    q_true = rng.dirichlet(np.ones(K), N)
    G = rng.binomial(2, p_true @ q_true.T).astype(np.uint8)
    P = rng.uniform(0.2, 0.8, (M, K))
    Q = rng.dirichlet(np.ones(K), N)
    block = np.arange(0, M, 2, dtype=np.uint32)
    return M, N, K, G, P, Q, block


### Encode one decoded test matrix with PLINK BED codes
def packGenotypes(G):
    M, N = G.shape
    code = np.ones((M, (N + 3) // 4, 4), dtype=np.uint8)
    recode = np.zeros(10, dtype=np.uint8)
    recode[[0, 1, 2, 9]] = (3, 2, 0, 1)
    code.reshape(M, -1)[:, :N] = recode[G]
    B = code[:, :, 0] | code[:, :, 1] << 2 | code[:, :, 2] << 4 | code[:, :, 3] << 6
    return packedGenotypes(B, N)


### Write one packed test matrix as a PLINK trio
def writePlink(pfx, G, fam=None, bim=None):
    M, N = G.shape
    if fam is None:
        fam = "".join(f"F{i} I{i} 0 0 0 -9\n" for i in range(N))
    if bim is None:
        bim = "".join(f"1 rs{i} 0 {i + 1} A C\n" for i in range(M))
    pfx.with_suffix(".fam").write_text(fam)
    pfx.with_suffix(".bim").write_text(bim)
    pfx.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01" + packGenotypes(G)["data"].tobytes())


### Compute the independent entry-level CV assignment
def foldMask(shape, fold, folds, seed):
    x = np.arange(np.prod(shape), dtype=np.uint64).reshape(shape)
    with np.errstate(over="ignore"):
        x += np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    x ^= x >> 31
    if sys.platform == "win32":
        group = x % np.uint64(folds)
    elif folds <= 1 << 32:
        low = (x & np.uint64(0xFFFFFFFF)) * np.uint64(folds)
        group = ((x >> 32) * np.uint64(folds) + (low >> 32)) >> 32
    else:
        group = np.fromiter((int(v) * folds >> 64 for v in x.flat), dtype=np.uint64)
        group = group.reshape(shape)
    return group == fold


### Decode one packed fixture and apply its lazy fold mask
def _unpack(G):
    N = G["samples"]
    shifts = np.arange(4, dtype=np.uint8) * 2
    codes = ((G["data"][:, :, None] >> shifts) & 3).reshape(G["data"].shape[0], -1)
    X = np.array([2, 9, 1, 0], dtype=np.uint8)[codes[:, :N]]
    if isFoldMasked(G):
        X[foldMask(X.shape, G["fold"], G["folds"], G["fold_seed"])] = 9
    return X


### Check P bounds and Q simplex constraints
def assertValid(p, q):
    assert np.all(np.isfinite(p))
    assert np.all(np.isfinite(q))
    assert np.all((p >= 1e-5) & (p <= 1.0 - 1e-5))
    assert np.all((q >= 0.0) & (q <= 1.0))
    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12)


### Compute the dense reference EM map
def referenceEmMap(geno, p, q):
    h = p @ q.T
    g = geno.astype(np.float64)
    d = np.where(geno == 9, 2.0 * h, g)
    a = d / h
    b = (2.0 - d) / (1.0 - h)
    pa = a @ q
    pb = b @ q
    p1 = p * pa / (p * (pa - pb) + pb)
    p1 = np.clip(p1, 1e-5, 1.0 - 1e-5)
    t = (a - b).T @ p + b.sum(axis=0)[:, None]
    q1 = np.clip(q * t / (2.0 * p.shape[0]), 1e-5, 1.0 - 1e-5)
    q1 /= q1.sum(axis=1, keepdims=True)
    return p1, q1


### Run the production bootstrap proposal on weighted or repeated markers
def bootstrapStep(G, P, Q, u, w, fixed=False, y=None):
    p1, p2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
    q1, q2 = np.empty_like(Q), np.empty_like(Q)
    S = functions.sqpState(P, Q, fixed=fixed)
    Z = functions.zalState(P[:0] if fixed else P, Q)
    Z["w"] = np.zeros(P.shape[0], dtype=np.uint32)
    Z["w"][u] = w
    L = kernels.loglikeWeighted(G, P, Q, u, w)
    return functions._bootstrapStep(
        G, P, Q, np.zeros_like(Q), p1, p2, q1, q2, u, w, y, int(w.sum()), S, Z, L, fixed
    )


### Load CUDA for device tests or report a missing device
def loadCupy():
    try:
        return gpu._loadCupy()
    except ValueError as err:
        raise unittest.SkipTest(str(err)) from err


### Use CPU references at mocked CUDA kernel boundaries
def cudaAux(_cp):
    def superQ(_grid, _block, args):
        q, idx, val, n, K = args
        assert n == idx.size and K == q.shape[1]
        y = np.zeros(q.shape[0], dtype=np.uint8)
        y[idx] = val
        kernels.superQ(q, y)

    def blend(_grid, _block, args):
        out, a, b, n, c = args
        assert n == out.size
        kernels.blend(a, b, out, c)

    return {"super_q": superQ, "blend": blend}


### Build deterministic EM inputs for each storage layout
def makeEmFixture(kind, M, N, K):
    if kind not in ("packed", "likelihood"):
        raise ValueError("EM fixtures require packed genotype or likelihood storage")
    rng = np.random.default_rng(7301)
    G = rng.integers(0, 3, (M, N), dtype=np.uint8)
    G[::7, ::9] = 9
    if kind == "packed":
        G = packGenotypes(G)
    elif kind == "likelihood":
        L = rng.random((M, N, 3), dtype=np.float32)
        L /= L.sum(axis=2, keepdims=True)
        L[::5, ::3] = np.float32(1 / 3)
        G = kernels.likelihoodData(L, check=False)
    return G, rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N), rng


### Construct one informative likelihood fixture
def makeLikelihoodFixture(M=120, N=30, K=3):
    rng = np.random.default_rng(71)
    P = rng.uniform(0.1, 0.9, (M, K))
    Q = rng.dirichlet(np.ones(K), N)
    G = rng.binomial(2, P @ Q.T).astype(np.uint8)
    L = np.full((M, N, 3), 0.01, dtype=np.float32)
    np.put_along_axis(L, G[..., None], 0.98, axis=2)
    return G, kernels.likelihoodData(np.ascontiguousarray(L)), P, Q


### Write one small gzipped ANGSD Beagle file
def writeBeagle(path, L):
    M, N = L.shape[:2]
    with gzip.open(path, "wt") as out:
        labels = " ".join(f"i{i} i{i} i{i}" for i in range(N))
        out.write(f"marker allele1 allele2 {labels}\n")
        for j in range(M):
            values = " ".join(str(x) for x in L[j].reshape(-1))
            out.write(f"m{j} A C {values}\n")
