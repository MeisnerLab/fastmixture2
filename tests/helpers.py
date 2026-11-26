"""Deterministic input fixtures and shared numerical checks."""

__author__ = "Jonas Meisner"

import gzip
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from fastmixture2 import defaults, functions, gpu, kernels, sqp, utils
from fastmixture2.kernels import isFoldMasked, packedGenotypes
from fastmixture2.main import setThreads


### CPU-backed device buffers for planner tests
class _CudaArray(np.ndarray):
    def set(self, x, stream=None):
        np.copyto(self, x)

    def get(self, *, out=None):
        if out is not None:
            np.copyto(out, self)
            return out
        return np.array(self, copy=True)


### Allocate one planner test buffer
def cudaEmpty(*args, **kwargs):
    return np.empty(*args, **kwargs).view(_CudaArray)


### Allocate one zero-filled planner test buffer
def cudaZeros(*args, **kwargs):
    return np.zeros(*args, **kwargs).view(_CudaArray)


### Record host-side CUDA event synchronization in planner tests
class FakeEvent:
    def __init__(self, disable_timing=True):
        self.recorded = 0
        self.synced = 0

    def record(self, stream=None):
        self.recorded += 1

    def synchronize(self):
        self.synced += 1


### Record host-side CUDA stream synchronization in planner tests
class FakeStream:
    def __init__(self, non_blocking=True):
        self.waits = 0
        self.synced = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def wait_event(self, event):
        self.waits += 1

    def synchronize(self):
        self.synced += 1


### Track planner allocations without reserving device memory
def cudaMemory(free, total, *, device_attrs=None):
    def empty(shape, dtype=np.float64):
        dims = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(shape)
        dt = np.dtype(dtype)
        size = int(np.prod(dims)) * dt.itemsize
        free[0] -= size
        return SimpleNamespace(shape=dims, dtype=dt, size=int(np.prod(dims)), nbytes=size)

    def emptyLike(arr, dtype=None):
        return empty(arr.shape, arr.dtype if dtype is None else dtype)

    pool = SimpleNamespace(free_all_blocks=MagicMock())
    pinned = SimpleNamespace(free_all_blocks=MagicMock())
    attrs = {} if device_attrs is None else dict(device_attrs)
    runtime = SimpleNamespace(
        memGetInfo=lambda: (free[0], total),
        deviceSynchronize=lambda: None,
        getDeviceProperties=lambda _dev=0: {"name": b"Fake CUDA"},
    )
    cuda = SimpleNamespace(
        runtime=runtime,
        memory=SimpleNamespace(OutOfMemoryError=MemoryError),
        Device=lambda _i=0: SimpleNamespace(id=0, attributes=attrs),
    )
    return SimpleNamespace(
        empty=empty,
        empty_like=emptyLike,
        zeros=empty,
        zeros_like=emptyLike,
        asarray=np.asarray,
        uint8=np.uint8,
        uint32=np.uint32,
        int32=np.int32,
        int64=np.int64,
        uint64=np.uint64,
        float32=np.float32,
        float64=np.float64,
        cuda=cuda,
        get_default_memory_pool=lambda: pool,
        get_default_pinned_memory_pool=lambda: pinned,
    )


### Build a mock CuPy namespace with memory pools and runtime stubs
def fakeCupy(free=16 << 30, total=16 << 30, *, array_empty=False, device_attrs=None, **overrides):
    pool = MagicMock()
    pinned = MagicMock()
    attrs = {} if device_attrs is None else dict(device_attrs)
    runtime = SimpleNamespace(
        memGetInfo=lambda: (free, total),
        deviceSynchronize=lambda: None,
        getDeviceProperties=lambda _dev=0: {"name": b"Fake CUDA"},
    )
    cuda = SimpleNamespace(
        runtime=runtime,
        memory=SimpleNamespace(OutOfMemoryError=MemoryError),
        Device=lambda _i=0: SimpleNamespace(id=0, attributes=attrs),
        Stream=FakeStream,
        Event=FakeEvent,
        alloc_pinned_memory=lambda n: bytearray(n),
    )
    ns = SimpleNamespace(
        cuda=cuda,
        empty=cudaEmpty if array_empty else np.empty,
        empty_like=(lambda x, dtype=None: cudaEmpty(x.shape, x.dtype if dtype is None else dtype))
        if array_empty
        else np.empty_like,
        zeros=cudaZeros if array_empty else np.zeros,
        zeros_like=np.zeros_like,
        asarray=(lambda x, dtype=None: np.asarray(x, dtype=dtype).view(_CudaArray))
        if array_empty
        else np.asarray,
        ascontiguousarray=np.ascontiguousarray,
        asnumpy=np.asarray,
        copyto=np.copyto,
        arange=np.arange,
        uint8=np.uint8,
        uint32=np.uint32,
        int32=np.int32,
        int64=np.int64,
        uint64=np.uint64,
        float32=np.float32,
        float64=np.float64,
        get_default_memory_pool=lambda: pool,
        get_default_pinned_memory_pool=lambda: pinned,
        RawModule=lambda **kw: SimpleNamespace(get_function=lambda name: MagicMock(name=name)),
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns, pool, pinned


### Load CuPy for a CUDA test and always release device pools on exit
@contextmanager
def cudaSession():
    cp = loadCupy()
    try:
        yield cp
    finally:
        gpu._releaseCuda(cp)


### Temporarily change native thread count and restore it on exit
@contextmanager
def threadLimit(n):
    prev = int(os.environ.get("OMP_NUM_THREADS", "1"))
    setThreads(int(n))
    try:
        yield
    finally:
        setThreads(prev)


### Convert called dosages (0, 1, 2, 9) into one-hot or softened likelihood triplets
def calledToLikelihood(G, eps=0.0):
    M, N = G.shape
    L = np.full((M, N, 3), np.float32(1 / 3), dtype=np.float32)
    obs = G != 9
    if eps == 0.0:
        L[obs] = 0.0
        rows, cols = np.nonzero(obs)
        L[rows, cols, G[rows, cols]] = 1.0
    else:
        L[obs] = np.float32(eps)
        rows, cols = np.nonzero(obs)
        L[rows, cols, G[rows, cols]] = np.float32(1.0 - 2.0 * eps)
    return np.ascontiguousarray(L)


### Save one array as a read-only NumPy memory map
def readonlyMemmap(arr, directory, name="data.npy"):
    path = Path(directory) / name
    np.save(path, arr)
    return np.load(path, mmap_mode="r")


### Restore supervised labels with the actual CUDA normalization
def supervisedQ(cp, Q, y):
    D = {"cp": cp, "np": np, "K": Q.shape[1]}
    gpu._prepareSupervision(D, y)
    q = cp.asarray(Q)
    gpu._superQ(D, q)
    return q.get()


### Compute dense float64 SQP score, curvature, gradient, and packed Hessian
def referenceSqpStats(X, P, Q, q_side, gl=False, fold=None, clip=None):
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    h = P64 @ Q64.T
    if gl:
        h = np.clip(h, 1e-5 if clip is None else clip, 1.0 - (1e-5 if clip is None else clip))
        l0, l1, l2 = np.asarray(X, dtype=np.float64).transpose(2, 0, 1)
        u = 1.0 - h
        a = l0 - 2.0 * l1 + l2
        den = np.maximum(l0 * u * u + 2.0 * l1 * h * u + l2 * h * h, 1e-300)
        c = 2.0 / den
        s = ((l1 - l0) + a * h) * c
        w = s * s - a * c
        flat = (l0 == l1) & (l1 == l2)
        s = np.where(flat, 0.0, s)
        w = np.where(flat, 0.0, w)
    else:
        lim = 1e-10 if clip is None else clip
        h = np.clip(h, lim, 1.0 - lim)
        g = np.asarray(X, dtype=np.float64)
        s = g / h - (2.0 - g) / (1.0 - h)
        w = g / (h * h) + (2.0 - g) / ((1.0 - h) ** 2)
        miss = X == 9
        s = np.where(miss, 0.0, s)
        w = np.where(miss, 0.0, w)
    if fold is not None:
        m = foldMask(h.shape, *fold)
        s = np.where(m, 0.0, s)
        w = np.where(m, 0.0, w)
    x = P64 if q_side else Q64
    i, j = np.triu_indices(x.shape[1])
    grad = (s.T if q_side else s) @ x
    hess = (w.T if q_side else w) @ (x[:, i] * x[:, j])
    return grad, hess


### Apply production CPU statistics with explicit shard metadata
def cpuSqp(X, P, Q, out, hess, grad, q_side, gl=False, B=None, **kw):
    pool, work = sqp.blasWorkspace(
        Q.shape[1], P.shape[0], Q.shape[0], fixed=q_side, score=kw.get("score", False)
    )
    B = functions.simplexBasis(Q.shape[1]) if B is None else B
    N = kw.pop("samples", 0) or (X.shape[1] if gl else Q.shape[0])
    with pool.limit(limits=1, user_api="blas"):
        return sqp.updateBlas(
            None if gl else X,
            X if gl else None,
            P,
            Q,
            out,
            hess,
            grad,
            B,
            work,
            q_side,
            gl,
            N,
            **kw,
        )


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
    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12, rtol=0)


### Compare SVD spectra, subspaces and reconstruction without fixing vector signs
def assertSvd(a, b, atol=2e-6, rtol=2e-6):
    u, s, v = (np.asarray(x, dtype=np.float64) for x in a)
    u0, s0, v0 = (np.asarray(x, dtype=np.float64) for x in b)
    a, b = svdProduct((u, s, v)), svdProduct((u0, s0, v0))
    np.testing.assert_allclose(s, s0, atol=atol, rtol=rtol)
    for x, y in ((u, u0), (v, v0)):
        np.testing.assert_allclose(x @ x.T, y @ y.T, atol=atol, rtol=rtol)
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


### Reconstruct stored SVD factors without adding FP32 product rounding
def svdProduct(factors):
    u, s, v = (np.asarray(x, dtype=np.float64) for x in factors)
    if not all(np.all(np.isfinite(x)) for x in (u, s, v)):
        raise AssertionError("SVD factors must be finite")
    return (u * s) @ v.T


### Check indexed GL rounding before sharing centered SVD input
def sharedCenter(G):
    center = utils._centeredChunk

    def decode(X, out, f, b, s=None):
        center(X, out, f, b, s)
        if kernels.isLikelihood(X) and s is not None:
            ref = np.empty_like(out)
            center(G, ref, G["freq"], b)
            np.testing.assert_allclose(out, ref, atol=4 * np.finfo(np.float32).eps, rtol=0)
            np.copyto(out, ref)

    return decode


### Check independent FP32 SVDs before sharing inputs to real ALS maps
def sharedAls():
    als, factors = utils.factorALS, []

    def factor(U, S, V, *args, **kw):
        if factors:
            np.testing.assert_allclose(
                svdProduct((U, S, V)), svdProduct(factors), atol=2e-6, rtol=2e-6
            )
        else:
            factors.extend((U.copy(), S.copy(), V.copy()))
        return als(*factors, *args, **kw)

    return factor


### Compute an observed-entry reference EM map
def referenceEmMap(geno, p, q):
    h = p @ q.T
    if geno.ndim == 3:
        h = np.clip(h, 1e-5, 1.0 - 1e-5)
        l0, l1, l2 = geno.astype(np.float64).transpose(2, 0, 1)
        obs = (l0 != l1) | (l1 != l2)
        u = 1.0 - h
        w0, w1, w2 = l0 * u * u, 2.0 * l1 * h * u, l2 * h * h
        den = np.maximum(w0 + w1 + w2, 1e-300)
        a = (w1 + 2.0 * w2) / (den * h)
        b = (2.0 * w0 + w1) / (den * u)
    else:
        obs = geno != 9
        a = geno.astype(np.float64) / h
        b = (2.0 - geno) / (1.0 - h)
    a, b = np.where(obs, a, 0.0), np.where(obs, b, 0.0)
    pa = a @ q
    pb = b @ q
    den = p * pa + (1.0 - p) * pb
    p1 = np.divide(p * pa, den, out=p.copy(), where=den > 0.0)
    p1 = np.clip(p1, 1e-5, 1.0 - 1e-5)
    t = (a - b).T @ p + b.sum(axis=0)[:, None]
    n = 2.0 * obs.sum(axis=0)
    keep = n > 0.0
    q1 = q.copy()
    q1[keep] = np.clip(q[keep] * t[keep] / n[keep, None], 1e-5, 1.0 - 1e-5)
    q1[keep] /= q1[keep].sum(axis=1, keepdims=True)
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
        G, P, Q, np.zeros_like(Q), p1, p2, q1, q2, u, w, y, S, Z, L, fixed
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
    return G, kernels.likelihoodData(calledToLikelihood(G, 0.01)), P, Q


### Build complete genotypes and independent fixed-Q projection targets
def makeProjectionFixture(K=5, singular=False):
    rng = np.random.default_rng(781)
    g = rng.integers(0, 3, (139, 53), dtype=np.uint8)
    q = rng.dirichlet(np.full(K, 0.7), g.shape[1])
    if singular:
        q[:, -1] = q[:, -2]
        q /= q.sum(axis=1, keepdims=True)
    f = (g.mean(axis=1) * 0.5).astype(np.float32)
    c = g.astype(float) - 2.0 * f[:, None]
    p = f[:, None] + 0.5 * c @ np.linalg.pinv(q, rcond=defaults.ALS_RCOND).T
    return g, q, f, np.clip(p, 1e-5, 1.0 - 1e-5)


### Build an informative likelihood panel with neutral entries
def makeGlFixture(K=3, M=137, N=53):
    rng = np.random.default_rng(952)
    p = rng.uniform(0.1, 0.9, (M, K))
    q = rng.dirichlet(np.ones(K), N)
    x = rng.binomial(2, p @ q.T).astype(np.uint8)
    x[::13, ::11] = 9
    L = calledToLikelihood(x, 0.01)
    return kernels.likelihoodData(L), rng.uniform(0.2, 0.8, p.shape), rng.dirichlet(np.ones(K), N)


### Build full-rank high-K statistics with missing and ambiguous entries
def makeLargeFixture(K, gl=False, M=151, N=157):
    rng = np.random.default_rng(72)
    P = rng.uniform(0.1, 0.9, (M, K))
    Q = rng.dirichlet(np.ones(K), N)
    g = rng.binomial(2, P @ Q.T).astype(np.uint8)
    g[::19, ::23] = 9
    G = packGenotypes(g)
    if gl:
        L = calledToLikelihood(g, 0.01)
        L[3, 5] = np.array([1, 0.05, 1]) / 2.05
        G = kernels.likelihoodData(L)
    return G, P, Q


### Write one small gzipped ANGSD Beagle file
def writeBeagle(path, L):
    M, N = L.shape[:2]
    with gzip.open(path, "wt") as out:
        labels = " ".join(f"i{i} i{i} i{i}" for i in range(N))
        out.write(f"marker allele1 allele2 {labels}\n")
        for j in range(M):
            values = " ".join(str(x) for x in L[j].reshape(-1))
            out.write(f"m{j} A C {values}\n")
