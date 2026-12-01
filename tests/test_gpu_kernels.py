"""CUDA numerical tests for SQP/BLAS statistics, EM, bootstrap, and high-K kernels."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import (
    assertValid,
    calledToLikelihood,
    cudaSession,
    foldMask,
    makeGlFixture,
    makeLargeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    referenceSqpStats,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared

_WEIGHTS_SOURCE = r"""
// Recover probability terms through the production weights for pure calls
extern "C" __global__ void precision_weights(
        const float *gl, const double *P, const double *Q,
        int count, double *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double *o = out + 4 * i;
    const float *x = gl + 3 * i;
    if (signbit(x[0])) {
        for (int j = 0; j < 4; ++j) o[j] = 0.0;
        return;
    }
    const double *p = P + (long long)i * FM_K;
    const double *q = Q + (long long)i * FM_K;
    const float alt[3] = {0, 0, 1}, ref[3] = {1, 0, 0};
    double a, b, h, u, tmp;
    gl_weights(x, p, q, a, b);
    gl_weights(alt, p, q, h, tmp);
    gl_weights(ref, p, q, tmp, u);
    o[0] = a;
    o[1] = b;
    o[2] = 2.0 / h;
    o[3] = 2.0 / u;
}
"""

_BOOT_SOURCE = r"""
// Compare bootstrap and regular EM weights at the same probability
extern "C" __global__ void boot_precision(
        const float *L, const double *h, double *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double p[FM_K], q[FM_K] = {};
    for (int k = 0; k < FM_K; ++k) p[k] = h[i];
    q[0] = 1.0;
    double a = 0.0, b = 0.0, c, d;
    boot_em_weights(L, i, 0, 1, 0, p, q, a, b);
    gl_weights(L + 3 * i, p, q, c, d);
    out[4 * i] = a;
    out[4 * i + 1] = b;
    out[4 * i + 2] = c;
    out[4 * i + 3] = d;
}
"""

_EM_SOURCE = r"""
extern "C" __global__ void probe_block_sum(
        const double *x, double *out, int count) {
    __shared__ double shared[4];
    const int t = threadIdx.x;
    for (int i = 0; i < count; ++i) {
        const long long j = ((long long)blockIdx.x * count + i) * 128 + t;
        const double v = block_sum(x[j], shared);
        if (t == 0) out[(long long)blockIdx.x * count + i] = v;
        __syncthreads();
    }
}

extern "C" __global__ void probe_gl_reduce(
        const double *x, double *out, int count) {
    extern __shared__ double shared[];
    double val[2 * FM_K];
    for (int k = 0; k < count; ++k)
        val[k] = x[((long long)blockIdx.x * count + k) * FM_BLOCK + threadIdx.x];
    gl_reduce(shared, val, count);
    if (threadIdx.x == 0)
        for (int k = 0; k < count; ++k) out[blockIdx.x * count + k] = shared[k * FM_BLOCK];
}
"""

_STATS_SOURCE = r"""
// Probe production statistics without a constrained solve
template <typename T>
__device__ void probe_stats(const float *L, const double *P, const double *Q, int i, double *out) {
    T g[FM_K] = {0};
    T h[FM_HESSIAN] = {0};
    like_stats(L + 3 * i, P + FM_K * i, Q + FM_K * i, P + FM_K * i, g, h);
    for (int k = 0; k < FM_K; ++k) out[k] = double(g[k]);
    for (int k = 0; k < FM_HESSIAN; ++k) out[FM_K + k] = double(h[k]);
}
extern "C" __global__ void probe(
        const float *L, const double *P, const double *Q, int M, int mixed, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    double *o = out + (long long)i * (FM_K + FM_HESSIAN);
    if (mixed) probe_stats<float>(L, P, Q, i, o);
    else probe_stats<double>(L, P, Q, i, o);
}
"""


### Compile a probe that exercises the production EM-weight helpers
def _weightProbe(cp, K):
    src = gpu._kernelSource(
        gpu._LIKELIHOOD_CUDA_SOURCE + _WEIGHTS_SOURCE, K, gpu._kernelConfiguration(K)[0], True
    )
    return cp.RawModule(code=src, options=("--std=c++17",)).get_function("precision_weights")


### Compile the production reduction helpers without unrelated kernels
def _reductionProbe(cp, K, block):
    src = gpu._LIKELIHOOD_CUDA_SOURCE
    a = src.index("__device__ __forceinline__ void gl_reduce(")
    gl = src[a : src.index("\n}\n", a) + 3]
    src = gpu._CUDA_COMMON
    a = src.index("__device__ __forceinline__ double block_sum(")
    bsum = src[a : src.index("\n}\n", a) + 3]
    code = "#define FM_K %(components)d\n#define FM_BLOCK %(block_size)d\n" + gl + bsum + _EM_SOURCE
    return cp.RawModule(code=gpu._kernelSource(code, K, block, True), options=("--std=c++17",))


### Derive posterior allele weights with independent float64 arithmetic
def _posterior(L, h, u, keep=None):
    x = L.astype(np.float64)
    w0, w1, w2 = x[..., 0] * u * u, 2.0 * x[..., 1] * h * u, x[..., 2] * h * h
    den = w0 + w1 + w2
    a = ((w1 + 2.0 * w2) / den) / h
    b = ((2.0 * w0 + w1) / den) / u
    flat = (x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])
    a[flat], b[flat] = 0.0, 0.0
    if keep is None:
        return a, b
    a[~keep], b[~keep] = 0.0, 0.0
    ll = np.log(den)
    ll[flat] = np.log(x[..., 0][flat])
    return a, b, float(ll[keep].sum())


### Derive simultaneous exact EM maps from independent posterior weights
def _emReference(P, Q, a, b, y):
    sa, sb = a @ Q, b @ Q
    den = P * (sa - sb) + sb
    po = np.clip(np.divide(P * sa, den, out=P.copy(), where=den > 0.0), 1e-5, 1.0 - 1e-5)
    stat = (a - b).T @ P + b.sum(axis=0)[:, None]
    total = (Q * stat).sum(axis=1, keepdims=True)
    qo = np.clip(np.divide(Q * stat, total, out=Q.copy(), where=total > 0), 1e-5, 1.0 - 1e-5)
    qo /= qo.sum(axis=1, keepdims=True)
    qo[total[:, 0] <= 0.0] = Q[total[:, 0] <= 0.0]
    if y is not None:
        qo[y > 0] = Q[y > 0]
    return po, qo


### Derive signed GL curvature independently in the selected precision
def _derivatives(L, h, dtype):
    x = L.astype(dtype)
    skip = np.signbit(L[:, 0]) | ((L[:, 0] == L[:, 1]) & (L[:, 1] == L[:, 2]))
    x[skip] = dtype(1 / 3)
    h = np.clip(h.astype(dtype), dtype(1e-5), dtype(1) - dtype(1e-5))
    u = dtype(1) - h
    a = x[:, 0] - dtype(2) * x[:, 1] + x[:, 2]
    den = np.maximum(
        x[:, 0] * u * u + dtype(2) * x[:, 1] * h * u + x[:, 2] * h * h,
        dtype(1e-30 if dtype == np.float32 else 1e-300),
    )
    c = dtype(2) / den
    s = ((x[:, 1] - x[:, 0]) + a * h) * c
    return s, s * s - a * c


### Round each float32 dot step once to match CUDA fused products
def _probability32(p, q):
    p, q = p.astype(np.float32).astype(np.float64), q.astype(np.float32).astype(np.float64)
    h = np.zeros(p.shape[0], np.float32)
    for k in range(p.shape[1]):
        h[:] = p[:, k] * q[:, k] + h.astype(np.float64)
    return h


### Form independent guarded GL statistics with the selected product precision
def _glStats(L, p, q, mixed):
    dtype = np.float32 if mixed else np.float64
    h = np.sum(p * q, axis=1)
    if mixed:
        h32 = _probability32(p, q)
        s, w = _derivatives(L, h32, np.float32)
        guard = (h32 < np.float32(1e-3)) | (h32 > np.float32(1) - np.float32(1e-3))
        s64, w64 = _derivatives(L[guard], h[guard], np.float64)
        s[guard], w[guard] = s64, w64
    else:
        s, w = _derivatives(L, h, np.float64)
    skip = np.signbit(L[:, 0]) | ((L[:, 0] == L[:, 1]) & (L[:, 1] == L[:, 2]))
    s[skip], w[skip] = 0, 0
    s, w, f = s.astype(dtype), w.astype(dtype), p.astype(dtype)
    g = s[:, None] * f
    H = w[:, None, None] * f[:, :, None] * f[:, None, :]
    a, b = np.triu_indices(p.shape[1])
    return np.concatenate((g, H[:, a, b]), axis=1)


### Build full-rank panels with interior and near-pure ancestry rows
def _residentFixture(K, gl):
    rng = np.random.default_rng(967 + K)
    M, N = 257, 53
    p = rng.uniform(0.1, 0.9, (M, K))
    q = rng.dirichlet(np.ones(K), N)
    q[:K] = np.eye(K)
    np.clip(q, 1e-5, 1.0 - 1e-5, out=q)
    q /= q.sum(axis=1, keepdims=True)
    x = rng.binomial(2, p @ q.T).astype(np.uint8)
    x[::13, ::11] = 9
    if not gl:
        return packGenotypes(x), p, q
    L = calledToLikelihood(x, 0.01)
    L[::17, ::7] = [0.49, 0.02, 0.49]
    return kernels.likelihoodData(L), p, q


### Reproduce the original binary reduction tree with independent FP64 additions
def _reductionTree(x):
    x = x.copy()
    n = x.shape[-1] // 2
    while n:
        x[..., :n] += x[..., n : 2 * n]
        n //= 2
    return x[..., 0]


### Include cancellation, scale changes, signed zeros, and tiny values
def _reductionValues(n):
    rng = np.random.default_rng(979)
    x = rng.standard_normal((12, n))
    x[0], x[1], x[2] = 0.0, -0.0, 1.0
    x[3] = np.where(np.arange(n) % 2, -1.0, 1.0)
    x[4] = np.resize([2.0**53, 1.0, -(2.0**53), 1.0], n)
    x[5] = np.resize([2.0**900, 2.0**-900, -(2.0**900), -(2.0**-900)], n)
    x[6] = np.where(np.arange(n) < n // 2, 2.0**54, -(2.0**54))
    x[7] = rng.integers(-16, 17, n) * 2.0**-40
    x[8] *= np.exp2(rng.integers(-900, 901, n))
    x[9] = np.nextafter(1.0, 2.0)
    x[10] = np.where(np.arange(n) % 8 == 0, np.finfo(float).tiny, 0.0)
    x[11] = np.resize([1e-300, -1e-300, 1e-310, -1e-310], n)
    return x


### Check invariant CUDA statistics reuse, casts, and scratch refreshes
class StatisticsCudaTest(unittest.TestCase):
    def test_fused_statistics_preserve_fp64_casts_sums_and_buffer_edges(self):
        with cudaSession() as cp:
            kern, _ = gpu._compileKernels(cp, 5, 128, ("add_stats32",))
            small = np.nextafter(np.float32(0), np.float32(1))
            vals = np.array([-0.0, 0.0, small, -small, 1e-30, -1e-30, 1e20, -1e20], np.float32)
            init = np.array([-0.0, 0.0, 1e-300, -1e-300, 1e200, -1e200, 1, -1])
            for ng, nh in ((1, 1), (65, 513), (76, 260)):
                x = cp.asarray(np.resize(vals, ng + nh + 9))
                g = cp.asarray(np.resize(init, ng + 5))
                h = cp.asarray(np.resize(init, nh + 7))
                gr, hr = g.get(), h.get()
                ref = cp.empty(x.shape, dtype=cp.float64)
                cp.copyto(ref, x)
                ref, host = ref.get(), x.get()
                normal = (np.abs(host) >= np.finfo(np.float32).tiny) | (host == 0)
                np.testing.assert_array_equal(
                    ref[normal].view(np.uint64), host.astype(float)[normal].view(np.uint64)
                )
                a, b = ref[3 : 3 + ng], ref[3 + ng : 3 + ng + nh]
                for first in (False, True, False, False, True):
                    if first:
                        gr[1 : 1 + ng], hr[2 : 2 + nh] = a, b
                    else:
                        gr[1 : 1 + ng] += a
                        hr[2 : 2 + nh] += b
                    kern["add_stats32"](
                        ((ng + nh + 255) // 256 + 1,),
                        (256,),
                        (x[3:], np.int32(ng), np.int32(nh), g[1:], h[2:], np.int32(first)),
                    )
                    with self.subTest(gradient=ng, hessian=nh, first=first):
                        np.testing.assert_array_equal(g.get().view(np.uint64), gr.view(np.uint64))
                        np.testing.assert_array_equal(h.get().view(np.uint64), hr.view(np.uint64))

    def test_cast_outer_preserves_rounding_products_offsets_and_tails(self):
        with cudaSession() as cp:
            small = float(np.nextafter(np.float32(0), np.float32(1)))
            edge = np.array(
                [
                    -0.0,
                    0.0,
                    small / 2,
                    small,
                    small * 1.5,
                    1e-300,
                    1e-40,
                    0.5,
                    0.5 + 2**-25,
                    0.5 + 3 * 2**-25,
                    1 - 2**-25,
                    1,
                ]
            )
            for k in (17, 32, 64, 128):
                kern, _ = gpu._compileKernels(cp, k, 128, ("tile_outer32", "tile_cast_outer32"))
                for n in (1, 3, 139):
                    with self.subTest(K=k, N=n):
                        rng = np.random.default_rng(166 + k + n)
                        x = rng.random((n, k))
                        x.reshape(-1)[::3] = np.resize(edge, x.size // 3 + bool(x.size % 3))
                        a = cp.empty(x.size + 1, cp.float64)[1:].reshape(x.shape)
                        a[:] = cp.asarray(x)
                        ref = cp.empty_like(a, dtype=cp.float32)
                        out = cp.empty_like(a, dtype=cp.float32)
                        zref = cp.empty((n, k * (k + 1) // 2), cp.float32)
                        z = cp.full_like(zref, cp.nan)
                        cp.copyto(ref, a, casting="unsafe")
                        kern["tile_outer32"]((n + 1,), (128,), (np.int32(n), ref, zref))
                        kern["tile_cast_outer32"]((n + 1,), (128,), (np.int32(n), a, out, z))
                        np.testing.assert_array_equal(
                            out.view(cp.uint32).get(), ref.view(cp.uint32).get()
                        )
                        np.testing.assert_array_equal(
                            z.view(cp.uint32).get(), zref.view(cp.uint32).get()
                        )

    def test_blas_outer_and_gemm_scratch_are_reused_without_stale_statistics(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(925)
            M, N, K = 187, 173, 4
            P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            G = rng.binomial(2, P @ Q.T).astype(np.uint8)
            G[::13, ::11] = 9
            D = gpu._residentBackend(cp, np, packGenotypes(G), P, Q, mixed=True)
            W = D["blas"]
            solve, matmul = W["solve_p"], cp.matmul
            W["outer"] = MagicMock(wraps=W["outer"])
            out = cp.empty_like(D["P"])
            for n in (N, 71):
                W["m"], W["n"] = 79, n
                for _ in range(2):
                    Q = rng.dirichlet(np.ones(K), N)
                    q = cp.asarray(Q)
                    states, used = [], []
                    W["outer"].reset_mock()

                    def record(grid, block, args):
                        states.append((args[2].get(), args[3].get()))
                        return solve(grid, block, args)

                    def multiply(a, b, **kw):
                        dst = kw.get("out")
                        self.assertIsNotNone(dst)
                        used.append(dst.data.ptr)
                        return matmul(a, b, **kw)

                    W["solve_p"] = record
                    with self.subTest(columns=n), patch.object(cp, "matmul", side_effect=multiply):
                        gpu._blasMap(D, D["P"], q, out, False)
                    gr, hr = referenceSqpStats(G, P, Q, False, clip=1e-5)
                    for a, ref in enumerate((gr, hr)):
                        got = np.concatenate([x[a] for x in states])
                        np.testing.assert_allclose(got, ref, atol=3e-3, rtol=5e-5)
                    owners = (M + W["m"] - 1) // W["m"]
                    sources = (N + n - 1) // n
                    self.assertEqual(W["outer"].call_count, 1 if n == N else owners * sources)
                    self.assertEqual(used.count(W["t"].data.ptr), owners * sources)
                    self.assertEqual(len(used), 3 * owners * sources)
                    for i in range(0, len(used), 3):
                        self.assertGreater(used[i + 2], used[i + 1])
                    assertValid(out.get(), Q)

    def test_tiled_owner_conversions_preserve_q_and_p_statistics_after_updates(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(926)
            M, N, K = 187, 173, 17
            P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            G = rng.binomial(2, P @ Q.T).astype(np.uint8)
            G[::13, ::11] = 9
            D = gpu._tiledBackend(cp, np, packGenotypes(G), P, Q)
            W, solve, copy = D["tiled"], gpu._tiledSolve, cp.copyto
            W["m"], W["n"], W["qn"] = 79, 71, 71
            W["cast_outer"] = MagicMock(wraps=W["cast_outer"])
            W["outer32"] = MagicMock(wraps=W["outer32"])
            p, q = D["P"], D["Q"]
            for _ in range(2):
                P, Q = p.get(), q.get()
                states, copied = [], []
                W["cast_outer"].reset_mock()
                W["outer32"].reset_mock()
                po, qo = cp.empty_like(p), cp.empty_like(q)

                def record(D, x, out, q_side, g, h):
                    states.append((q_side, g.get(), h.get()))
                    return solve(D, x, out, q_side, g, h)

                def convert(dst, src, **kw):
                    copied.append(dst.data.ptr)
                    return copy(dst, src, **kw)

                with (
                    patch.object(gpu, "_tiledSolve", side_effect=record),
                    patch.object(cp, "copyto", side_effect=convert),
                ):
                    D["map"](D, p, q, po, qo, True)
                aq = qo.get()
                for side in (True, False):
                    gr, hr = referenceSqpStats(G, P, Q if side else aq, side, clip=1e-5)
                    for a, ref in enumerate((gr, hr), 1):
                        got = np.concatenate([x[a] for x in states if x[0] == side])
                        np.testing.assert_allclose(got, ref, atol=3e-3, rtol=5e-5)
                m, n = (M + W["m"] - 1) // W["m"], (N + W["n"] - 1) // W["n"]
                self.assertEqual(copied.count(W["p32"].data.ptr), m)
                self.assertEqual(copied.count(W["q32"].data.ptr), n)
                self.assertEqual(W["cast_outer"].call_count, 2 * m * n)
                W["outer32"].assert_not_called()
                refs = []
                pr, qr = cp.empty_like(p), cp.empty_like(q)

                def separate(grid, block, args, outer=W["outer32"]):
                    rows, x, cast, z = args
                    copy(cast, x, casting="unsafe")
                    outer((int(rows),), block, (rows, cast, z))

                def reference(D, x, out, q_side, g, h):
                    refs.append((q_side, g.get(), h.get()))
                    return solve(D, x, out, q_side, g, h)

                with (
                    patch.dict(W, cast_outer=separate),
                    patch.object(gpu, "_tiledSolve", side_effect=reference),
                ):
                    D["map"](D, p, q, pr, qr, True)
                self.assertEqual(len(states), len(refs))
                for a, b in zip(states, refs):
                    self.assertEqual(a[0], b[0])
                    for x, z in zip(a[1:], b[1:]):
                        np.testing.assert_array_equal(x.view(np.uint64), z.view(np.uint64))
                for x, z in ((po, pr), (qo, qr)):
                    np.testing.assert_array_equal(x.view(cp.uint64).get(), z.view(cp.uint64).get())
                assertValid(po.get(), aq)
                p, q = po, qo

    def test_cuda_fused_statistics_match_float64_at_offsets_and_tails(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(920)
            M, N, K = 262, 532, 5
            P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            geno = rng.binomial(2, P @ Q.T).astype(np.uint8)
            geno[::7, ::11] = 9
            geno[9], geno[:, 17] = 9, 9
            G = packGenotypes(geno)
            with patch.object(gpu, "_useFused", return_value=True):
                D = gpu._residentBackend(cp, np, G, P, Q, mixed=True)
            W = D["blas"]
            self.assertNotIn("s", W)
            P, Q, geno = P[3:], Q[5:], geno[3:, 5:]
            pt, qt = cp.asarray(P, dtype=cp.float32), cp.asarray(Q, dtype=cp.float32)
            for side in (True, False):
                with self.subTest(q_side=side):
                    grad, hess = referenceSqpStats(geno, P, Q, side)
                    g, h = cp.full(grad.shape, cp.nan), cp.full(hess.shape, cp.nan)
                    gpu._fusedStats(D, W, D["G"], pt, qt, 3, 5, g, h, side, first=True)
                    np.testing.assert_allclose(g.get(), grad, atol=2e-4, rtol=5e-5)
                    np.testing.assert_allclose(h.get(), hess, atol=2e-4, rtol=5e-5)
                    gpu._fusedStats(D, W, D["G"], pt, qt, 3, 5, g, h, side)
                    np.testing.assert_allclose(g.get(), 2 * grad, atol=4e-4, rtol=5e-5)
                    np.testing.assert_allclose(h.get(), 2 * hess, atol=4e-4, rtol=5e-5)

    def test_cuda_mixed_tiled_statistics_accumulate_across_tails(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(919)
            M, N, K = 779, 525, 17
            P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            geno = rng.binomial(2, P @ Q.T).astype(np.uint8)
            geno[::13, ::11] = 9
            D = gpu._tiledBackend(cp, np, packGenotypes(geno), P, Q)
            W = D["tiled"]
            gr, hr = referenceSqpStats(geno, P, Q, True)
            solve, maps = gpu._tiledSolve, []
            for rows, cols in ((W["m"], W["n"]), (89, 71)):
                W["m"], W["n"], W["qn"] = rows, cols, cols
                states = []

                def record(D, x, out, q_side, g, h):
                    states.append((g.get(), h.get()))
                    return solve(D, x, out, q_side, g, h)

                q = cp.empty_like(D["Q"])
                with (
                    self.subTest(rows=rows, columns=cols),
                    patch.object(gpu, "_tiledSolve", side_effect=record),
                ):
                    D["map_q"](D, D["P"], D["Q"], q, True)
                    gs, hs = (np.concatenate([x[a] for x in states]) for a in (0, 1))
                    np.testing.assert_allclose(gs, gr, atol=3e-3, rtol=5e-5)
                    np.testing.assert_allclose(hs, hr, atol=2e-3, rtol=5e-5)
                    maps.append(q.get())
                    assertValid(P, maps[-1])
            np.testing.assert_allclose(maps[0], maps[1], atol=3e-5, rtol=3e-4)

    def test_cuda_exact_q_shards_preserve_native_solves_and_frozen_tails(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(748)
            M, N = 257, 141
            geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
            geno[::13, ::11] = 9
            G = packGenotypes(geno)
            for K in (4, 5, 8, 9, 10, 16):
                p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
                D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                gpu._prepareSupervision(D, q[-3:])
                W = D["blas"]
                W["g64"], W["h64"] = W["g64"][:37], W["h64"][:37]
                out, ref = cp.empty_like(D["Q"]), cp.empty_like(D["Q"])
                D["blas"] = None
                gpu._residentQMap(D, D["P"], D["Q"], ref)
                D["blas"] = W
                for solve in (None,) if W["solve"] is None else (W["solve"], None):
                    with self.subTest(K=K, cooperative=solve is not None):
                        W["solve"] = solve
                        gpu._residentQMap(D, D["P"], D["Q"], out)
                        np.testing.assert_allclose(out.get(), ref.get(), atol=2e-12, rtol=2e-12)
                        np.testing.assert_array_equal(out[-3:].get(), q[-3:])

    def test_cuda_exact_phase_releases_mixed_storage_without_changing_maps(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(749)
            M, N = 257, 141
            G = packGenotypes(rng.integers(0, 3, (M, N), dtype=np.uint8))
            for K in (5, 8, 9, 16, 17, 32):
                p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
                for resident in (False, True):
                    with (
                        self.subTest(K=K, resident=resident),
                        patch.object(gpu, "_useFused", return_value=gpu._useFused(2048, 1024, K)),
                    ):
                        D = (
                            gpu._residentBackend(cp, np, G, p, q, mixed=True)
                            if resident
                            else gpu._streamedBackend(
                                cp,
                                np,
                                G,
                                p,
                                q,
                                max_bytes=2048,
                                prefetch=False,
                                exact=True,
                                mixed=True,
                            )
                        )
                        po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        D["map"](D, D["P"], D["Q"], po, qo)
                        ref = po.get(), qo.get()
                        before = cp.get_default_memory_pool().used_bytes()
                        gpu._releaseMixed(D)
                        self.assertLess(cp.get_default_memory_pool().used_bytes(), before)
                        D["map"](D, D["P"], D["Q"], po, qo)
                        np.testing.assert_array_equal(po.get(), ref[0])
                        np.testing.assert_array_equal(qo.get(), ref[1])
                        del D, po, qo

    def test_cuda_q_curvature_refreshes_after_parameter_updates(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(741)
            M, N = 257, 141
            geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
            geno[::13, ::11] = 9
            G = packGenotypes(geno)
            for K in (10, 12, 16):
                p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
                D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                W = D["blas"]
                W["m"], W["n"] = 64, 64
                po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                pf, qf = cp.empty_like(po), cp.empty_like(qo)
                solve, tile = W["solve_q"], W["solve"]
                states, prev = [], None

                def record(grid, block, args):
                    tiled = len(args) == 7
                    i = 3 if tiled else 2
                    states.append((args[i].copy(), args[i + 1].copy()))
                    (tile if tiled else solve)(grid, block, args)

                W["solve_q"] = record
                W["solve"] = record if tile is not None else None
                for step in range(2):
                    p, q = 0.99 * p + 0.005, 0.99 * q + 0.01 / K
                    a, b = cp.asarray(p), cp.asarray(q)
                    F = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                    V = F["blas"]
                    V["m"], V["n"] = 64, 64
                    V["solve_q"] = record
                    V["solve"] = record if tile is not None else None
                    with self.subTest(K=K, step=step):
                        states.clear()
                        gpu._blasMap(D, a, b, qo, True)
                        got = [cp.concatenate([x[i] for x in states]).get() for i in (0, 1)]
                        states.clear()
                        gpu._blasMap(F, F["P"], F["Q"], qf, True)
                        ref = [cp.concatenate([x[i] for x in states]).get() for i in (0, 1)]
                        for x, y in zip(got, ref, strict=True):
                            np.testing.assert_array_equal(x, y)
                        np.testing.assert_array_equal(qo.get(), qf.get())
                        if prev is not None:
                            for x, y in zip(got, prev, strict=True):
                                self.assertGreater(float(np.max(np.abs(x - y))), 0.0)
                        prev = got
                        for mixed in (True, False):
                            D["map"](D, a, b, po, qo, mixed)
                            F["map"](F, F["P"], F["Q"], pf, qf, mixed)
                            np.testing.assert_array_equal(po.get(), pf.get())
                            np.testing.assert_array_equal(qo.get(), qf.get())
                            assertValid(po.get(), qo.get())
                    del F, V


### Check resident called/GL SQP maps, scoring tails, and wide updates on CUDA
class ResidentPrecisionCudaTest(unittest.TestCase):
    def test_resident_maps_match_cpu_blas(self):
        with cudaSession() as cp:
            for gl in (False, True):
                for K in (2, 3, 4, 5, 7, 8, 9, 10, 12, 16):
                    G, p, q = _residentFixture(K, gl)
                    pr, qr = np.empty_like(p), np.empty_like(q)
                    functions.sqpMap(G, p, q, pr, qr, functions.sqpState(p, q))
                    self.assertGreater(np.max(np.abs(pr - p)), 1e-5)
                    self.assertGreater(np.max(np.abs(qr - q)), 1e-5)
                    D = (
                        gpu._likelihoodResidentBackend(cp, np, G, p, q, mixed=True)
                        if gl
                        else gpu._residentBackend(cp, np, G, p, q, mixed=True)
                    )
                    self.assertEqual(D["blas"] is not None, K >= 4)
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn, q_fn = (D["sqp"], D["sqp_q"]) if gl else (D["map"], D["map_q"])
                    for mixed in (False, True):
                        with self.subTest(K=K, gl=gl, mixed=mixed):
                            tol = 2e-4 if mixed else 2e-10
                            q_fn(D, D["P"], D["Q"], qo, mixed)
                            aq = qo.get()
                            np.testing.assert_allclose(aq, qr, atol=tol, rtol=tol)
                            fn(D, D["P"], D["Q"], po, qo, mixed)
                            ap, bq = po.get(), qo.get()
                            np.testing.assert_array_equal(bq, aq)
                            np.testing.assert_allclose(ap, pr, atol=tol, rtol=tol)
                            assertValid(ap, bq)
                            if gl:
                                self.assertGreaterEqual(bq.min(), 1e-5 - 1e-13)
                            np.testing.assert_array_equal(D["P"].get(), p)
                            np.testing.assert_array_equal(D["Q"].get(), q)
                    del D, po, qo

    def test_cuda_small_blas_maps_refresh_parameters(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(742)
            for M, N, K in (
                *((257, 141, k) for k in (4, 5, 8, 9, 10, 12, 16)),
                *((8193, 73, k) for k in (4, 7, 16)),
            ):
                p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
                geno = rng.binomial(2, p @ q.T).astype(np.uint8)
                geno[::13, ::11] = 9
                G = packGenotypes(geno)
                D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                for mixed in (True, True, False):
                    with self.subTest(M=M, N=N, K=K, mixed=mixed):
                        p, q = 0.98 * p + 0.01, 0.98 * q + 0.02 / K
                        D["P"].set(p)
                        D["Q"].set(q)
                        pr, qr = np.empty_like(p), np.empty_like(q)
                        functions.sqpMap(G, p, q, pr, qr, functions.sqpState(p, q))
                        D["map"](D, D["P"], D["Q"], po, qo, mixed)
                        a, b = po.get(), qo.get()
                        tol = 2e-4 if mixed else 2e-10
                        np.testing.assert_allclose(a, pr, atol=tol, rtol=tol)
                        np.testing.assert_allclose(b, qr, atol=tol, rtol=tol)
                        assertValid(a, b)
                del D, po, qo

    def test_cuda_tiled_blas_maps_match_cpu_with_tails_folds_and_supervision(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(729)
            M, N = 2049, 4097
            for K in (2, 3, 4, 5, 8, 16):
                with self.subTest(K=K):
                    p = rng.uniform(0.1, 0.9, (M, K))
                    q = rng.dirichlet(np.ones(K), N)
                    np.clip(q, 1e-5, 1.0 - 1e-5, out=q)
                    q /= q.sum(axis=1, keepdims=True)
                    geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
                    geno[::13, ::11] = 9
                    geno[5, :], geno[:, 7] = 9, 9
                    G = packGenotypes(geno)
                    y = None
                    if K in (5, 8):
                        G = kernels.foldView(G, 2, 5, 8271)
                        y = np.zeros(N, dtype=np.uint8)
                        y[::17] = np.resize(np.arange(1, K + 1, dtype=np.uint8), y[::17].shape)
                        kernels.superQ(q, y)
                    p_ref, q_ref = np.empty_like(p), np.empty_like(q)
                    functions.sqpMap(G, p, q, p_ref, q_ref, functions.sqpState(p, q, M, N), y)
                    D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                    gpu._prepareSupervision(D, y)
                    self.assertIsNotNone(D["blas"])
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    stream = cp.cuda.Stream(non_blocking=True)
                    blas = cp.cuda.cublas
                    handle = cp.cuda.device.get_cublas_handle()
                    mode, math = blas.getPointerMode(handle), blas.getMathMode(handle)
                    try:
                        blas.setPointerMode(handle, blas.CUBLAS_POINTER_MODE_DEVICE)
                        blas.setMathMode(handle, blas.CUBLAS_TENSOR_OP_MATH)
                        with stream:
                            D["map"](D, D["P"], D["Q"], po, qo, mixed=True)
                        stream.synchronize()
                        self.assertEqual(
                            blas.getPointerMode(handle), blas.CUBLAS_POINTER_MODE_DEVICE
                        )
                        self.assertEqual(blas.getMathMode(handle), blas.CUBLAS_TENSOR_OP_MATH)
                    finally:
                        blas.setPointerMode(handle, mode)
                        blas.setMathMode(handle, math)
                    pp, qq = cp.asnumpy(po), cp.asnumpy(qo)
                    np.testing.assert_allclose(pp, p_ref, atol=2e-4, rtol=2e-4)
                    np.testing.assert_allclose(qq, q_ref, atol=2e-4, rtol=2e-4)
                    assertValid(pp, qq)
                    if y is not None:
                        np.testing.assert_allclose(qq[y > 0], q[y > 0], atol=1e-15, rtol=0)
                    p0 = cp.asnumpy(D["P"])
                    D["map_q"](D, D["P"], D["Q"], qo, mixed=True)
                    np.testing.assert_array_equal(cp.asnumpy(D["P"]), p0)
                    np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-4, rtol=2e-4)
                    D["map"](D, D["P"], D["Q"], po, qo)
                    np.testing.assert_allclose(cp.asnumpy(po), p_ref, atol=2e-10, rtol=2e-10)
                    np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-10, rtol=2e-10)

    def test_cuda_tiled_weights_preserve_missing_values_and_probability_clamps(self):
        with cudaSession() as cp:
            geno = np.array([[0, 1, 2, 9, 0], [1, 2, 0, 1, 9]], dtype=np.uint8)
            G = packGenotypes(geno)
            prob = np.array([[0, 1, 0.5, 0.5, 1], [1, 0, 0, 0.25, 0]], dtype=np.float32)
            score = cp.asarray(prob)
            weight = cp.empty_like(score)
            block = gpu._kernelConfiguration(4)[0]
            kern, _ = gpu._compileKernels(cp, 4, block, ("tile_weights32",))
            kern["tile_weights32"](
                (1,),
                (256,),
                (
                    cp.asarray(G["data"]),
                    np.int32(2),
                    np.int32(5),
                    np.int32(2),
                    np.int32(0),
                    np.int32(0),
                    score,
                    weight,
                ),
            )
            h = np.clip(prob, np.float32(1e-7), np.float32(1) - np.float32(1e-7)).astype(np.float64)
            s1, s0 = geno / h, (2.0 - geno) / (1.0 - h)
            s, w = s1 - s0, s1 / h + s0 / (1.0 - h)
            s[geno == 9], w[geno == 9] = 0.0, 0.0
            np.testing.assert_allclose(cp.asnumpy(score), s, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(cp.asnumpy(weight), w, rtol=1e-6, atol=1e-6)

    def test_cuda_collinear_called_maps_reach_exact_safeguards(self):
        with cudaSession():
            for K in (4, 8):
                with self.subTest(K=K):
                    rng = np.random.default_rng(916)
                    M, N = 257, 141
                    p = rng.uniform(0.2, 0.8, (M, 1)) + 1e-5 * rng.normal(size=(M, K))
                    q = rng.dirichlet(np.ones(K), N)
                    geno = rng.binomial(2, p @ q.T).astype(np.uint8)
                    geno[::13, ::11] = 9
                    G = packGenotypes(geno)
                    p0 = p.copy()
                    nrm = 2.0 * np.count_nonzero(geno != 9, axis=0)
                    start = kernels.loglikeMissing(G, p, q)
                    attempts, checks, saves = [], [], []
                    proposal, em = gpu._sqpProposal, gpu._emProposal

                    def step(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed=False, tol=0.0):
                        self.assertIsNotNone(D["blas"])
                        result = proposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed, tol)
                        attempts.append((mixed, L, result[0]))
                        return result

                    def confirm(*args, **kwargs):
                        checks.append(True)
                        return em(*args, **kwargs)

                    def save(p, q, L, it):
                        exact = kernels.loglikeMissing(G, p, q)
                        tol = max(1e-8, 128.0 * np.finfo(float).eps * abs(exact))
                        self.assertLessEqual(abs(L - exact), tol)
                        assertValid(p, q)
                        np.testing.assert_array_equal(p, p0)
                        saves.append((exact, it))

                    run = {"iter": 20, "tole": 1e-7, "check": 100, "quiet": True, "save": save}
                    with (
                        patch.object(gpu, "_sqpProposal", side_effect=step),
                        patch.object(gpu, "_emProposal", side_effect=confirm),
                        patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
                    ):
                        result = gpu.sqpRun(G, p, q, nrm, None, run, L0=start, fixed=True)
                    self.assertTrue(any(x[0] for x in attempts) and any(not x[0] for x in attempts))
                    retry = any(
                        a[0] and not b[0] and a[1] == b[1] for a, b in zip(attempts, attempts[1:])
                    )
                    self.assertTrue(retry or checks)
                    tol = max(1e-8, 128.0 * np.finfo(float).eps * abs(start))
                    self.assertTrue(all(b[0] >= a[0] - tol for a, b in zip(saves, saves[1:])))
                    self.assertGreaterEqual(result["like"], start - tol)
                    self.assertLessEqual(abs(result["like"] - saves[-1][0]), tol)
                    self.assertLessEqual(result["iter"], run["iter"])
                    self.assertNotEqual(result["status"], "numerical failure")
                    np.testing.assert_array_equal(p, p0)
                    assertValid(p, q)

    def test_shared_scores_preserve_grouping_bounds_missing_calls_and_tails(self):
        with cudaSession() as cp:
            names = ("packed_loglike", "packed_loglike_shared")
            rng = np.random.default_rng(31241)
            for K in (16, 17, 44, 45, 64, 128):
                block, _, mem = gpu._kernelConfiguration(K)
                kern, _ = gpu._compileKernels(cp, K, block, names)
                for M, N in (
                    (1, 1),
                    (3, block - 1),
                    (4, block),
                    (5, block + 1),
                    (7, 257),
                    (17, 1024),
                    (19, 4101),
                ):
                    P = rng.uniform(0.1, 0.9, (M, K))
                    P[0] = 1e-5
                    if M > 1:
                        P[1] = 1.0 - 1e-5
                    Q = rng.dirichlet(np.ones(K), N)
                    x = rng.integers(0, 3, (M, N), dtype=np.uint8)
                    x[2::7] = 9
                    x[::3, ::13] = 9
                    G = packGenotypes(x)
                    with self.subTest(K=K, M=M, N=N), cp.cuda.Stream(non_blocking=True):
                        p, q, B = cp.asarray(P), cp.asarray(Q), cp.asarray(G["data"])
                        ref, out = cp.empty(M), cp.empty(M)
                        args = (B, np.int32(M), np.int32(N), np.int32(G["data"].shape[1]), p, q)
                        kern["packed_loglike"]((M,), (block,), (*args, ref), shared_mem=mem)
                        kern["packed_loglike_shared"](
                            ((M + 3) // 4,), (block * 4,), (*args, out), shared_mem=mem
                        )
                        np.testing.assert_array_equal(out.get(), ref.get())

    def test_packed_and_likelihood_scores_cover_component_tails_and_bounds(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(901)
            for K in (17, 18, 31, 32, 33, 64, 127, 128):
                block = gpu._kernelConfiguration(K)[0]
                kern, _ = gpu._compileKernels(cp, K, block, ["packed_loglike"])
                for N in (35, 257):
                    P = rng.uniform(0.1, 0.9, (7, K))
                    P[0], P[1] = 1e-5, 1.0 - 1e-5
                    Q = np.full((N, K), 1e-5)
                    Q[np.arange(N), np.arange(N) % K] = 1.0 - (K - 1) * 1e-5
                    Q /= Q.sum(axis=1, keepdims=True)
                    g = rng.integers(0, 3, (7, N), dtype=np.uint8)
                    g[2] = 9
                    G = packGenotypes(g)
                    out = cp.empty(7, dtype=cp.float64)
                    kern["packed_loglike"](
                        (7,),
                        (block,),
                        (
                            cp.asarray(G["data"]),
                            np.int32(7),
                            np.int32(N),
                            np.int32(G["data"].shape[1]),
                            cp.asarray(P),
                            cp.asarray(Q),
                            out,
                        ),
                        shared_mem=block * 8,
                    )
                    with self.subTest(packed_k=K, N=N):
                        self.assertEqual(float(out[2].get()), 0.0)
                        ref = kernels.loglikeMissing(G, P, Q)
                        self.assertLess(
                            abs(float(out.sum().get()) - ref), 1e-9 * np.count_nonzero(g != 9)
                        )

            rng = np.random.default_rng(903)
            names = ["likelihood_loglike", "deviance_fold_likelihood"]
            for K in (3, 16, 17, 18, 31, 128):
                block = gpu._kernelConfiguration(K)[0]
                kern, _ = gpu._compileKernels(cp, K, block, names, gl=True, opt=True)
                for N in (35, 1031):
                    L = rng.uniform(0.01, 1.0, (7, N, 3))
                    L = (L / L.sum(axis=2, keepdims=True)).astype(np.float32)
                    P = rng.uniform(0.1, 0.9, (7, K))
                    P[1], P[2] = 1e-5, 1.0 - 1e-5
                    Q = np.full((N, K), 1e-5)
                    Q[np.arange(N), np.arange(N) % K] = 1.0 - (K - 1) * 1e-5
                    Q /= Q.sum(axis=1, keepdims=True)
                    L[1], L[2], L[3] = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), np.float32(1 / 3)
                    L[4] = np.float32(1e-36)
                    L[5] = np.float32(1 / 3)
                    L[5, :, 2] = np.nextafter(np.float32(1 / 3), np.float32(1.0))
                    mask = np.zeros((7, N), dtype=bool)
                    mask[:, ::7] = True
                    mask[0], mask[6] = False, True
                    tagged = L.copy()
                    tagged[:, :, 0][mask] = -tagged[:, :, 0][mask]
                    flat = (L[:, :, 0] == L[:, :, 1]) & (L[:, :, 1] == L[:, :, 2])
                    held = mask & ~flat
                    args = (
                        cp.asarray(tagged),
                        np.int32(7),
                        np.int32(N),
                        cp.asarray(P),
                        cp.asarray(Q),
                    )
                    out = cp.empty(7, dtype=cp.float64)
                    dev = cp.empty((7, 2), dtype=cp.float64)
                    kern[names[0]]((7,), (block,), (*args, out), shared_mem=block * 8)
                    kern[names[1]]((7,), (block,), (*args, dev), shared_mem=block * 8)
                    out, dev = out.get(), dev.get()
                    train, test = L.copy(), L.copy()
                    train[mask], test[~held] = 1.0, 1.0
                    with self.subTest(gl_k=K, N=N):
                        self.assertTrue(np.isfinite(out).all() and np.isfinite(dev).all())
                        self.assertEqual((out[6], dev[3, 0], dev[4, 0]), (0.0, 0.0, 0.0))
                        np.testing.assert_array_equal(dev[:, 1], held.sum(axis=1))
                        for j in range(7):
                            a = kernels.loglike(
                                kernels.likelihoodData(train[j : j + 1], check=False),
                                P[j : j + 1],
                                Q,
                            )
                            b = -kernels.loglike(
                                kernels.likelihoodData(test[j : j + 1], check=False),
                                P[j : j + 1],
                                Q,
                            )
                            self.assertLess(abs(out[j] - a), 1e-9 * max(1, int((~mask[j]).sum())))
                            self.assertLess(abs(dev[j, 0] - b), 1e-9 * max(1, int(held[j].sum())))

    def test_high_k_maps_match_cpu_blas_across_tile_tails(self):
        with cudaSession() as cp:
            cases = [(K, 151, 157) for K in (17, 24, 32, 33, 64, 127, 128)]
            cases.extend(((32, 1027, 1031), (64, 1027, 1031)))
            for K, m, n in cases:
                for gl in (False, True):
                    G, P, Q = makeLargeFixture(K, gl, m, n)
                    pr, qr = np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(G, P, Q, pr, qr, functions.sqpState(P, Q))
                    D = gpu._tiledBackend(cp, np, G, P, Q, gl=gl)
                    p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn = D["sqp"] if gl else D["map"]
                    fn(D, D["P"], D["Q"], p, q)
                    po, qo = p.get(), q.get()
                    with self.subTest(K=K, gl=gl, m=m, n=n):
                        np.testing.assert_allclose(po, pr, atol=5e-10, rtol=5e-9)
                        np.testing.assert_allclose(qo, qr, atol=5e-10, rtol=5e-9)
                        self.assertGreater(np.max(np.abs(qr - Q)), 1e-4)
                        assertValid(po, qo)
                        if K == 128 and not gl:
                            fn(D, D["P"], D["Q"], p, q, True)
                            np.testing.assert_allclose(p.get(), po, atol=2e-5, rtol=2e-4)
                            np.testing.assert_allclose(q.get(), qo, atol=2e-5, rtol=2e-4)
                            assertValid(p.get(), q.get())
                        if K == 128 and gl:
                            G["data"][:7, :11] = [1, 0.05, 1]
                            D["G"].set(G["data"])
                            W = D["tiled"]
                            g, h = W["g"][:11], W["h"][:11]
                            g.fill(0)
                            h.fill(0)
                            gpu._tiledStats(
                                D, D["G"], D["P"][:7], D["Q"][:11], 0, 0, g, h, True, False
                            )
                            gr, hr = referenceSqpStats(
                                G["data"][:7, :11], P[:7], Q[:11], True, gl=True
                            )
                            self.assertTrue(np.any(hr < 0))
                            np.testing.assert_allclose(g.get(), gr, atol=1e-12, rtol=1e-12)
                            np.testing.assert_allclose(h.get(), hr, atol=1e-12, rtol=1e-12)
                    del D

    def test_wide_qn_and_zal_update_every_component(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(102)
            for K in (17, 32, 33, 64, 127, 128):
                q, q1, q2 = (rng.dirichlet(np.ones(K), 9) for _ in range(3))
                u, v = q1 - q, q2 - 2 * q1 + q
                c = np.clip(-np.sum(u * u) / np.sum(u * v), 1, 100)
                ref = np.clip((1 - c) * q1 + c * q2, 1e-5, 1 - 1e-5)
                ref /= ref.sum(axis=1, keepdims=True)
                x, x1, x2 = (cp.asarray(a) for a in (q, q1, q2))
                gpu._qn(cp, x, x1, x2, x1)
                np.testing.assert_allclose(x1.get(), ref, atol=2e-12, rtol=2e-12)
                v = rng.normal(0, 0.01, (2, 9, K)).astype(np.float32)
                a = np.array([0.3, -0.2], dtype=np.float32)
                d = a[0] * v[0] + a[1] * v[1]
                ref = np.clip(q1 - d.astype(np.float64), 1e-5, 1 - 1e-5)
                ref /= ref.sum(axis=1, keepdims=True)
                x1.set(q1)
                gpu._zalCorrect(cp, x1, cp.asarray(v), cp.asarray(a), True)
                with self.subTest(K=K):
                    np.testing.assert_allclose(x1.get(), ref, atol=2e-9, rtol=2e-8)
                    np.testing.assert_allclose(x1.get().sum(axis=1), 1, atol=1e-12, rtol=0)

    def test_likelihood_cuda_large_frequency_matches_cpu_when_available(self):
        with cudaSession() as cp:
            N = 1_000_003
            L = np.empty((1, N, 3), dtype=np.float32)
            L[..., 0], L[..., 1], L[..., 2] = 0.05, 0.70, 0.25
            expected = np.empty(1, dtype=np.float32)
            shared.estimateLikelihoodFreq(L, expected)
            block = gpu._kernelConfiguration(3)[0]
            kern = gpu._auxKernels(cp)
            actual = cp.empty(1, dtype=cp.float32)
            kern["estimate_likelihood_freq"](
                (1,), (block,), (cp.asarray(L), np.int32(1), np.int32(N), actual)
            )
            np.testing.assert_allclose(cp.asnumpy(actual), expected, atol=2e-7, rtol=0.0)


### Check CUDA likelihood precision, signed curvature, P-tile routes, and backtracking
class GlPrecisionCudaTest(unittest.TestCase):
    def test_gl_boundary_weights_and_maps_match_independent_posterior(self):
        with cudaSession() as cp:
            for K in (3, 8, 17):
                rng = np.random.default_rng(918)
                M, N = 43, 37
                P = rng.uniform(0.03, 0.97, (M, K))
                P[0], P[1] = 1e-5, 1.0 - 1e-5
                P[2] = np.where(np.arange(K) % 2, 1e-5, 1.0 - 1e-5)
                Q = rng.dirichlet(np.ones(K), N)
                Q[:K] = np.eye(K)
                L = rng.dirichlet([0.2, 0.3, 0.4], (M, N)).astype(np.float32)
                edge = np.float32(
                    [
                        [1, 0, 0],
                        [0, 1, 0],
                        [0, 0, 1],
                        [0.6, 0.4, 1e-44],
                        [0.49, 0.02, 0.49],
                        [1 / 3] * 3,
                    ]
                )
                L[0], L[1] = edge[np.arange(N) % 6], edge[(np.arange(N) + 4) % 6]
                L[3], L[:, -2] = np.float32(1 / 3), np.float32(1 / 3)
                L[4, ::2] = [1e-44, 1, -0.0]
                G, probe = kernels.likelihoodData(L), _weightProbe(cp, K)
                for fold in (False, True):
                    X = kernels.foldView(G, 1, 3, 918) if fold else G
                    keep = ~foldMask((M, N), 1, 3, 918) if fold else np.ones((M, N), bool)
                    for mode in ("joint", "fixed", "supervised"):
                        fixed, y, q = mode == "fixed", None, Q.copy()
                        if mode == "supervised":
                            y = np.zeros(N, np.uint8)
                            y[::11] = np.arange(y[::11].size) % K + 1
                            kernels.superQ(q, y)
                        h = np.clip(P @ q.T, 1e-5, 1.0 - 1e-5)
                        a, b, ll = _posterior(L, h, 1.0 - h, keep)
                        pr, qr = _emReference(P, q, a, b, y)
                        D = gpu._likelihoodResidentBackend(cp, np, X, P, q, fixed=fixed)
                        gpu._prepareSupervision(D, y)
                        pd = cp.asarray(np.repeat(P, N, axis=0))
                        qd = cp.asarray(np.tile(q, (M, 1)))
                        out = cp.empty((M * N, 4), cp.float64)
                        po = None if fixed else cp.empty_like(D["P"])
                        qo = cp.empty_like(D["Q"])
                        qy = D["Q"].copy()
                        gpu._superQ(D, qy)
                        if y is not None:
                            np.testing.assert_allclose(
                                qy.get()[y > 0], q[y > 0], atol=1e-14, rtol=0
                            )
                        with self.subTest(K=K, fold=fold, mode=mode):
                            probe(
                                ((M * N + 127) // 128,),
                                (128,),
                                (D["G"], pd, qd, np.int32(M * N), out),
                            )
                            got = out.get().reshape(M, N, 4)
                            hh, uu = got[..., 2].copy(), got[..., 3].copy()
                            hh[~keep], uu[~keep] = 0.5, 0.5
                            ar, br, _ = _posterior(L, hh, uu, keep)
                            np.testing.assert_allclose(got[..., 0], ar, atol=2e-6, rtol=3e-11)
                            np.testing.assert_allclose(got[..., 1], br, atol=2e-6, rtol=3e-11)
                            np.testing.assert_array_equal(got[~keep], 0)
                            np.testing.assert_allclose(
                                hh[keep], h[keep], rtol=8 * (K + 2) * np.finfo(float).eps, atol=0
                            )
                            np.testing.assert_allclose(
                                uu[keep], 1.0 - h[keep], rtol=3e-11, atol=2e-15
                            )
                            if fixed:
                                D["map_q"](D, D["P"], D["Q"], qo)
                            else:
                                D["map"](D, D["P"], D["Q"], po, qo)
                            gpu._superQ(D, qo)
                            ap, aq = P if fixed else po.get(), qo.get()
                            np.testing.assert_allclose(aq, qr, atol=2e-12, rtol=5e-11)
                            if not fixed:
                                np.testing.assert_allclose(ap, pr, atol=2e-12, rtol=5e-11)
                            assertValid(ap, aq)
                            np.testing.assert_allclose(
                                D["likelihood"](D, D["P"], D["Q"]), ll, atol=1e-8, rtol=1e-12
                            )
                        del D, pd, qd, out, po, qo

    def test_native_statistics_preserve_boundaries_and_signed_curvature(self):
        with cudaSession() as cp:
            for K in (2, 3, 4, 8, 9, 16):
                rng = np.random.default_rng(953)
                M = 73
                p, q = rng.uniform(0.01, 0.99, (M, K)), rng.dirichlet(np.ones(K), M)
                p[0], p[1], p[2] = 1e-5, 1 - 1e-5, 0.5
                q[:K] = np.eye(K)
                L = rng.dirichlet([0.3, 0.4, 0.3], M).astype(np.float32)
                L[0], L[1], L[2] = [0, 0, 1], [1, 0, 0], [0.49, 0.02, 0.49]
                L[3:6] = np.float32(1 / 3)
                L[6:8, 0] *= -1
                L[7] = [-0.0, 0.0, 1.0]
                p[8:10] = 0.5
                L[8] = [0.3333334, 0.3333332, 0.3333334]
                L[9] = [0.3333332, 0.3333334, 0.3333332]
                p[10], p[11] = 1e-5, 1 - 1e-5
                q[[10, 11]] = 0
                q[[10, 11], -1] = 1
                L[10], L[11] = [0, 0, 1], [1, 0, 0]
                src = gpu._kernelSource(
                    gpu._CUDA_SOURCE + gpu._LIKELIHOOD_CUDA_SOURCE + _STATS_SOURCE,
                    K,
                    gpu._kernelConfiguration(K)[0],
                    True,
                )
                fn = cp.RawModule(code=src, options=("--std=c++17",)).get_function("probe")
                out = cp.empty((M, K + K * (K + 1) // 2), cp.float64)
                for mixed in (False, True):
                    with self.subTest(K=K, mixed=mixed):
                        fn(
                            ((M + 127) // 128,),
                            (128,),
                            (
                                cp.asarray(L),
                                cp.asarray(p),
                                cp.asarray(q),
                                np.int32(M),
                                np.int32(mixed),
                                out,
                            ),
                        )
                        got = out.get()
                        expected = _glStats(L, p, q, mixed)
                        if mixed:
                            np.testing.assert_allclose(got, expected, rtol=2e-5, atol=5e-6)
                            np.testing.assert_allclose(
                                got[[0, 1, 10, 11]], expected[[0, 1, 10, 11]], rtol=8e-7, atol=2e-7
                            )
                        else:
                            np.testing.assert_allclose(got, expected, rtol=2e-12, atol=2e-7)
                        self.assertTrue(np.all(np.isfinite(got)))
                        self.assertTrue(np.all(got[2, K:] < 0) and np.all(got[8, K:] < 0))
                        self.assertTrue(np.all(got[9, K:] > 0))
                        np.testing.assert_array_equal(got[3:8], 0)

    def test_blas_weights_preserve_boundaries_masks_and_signed_curvature(self):
        with cudaSession() as cp:
            for K in (4, 5, 8, 9, 16):
                with self.subTest(K=K):
                    G, p, q = makeGlFixture(K, M=19, N=17)
                    m0, n0, m, n = 3, 5, 11, 9
                    p[3], p[4], p[5] = 1e-5, 1.0 - 1e-5, 0.5
                    G["data"][3], G["data"][4] = [0, 0, 1], [1, 0, 0]
                    G["data"][5] = [0.49, 0.02, 0.49]
                    G["data"][6], G["data"][7] = np.float32(1 / 3), [-0.0, 0.0, 1.0]
                    p[8:10] = 0.5
                    G["data"][8] = [0.3333334, 0.3333332, 0.3333334]
                    G["data"][9] = [0.3333332, 0.3333334, 0.3333332]
                    raw = G["data"].copy()
                    D = gpu._likelihoodResidentBackend(cp, np, G, p, q, mixed=True)
                    W = D["blas"]
                    pt, qt = D["P"][m0 : m0 + m], D["Q"][n0 : n0 + n]
                    s, w = W["s"][: m * n].reshape(m, n), W["w"][: m * n].reshape(m, n)
                    cp.matmul(pt.astype(cp.float32), qt.astype(cp.float32).T, out=s)
                    h32 = s.get().reshape(-1)
                    h64 = (p[m0 : m0 + m] @ q[n0 : n0 + n].T).reshape(-1)
                    L = raw[m0 : m0 + m, n0 : n0 + n].reshape(-1, 3)
                    a, b = _derivatives(L, h32, np.float32)
                    guard = (h32 < np.float32(1e-3)) | (h32 > np.float32(1) - np.float32(1e-3))
                    a64, b64 = _derivatives(L[guard], h64[guard], np.float64)
                    a[guard], b[guard] = a64, b64
                    skip = np.signbit(L[:, 0]) | ((L[:, 0] == L[:, 1]) & (L[:, 1] == L[:, 2]))
                    a[skip], b[skip] = 0, 0
                    W["weights"](
                        ((m * n + 255) // 256,),
                        (256,),
                        (
                            D["G"],
                            np.int32(m),
                            np.int32(n),
                            np.int32(17),
                            np.int32(m0),
                            np.int32(n0),
                            s,
                            w,
                            pt,
                            qt,
                        ),
                    )
                    np.testing.assert_allclose(s.get().reshape(-1), a, rtol=2e-6, atol=2e-7)
                    np.testing.assert_allclose(w.get().reshape(-1), b, rtol=2e-6, atol=2e-7)
                    np.testing.assert_allclose(w.get()[:2], b.reshape(m, n)[:2], rtol=8e-7)
                    self.assertTrue(np.all(w.get()[[2, 5]] < 0) and np.all(w.get()[6] > 0))
                    np.testing.assert_array_equal(s.get()[3:5], 0)
                    np.testing.assert_array_equal(w.get()[3:5], 0)
                    np.testing.assert_array_equal(G["data"], raw)

    def test_blas_maps_refresh_tails_folds_and_fixed_rows_before_native_exact(self):
        with cudaSession() as cp:
            for K, mode, fold, M in (
                (4, "joint", False, 257),
                (5, "joint", False, 257),
                (8, "joint", True, 257),
                (16, "joint", False, 257),
                (8, "fixed", True, 257),
                (8, "supervised", True, 257),
                (5, "joint", False, 8193),
                (16, "joint", True, 8193),
            ):
                with self.subTest(K=K, mode=mode, fold=fold, M=M):
                    G, p, q = makeGlFixture(K, M=M, N=141)
                    G["data"][:2] = np.float32(1 / 3)
                    G["data"][17::19, 7::11] = [0.49, 0.02, 0.49]
                    G = kernels.foldView(G, 1, 3, 953) if fold else G
                    raw = G["data"].copy()
                    fixed, y = mode == "fixed", None
                    if mode == "supervised":
                        y = np.zeros(q.shape[0], np.uint8)
                        y[::11] = np.resize([1, K], y[::11].shape)
                    D = gpu._likelihoodResidentBackend(cp, np, G, p, q, fixed=fixed, mixed=True)
                    F = gpu._likelihoodResidentBackend(cp, np, G, p, q, fixed=fixed)
                    if M == 257:
                        D["blas"]["m"], D["blas"]["n"] = 71, 43
                    else:
                        self.assertEqual(D["blas"]["m"], 8192)
                    self.assertIsNone(F["blas"])
                    for d in (D, F):
                        gpu._prepareSupervision(d, y)
                    po, qo = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    pf, qf = None if fixed else cp.empty_like(F["P"]), cp.empty_like(F["Q"])
                    key = "sqp_q" if fixed else "sqp"
                    for mixed in (True, True, False):
                        p, q = 0.98 * p + 0.01, 0.98 * q + 0.02 / K
                        p[0], p[1] = 1e-5, 1.0 - 1e-5
                        for d in (D, F):
                            d["P"].set(p)
                            d["Q"].set(q)
                            gpu._superQ(d, d["Q"])
                        q0 = D["Q"].get()
                        if fixed:
                            D[key](D, D["P"], D["Q"], qo, mixed)
                            F[key](F, F["P"], F["Q"], qf)
                        else:
                            D[key](D, D["P"], D["Q"], po, qo, mixed)
                            F[key](F, F["P"], F["Q"], pf, qf)
                        a, b = p.copy() if fixed else po.get(), qo.get()
                        ar, br = p.copy() if fixed else pf.get(), qf.get()
                        if mixed:
                            np.testing.assert_allclose(a, ar, atol=2e-4, rtol=2e-4)
                            np.testing.assert_allclose(b, br, atol=2e-4, rtol=2e-4)
                        else:
                            np.testing.assert_allclose(a, ar, atol=2e-12, rtol=2e-12)
                            np.testing.assert_allclose(b, br, atol=2e-12, rtol=2e-12)
                            pr, qr = None if fixed else np.empty_like(p), np.empty_like(q0)
                            functions.sqpMap(
                                G, p, q0, pr, qr, functions.sqpState(p, q0, fixed=fixed), y
                            )
                            if not fixed:
                                np.testing.assert_allclose(a, pr, atol=2e-10, rtol=2e-10)
                            np.testing.assert_allclose(b, qr, atol=2e-10, rtol=2e-10)
                        assertValid(a, b)
                        self.assertLessEqual(
                            np.max(np.abs(a - p)), defaults.LIKELIHOOD_TRUST_RADIUS + 2e-12
                        )
                        self.assertLessEqual(
                            np.max(np.abs(b - q0)), defaults.LIKELIHOOD_TRUST_RADIUS + 2e-12
                        )
                        if y is not None:
                            np.testing.assert_array_equal(b[y > 0], q0[y > 0])
                        if fixed:
                            np.testing.assert_array_equal(D["P"].get(), p)
                        L = D["likelihood"](D, D["P"] if fixed else po, qo)
                        np.testing.assert_allclose(
                            L, kernels.loglikeMissing(G, a, b), atol=1e-7, rtol=1e-12
                        )
                    np.testing.assert_array_equal(G["data"], raw)

    def test_mixed_gl_statistics_preserve_boundaries_curvature_and_tails(self):
        with cudaSession() as cp:
            eps = np.finfo(np.float32).eps
            gamma = 16 * eps / (1 - 16 * eps)
            for K in (17, 32, 64, 128):
                rng = np.random.default_rng(20261008 + K)
                M, N = 143, 149
                P = rng.uniform(0.1, 0.9, (M, K))
                Q = rng.dirichlet(np.ones(K), N)
                Q[:K] = np.eye(K) * (1 - K * 1e-5) + 1e-5
                L = rng.dirichlet([0.3, 0.4, 0.3], (M, N)).astype(np.float32)
                P[0], P[1], P[2], P[4], P[5] = 1e-5, 1 - 1e-5, 0.5, 0.5, 0.5
                L[0], L[1], L[2], L[3] = [0, 0, 1], [1, 0, 0], [0.49, 0.02, 0.49], np.float32(1 / 3)
                L[4], L[5] = [0.3333334, 0.3333332, 0.3333334], [0.3333332, 0.3333334, 0.3333332]
                L[:, -1] = np.float32(1 / 3)
                G = kernels.likelihoodData(L)
                G["data"][6] = [-0.0, 0.0, 1.0]
                G["data"][7, ::2, 0] *= -1
                D = gpu._likelihoodResidentBackend(cp, np, G, P, Q, mixed=True)
                W = D["tiled"]
                a, b = np.triu_indices(K)
                with gpu._cublasDefault(cp):
                    for q_side in (True, False):
                        owner, source = (N, M) if q_side else (M, N)
                        step, tile = (41, 37) if q_side else (37, 41)
                        for lo in range(0, owner, step):
                            hi = min(lo + step, owner)
                            g, h = W["g"][: hi - lo], W["h"][: hi - lo]
                            g.fill(0)
                            h.fill(0)
                            gr, hr = np.zeros(g.shape), np.zeros(h.shape)
                            ga, ha = np.zeros(g.shape), np.zeros(h.shape)
                            for i in range(0, source, tile):
                                j = min(i + tile, source)
                                m0, n0 = (i, lo) if q_side else (lo, i)
                                m1, n1 = (j, hi) if q_side else (hi, j)
                                p, q = D["P"][m0:m1], D["Q"][n0:n1]
                                pp, qq = P[m0:m1], Q[n0:n1]
                                pm, qm = pp.astype(np.float32), qq.astype(np.float32)
                                cp.copyto(W["p32"][: p.shape[0]], p, casting="unsafe")
                                cp.copyto(W["q32"][: q.shape[0]], q, casting="unsafe")
                                s = W["s32"][: p.shape[0] * q.shape[0]].reshape(
                                    p.shape[0], q.shape[0]
                                )
                                cp.matmul(W["p32"][: p.shape[0]], W["q32"][: q.shape[0]].T, out=s)
                                prob = s.get()
                                ideal = pm.astype(float) @ qm.astype(float).T
                                dot = (K + 2) * eps / (1 - (K + 2) * eps)
                                self.assertTrue(np.all(np.abs(prob - ideal) <= dot * np.abs(ideal)))
                                guard = (prob < np.float32(1e-3)) | (
                                    prob > np.float32(1) - np.float32(1e-3)
                                )
                                prob = np.clip(
                                    np.where(guard, pp @ qq.T, prob.astype(float)), 1e-5, 1 - 1e-5
                                )
                                x = G["data"][m0:m1, n0:n1].astype(float)
                                mask = np.signbit(x[..., 0]) | (
                                    (x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])
                                )
                                x[mask] = 1 / 3
                                u = 1 - prob
                                c = x[..., 0] - 2 * x[..., 1] + x[..., 2]
                                den = (
                                    x[..., 0] * u * u
                                    + 2 * x[..., 1] * prob * u
                                    + x[..., 2] * prob * prob
                                )
                                sr = (2 * (x[..., 1] - x[..., 0]) + 2 * c * prob) / den
                                wr = sr * sr - 2 * c / den
                                sr[mask], wr[mask] = 0, 0
                                coeff = (
                                    np.abs(x[..., 0]) + 2 * np.abs(x[..., 1]) + np.abs(x[..., 2])
                                )
                                num = 2 * (np.abs(x[..., 1]) + np.abs(x[..., 0])) + 2 * coeff * (
                                    np.abs(prob)
                                )
                                sb = gamma * (num / den + np.abs(sr))
                                wb = gamma * (sr * sr + 2 * np.abs(c) / den + 2 * coeff / den)
                                wb += (2 * np.abs(sr) + sb) * sb
                                gpu._tiledStats(
                                    D,
                                    D["G"],
                                    p,
                                    q,
                                    m0,
                                    n0,
                                    g,
                                    h,
                                    q_side,
                                    True,
                                    copy_p=False,
                                    copy_q=False,
                                )
                                s = W["s32"][: sr.size].get().reshape(sr.shape)
                                w = W["w32"][: sr.size].get().reshape(sr.shape)
                                with self.subTest(K=K, q_side=q_side, m0=m0, n0=n0):
                                    np.testing.assert_array_equal(s[mask], 0)
                                    np.testing.assert_array_equal(w[mask], 0)
                                    self.assertTrue(np.all(np.abs(s - sr) <= sb))
                                    self.assertTrue(np.all(np.abs(w - wr) <= wb))
                                    np.testing.assert_allclose(
                                        s[guard], sr[guard], rtol=2e-6, atol=1e-6
                                    )
                                    np.testing.assert_allclose(
                                        w[guard], wr[guard], rtol=2e-6, atol=1e-6
                                    )
                                    if m0 == 0 and n0 == 0:
                                        self.assertTrue(
                                            np.all(w[2] < 0)
                                            and np.all(w[4] < 0)
                                            and np.all(w[5] > 0)
                                        )
                                f = pm if q_side else qm
                                z = (f[:, a] * f[:, b]).astype(float)
                                s, w, f = s.astype(float), w.astype(float), f.astype(float)
                                ss, ww = (s.T, w.T) if q_side else (s, w)
                                gr += ss @ f
                                hr += ww @ z
                                ga += np.abs(ss) @ np.abs(f)
                                ha += np.abs(ww) @ np.abs(z)
                            with self.subTest(K=K, q_side=q_side, lo=lo):
                                self.assertTrue(
                                    np.all(np.abs(g.get() - gr) <= 64 * eps * ga + 1e-6)
                                )
                                self.assertTrue(
                                    np.all(np.abs(h.get() - hr) <= 64 * eps * ha + 1e-6)
                                )
                weights = W["weights32"]

                def check(*args, **kwargs):
                    self.assertEqual(
                        (args[2][-2].dtype, args[2][-1].dtype), (cp.float64, cp.float64)
                    )
                    return weights(*args, **kwargs)

                p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                with patch.dict(W, weights32=check), self.subTest(K=K):
                    D["sqp"](D, D["P"], D["Q"], p, q, True)
                    assertValid(p.get(), q.get())
                    np.testing.assert_array_equal(D["P"].get(), P)
                    np.testing.assert_array_equal(D["Q"].get(), Q)
                del D, W, p, q, g, h

    def test_exact_p_tiles_preserve_native_q_and_cpu_maps(self):
        with cudaSession() as cp:
            for K in (8, 9, 10, 12, 16):
                for mode in ("joint", "supervised", "fold"):
                    with self.subTest(K=K, mode=mode):
                        G, p, q = makeGlFixture(K, M=257, N=141)
                        G["data"][:2] = np.float32(1 / 3)
                        G["data"][17::19, 7::11] = [0.49, 0.02, 0.49]
                        G["data"].flags.writeable = False
                        raw = G["data"].copy()
                        G = kernels.foldView(G, 1, 3, 953) if mode == "fold" else G
                        y = None
                        if mode == "supervised":
                            y = np.zeros(q.shape[0], np.uint8)
                            y[::11] = np.resize([1, K], y[::11].shape)
                        D = gpu._likelihoodResidentBackend(cp, np, G, p, q, mixed=True)
                        gpu._prepareSupervision(D, y)
                        D["tiled"]["m"], D["tiled"]["n"] = 71, 43
                        po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        pn, qn = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        stream = cp.cuda.Stream(non_blocking=True)
                        ready = cp.cuda.Event(disable_timing=True)
                        ready.record()
                        stream.wait_event(ready)
                        for _ in range(2):
                            p, q = 0.98 * p + 0.01, 0.98 * q + 0.02 / K
                            p[0], p[1] = 1e-5, 1 - 1e-5
                            with stream:
                                D["P"].set(p)
                                D["Q"].set(q)
                                gpu._superQ(D, D["Q"])
                                q0 = D["Q"].get()
                                gpu._residentMap(D, D["P"], D["Q"], po, qo)
                                D["q_sqp"](
                                    (D["N"],),
                                    (D["block"],),
                                    (D["G"], *D["dims"], D["P"], D["Q"], qn),
                                    shared_mem=D["sqp_mem"],
                                )
                                gpu._superQ(D, qn)
                                D["p_sqp"](
                                    (D["M"],),
                                    (D["block"],),
                                    (D["G"], *D["dims"], D["P"], qn, pn),
                                    shared_mem=D["sqp_mem"],
                                )
                                a, b = po.get(), qo.get()
                                np.testing.assert_allclose(b, qn.get(), atol=2e-12, rtol=2e-12)
                                np.testing.assert_allclose(a, pn.get(), atol=2e-10, rtol=2e-10)
                                L = D["likelihood"](D, po, qo)
                            pr, qr = np.empty_like(p), np.empty_like(q0)
                            functions.sqpMap(G, p, q0, pr, qr, functions.sqpState(p, q0), y)
                            np.testing.assert_allclose(a, pr, atol=2e-10, rtol=2e-10)
                            np.testing.assert_allclose(b, qr, atol=2e-10, rtol=2e-10)
                            np.testing.assert_allclose(
                                L, kernels.loglike(G, a, b), atol=1e-7, rtol=1e-12
                            )
                            assertValid(a, b)
                            self.assertLessEqual(
                                float(np.max(np.abs(a - p))),
                                defaults.LIKELIHOOD_TRUST_RADIUS + 2e-12,
                            )
                            self.assertLessEqual(
                                float(np.max(np.abs(b - q0))),
                                defaults.LIKELIHOOD_TRUST_RADIUS + 2e-12,
                            )
                            if y is not None:
                                np.testing.assert_array_equal(b[y > 0], q0[y > 0])
                            np.testing.assert_array_equal(G["data"], raw)
                        del D, po, qo, pn, qn
                        gpu._releaseCuda(cp)

    def test_fixed_p_never_allocates_or_uses_p_tiles(self):
        with cudaSession() as cp:
            for K in (8, 12, 16):
                for mixed in (False, True):
                    G, p, q = makeGlFixture(K, M=73, N=53)
                    D = gpu._likelihoodResidentBackend(cp, np, G, p, q, fixed=True, mixed=mixed)
                    self.assertNotIn("tiled", D)
                    out = cp.empty_like(D["Q"])
                    with patch.object(
                        gpu, "_tiledPMap", side_effect=AssertionError("Fixed P used P tiles")
                    ):
                        D["sqp_q"](D, D["P"], D["Q"], out, mixed)
                    np.testing.assert_array_equal(D["P"].get(), p)
                    assertValid(p, out.get())
                    del D, out

    def test_mixed_proposals_skip_exact_backtracking_buffers(self):
        with cudaSession() as cp:
            extrapolate = gpu._zalExtrapolate
            for stream, fixed in ((False, False), (False, True), (True, False), (True, True)):
                with self.subTest(stream=stream, fixed=fixed):
                    G, p, q = makeGlFixture(5, M=139)
                    if stream:
                        D = gpu._likelihoodStreamedBackend(
                            cp,
                            np,
                            G,
                            p,
                            q,
                            max_bytes=11 * G["data"][0].nbytes,
                            prefetch=False,
                            exact=True,
                            mixed=True,
                            fixed=fixed,
                        )
                    else:
                        D = gpu._likelihoodResidentBackend(cp, np, G, p, q, mixed=True, fixed=fixed)
                    gpu._prepareOptimizer(D, None, fixed)

                    def check(*args, **kw):
                        cache = kw["base"]
                        if kw["mixed"]:
                            self.assertIsNone(cache)
                            return extrapolate(*args, **kw)
                        self.assertIsNotNone(cache)
                        p1, q1 = args[3].copy(), args[5].copy()
                        ok = extrapolate(*args, **kw)
                        self.assertTrue(ok)
                        np.testing.assert_array_equal(cache[1].get(), q1.get())
                        if not fixed:
                            np.testing.assert_array_equal(cache[0].get(), p1.get())
                        return ok

                    for mixed in (True, False):
                        if not mixed:
                            gpu._releaseMixed(D)
                            gpu.zalRestart(D["Z"])
                        L = D["likelihood"](D, D["P"], D["Q"])
                        with (
                            patch.object(gpu, "_zalExtrapolate", side_effect=check) as call,
                            patch.object(
                                gpu,
                                "_zalSolve",
                                side_effect=lambda a, b: np.zeros_like(b, dtype=np.float32),
                            ),
                        ):
                            gpu._sqpProposal(
                                cp,
                                D,
                                D["P"],
                                D["Q"],
                                D["p1"],
                                D["p2"],
                                D["q1"],
                                D["q2"],
                                D["Z"],
                                L,
                                mixed,
                                fixed,
                            )
                        call.assert_called_once()
                        if mixed:
                            self.assertNotIn("base", D)

    def test_actual_first_map_survives_rejected_acceleration(self):
        with cudaSession() as cp:
            for k in (3, 17):
                _, g, p, q = makeLikelihoodFixture(M=67, N=43, K=k)
                g = kernels.foldView(g, 1, 3, 37)
                y = np.zeros(q.shape[0], np.uint8)
                y[::11] = 1
                kernels.superQ(q, y)
                for fixed in (False, True):
                    for stream in (False, True):
                        for success in (False, True):
                            with self.subTest(k=k, fixed=fixed, stream=stream, success=success):
                                d = (
                                    gpu._likelihoodStreamedBackend(
                                        cp,
                                        np,
                                        g,
                                        p,
                                        q,
                                        max_bytes=7 * q.shape[0] * 12,
                                        prefetch=False,
                                        exact=True,
                                        fixed=fixed,
                                    )
                                    if stream
                                    else gpu._likelihoodResidentBackend(
                                        cp, np, g, p, q, fixed=fixed
                                    )
                                )
                                gpu._prepareOptimizer(d, y, fixed)
                                pr = None if fixed else cp.empty_like(d["P"])
                                qr = cp.empty_like(d["Q"])
                                fn = d["sqp_q" if fixed else "sqp"]
                                if fixed:
                                    fn(d, d["P"], d["Q"], qr)
                                else:
                                    fn(d, d["P"], d["Q"], pr, qr)
                                ref = d["likelihood"](d, d["P"] if fixed else pr, qr)
                                d["base"] = (
                                    None if fixed else cp.full_like(d["P"], cp.nan),
                                    cp.full_like(d["Q"], cp.nan),
                                )
                                d["sqp_q" if fixed else "sqp"] = MagicMock(wraps=fn)
                                correct = gpu._zalCorrect

                                def corrupt(*args, **kwargs):
                                    correct(*args, **kwargs)
                                    args[1].fill(cp.nan)

                                pair = gpu._streamedPair
                                used = []

                                def trackPair(*args, **kwargs):
                                    ok = pair(*args, **kwargs)
                                    used.append(ok)
                                    return ok

                                with (
                                    patch.object(gpu, "_streamedPair", side_effect=trackPair),
                                    patch.object(
                                        gpu,
                                        "_zalSolve",
                                        side_effect=lambda a, b: (
                                            np.zeros_like(b, dtype=np.float32) if success else None
                                        ),
                                    ),
                                    patch.object(gpu, "_zalCorrect", side_effect=corrupt),
                                    patch.object(
                                        gpu, "_zalScore", return_value=(ref - 11.0, False)
                                    ),
                                ):
                                    result = gpu._sqpProposal(
                                        cp,
                                        d,
                                        d["P"],
                                        d["Q"],
                                        d["p1"],
                                        d["p2"],
                                        d["q1"],
                                        d["q2"],
                                        d["Z"],
                                        ref - 10.0,
                                        False,
                                        fixed,
                                    )
                                self.assertEqual(
                                    d["sqp_q" if fixed else "sqp"].call_count, 0 if any(used) else 2
                                )
                                self.assertEqual(result, (ref, True))
                                np.testing.assert_array_equal(d["q1"].get(), qr.get())
                                if not fixed:
                                    np.testing.assert_array_equal(d["p1"].get(), pr.get())
                                if not success:
                                    self.assertTrue(bool(cp.isnan(d["base"][1]).all().get()))
                                del d, pr, qr
                                gpu._releaseCuda(cp)

    def test_cuda_flat_likelihoods_are_neutral_when_available(self):
        with cudaSession() as cp:
            M, N, K = 16, 11, 3
            flat = np.float32(1.0 / 3.0)
            G = kernels.likelihoodData(np.full((M, N, 3), flat, dtype=np.float32), check=False)
            rng = np.random.default_rng(41)
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.random((N, K))
            Q /= Q.sum(axis=1, keepdims=True)
            D = gpu._likelihoodResidentBackend(cp, np, G, P, Q)
            p1, q1 = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            gpu._residentEmMap(D, D["P"], D["Q"], p1, q1)
            np.testing.assert_allclose(cp.asnumpy(p1), P, atol=2e-15, rtol=0.0)
            np.testing.assert_allclose(cp.asnumpy(q1), Q, atol=2e-15, rtol=0.0)
            gpu._residentMap(D, D["P"], D["Q"], p1, q1)
            np.testing.assert_allclose(cp.asnumpy(p1), P, atol=2e-15, rtol=0.0)
            np.testing.assert_allclose(cp.asnumpy(q1), Q, atol=2e-15, rtol=0.0)
            np.testing.assert_allclose(
                D["likelihood"](D, D["P"], D["Q"]),
                M * N * np.log(float(flat)),
                atol=1e-12,
                rtol=0.0,
            )
            X = kernels.foldView(G, 1, 3, 71)
            F = gpu._likelihoodResidentBackend(cp, np, X, P, Q)
            np.testing.assert_allclose(
                gpu._foldDeviance(F, F["P"], F["Q"]),
                kernels.devianceFold(G, P, Q, 1, 3, 71),
                atol=1e-12,
                rtol=0.0,
            )
            T = gpu._svdTiles(cp, np, G, None, K, 1 << 20)
            np.testing.assert_array_equal(
                gpu._svdFrequencies(T), np.full(M, -1.0, dtype=np.float32)
            )
            for _, _, tile in gpu._svdRows(T):
                self.assertFalse(bool(cp.any(tile).get()))
            mix = np.full((2, N, 3), flat, dtype=np.float32)
            mix[0, ::2] = (1.0, 0.0, 0.0)
            H = kernels.likelihoodData(mix, check=False)
            f_ref = np.empty(2, dtype=np.float32)
            kernels.estimateFreq(H, f_ref, empty=-1.0)
            np.testing.assert_allclose(
                gpu._svdFrequencies(gpu._svdTiles(cp, np, H, None, K, 1 << 20)),
                f_ref,
                atol=2e-7,
                rtol=0.0,
            )
            Ds = gpu._likelihoodStreamedBackend(
                cp, np, G, P, Q, max_bytes=3 * G["data"][0].nbytes, exact=True
            )
            p1, q1 = cp.empty_like(Ds["P"]), cp.empty_like(Ds["Q"])
            gpu._streamedEmMap(Ds, Ds["P"], Ds["Q"], p1, q1)
            np.testing.assert_allclose(cp.asnumpy(p1), P, atol=2e-15, rtol=0.0)
            np.testing.assert_allclose(cp.asnumpy(q1), Q, atol=2e-15, rtol=0.0)


### Check CUDA EM maps, bootstrap kernels, and exact binary-tree reductions
class CudaEmAndBootstrapTest(unittest.TestCase):
    def test_exact_em_covers_marker_and_sample_tile_tails(self):
        with cudaSession() as cp:
            M, N, K = 263, 4101, 17
            rng = np.random.default_rng(27431)
            P = rng.uniform(0.1, 0.9, (M, K))
            P[0], P[1] = 1e-5, 1 - 1e-5
            Q = rng.dirichlet(np.ones(K), N)
            x = rng.integers(0, 3, (M, N), dtype=np.uint8)
            x[3], x[:, -1] = 9, 9
            x[::13, ::11] = 9
            L = rng.uniform(0.01, 1.0, (M, N, 3)).astype(np.float32)
            L /= L.sum(axis=2, keepdims=True)
            L[3], L[:, -1] = np.float32(1 / 3), np.float32(1 / 3)
            a, b = np.empty_like(P), np.empty_like(P)
            c, d = np.empty_like(Q), np.empty_like(Q)
            for gl in (False, True):
                G = kernels.foldView(
                    kernels.likelihoodData(L) if gl else packGenotypes(x), 2, 5, 27431
                )
                functions._emMaps(G, P, Q, np.zeros_like(Q), a, b, c, d, None)
                for mode in ("resident", "streamed"):
                    if mode == "resident":
                        D = (gpu._likelihoodResidentBackend if gl else gpu._residentBackend)(
                            cp, np, G, P, Q
                        )
                    else:
                        D = (gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend)(
                            cp,
                            np,
                            G,
                            P,
                            Q,
                            max_bytes=31 * G["data"][0].nbytes,
                            exact=True,
                            prefetch=False,
                        )
                    gpu._prepareOptimizer(D, None, False)
                    E = D["em"] = gpu._emBackend(D, False)
                    with self.subTest(mode=mode, gl=gl):
                        E["map"](D, D["P"], D["Q"], D["p1"], D["q1"])
                        np.testing.assert_allclose(D["p1"].get(), a, atol=2e-12, rtol=1e-12)
                        np.testing.assert_allclose(D["q1"].get(), c, atol=2e-12, rtol=1e-12)
                        E["map_q"](D, D["P"], D["Q"], D["q1"])
                        np.testing.assert_allclose(D["q1"].get(), c, atol=2e-12, rtol=1e-12)
                        size = sum(
                            v.nbytes for v in E["em_blas"].values() if isinstance(v, cp.ndarray)
                        )
                        self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)

    def test_maps_preserve_precision_modes_masks_and_missing_rows(self):
        with cudaSession() as cp:
            for K in (1, 5, 17, 128):
                rng = np.random.default_rng(21743 + K)
                M, N = 139, 137
                P = rng.uniform(0.1, 0.9, (M, K))
                P[0], P[1] = 1e-5, 1 - 1e-5
                Q = rng.dirichlet(np.ones(K), N)
                x = rng.integers(0, 3, (M, N), dtype=np.uint8)
                x[0], x[1], x[3], x[:, 7] = 0, 2, 9, 9
                x[::13, ::11] = 9
                G = packGenotypes(x)
                if K == 5:
                    G = kernels.foldView(G, 2, 5, 21743)
                before = G["data"].tobytes()
                for storage in ("resident", "streamed"):
                    for mode in ("joint", "fixed", "supervised"):
                        fixed = mode == "fixed"
                        y = np.zeros(N, dtype=np.uint8) if mode == "supervised" else None
                        if y is not None:
                            y[:2] = [1, min(K, 2)]
                        q = Q.copy()
                        if y is not None:
                            kernels.superQ(q, y)
                        a, b = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                        c, d = np.empty_like(q), np.empty_like(q)
                        functions._emMaps(G, P, q, np.zeros_like(q), a, b, c, d, y)
                        D = (
                            gpu._residentBackend(cp, np, G, P, q, fixed=fixed)
                            if storage == "resident"
                            else gpu._streamedBackend(
                                cp,
                                np,
                                G,
                                P,
                                q,
                                fixed=fixed,
                                max_bytes=31 * G["data"][0].nbytes,
                                exact=True,
                                prefetch=False,
                            )
                        )
                        gpu._prepareOptimizer(D, y, fixed)
                        E = D["em"] = gpu._emBackend(D, fixed)
                        p1, p2, q1, q2 = (D[k] for k in ("p1", "p2", "q1", "q2"))
                        with self.subTest(K=K, storage=storage, mode=mode):
                            if fixed:
                                E["map_q"](D, D["P"], D["Q"], q1)
                                E["map_q"](D, D["P"], q1, q2)
                            else:
                                E["map"](D, D["P"], D["Q"], p1, q1)
                                gpu._superQ(D, q1)
                                E["map"](D, p1, q1, p2, q2)
                            gpu._superQ(D, q2)
                            np.testing.assert_allclose(q1.get(), c, atol=2e-12, rtol=1e-12)
                            np.testing.assert_allclose(q2.get(), d, atol=2e-12, rtol=1e-12)
                            if not fixed:
                                np.testing.assert_allclose(p1.get(), a, atol=2e-12, rtol=1e-12)
                                np.testing.assert_allclose(p2.get(), b, atol=2e-12, rtol=1e-12)
                            np.testing.assert_array_equal(D["P"].get(), P)
                            np.testing.assert_array_equal(D["Q"].get(), q)
                            np.testing.assert_array_equal(q2.get()[7], q[7])
                            np.testing.assert_array_equal((D["P"] if fixed else p2).get()[3], P[3])
                            assertValid((D["P"] if fixed else p2).get(), q2.get())
                            self.assertEqual(G["data"].tobytes(), before)
                        del D, E, p1, p2, q1, q2
                        gpu._releaseCuda(cp)

    def test_weak_qn_uses_the_better_second_em_map(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(21747)
            M, N, K = 71, 53, 5
            G = packGenotypes(rng.integers(0, 3, (M, N), dtype=np.uint8))
            P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            for storage in ("resident", "streamed"):
                for fixed in (False, True):
                    D = (
                        gpu._residentBackend(cp, np, G, P, Q, fixed=fixed)
                        if storage == "resident"
                        else gpu._streamedBackend(
                            cp,
                            np,
                            G,
                            P,
                            Q,
                            fixed=fixed,
                            max_bytes=19 * G["data"][0].nbytes,
                            exact=True,
                            prefetch=False,
                        )
                    )
                    gpu._prepareOptimizer(D, None, fixed)
                    p1, p2, q1, q2 = (D[k] for k in ("p1", "p2", "q1", "q2"))
                    a, b = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                    c, d = np.empty_like(Q), np.empty_like(Q)
                    functions._emMaps(G, P, Q, np.zeros_like(Q), a, b, c, d)
                    initial = D["likelihood"](D, D["P"], D["Q"])
                    ref = kernels.loglikeMissing(G, P if fixed else b, d)

                    def weak(
                        cp, q, q1, q2, out, p=None, p1=None, p2=None, po=None, w=None, red=None
                    ):
                        cp.copyto(out, q + 1e-9 * (q2 - q))
                        if po is not None:
                            cp.copyto(po, p + 1e-9 * (p2 - p))

                    with (
                        self.subTest(storage=storage, fixed=fixed),
                        patch.object(gpu, "_qn", side_effect=weak),
                        patch.object(
                            cp, "asnumpy", side_effect=AssertionError("EM left the device")
                        ),
                    ):
                        val, first = gpu._emProposal(
                            D, G, P, D["P"], D["Q"], p1, p2, q1, q2, initial, None, fixed, 1e-3
                        )
                        tiny = D["likelihood"](D, D["P"] if fixed else p1, q1)
                        self.assertTrue(
                            kernels.scoreImproves(tiny, initial) and tiny - initial < 1e-3
                        )
                        self.assertTrue(not first and ref - initial > 1e-3)
                        self.assertAlmostEqual(val, ref, places=9)
                        np.testing.assert_allclose(q2.get(), d, atol=2e-12, rtol=1e-12)
                        if not fixed:
                            np.testing.assert_allclose(p2.get(), b, atol=2e-12, rtol=1e-12)

    def test_high_k_likelihood_em_matches_cpu_and_rescue_is_monotone(self):
        with cudaSession() as cp:
            G, P, Q = makeLargeFixture(128, True)
            Gf = kernels.foldView(G, 1, 3, 1881)
            pr, qr, t = np.empty_like(P), np.empty_like(Q), np.zeros_like(Q)
            kernels.accelP(Gf, P, pr, Q, t)
            kernels.accelQ(Q, qr, t)
            for fixed in (False, True):
                for stream in (False, True):
                    args = {"max_bytes": 19 * Gf["data"][0].nbytes, "exact": True} if stream else {}
                    D = gpu._tiledBackend(cp, np, Gf, P, Q, gl=True, fixed=fixed, **args)
                    p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    if fixed:
                        D["map_q"](D, D["P"], D["Q"], q)
                    else:
                        D["map"](D, D["P"], D["Q"], p, q)
                    with self.subTest(em_fixed=fixed, stream=stream):
                        np.testing.assert_allclose(q.get(), qr, atol=2e-12, rtol=2e-12)
                        if not fixed:
                            np.testing.assert_allclose(p.get(), pr, atol=2e-12, rtol=2e-12)
                    del D, p, q

                Dr = gpu._tiledBackend(cp, np, G, P, Q, gl=True, fixed=fixed)
                gpu._prepareOptimizer(Dr, None, fixed)
                p, q = Dr["P"], Dr["Q"]
                L = Dr["likelihood"](Dr, p, q)
                L1, first = gpu._gpuEmProposal(
                    Dr, p, q, Dr["p1"], Dr["p2"], Dr["q1"], Dr["q2"], L, fixed
                )
                po = p if fixed else Dr["p1" if first else "p2"]
                qo = Dr["q1" if first else "q2"]
                with self.subTest(rescue_fixed=fixed):
                    self.assertGreater(L1, L)
                    self.assertAlmostEqual(L1, kernels.loglike(G, po.get(), qo.get()), places=8)
                    assertValid(po.get(), qo.get())
                    np.testing.assert_array_equal(p.get(), P)
                    np.testing.assert_array_equal(q.get(), Q)
                del Dr, p, q, po, qo

    def test_bootstrap_weights_share_the_stable_posterior_formula(self):
        with cudaSession() as cp:
            h = np.tile([1e-5, 0.3, 1.0 - 1e-5], 6)
            L = np.repeat(
                np.float32(
                    [
                        [1, 0, 0],
                        [0, 1, 0],
                        [0, 0, 1],
                        [0.49, 0.02, 0.49],
                        [0.001, 0.099, 0.9],
                        [1 / 3] * 3,
                    ]
                ),
                3,
                axis=0,
            )
            a, b = _posterior(L, h, 1.0 - h)
            src = gpu._CUDA_SOURCE + gpu._LIKELIHOOD_CUDA_SOURCE
            src += gpu._TILED_CUDA_SOURCE + gpu._BOOT_CUDA_SOURCE + _BOOT_SOURCE
            src = gpu._kernelSource(src, 3, gpu._kernelConfiguration(3)[0], True)
            fn = cp.RawModule(code=src, options=("--std=c++17",)).get_function("boot_precision")
            out = cp.empty((h.size, 4), cp.float64)
            fn((1,), (128,), (cp.asarray(L), cp.asarray(h), out, np.int32(h.size)))
            got = out.get()
            np.testing.assert_array_equal(got[:, :2], got[:, 2:])
            np.testing.assert_allclose(got[:, 0], a, atol=2e-13, rtol=2e-14)
            np.testing.assert_allclose(got[:, 1], b, atol=2e-13, rtol=2e-14)

    def test_weighted_boundary_maps_and_em_rescue_preserve_modes(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(947)
            M, N = 37, 1029
            u = np.array([0, 1, 2, 3, 6, 12, 18, 25, 36], np.uint32)
            w = np.array([2, 5, 0, 4, 5, 6, 3, 8, 3], np.uint32)
            for K in (3, 17):
                P = rng.uniform(0.1, 0.9, (M, K))
                P[0], P[1] = 1e-5, 1.0 - 1e-5
                Q = rng.dirichlet(np.ones(K), N)
                Q[:K] = np.eye(K)
                L = rng.dirichlet([0.3, 0.2, 0.4], (M, N)).astype(np.float32)
                L[0], L[1] = [0.49, 0.02, 0.49], [0.9, 0.099, 0.001]
                L[3], L[:, -1] = np.float32(1.0 / 3.0), np.float32(1.0 / 3.0)
                L[u[4], :3] = [0.333, 0.334, 0.333]
                G = kernels.likelihoodData(L)
                for mode in ("joint", "fixed", "supervised"):
                    fixed, y, q = mode == "fixed", None, Q.copy()
                    if mode == "supervised":
                        y = np.zeros(N, np.uint8)
                        y[-3:] = [1, 2, 3]
                    q_start = q.copy()
                    for streamed in (False, True):
                        with self.subTest(K=K, mode=mode, streamed=streamed):
                            run = {"fixed": fixed}
                            if streamed:
                                run["boot_bytes"] = 5 * G["data"][0].nbytes
                            D = gpu._bootBackend(cp, np, G, P, q, y, run)
                            D["u"] = u
                            if "s" in D:
                                D["s"][: u.size].set(u)
                            D["w"][: u.size].set(w)
                            p = D["P"][: u.size]
                            p.set(P[u])
                            cp.copyto(D["Q"], D["Q0"])
                            gpu._superQ(D, D["Q"])
                            q0 = D["Q"].get()
                            if y is not None:
                                np.testing.assert_array_equal(D["Q0"].get()[y > 0], q0[y > 0])
                            h = np.clip(P[u] @ q0.T, 1e-5, 1.0 - 1e-5)
                            a, b = _posterior(L[u], h, 1.0 - h)
                            sa, sb = a @ q0, b @ q0
                            den = P[u] * sa + (1.0 - P[u]) * sb
                            pr = np.clip(
                                np.divide(P[u] * sa, den, out=P[u].copy(), where=den > 0),
                                1e-5,
                                1 - 1e-5,
                            )
                            pr[w == 0] = P[u[w == 0]]
                            t = (a - b).T @ (w[:, None] * P[u]) + (w[:, None] * b).sum(0)[:, None]
                            obs = np.any(L[u] != L[u, :, :1], axis=2)
                            n = 2.0 * (w[:, None] * obs).sum(axis=0)
                            keep = n > 0.0
                            qr = q0.copy()
                            qr[keep] = np.clip(q0[keep] * t[keep] / n[keep, None], 1e-5, 1.0 - 1e-5)
                            qr[keep] /= qr[keep].sum(axis=1, keepdims=True)
                            if y is not None:
                                qr[y > 0] = q0[y > 0]
                            po = None if fixed else D["P1"][: u.size]
                            gpu._bootScan(D, p, D["Q"], po, D["Q1"])
                            np.testing.assert_allclose(D["Q1"].get(), qr, atol=2e-10, rtol=2e-10)
                            if not fixed:
                                np.testing.assert_allclose(po.get(), pr, atol=2e-10, rtol=2e-10)
                            L0 = gpu._bootScan(D, p, D["Q"])
                            np.testing.assert_allclose(
                                L0, kernels.loglikeWeighted(G, P, q0, u, w), atol=1e-9, rtol=2e-12
                            )
                            L1 = gpu._bootScan(D, p if fixed else po, D["Q1"])
                            p2 = None if fixed else D["P2"][: u.size]
                            gpu._bootScan(D, p if fixed else po, D["Q1"], p2, D["Q2"])
                            L2 = gpu._bootScan(D, p if fixed else p2, D["Q2"])
                            ll = gpu._bootEmStep(D, L0)
                            self.assertGreaterEqual(ll + 1e-9, max(L0, L1, L2))
                            self.assertAlmostEqual(ll, gpu._bootScan(D, p, D["Q"]), places=9)
                            assertValid(p.get(), D["Q"].get())
                            if fixed:
                                np.testing.assert_array_equal(p.get(), P[u])
                            if y is not None:
                                np.testing.assert_array_equal(D["Q"].get()[y > 0], q0[y > 0])
                            np.testing.assert_array_equal(q, q_start)
                            del D, p, po, p2

    def test_block_sum_and_gl_reduce_match_binary_tree(self):
        with cudaSession() as cp:
            v = _reductionValues(128)
            x = np.stack([np.roll(v, 3 * i, axis=1) for i in range(5)])
            ref = _reductionTree(_reductionTree(x.reshape(x.shape[0], x.shape[1], 4, 32)))
            out = cp.empty((x.shape[0], x.shape[1]), cp.float64)
            _reductionProbe(cp, 3, 128).get_function("probe_block_sum")(
                (5,), (128,), (cp.asarray(x), out, np.int32(v.shape[0]))
            )
            got = out.get()
            np.testing.assert_array_equal(got, ref)
            self.assertEqual(got.tobytes(), ref.tobytes())

            for K in (1, 3, 8, 16):
                for block in (32, 64, 128):
                    v, mod = _reductionValues(block), _reductionProbe(cp, K, block)
                    fn = mod.get_function("probe_gl_reduce")
                    for count in (K, 2 * K):
                        x = np.stack(
                            [
                                np.roll(v[(np.arange(count) + i) % len(v)], i, axis=1)
                                for i in range(len(v))
                            ]
                        )
                        ref = _reductionTree(x)
                        out = cp.empty((len(v), count), cp.float64)
                        with self.subTest(K=K, block=block, count=count):
                            fn(
                                (len(v),),
                                (block,),
                                (cp.asarray(x), out, np.int32(count)),
                                shared_mem=count * block * 8,
                            )
                            got = out.get()
                            np.testing.assert_array_equal(got, ref)
                            self.assertEqual(got.tobytes(), ref.tobytes())

    def test_packed_loglike_and_shared_handle_extreme_underflow_missing_and_nonfinite(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(2026)
            for K in (1, 5, 16, 24):
                block, _, mem = gpu._kernelConfiguration(K)
                names = ["packed_loglike"]
                if K >= 16:
                    names.append("packed_loglike_shared")
                kern, _ = gpu._compileKernels(cp, K, block, names)
                for N in (1, 31, 128, 4200):
                    M = 8
                    P = rng.uniform(0.1, 0.9, (M, K))
                    Q = rng.dirichlet(np.ones(K), N)
                    geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
                    # Row 0: 30+ homozygotes at h=1e-10 (p2^2 underflow fallback)
                    P[0] = 0.0
                    geno[0] = 2
                    # Row 1: 30+ heterozygotes at h=1e-10 (p1 underflow fallback)
                    P[1] = 0.0
                    geno[1] = 1
                    # Row 2: alternating hom + het at h=1e-10
                    P[2] = 0.0
                    geno[2, 0::2] = 2
                    geno[2, 1::2] = 1
                    # Row 3: all missing -> exact 0.0
                    geno[3] = 9
                    # Row 4: non-finite P -> NaN without poisoning neighboring rows
                    P[4, 0] = np.nan
                    P[5, 0] = np.inf
                    geno[4], geno[5] = 1, 0
                    G = packGenotypes(geno)
                    B = cp.asarray(G["data"])
                    Pd, Qd = cp.asarray(P), cp.asarray(Q)
                    h = np.clip(P[:4] @ Q.T, 1e-10, 1.0 - 1e-10)
                    v = np.where(
                        geno[:4] == 0,
                        (1.0 - h) ** 2,
                        np.where(geno[:4] == 2, h * h, np.where(geno[:4] == 1, h * (1.0 - h), 1.0)),
                    )
                    ref = np.log(v).sum(axis=1)
                    ref_tail = kernels.loglikeMissing(
                        kernels.packedGenotypes(np.ascontiguousarray(G["data"][6:]), N),
                        np.ascontiguousarray(P[6:]),
                        Q,
                    )
                    for name, rows in (("packed_loglike", 1), ("packed_loglike_shared", 4)):
                        if name not in kern:
                            continue
                        out = cp.empty(M, dtype=cp.float64)
                        args = (
                            B,
                            np.int32(M),
                            np.int32(N),
                            np.int32(G["data"].shape[1]),
                            Pd,
                            Qd,
                            out,
                        )
                        kern[name](((M + rows - 1) // rows,), (block * rows,), args, shared_mem=mem)
                        got = out.get()
                        with self.subTest(kernel=name, K=K, N=N):
                            np.testing.assert_allclose(got[:4], ref, rtol=1e-12, atol=1e-8)
                            self.assertEqual(got[3], 0.0)
                            self.assertTrue(np.isnan(got[4]) and np.isnan(got[5]))
                            np.testing.assert_allclose(
                                got[6:].sum(), ref_tail, rtol=1e-12, atol=1e-8
                            )

    def test_single_launch_fused_stats_and_high_k_resident_tiles_match_reference(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(2027)
            for K in (2, 5, 8, 9):
                M, N = 1029, 1100
                P = rng.uniform(0.1, 0.9, (M, K))
                Q = rng.dirichlet(np.ones(K), N)
                geno = rng.binomial(2, np.clip(P @ Q.T, 0.05, 0.95)).astype(np.uint8)
                geno[::23, ::17] = 9
                G = packGenotypes(geno)
                with patch.object(gpu, "_useFused", return_value=True):
                    D = gpu._residentBackend(cp, np, G, P, Q, mixed=True)
                W = D["blas"]
                P_sub, Q_sub, g_sub = P[5:], Q[7:], geno[5:, 7:]
                pt, qt = cp.asarray(P_sub, dtype=cp.float32), cp.asarray(Q_sub, dtype=cp.float32)
                for q_side in (True, False):
                    grad, hess = referenceSqpStats(g_sub, P_sub, Q_sub, q_side)
                    g = cp.full(grad.shape, cp.nan, dtype=cp.float64)
                    h = cp.full(hess.shape, cp.nan, dtype=cp.float64)
                    with self.subTest(K=K, q_side=q_side):
                        gpu._fusedStats(D, W, D["G"], pt, qt, 5, 7, g, h, q_side, first=True)
                        np.testing.assert_allclose(g.get(), grad, atol=5e-4, rtol=1e-4)
                        np.testing.assert_allclose(h.get(), hess, atol=5e-4, rtol=1e-4)
                        gpu._fusedStats(D, W, D["G"], pt, qt, 5, 7, g, h, q_side, first=False)
                        np.testing.assert_allclose(g.get(), 2.0 * grad, atol=1e-3, rtol=1e-4)
                        np.testing.assert_allclose(h.get(), 2.0 * hess, atol=1e-3, rtol=1e-4)
                del D

            # Resident K=24 with m32=2048, n32=2048 active matches exact reference maps
            M, N, K = 2100, 1200, 24
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            geno = rng.binomial(2, np.clip(P @ Q.T, 0.05, 0.95)).astype(np.uint8)
            geno[::31, ::29] = 9
            G = packGenotypes(geno)
            D = gpu._residentBackend(cp, np, G, P, Q, mixed=True)
            W = D["tiled"]
            self.assertEqual((W.get("m32"), W.get("n32")), (2048, 1200))
            self.assertEqual((W["m"], W["n"]), (512, 512))
            p_mix, q_mix = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            p_ref, q_ref = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            D["map"](D, D["P"], D["Q"], p_mix, q_mix, True)
            D["map"](D, D["P"], D["Q"], p_ref, q_ref, False)
            np.testing.assert_allclose(q_mix.get(), q_ref.get(), atol=5e-5, rtol=5e-5)
            np.testing.assert_allclose(p_mix.get(), p_ref.get(), atol=5e-5, rtol=5e-5)
            del D

    def test_gpu_supervised_skipping_matches_cpu_across_layouts_and_modes(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(2029)
            M, N = 280, 131
            for K in (3, 5, 12, 24):
                P = rng.uniform(0.1, 0.9, (M, K))
                Q0 = rng.dirichlet(np.ones(K), N)
                geno = rng.binomial(2, np.clip(P @ Q0.T, 0.05, 0.95)).astype(np.uint8)
                geno[::19, ::13] = 9
                G = packGenotypes(geno)
                lbl = (np.arange(N, dtype=np.uint8) % K) + 1
                layouts = (
                    ("prefix", np.concatenate([lbl[:65], np.zeros(N - 65, np.uint8)])),
                    ("suffix", np.concatenate([np.zeros(66, np.uint8), lbl[66:]])),
                    ("interlv", np.where(np.arange(N) % 5 != 0, lbl, 0).astype(np.uint8)),
                    ("full", lbl.copy()),
                )
                for name, y in layouts:
                    Q = Q0.copy()
                    kernels.initQ(Q, y)
                    pr, qr = np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(G, P, Q, pr, qr, functions.sqpState(P, Q), y)
                    pe_r, qe_r = np.empty_like(P), np.empty_like(Q)
                    functions._emMap(G, P, pe_r, Q, qe_r, np.zeros_like(Q), y)
                    for mode in ("resident", "streamed"):
                        with patch.object(gpu, "_useFused", return_value=(K == 5)):
                            if mode == "resident":
                                D = gpu._residentBackend(cp, np, G, P, Q, mixed=True, fixed=False)
                            else:
                                D = gpu._streamedBackend(
                                    cp,
                                    np,
                                    G,
                                    P,
                                    Q,
                                    max_bytes=96 * G["data"][0].nbytes,
                                    exact=True,
                                    mixed=True,
                                    fixed=False,
                                    prefetch=False,
                                )
                        gpu._prepareSupervision(D, y)
                        po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        for mixed in (True, False):
                            with self.subTest(K=K, layout=name, mode=mode, mixed=mixed):
                                qo.fill(cp.nan)
                                po.fill(cp.nan)
                                D["map"](D, D["P"], D["Q"], po, qo, mixed)
                                got_q, got_p = qo.get(), po.get()
                                np.testing.assert_allclose(
                                    got_q[y > 0], Q[y > 0], atol=2e-15, rtol=0
                                )
                                tol = 1e-4 if mixed else 1e-9
                                np.testing.assert_allclose(got_q, qr, atol=tol, rtol=tol)
                                np.testing.assert_allclose(got_p, pr, atol=tol, rtol=tol)
                        # Also verify resident mixed indexed Q when q32 is absent
                        if mode == "resident" and K == 3 and name == "interlv":
                            D["q32"] = None
                            qo.fill(cp.nan)
                            po.fill(cp.nan)
                            D["map"](D, D["P"], D["Q"], po, qo, True)
                            got_q = qo.get()
                            np.testing.assert_allclose(got_q[y > 0], Q[y > 0], atol=2e-15, rtol=0)
                            np.testing.assert_allclose(got_q, qr, atol=1e-4, rtol=1e-4)
                        # Verify GPU EM maps skip fixed samples cleanly too
                        D["em"] = gpu._emBackend(D, fixed=False)
                        qo.fill(cp.nan)
                        po.fill(cp.nan)
                        D["em"]["map"](D, D["P"], D["Q"], po, qo)
                        gpu._superQ(D, qo)
                        with self.subTest(K=K, layout=name, mode=mode, em=True):
                            np.testing.assert_allclose(
                                qo.get()[y > 0], Q[y > 0], atol=2e-15, rtol=0
                            )
                            np.testing.assert_allclose(qo.get(), qe_r, atol=1e-11, rtol=1e-11)
                            np.testing.assert_allclose(po.get(), pe_r, atol=1e-11, rtol=1e-11)
                        del D

    def test_double_float_packed_loglike_matches_exact_across_edge_cases(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(7711)
            M, N = 521, 509
            raw = rng.integers(0, 3, (M, N), dtype=np.uint8)
            raw[::17, ::13] = 9
            G = packGenotypes(raw)
            for K in (2, 4, 8, 12, 16, 32, 64, 128):
                P = rng.uniform(0.05, 0.95, (M, K))
                Q = rng.dirichlet(np.ones(K), N)
                if K == 12:
                    # Include extreme discordant probabilities inside the [1e-10, 1-1e-10] domain
                    P[0] = 1e-9
                    P[1] = 1.0 - 1e-9
                    P[2] = 1e-5
                    P[3] = 1.0 - 1e-5
                ref = kernels.loglikeMissing(G, P, Q)
                for mode in ("resident", "streamed"):
                    with patch.object(gpu, "_lowFp64", return_value=True):
                        if mode == "resident":
                            D = gpu._makeResidentBackend(cp, np, G, P, Q, mixed=False)
                        elif K > 16:
                            D = gpu._tiledBackend(
                                cp,
                                np,
                                G,
                                P,
                                Q,
                                max_bytes=96 * G["data"][0].nbytes,
                                exact=True,
                                mixed=False,
                                prefetch=False,
                            )
                        else:
                            D = gpu._streamedBackend(
                                cp,
                                np,
                                G,
                                P,
                                Q,
                                max_bytes=96 * G["data"][0].nbytes,
                                exact=True,
                                mixed=False,
                                prefetch=False,
                            )
                        got = D["likelihood"](D, D["P"], D["Q"])
                        self.assertIsInstance(D.get("like_df"), dict)
                        D["like_df"] = False
                        ref_gpu = D["likelihood"](D, D["P"], D["Q"])
                        with self.subTest(K=K, mode=mode):
                            np.testing.assert_allclose(got, ref_gpu, rtol=1e-13, atol=1e-10)
                            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-8)
                        del D

            # Verify clamped 0/1e-12/1 bounds, out-of-range fallback (1e100 * 0.0), and NaN
            K = 4
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            P[0], P[1], P[2], P[3] = 0.0, 1.0, 1e-12, 1.0 - 1e-12
            with patch.object(gpu, "_lowFp64", return_value=True):
                D_df = gpu._makeResidentBackend(cp, np, G, P, Q, mixed=False)
                got01 = D_df["likelihood"](D_df, D_df["P"], D_df["Q"])
                D_df["like_df"] = False
                ref01 = D_df["likelihood"](D_df, D_df["P"], D_df["Q"])
                np.testing.assert_allclose(got01, ref01, rtol=1e-13, atol=1e-10)
                del D_df
            P = rng.uniform(0.1, 0.9, (M, K))
            P[0, 0] = 1e100
            Q[:, 0] = 0.0
            with patch.object(gpu, "_lowFp64", return_value=True):
                D = gpu._makeResidentBackend(cp, np, G, P, Q, mixed=False)
                got = D["likelihood"](D, D["P"], D["Q"])
                np.testing.assert_allclose(
                    got, kernels.loglikeMissing(G, P, Q), rtol=1e-13, atol=1e-10
                )
                D["P"][5, 1] = np.nan
                self.assertTrue(np.isnan(D["likelihood"](D, D["P"], D["Q"])))
                del D

            # Rare-variant panel near P = 1e-5 stays accurate and _releaseMixed disables like_df
            P_rare = np.full((M, 4), 1e-5, dtype=np.float64)
            Q_rare = rng.dirichlet(np.ones(4), N)
            with patch.object(gpu, "_lowFp64", return_value=True):
                D_r = gpu._makeResidentBackend(cp, np, G, P_rare, Q_rare, mixed=False)
                got_r = D_r["likelihood"](D_r, D_r["P"], D_r["Q"])
                self.assertIsInstance(D_r.get("like_df"), dict)
                gpu._releaseMixed(D_r)
                self.assertIs(D_r.get("like_df"), False)
                ref_r = D_r["likelihood"](D_r, D_r["P"], D_r["Q"])
                np.testing.assert_allclose(got_r, ref_r, rtol=1e-13, atol=1e-12)
                del D_r

    def test_fused_k10_to_k12_and_flipped_pmap_match_exact_references(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(8821)
            M, N = 263, 257
            raw = rng.integers(0, 3, (M, N), dtype=np.uint8)
            raw[::19, ::11] = 9
            G = packGenotypes(raw)
            for K in (10, 11, 12):
                self.assertTrue(gpu._useFused(2048, 1024, K))
                P = rng.uniform(0.05, 0.95, (M, K))
                Q = rng.dirichlet(np.ones(K), N)
                with patch.object(gpu, "_useFused", return_value=True):
                    D = gpu._makeResidentBackend(cp, np, G, P, Q, mixed=True, fixed=False)
                po_m, qo_m = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                po_e, qo_e = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                D["map"](D, D["P"], D["Q"], po_m, qo_m, True)
                D["map"](D, D["P"], D["Q"], po_e, qo_e, False)
                with self.subTest(fused_k=K):
                    np.testing.assert_allclose(qo_m.get(), qo_e.get(), rtol=5e-5, atol=5e-5)
                    np.testing.assert_allclose(po_m.get(), po_e.get(), rtol=5e-5, atol=5e-5)
                del D

            # Verify flipped _tiledPMap super-block loop matches standard _tiledPBlock
            K = 32
            Mf, Nf = 387, 1029
            raw_f = rng.integers(0, 3, (Mf, Nf), dtype=np.uint8)
            raw_f[::23, ::19] = 9
            G_f = packGenotypes(raw_f)
            P = rng.uniform(0.05, 0.95, (Mf, K))
            Q = rng.dirichlet(np.ones(K), Nf)
            D = gpu._tiledBackend(
                cp,
                np,
                G_f,
                P,
                Q,
                max_bytes=Mf * G_f["data"][0].nbytes,
                exact=True,
                mixed=True,
                prefetch=False,
            )
            W = D["tiled"]
            W.pop("prod", None)
            W.pop("q_full", None)
            W["m"], W["n"] = 128, 256
            W["m32"], W["n32"] = 128, 256
            W["g"] = cp.empty((384, K), dtype=cp.float64)
            W["h"] = cp.empty((384, K * (K + 1) // 2), dtype=cp.float64)
            p_flip = cp.empty_like(D["P"])
            p_ref = cp.empty_like(D["P"])
            gpu._tiledPMap(D, D["P"], D["Q"], p_flip, mixed=True)
            W["g"] = W["g"][:128]
            W["h"] = W["h"][:128]
            gpu._tiledPMap(D, D["P"], D["Q"], p_ref, mixed=True)
            np.testing.assert_allclose(p_flip.get(), p_ref.get(), rtol=1e-12, atol=1e-12)
            del D

            # packed_loglike_df rejects negative inputs to avoid cancellation and falls back
            K_df = 8
            M_df, N_df = 16, 37
            raw_df = rng.integers(0, 3, (M_df, N_df), dtype=np.uint8)
            G_df = packGenotypes(raw_df)
            P_neg = rng.uniform(0.1, 0.9, (M_df, K_df))
            Q_neg = rng.dirichlet(np.ones(K_df), N_df)
            P_neg[0, 0] = 1e6
            P_neg[0, 1] = -1e6 + 0.4
            Q_neg[0, 0] = 0.5
            Q_neg[0, 1] = 0.5
            P_d, Q_d = cp.asarray(P_neg), cp.asarray(Q_neg)
            B_d = cp.asarray(G_df["data"])
            df_kern = gpu._auxKernels(cp)
            q_df = cp.empty(Q_d.size * 2, dtype=cp.float32)
            q_bad = cp.zeros(1, dtype=cp.int32)
            df_kern["split_f64_df"]((1,), (256,), (Q_d, q_df, np.int64(Q_d.size), q_bad))
            out_df = cp.empty(M_df, dtype=cp.float64)
            df_kern["packed_loglike_df"](
                ((M_df + 3) // 4,),
                (512,),
                (
                    B_d,
                    np.int32(M_df),
                    np.int32(N_df),
                    np.int32(G_df["data"].shape[1]),
                    np.int32(K_df),
                    P_d,
                    Q_d,
                    q_df,
                    q_bad,
                    out_df,
                ),
                shared_mem=4 * K_df * 8,
            )
            H_ref = np.clip(P_neg @ Q_neg.T, 1e-10, 1.0 - 1e-10)
            ref_row0 = np.sum(
                np.where(
                    raw_df[0] == 2,
                    2.0 * np.log(H_ref[0]),
                    np.where(
                        raw_df[0] == 0,
                        2.0 * np.log(1.0 - H_ref[0]),
                        np.log(H_ref[0] * (1.0 - H_ref[0])),
                    ),
                )
            )
            self.assertAlmostEqual(float(out_df[0].get()), float(ref_row0), delta=1e-11)

    def test_tile_pdqp_fallback_sync_fitstart_and_fused_split_guards(self):
        with cudaSession() as cp:
            # _fusedSplit clamps per_split to extent when split == 1 without int32 wrap
            self.assertEqual(
                gpu._fusedSplit(cp, 2_147_483_647, 1000, 1024, 128, 1024, {}, "k"),
                (1, 2_147_483_647, None),
            )
            # _fitStart ignores stale cached informative count on writable likelihood arrays
            L_rw = np.tile(np.array([0.8, 0.1, 0.1], dtype=np.float32), (8, 5, 1))
            G_rw = kernels.likelihoodData(L_rw, check=False)
            G_rw["informative"] = 999
            D_mock = {
                "cp": cp,
                "np": np,
                "gl": True,
                "mode": "resident",
                "fold_count": True,
                "M": 8,
                "N": 5,
                "P": cp.full((8, 2), 0.5),
                "Q": cp.full((5, 2), 0.5),
                "likelihood": lambda *_: -1.0,
            }
            with patch.object(gpu, "_foldCounts", return_value=cp.full(5, 16.0)) as fc:
                nrm_rw, _ = gpu._fitStart(D_mock, np.full(5, 16.0), {}, -1.0, G=G_rw)
                self.assertEqual(nrm_rw, 40.0)
                self.assertEqual(fc.call_count, 1)
                L_rw.setflags(write=False)
                nrm_ro, _ = gpu._fitStart(D_mock, np.full(5, 16.0), {}, -1.0, G=G_rw)
                self.assertEqual(nrm_ro, 999.0)
                self.assertEqual(fc.call_count, 1)

            # Stress tile_pdqp -> tableau fallback with singular/indefinite Hessians at K=16,32,64
            rng = np.random.default_rng(2029)
            n_rows = 256
            for K in (16, 32, 64):
                block, _, _ = gpu._kernelConfiguration(K)
                names = (
                    ("tile_solve", "solve_q_statistics", "solve_p_statistics")
                    if K <= 16
                    else ("tile_solve",)
                )
                kern, _ = gpu._compileKernels(cp, K, block, names)
                kp = K * (K + 1) // 2
                iu, ju = np.triu_indices(K)
                H_host = np.zeros((n_rows, kp), dtype=np.float64)
                G_host = rng.normal(0.0, 2.0, (n_rows, K))
                for r in range(n_rows):
                    kind = r % 5
                    if kind == 0:
                        # Rank-1 singular positive semidefinite Hessian
                        v = rng.normal(size=K)
                        A = np.outer(v, v)
                    elif kind == 1:
                        # Strongly indefinite Hessian with negative diagonal
                        A = rng.normal(size=(K, K))
                        A = 0.5 * (A + A.T)
                        np.fill_diagonal(A, -5.0)
                    elif kind == 2:
                        # All-zero Hessian (triggers pivot failure on first factor step)
                        A = np.zeros((K, K))
                    elif kind == 3:
                        # Near-singular with repeated columns (triggers late pivot failure)
                        B = rng.normal(size=(K, max(2, K // 4)))
                        A = B @ B.T
                    else:
                        # Well-conditioned SPD Hessian (stays on fast tile_pdqp path)
                        B = rng.normal(size=(K, K))
                        A = B @ B.T + np.eye(K)
                    H_host[r] = A[iu, ju]
                H_d = cp.asarray(H_host)
                G_d = cp.asarray(G_host)
                tab_d = cp.empty(1, dtype=cp.float64)
                for q_side in (1, 0):
                    with self.subTest(K=K, q_side=q_side):
                        X_host = (
                            rng.dirichlet(np.ones(K), n_rows)
                            if q_side
                            else rng.uniform(1e-4, 1.0 - 1e-4, (n_rows, K))
                        )
                        X_d = cp.asarray(X_host)
                        out_tile = cp.empty_like(X_d)
                        out_rep = cp.empty_like(X_d)
                        kern["tile_solve"](
                            (n_rows,),
                            (64,),
                            (np.int32(n_rows), np.int32(q_side), X_d, G_d, H_d, tab_d, out_tile),
                        )
                        kern["tile_solve"](
                            (n_rows,),
                            (128,),
                            (np.int32(n_rows), np.int32(q_side), X_d, G_d, H_d, tab_d, out_rep),
                        )
                        got = out_tile.get()
                        rep = out_rep.get()
                        self.assertTrue(np.all(np.isfinite(got)))
                        np.testing.assert_allclose(got, rep, atol=1e-12, rtol=1e-12)
                        if q_side:
                            self.assertTrue(np.all(got >= 0.0))
                            np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
                        else:
                            self.assertTrue(np.all((got >= 1e-5) & (got <= 1.0 - 1e-5)))
                        if K <= 16:
                            out_ref = cp.empty_like(X_d)
                            ref_name = "solve_q_statistics" if q_side else "solve_p_statistics"
                            kern[ref_name](
                                ((n_rows + 63) // 64,),
                                (64,),
                                (np.int32(n_rows), X_d, G_d, H_d, out_ref),
                            )
                            np.testing.assert_allclose(got, out_ref.get(), atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
