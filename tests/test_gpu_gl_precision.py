"""Check adaptive CUDA likelihood statistics and exact convergence."""

__author__ = "Jonas Meisner"

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import assertValid, cudaEmpty, loadCupy

from fastmixture2 import defaults, functions, gpu, kernels

_STATS_SOURCE = r"""
// Probe production statistics without a constrained solve.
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


### Build CPU-backed CUDA planning stubs
def fakeCupy():
    return SimpleNamespace(
        asarray=np.asarray,
        empty=cudaEmpty,
        empty_like=np.empty_like,
        float32=np.float32,
        float64=np.float64,
        cuda=SimpleNamespace(
            Stream=MagicMock(),
            Event=MagicMock(),
            runtime=SimpleNamespace(deviceSynchronize=lambda: None),
        ),
    )


### Return independent stubs for requested CUDA kernels
def fakeKernels(_cp, _K, _block, names, **_kw):
    return {name: MagicMock() for name in names}, 0.0


### Make an informative likelihood panel with neutral entries
def fixture(K=3, M=137, N=53):
    rng = np.random.default_rng(952)
    p = rng.uniform(0.1, 0.9, (M, K))
    q = rng.dirichlet(np.ones(K), N)
    x = rng.binomial(2, p @ q.T)
    L = np.full((M, N, 3), 0.01, np.float32)
    np.put_along_axis(L, x[..., None], 0.98, axis=2)
    L[::13, ::11] = np.float32(1 / 3)
    return kernels.likelihoodData(L), rng.uniform(0.2, 0.8, p.shape), rng.dirichlet(np.ones(K), N)


### Derive signed curvature independently in the selected precision
def derivatives(L, h, dtype):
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
    s = (dtype(2) * (x[:, 1] - x[:, 0]) + dtype(2) * a * h) / den
    return s, s * s - dtype(2) * a / den


### Round each float32 dot step once to match CUDA fused products
def probability32(p, q):
    p, q = p.astype(np.float32).astype(np.float64), q.astype(np.float32).astype(np.float64)
    h = np.zeros(p.shape[0], np.float32)
    for k in range(p.shape[1]):
        h[:] = p[:, k] * q[:, k] + h.astype(np.float64)
    return h


### Form independent guarded statistics with the selected product precision
def stats(L, p, q, mixed):
    dtype = np.float32 if mixed else np.float64
    h = np.sum(p * q, axis=1)
    if mixed:
        h32 = probability32(p, q)
        s, w = derivatives(L, h32, np.float32)
        guard = (h32 < np.float32(1e-3)) | (h32 > np.float32(1) - np.float32(1e-3))
        s64, w64 = derivatives(L[guard], h[guard], np.float64)
        s[guard], w[guard] = s64, w64
    else:
        s, w = derivatives(L, h, np.float64)
    skip = np.signbit(L[:, 0]) | ((L[:, 0] == L[:, 1]) & (L[:, 1] == L[:, 2]))
    s[skip], w[skip] = 0, 0
    s, w, f = s.astype(dtype), w.astype(dtype), p.astype(dtype)
    g = s[:, None] * f
    H = w[:, None, None] * f[:, :, None] * f[:, None, :]
    a, b = np.triu_indices(p.shape[1])
    return np.concatenate((g, H[:, a, b]), axis=1)


class GlDispatchTest(unittest.TestCase):
    def test_small_resident_panels_select_blas_by_k_and_precision(self):
        cp = fakeCupy()

        for M, N in ((1, 1), (23, 11)):
            G = kernels.likelihoodData(np.full((M, N, 3), 1 / 3, np.float32))
            B = kernels.packedGenotypes(np.zeros((M, (N + 3) // 4), np.uint8), N)
            for K in range(1, 18):
                p, q = np.full((M, K), 0.4), np.full((N, K), 1 / K)
                for mixed in (False, True):
                    for fixed in (False, True):
                        with (
                            self.subTest(M=M, N=N, K=K, mixed=mixed, fixed=fixed),
                            patch.object(gpu, "_compileKernels", side_effect=fakeKernels),
                            patch.object(gpu, "_tiledBackend", return_value="tiled") as tiled,
                        ):
                            D = gpu._likelihoodResidentBackend(
                                cp, np, G, p, q, mixed=mixed, fixed=fixed
                            )
                            if K <= 16:
                                C = gpu._residentBackend(cp, np, B, p, q, mixed=mixed, fixed=fixed)
                        if K > 16:
                            self.assertEqual(D, "tiled")
                            self.assertEqual(
                                tiled.call_args.kwargs, {"gl": True, "fixed": fixed, "mixed": mixed}
                            )
                            continue
                        tiled.assert_not_called()
                        self.assertEqual("tiled" in D, K >= 8 and not fixed)
                        self.assertNotIn("tiled", C)
                        self.assertEqual(C["blas"] is not None, mixed and K >= 4)
                        self.assertEqual(D["blas"] is not None, mixed and K >= 4)
                        self.assertEqual(D["q_sqp32"] is not None, mixed and K <= 3)
                        self.assertEqual("p_sqp" not in D, fixed)
                        if not fixed:
                            self.assertEqual(D["p_sqp32"] is not None, mixed and K <= 3)
                        if D["blas"] is not None:
                            self.assertEqual(D["blas"]["solve_p"] is None, fixed)
                            self.assertEqual(D["blas"]["solve"] is not None, K >= 8)
                            self.assertEqual(C["blas"]["solve"] is not None, K >= 8)
                        if "tiled" in D:
                            self.assertNotIn("p32", D["tiled"])

    def test_small_panel_memory_accounts_for_blas_mirrors(self):
        M, N = 23, 11
        G = kernels.likelihoodData(np.full((M, N, 3), 1 / 3, np.float32))
        total = 16 << 30
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        for K in (1, 3, 4, 5, 16, 17):
            p, q = np.full((M, K), 0.4), np.full((N, K), 1 / K)
            for fixed in (False, True):
                for run in ({"iter": 2}, {"iter": 10}, {"iter": 10, "off": 1}):
                    mixed = (
                        not run.get("off")
                        and run["iter"] > defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
                    )
                    size = G["data"].nbytes + 8 * (p.size + q.size)
                    size += gpu._optimizerBytes(M, N, K, fixed) + 8 * (M + N) + (64 << 20)
                    if mixed and 4 <= K <= 16:
                        size += 4 * (p.size + q.size)
                    for free in (size + reserve, size + reserve - 1):
                        cp = SimpleNamespace(
                            cuda=SimpleNamespace(
                                runtime=SimpleNamespace(memGetInfo=lambda: (free, total))
                            ),
                            get_default_memory_pool=lambda: SimpleNamespace(
                                free_all_blocks=lambda: None
                            ),
                        )
                        with (
                            self.subTest(K=K, fixed=fixed, run=run, free=free),
                            patch.object(
                                gpu, "_likelihoodResidentBackend", return_value="resident"
                            ) as resident,
                            patch.object(gpu, "_streamedRetry", return_value="streamed"),
                            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D),
                        ):
                            mode = gpu._selectBackend(cp, np, G, p, q, run, gl=True, fixed=fixed)
                        self.assertEqual(mode, "resident" if free == size + reserve else "streamed")
                        if mode == "resident":
                            self.assertEqual(resident.call_args.kwargs["mixed"], mixed)


class GlPrecisionCudaTest(unittest.TestCase):
    def test_mixed_proposals_skip_exact_backtracking_buffers(self):
        cp = loadCupy()
        extrapolate = gpu._zalExtrapolate
        for stream, fixed in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(stream=stream, fixed=fixed):
                G, p, q = fixture(5, M=139)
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

                    # Force a zero correction after the real CUDA maps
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
        gpu._releaseCuda(cp)

    def test_native_statistics_preserve_boundaries_and_signed_curvature(self):
        cp = loadCupy()
        for K in (2, 3, 4, 8, 16):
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
                    expected = stats(L, p, q, mixed)
                    if mixed:
                        # Independent float formulas allow contraction of scalar products.
                        np.testing.assert_allclose(
                            got, expected, rtol=16 * np.finfo(np.float32).eps, atol=2e-7
                        )
                        np.testing.assert_allclose(
                            got[[0, 1, 10, 11]], expected[[0, 1, 10, 11]], rtol=8e-7, atol=2e-7
                        )
                    else:
                        np.testing.assert_allclose(got, expected, rtol=2e-12, atol=2e-7)
                    self.assertTrue(np.all(np.isfinite(got)))
                    self.assertTrue(np.all(got[2, K:] < 0))
                    self.assertTrue(np.all(got[8, K:] < 0))
                    self.assertTrue(np.all(got[9, K:] > 0))
                    np.testing.assert_array_equal(got[3:8], 0)
        gpu._releaseCuda(cp)

    def test_blas_weights_preserve_boundaries_masks_and_signed_curvature(self):
        cp = loadCupy()
        for K in (4, 5, 8, 16):
            with self.subTest(K=K):
                G, p, q = fixture(K, M=19, N=17)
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
                a, b = derivatives(L, h32, np.float32)
                guard = (h32 < np.float32(1e-3)) | (h32 > np.float32(1) - np.float32(1e-3))
                a64, b64 = derivatives(L[guard], h64[guard], np.float64)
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
                self.assertTrue(np.all(w.get()[[2, 5]] < 0))
                self.assertTrue(np.all(w.get()[6] > 0))
                np.testing.assert_array_equal(s.get()[3:5], 0)
                np.testing.assert_array_equal(w.get()[3:5], 0)
                np.testing.assert_array_equal(G["data"], raw)
        gpu._releaseCuda(cp)

    def test_blas_maps_refresh_tails_folds_and_fixed_rows_before_native_exact(self):
        cp = loadCupy()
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
                G, p, q = fixture(K, M=M, N=141)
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
                        np.testing.assert_array_equal(a, ar)
                        np.testing.assert_array_equal(b, br)
                        pr, qr = None if fixed else np.empty_like(p), np.empty_like(q0)
                        S = functions.sqpState(p, q0, fixed=fixed)
                        functions.sqpMap(G, p, q0, pr, qr, S, y)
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
                        L, kernels.loglikeMissing(G, a, b), atol=1e-7, rtol=2e-13
                    )
                np.testing.assert_array_equal(G["data"], raw)
        gpu._releaseCuda(cp)

    def test_streamed_pair_preserves_rotations_tails_and_frozen_rows(self):
        cp = loadCupy()
        for K in (4, 5, 8, 10, 16):
            G, p, q = fixture(K, M=257, N=141)
            G["data"][::17, ::19, 0] *= -1
            G["data"][3], G["data"][:, 4] = np.float32(1 / 3), np.float32(1 / 3)
            raw = G["data"].copy()
            D = gpu._likelihoodStreamedBackend(
                cp,
                np,
                G,
                p,
                q,
                max_bytes=19 * G["data"][0].nbytes,
                prefetch=False,
                exact=True,
                mixed=True,
            )
            W = D["tiled"]
            for key in ("s", "w", "z", "t"):
                self.assertNotIn(key, W)
                self.assertEqual(W[key + "32"].dtype, cp.float32)
            self.assertEqual(W["g"].dtype, cp.float64)
            self.assertEqual(W["h"].dtype, cp.float64)
            del W
            ny = 80 if K == 8 else 3
            D = gpu._prepareOptimizer(D, q[-ny:], False)
            r = min(32, p.size // (K + K * (K + 1) // 2))
            D["tiled"]["m"], D["tiled"]["n"] = r, 64
            p, q, p1, p2, q1, q2 = (D[key] for key in ("P", "Q", "p1", "p2", "q1", "q2"))
            for rot in range(3):
                with self.subTest(K=K, rotation=rot):
                    if rot:
                        self.assertIsNot(p2, D["p2"])
                    D["sqp"](D, p, q, p1, q1, True)
                    D["sqp"](D, p1, q1, p2, q2, True)
                    ref = [x.get() for x in (p1, p2, q1, q2)]
                    p2.fill(cp.nan)
                    size = cp.get_default_memory_pool().used_bytes()
                    self.assertTrue(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
                    got = [x.get() for x in (p1, p2, q1, q2)]
                    for a, b in zip(got, ref, strict=True):
                        np.testing.assert_array_equal(a, b)
                    self.assertEqual(cp.get_default_memory_pool().used_bytes(), size)
                    assertValid(got[1], got[3])
                    np.testing.assert_array_equal(got[3][-ny:], D["y_val"].get())
                    p, p1, p2 = p2, p, p1
                    q, q1, q2 = q2, q, q1
            np.testing.assert_array_equal(G["data"], raw)
            del D, p, q, p1, p2, q1, q2
            gpu._releaseCuda(cp)

    def test_boundary_fixed_p_fit_preserves_scores_and_final_em_stationarity(self):
        cp = loadCupy()
        G, p, q = fixture(M=73, N=11)
        p[0], p[1] = 1e-5, 1.0 - 1e-5
        G["data"][0], G["data"][1] = [0, 0, 1], [1, 0, 0]
        G["data"][2] = [0.49, 0.02, 0.49]
        G["data"][3] = [0.3333334, 0.3333332, 0.3333334]
        G["data"][4], G["data"][:, -1] = np.float32(1 / 3), np.float32(1 / 3)
        p0, raw = p.copy(), G["data"].copy()
        proposal = gpu._sqpProposal
        phases, scores = [], []

        def step(*args, **kwargs):
            phases.append(args[10])
            return proposal(*args, **kwargs)

        def save(p, q, L, it):
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_allclose(L, kernels.loglikeMissing(G, p, q), atol=1e-7, rtol=2e-13)
            assertValid(p, q)
            self.assertGreaterEqual(q.min(), 1e-5 / q.shape[1] - 1e-13)
            scores.append(L)

        nrm = np.full(q.shape[0], 2.0 * p.shape[0])
        run = {"iter": 1_000, "tole": 1e-9, "check": 100, "quiet": True, "save": save}
        with (
            patch.object(gpu, "_sqpProposal", side_effect=step),
            patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
        ):
            res = gpu.likelihoodRun(G, p, q, nrm, None, run, fixed=True)
        self.assertIn(res["status"], ("converged", "stalled optimization"))
        self.assertTrue(phases[0])
        self.assertGreaterEqual(len(phases), defaults.LIKELIHOOD_CONVERGENCE_WINDOW + 1)
        self.assertTrue(all(not x for x in phases[-defaults.LIKELIHOOD_CONVERGENCE_WINDOW :]))
        self.assertTrue(all(b >= a - 1e-7 for a, b in zip(scores, scores[1:])))
        np.testing.assert_array_equal(G["data"], raw)

        # Independently check stationarity even if rounding rejects the final step.
        d = gpu._likelihoodResidentBackend(cp, np, G, p, q, fixed=True)
        qo = cp.empty_like(d["Q"])
        d["map_q"](d, d["P"], d["Q"], qo)
        L = d["likelihood"](d, d["P"], qo)
        self.assertLessEqual(L - res["like"], run["tole"] * kernels.stoppingCount(G, nrm) + 1e-7)
        gpu._releaseCuda(cp)

    def test_actual_fits_preserve_modes_masks_and_resume_precision(self):
        cp = loadCupy()
        select, proposal = gpu._selectBackend, gpu._sqpProposal
        for K, stream, off, mode, fold in (
            (3, False, 0, "joint", False),
            (3, False, 0, "fixed", True),
            (3, False, 0, "supervised", True),
            (3, False, 5, "supervised", False),
            (3, True, 0, "joint", True),
            (3, True, 0, "fixed", False),
            (4, False, 0, "joint", False),
            (5, False, 0, "joint", False),
            (5, False, 5, "supervised", False),
            (5, True, 0, "joint", True),
            (16, False, 0, "fixed", True),
            (17, False, 0, "joint", False),
            (17, False, 5, "supervised", False),
            (17, True, 0, "fixed", True),
        ):
            with self.subTest(K=K, stream=stream, off=off, mode=mode, fold=fold):
                G, p, q = fixture(K)
                G = kernels.foldView(G, 1, 3, 953) if fold else G
                fixed, y = mode == "fixed", None
                if mode == "supervised":
                    y = np.zeros(q.shape[0], np.uint8)
                    y[:K] = np.arange(1, K + 1)
                    d = {"cp": cp, "np": np, "K": K}
                    gpu._prepareSupervision(d, y)
                    z = cp.asarray(q)
                    gpu._superQ(d, z)
                    q = z.get()
                p0, q0, raw = p.copy(), q.copy(), G["data"].copy()
                phases, scores = [], []

                def backend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
                    if not stream:
                        return select(cp, np, G, P, Q, run, gl=gl, fixed=fixed, y=y)
                    d = gpu._likelihoodStreamedBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        max_bytes=11 * G["data"][0].nbytes,
                        prefetch=False,
                        exact=True,
                        fixed=fixed,
                        mixed=not off,
                    )
                    return gpu._prepareOptimizer(d, y, fixed)

                def step(*args, **kwargs):
                    phases.append(args[10])
                    return proposal(*args, **kwargs)

                def save(p, q, L, it):
                    exact = kernels.loglikeMissing(G, p, q)
                    np.testing.assert_allclose(L, exact, atol=1e-7, rtol=2e-13)
                    assertValid(p, q)
                    if fixed:
                        np.testing.assert_array_equal(p, p0)
                    if y is not None:
                        np.testing.assert_array_equal(q[y > 0], q0[y > 0])
                    scores.append(exact)

                run = {
                    "iter": 14,
                    "off": off,
                    "tole": 0.0,
                    "check": 100,
                    "quiet": True,
                    "save": save,
                }
                with (
                    patch.object(gpu, "_selectBackend", side_effect=backend),
                    patch.object(gpu, "_sqpProposal", side_effect=step),
                    patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
                ):
                    res = gpu.likelihoodRun(
                        G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), y, run, fixed=fixed
                    )
                self.assertEqual(any(phases), not off)
                self.assertTrue(any(not v for v in phases))
                self.assertTrue(all(b >= a - 1e-7 for a, b in zip(scores, scores[1:])))
                self.assertNotEqual(res["status"], "numerical failure")
                np.testing.assert_array_equal(G["data"], raw)
        gpu._releaseCuda(cp)

    def test_rejected_mixed_candidate_retries_exact_before_em(self):
        cp = loadCupy()
        G, p, q = fixture()
        proposal, em = gpu._sqpProposal, gpu._emProposal
        seen = []

        def step(*args, **kwargs):
            if seen and seen[-1][0] == "em":
                self.assertEqual((args[8]["n"], args[8]["i"]), (0, 0))
            mixed = args[10]
            seen.append(("sqp", mixed))
            out = proposal(*args, **kwargs)
            return (float("-inf"), False) if len(seen) <= 2 else out

        def rescue(*args, **kwargs):
            seen.append(("em", False))
            args[0]["Z"]["n"], args[0]["Z"]["i"] = 3, 2
            return em(*args, **kwargs)

        run = {"iter": 5, "tole": 0.0, "check": 100, "quiet": True}
        with (
            patch.object(gpu, "_sqpProposal", side_effect=step),
            patch.object(gpu, "_emProposal", side_effect=rescue),
        ):
            res = gpu.likelihoodRun(G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), None, run)
        self.assertEqual(seen[:3], [("sqp", True), ("sqp", False), ("em", False)])
        self.assertTrue(all(not mixed for _, mixed in seen[1:]))
        self.assertTrue(np.isfinite(res["like"]))
        np.testing.assert_allclose(res["like"], kernels.loglikeMissing(G, p, q), atol=1e-7)
        gpu._releaseCuda(cp)

    def test_small_gain_requires_an_exact_window_and_independent_em(self):
        cp = loadCupy()
        select, proposal = gpu._selectBackend, gpu._sqpProposal
        for K, fixed, stream in (
            (K, fixed, stream)
            for K in (3, 5, 17)
            for fixed in (False, True)
            for stream in (False, True)
        ):
            G, p, q = fixture(K)
            phases, checks = [], []

            def backend(*args, **kwargs):
                if stream:
                    d = gpu._likelihoodStreamedBackend(
                        cp,
                        np,
                        G,
                        p,
                        q,
                        max_bytes=11 * G["data"][0].nbytes,
                        prefetch=False,
                        exact=True,
                        fixed=fixed,
                        mixed=True,
                    )
                    d = gpu._prepareOptimizer(d, None, fixed)
                else:
                    d = select(*args, **kwargs)
                key = "map_q" if fixed else "map"
                em = d[key]

                def check(*args, **kwargs):
                    if len(phases) == 1 + defaults.LIKELIHOOD_CONVERGENCE_WINDOW:
                        checks.append(len(args))
                    return em(*args, **kwargs)

                d[key] = check
                return d

            def step(*args, **kwargs):
                phases.append(args[10])
                return proposal(*args, **kwargs)

            run = {"iter": 20, "tole": 1e6, "check": 100, "quiet": True}
            with (
                patch.object(gpu, "_selectBackend", side_effect=backend),
                patch.object(gpu, "_sqpProposal", side_effect=step),
            ):
                res = gpu.likelihoodRun(
                    G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), None, run, fixed=fixed
                )
            self.assertEqual(phases, [True] + [False] * defaults.LIKELIHOOD_CONVERGENCE_WINDOW)
            self.assertTrue(res["conv"])
            self.assertTrue(checks)
            self.assertTrue(all(v == (4 if fixed else 5) for v in checks))
        gpu._releaseCuda(cp)


class GlTiledPlanTest(unittest.TestCase):
    def test_mixed_and_exact_workspaces_share_the_existing_budget(self):
        def empty(shape, dtype):
            return SimpleNamespace(
                shape=shape, nbytes=int(np.prod(shape)) * np.dtype(dtype).itemsize
            )

        cp = SimpleNamespace(
            empty=empty,
            empty_like=lambda a, dtype: empty(a.shape, dtype),
            float32=np.float32,
            float64=np.float64,
        )
        names = (
            "likelihood_weights32",
            "add_stats32",
            "outer32",
            "accumulate_q_sqp_likelihood",
            "solve_q_statistics",
            "solve_p_statistics",
            "tile_weights",
            "tile_outer",
            "tile_solve",
        )
        for K in range(8, 17):
            for M, N in (
                (1, 1),
                (23, 11),
                (37567, 73),
                (32768, 170),
                (32768, 330),
                (32768, 512),
                (1000000, 1),
                (1000000, 317),
                (1000000, 1024),
            ):
                with self.subTest(K=K, M=M, N=N):
                    D = dict(
                        cp=cp,
                        M=M,
                        N=N,
                        K=K,
                        gl=True,
                        mode="resident",
                        P=empty((M, K), np.float64),
                        Q=empty((N, K), np.float64),
                    )
                    a = gpu._blasWorkspace(D, dict.fromkeys(names))
                    b = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=False)
                    x = sum(a[k].nbytes for k in ("s", "w", "z", "t", "g64", "h64"))
                    y = sum(v.nbytes for v in b.values() if hasattr(v, "nbytes"))
                    extra = 4 * max(a["m"], a["n"]) * (K + K * (K + 1) // 2)
                    self.assertLessEqual(x + y + extra, defaults.SQP_BLAS_WORKSPACE_BYTES)
                    self.assertEqual(a["p"].nbytes + a["q"].nbytes, 4 * K * (M + N))
                    self.assertFalse(any(k.endswith("32") for k in b))
                    r = gpu._tiledRows(
                        M, N, K, fp32=False, limit=defaults.SQP_BLAS_WORKSPACE_BYTES // 2
                    )
                    self.assertEqual((b["m"], b["n"]), (min(M, r), r))

    def test_wide_panels_keep_the_original_workspace_and_route(self):
        cp = fakeCupy()

        for N in (1024, 1025, 4096):
            for K in (8, 16):
                for fixed in (False, True):
                    P, Q = np.full((23, K), 0.4), np.full((N, K), 1 / K)
                    G = kernels.likelihoodData(np.full((23, N, 3), 1 / 3, np.float32))
                    tile = not fixed and N <= 1024
                    with (
                        self.subTest(K=K, N=N, fixed=fixed),
                        patch.object(gpu, "_compileKernels", side_effect=fakeKernels),
                        patch.object(gpu, "_blasWorkspace", return_value={}) as rectangular,
                        patch.object(gpu, "_tiledWorkspace", return_value={}) as cooperative,
                    ):
                        D = gpu._likelihoodResidentBackend(cp, np, G, P, Q, fixed=fixed, mixed=True)
                    self.assertEqual("tiled" in D, tile)
                    self.assertFalse(rectangular.call_args.kwargs)
                    self.assertEqual(cooperative.call_count, int(tile))
                    if tile:
                        self.assertFalse(cooperative.call_args.kwargs["mixed"])

    def test_compiler_reuses_compatible_tiled_modules(self):
        def module(code, **_kw):
            tiled = "void tile_solve(" in code
            return SimpleNamespace(get_function=lambda name: (tiled, name))

        for K, gl, opt in (
            (7, True, True),
            (8, True, True),
            (16, True, True),
            (8, False, False),
            (17, False, False),
            (17, True, False),
        ):
            for reverse in (False, True):
                cp = SimpleNamespace(
                    cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)),
                    RawModule=MagicMock(side_effect=module),
                )
                name = "likelihood_loglike" if gl else "packed_loglike"
                names = [name] if gl and not opt else [name, "tile_weights", name, "tile_solve"]
                with self.subTest(K=K, gl=gl, opt=opt, reverse=reverse):
                    for kernel in reversed(names) if reverse else names:
                        kern, _ = gpu._compileKernels(
                            cp, K, gpu._kernelConfiguration(K)[0], [kernel], gl=gl, opt=opt
                        )
                        tiled = (not gl or opt) and (
                            K > 16 or kernel.startswith("tile_") or reverse
                        )
                        self.assertEqual(kern[kernel], (tiled, kernel))
                    self.assertEqual(
                        cp.RawModule.call_count,
                        2 if K <= 16 and (not gl or opt) and not reverse else 1,
                    )


class GlTiledCudaTest(unittest.TestCase):
    def test_exact_p_tiles_preserve_native_q_and_cpu_maps(self):
        cp = loadCupy()
        for K in range(8, 17):
            for mode in ("joint", "supervised", "fold"):
                with self.subTest(K=K, mode=mode):
                    G, p, q = fixture(K, M=257, N=141)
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
                    po, qo, pn, qn = (
                        cp.empty_like(D["P"]),
                        cp.empty_like(D["Q"]),
                        cp.empty_like(D["P"]),
                        cp.empty_like(D["Q"]),
                    )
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
                                (D["G"], *D["dims"], D["P"], D["Q"], D["V"], qn),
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
                            np.testing.assert_array_equal(b, qn.get())
                            np.testing.assert_allclose(a, pn.get(), atol=2e-10, rtol=2e-10)
                            L = D["likelihood"](D, po, qo)
                        pr, qr = np.empty_like(p), np.empty_like(q0)
                        S = functions.sqpState(p, q0)
                        functions.sqpMap(G, p, q0, pr, qr, S, y)
                        np.testing.assert_allclose(a, pr, atol=2e-10, rtol=2e-10)
                        np.testing.assert_allclose(b, qr, atol=2e-10, rtol=2e-10)
                        np.testing.assert_allclose(
                            L, kernels.loglike(G, a, b), atol=1e-7, rtol=2e-13
                        )
                        assertValid(a, b)
                        self.assertLessEqual(
                            float(np.max(np.abs(a - p))), defaults.LIKELIHOOD_TRUST_RADIUS + 2e-12
                        )
                        self.assertLessEqual(
                            float(np.max(np.abs(b - q0))), defaults.LIKELIHOOD_TRUST_RADIUS + 2e-12
                        )
                        if y is not None:
                            np.testing.assert_array_equal(b[y > 0], q0[y > 0])
                        np.testing.assert_array_equal(G["data"], raw)
                    del D, po, qo, pn, qn
                    gpu._releaseCuda(cp)

    def test_fixed_p_never_allocates_or_uses_p_tiles(self):
        cp = loadCupy()
        for K in (8, 12, 16):
            for mixed in (False, True):
                G, p, q = fixture(K, M=73, N=53)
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
                gpu._releaseCuda(cp)
