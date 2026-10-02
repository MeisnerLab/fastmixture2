"""Regression tests for bounded high-K CUDA updates."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import assertValid, loadCupy, nativeSqpMap, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels


### Build full-rank statistics with missing and ambiguous entries
def fixture(K, gl=False):
    rng = np.random.default_rng(72)
    M, N = 151, 157
    P = rng.uniform(0.1, 0.9, (M, K))
    Q = rng.dirichlet(np.ones(K), N)
    g = rng.binomial(2, P @ Q.T).astype(np.uint8)
    g[::19, ::23] = 9
    G = packGenotypes(g)
    if gl:
        L = np.full((M, N, 3), 0.01, dtype=np.float32)
        for a in range(3):
            L[:, :, a][g == a] = 0.98
        L[g == 9] = 1.0 / 3.0
        L[3, 5] = np.array([1, 0.05, 1]) / 2.05
        G = kernels.likelihoodData(L)
    return G, P, Q


### Check high-K validation and bounded scratch without a CUDA device
class LargePlanTest(unittest.TestCase):
    def test_workspace_is_bounded_independently_of_panel_dimensions(self):
        names = ("tile_weights", "tile_weights32", "tile_outer", "tile_outer32", "tile_solve")
        for K in (17, 32, 64, 96, 128):
            for gl in (False, True):
                D = {"cp": np, "M": 1_000_000, "N": 500_000, "K": K, "gl": gl}
                W = gpu._tiledWorkspace(D, dict.fromkeys(names))
                with self.subTest(K=K, gl=gl):
                    size = sum(x.nbytes for x in W.values() if isinstance(x, np.ndarray))
                    self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                    self.assertLessEqual(W["m"], 256)
                    self.assertLessEqual(W["n"], 256)
                    self.assertEqual(gpu._kernelConfiguration(K), (128, 0, 1024))

    def test_invalid_k_is_rejected_before_loading_cuda(self):
        for gl in (False, True):
            for K in (1, 129):
                G, P, Q = fixture(K, gl)
                fit = gpu.likelihoodRun if gl else gpu.sqpRun
                nrm = np.full(Q.shape[0], 2.0 * P.shape[0])
                with self.subTest(gl=gl, K=K), patch.object(gpu, "_loadCupy") as load:
                    for call in (
                        lambda: fit(G, P, Q, nrm, None, {}),
                        lambda: gpu.bootRun(G, P, Q, None, np.random.default_rng(7), {}),
                        lambda: gpu.initializeUnsupervised(G, K, np.random.default_rng(7)),
                    ):
                        with self.assertRaisesRegex(ValueError, "K=2..128"):
                            call()
                    load.assert_not_called()


### Check actual cuBLAS statistics and cooperative CUDA active sets
class LargeCudaTest(unittest.TestCase):
    def test_high_k_maps_match_native_cpu_statistics(self):
        cp = loadCupy()
        for K in (17, 24, 32, 33, 64, 127, 128):
            for gl in (False, True):
                G, P, Q = fixture(K, gl)
                S = functions.sqpState(P, Q)
                pr, qr = np.empty_like(P), np.empty_like(Q)
                nativeSqpMap(G, P, Q, pr, qr, S)
                D = gpu._tiledBackend(cp, np, G, P, Q, gl=gl)
                p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                (D["sqp"] if gl else D["map"])(D, D["P"], D["Q"], p, q)
                with self.subTest(K=K, gl=gl):
                    np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                    np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                    self.assertGreater(np.max(np.abs(qr - Q)), 1e-4)
                    assertValid(p.get(), q.get())
                del D, p, q
        gpu._releaseCuda(cp)

    def test_streamed_maps_preserve_folds_supervision_and_projection(self):
        cp = loadCupy()
        for gl in (False, True):
            G, P, Q = fixture(128, gl)
            G = kernels.foldView(G, 1, 3, 1881)
            for fixed in (False, True):
                y = np.zeros(Q.shape[0], dtype=np.uint8)
                y[::17] = 128
                kernels.superQ(Q, y)
                S = functions.sqpState(P, Q, fixed=fixed)
                pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                nativeSqpMap(G, P, Q, pr, qr, S, y)
                for stream in (False, True):
                    args = {"max_bytes": 19 * G["data"][0].nbytes, "exact": True} if stream else {}
                    D = gpu._tiledBackend(cp, np, G, P, Q, gl=gl, fixed=fixed, **args)
                    gpu._prepareSupervision(D, y)
                    p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn = D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                    if fixed:
                        fn(D, D["P"], D["Q"], q)
                    else:
                        fn(D, D["P"], D["Q"], p, q)
                    with self.subTest(gl=gl, fixed=fixed, stream=stream):
                        np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                        np.testing.assert_allclose(q.get()[y > 0], Q[y > 0], atol=2e-16, rtol=0)
                        np.testing.assert_array_equal(D["P"].get(), P)
                        if not fixed:
                            np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                        L = D["likelihood"](D, D["P"], D["Q"])
                        self.assertAlmostEqual(L, kernels.loglikeMissing(G, P, Q), places=8)
                        dev, count = gpu._foldDeviance(D, D["P"], D["Q"])
                        ref = kernels.devianceFold(G, P, Q, G["fold"], G["folds"], G["fold_seed"])
                        self.assertAlmostEqual(dev, ref[0], places=8)
                        self.assertEqual(count, ref[1])
                    del D, p, q
        gpu._releaseCuda(cp)

    def test_signed_gl_curvature_matches_direct_derivatives(self):
        cp = loadCupy()
        G, P, Q = fixture(128, True)
        G["data"][:7, :11] = [1, 0.05, 1]
        D = gpu._tiledBackend(cp, np, G, P, Q, gl=True)
        W = D["tiled"]
        g, h = W["g"][:11], W["h"][:11]
        g.fill(0)
        h.fill(0)
        gpu._tiledStats(D, D["G"], D["P"][:7], D["Q"][:11], 0, 0, g, h, True, False)
        prob = np.clip(P[:7] @ Q[:11].T, 1e-5, 1 - 1e-5)
        l0, l1, l2 = G["data"][0, 0].astype(np.float64)
        a = l0 - 2 * l1 + l2
        den = l0 * (1 - prob) ** 2 + 2 * l1 * prob * (1 - prob) + l2 * prob**2
        s = (2 * (l1 - l0) + 2 * a * prob) / den
        w = s * s - 2 * a / den
        self.assertTrue(np.any(w < 0))
        i, j = np.triu_indices(128)
        np.testing.assert_allclose(g.get(), s.T @ P[:7], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(h.get(), w.T @ (P[:7, i] * P[:7, j]), atol=1e-12, rtol=1e-12)
        del D, W, g, h
        gpu._releaseCuda(cp)

    def test_high_k_likelihood_em_matches_cpu_and_streaming(self):
        cp = loadCupy()
        G, P, Q = fixture(128, True)
        G = kernels.foldView(G, 1, 3, 1881)
        pr, qr, t = np.empty_like(P), np.empty_like(Q), np.zeros_like(Q)
        kernels.accelP(G, P, pr, Q, t)
        kernels.accelQ(Q, qr, t, P.shape[0])
        for fixed in (False, True):
            for stream in (False, True):
                args = {"max_bytes": 19 * G["data"][0].nbytes, "exact": True} if stream else {}
                D = gpu._tiledBackend(cp, np, G, P, Q, gl=True, fixed=fixed, **args)
                p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                if fixed:
                    D["map_q"](D, D["P"], D["Q"], q)
                else:
                    D["map"](D, D["P"], D["Q"], p, q)
                with self.subTest(fixed=fixed, stream=stream):
                    np.testing.assert_allclose(q.get(), qr, atol=2e-12, rtol=2e-12)
                    if not fixed:
                        np.testing.assert_allclose(p.get(), pr, atol=2e-12, rtol=2e-12)
                if not stream:
                    if fixed:
                        D["map_q"](D, D["P"], D["Q"], q, True)
                    else:
                        D["map"](D, D["P"], D["Q"], p, q, True)
                    np.testing.assert_allclose(q.get(), qr, atol=2e-7, rtol=2e-6)
                    if not fixed:
                        np.testing.assert_allclose(p.get(), pr, atol=2e-7, rtol=2e-6)
                del D, p, q
        gpu._releaseCuda(cp)

    def test_high_k_likelihood_warmup_keeps_valid_monotone_parameters(self):
        cp = loadCupy()
        for fixed in (False, True):
            G, P, Q = fixture(128, True)
            D = gpu._tiledBackend(cp, np, G, P, Q, gl=True, fixed=fixed)
            gpu._prepareOptimizer(D, None, fixed)
            p, q = D["P"], D["Q"]
            L = D["likelihood"](D, p, q)
            run = {"batches": 3, "hybrid_min_block_markers": 5, "quiet": True}
            L1 = gpu._miniBatchWarm(
                np,
                D,
                p,
                q,
                D["p1"],
                D["p2"],
                D["q1"],
                D["q2"],
                P,
                Q,
                np.random.default_rng(41),
                L,
                run,
                fixed,
            )
            with self.subTest(fixed=fixed):
                self.assertGreaterEqual(L1, L)
                self.assertAlmostEqual(L1, kernels.loglike(G, p.get(), q.get()), places=8)
                assertValid(p.get(), q.get())
                if fixed:
                    np.testing.assert_array_equal(p.get(), P)
            del D, p, q
        gpu._releaseCuda(cp)

    def test_wide_qn_and_zal_update_every_component(self):
        cp = loadCupy()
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
                np.testing.assert_allclose(x1.get().sum(axis=1), 1, atol=1e-12)
        del x, x1, x2
        gpu._releaseCuda(cp)

    def test_high_k_initialization_supports_both_formats(self):
        loadCupy()
        for gl in (False, True):
            G, _, _ = fixture(128, gl)
            with patch.object(defaults, "ALS_MAX_ITERATIONS", 2):
                p, q = gpu.initializeUnsupervised(G, 128, np.random.default_rng(39))
            with self.subTest(gl=gl):
                self.assertEqual(p.shape, (151, 128))
                self.assertEqual(q.shape, (157, 128))
                assertValid(p, q)

    def test_mixed_called_statistics_remain_close_to_float64_maps(self):
        cp = loadCupy()
        G, P, Q = fixture(128)
        D = gpu._tiledBackend(cp, np, G, P, Q)
        maps = []
        for mixed in (False, True):
            p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            D["map"](D, D["P"], D["Q"], p, q, mixed)
            maps.append((p.get(), q.get()))
            assertValid(*maps[-1])
        for a, b in zip(*maps):
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-4)
        del D, p, q
        gpu._releaseCuda(cp)

    def test_high_k_optimizer_accepts_finite_monotone_updates(self):
        cp = loadCupy()
        for gl in (False, True):
            for fixed in (False, True):
                G, P, Q = fixture(128, gl)
                initial = kernels.loglikeMissing(G, P, Q)
                seen = []
                run = {
                    "iter": 3,
                    "tole": 1e-9,
                    "check": 1,
                    "quiet": True,
                    "hybrid_warm_iterations": 0,
                }
                run["save"] = lambda p, q, L, n: seen.append((L, n))
                fn = gpu.likelihoodRun if gl else gpu.sqpRun
                res = fn(G, P, Q, np.full(Q.shape[0], 2.0 * P.shape[0]), None, run, fixed=fixed)
                with self.subTest(gl=gl, fixed=fixed):
                    self.assertGreater(res["like"], initial)
                    self.assertAlmostEqual(res["like"], kernels.loglikeMissing(G, P, Q), places=8)
                    self.assertTrue(all(np.isfinite(L) for L, _ in seen))
                    self.assertTrue(all(a[0] <= b[0] for a, b in zip(seen, seen[1:])))
                    assertValid(P, Q)
        gpu._releaseCuda(cp)
