"""CUDA ALS arithmetic, rank and allocation fallbacks."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import assertValid, loadCupy, packGenotypes

from fastmixture2 import defaults, gpu, kernels, utils


### Build augmented full-rank marker and sample factors
def fixture(K):
    rng = np.random.default_rng(31)
    U = np.linalg.qr(rng.standard_normal((257, K - 1)))[0].astype(np.float32)
    V = np.linalg.qr(rng.standard_normal((271, K - 1)))[0].astype(np.float32)
    S = np.linspace(12, 3, K - 1, dtype=np.float32)
    f = rng.uniform(0.1, 0.9, U.shape[0]).astype(np.float32)
    return utils._alsFactors(U, S, V, f)


### Check unsupported factor sizes before any CUDA allocation
class AlsPlanTest(unittest.TestCase):
    def test_small_and_high_k_factors_retain_cpu_als(self):
        for K in (3, 9, 17, 128):
            X, W = fixture(K)
            p0, q0 = utils._factorALS(X, W, 2, 1e-4, np.random.default_rng(1))
            markers = defaults.INITIALIZATION_MARKERS if K == 3 else 1
            with self.subTest(K=K), patch.object(defaults, "INITIALIZATION_MARKERS", markers):
                p, q = gpu._factorALS(None, np, utils, X, W, 2, 1e-4, np.random.default_rng(1))
                np.testing.assert_array_equal(p, p0)
                np.testing.assert_array_equal(q, q0)

    def test_initialization_rejects_k_above_markers_before_cuda(self):
        G = packGenotypes(np.ones((2, 53), dtype=np.uint8))
        with patch.object(gpu, "_loadCupy") as load:
            with self.assertRaisesRegex(ValueError, "matrix dimensions"):
                gpu.initializeUnsupervised(G, 3, np.random.default_rng(1))
            load.assert_not_called()

    def test_invalid_frequency_shapes_are_rejected_before_cuda(self):
        G = packGenotypes(np.ones((97, 53), dtype=np.uint8))
        for f in (np.ones(1), np.ones((97, 1)), np.ones(98)):
            for cached in (False, True):
                H = {**G, "freq": f} if cached else G
                with patch.object(gpu, "_loadCupy") as load:
                    with self.assertRaisesRegex(ValueError, "frequencies"):
                        gpu.initializeUnsupervised(
                            H, 3, np.random.default_rng(1), f=None if cached else f
                        )
                    load.assert_not_called()


### Check measured CUDA ALS against the actual CPU kernels
class AlsCudaTest(unittest.TestCase):
    def test_fused_rmse_subtraction_preserves_double_arithmetic(self):
        cp = loadCupy()
        try:
            lim = np.finfo(np.float32)
            a = np.array(
                [-lim.max, -1, -lim.tiny, -0.0, 0.0, lim.smallest_subnormal, 1e-5, 0.5, 1, lim.max],
                dtype=np.float32,
            )
            a = np.concatenate((a, np.nextafter(a, np.float32(0))))
            x = cp.asarray(np.repeat(a, a.size))
            y = cp.asarray(np.tile(a, a.size))
            ref = x.astype(cp.float64) - y.astype(cp.float64)
            out = cp.subtract(x, y, dtype=cp.float64)
            self.assertEqual(out.dtype, cp.float64)
            np.testing.assert_array_equal(out.get(), ref.get())
            np.testing.assert_array_equal(cp.sum(out * out).get(), cp.sum(ref * ref).get())
        finally:
            gpu._releaseCuda(cp)

    def test_fused_rmse_preserves_als_factors_and_sweep_count(self):
        cp = loadCupy()
        try:
            subtract = cp.subtract

            def promoted(a, b, *, dtype):
                self.assertEqual(dtype, cp.float64)
                return a.astype(dtype) - b.astype(dtype)

            for K, cache in ((3, defaults.ALS_CACHE_BYTES), (5, 8 << 10)):
                X, W = fixture(K)
                with (
                    self.subTest(K=K, cache=cache),
                    patch.object(defaults, "ALS_CACHE_BYTES", cache),
                ):
                    with patch.object(cp, "subtract", side_effect=promoted) as old:
                        p0, q0 = gpu._alsFit(
                            cp, np, utils, X, W, 24, 1e-4, np.random.default_rng(41)
                        )
                    with patch.object(cp, "subtract", wraps=subtract) as fused:
                        p, q = gpu._alsFit(cp, np, utils, X, W, 24, 1e-4, np.random.default_rng(41))
                    self.assertGreater(old.call_count, 0)
                    self.assertEqual(fused.call_count, old.call_count)
                    np.testing.assert_array_equal(p, p0)
                    np.testing.assert_array_equal(q, q0)
        finally:
            gpu._releaseCuda(cp)

    def test_fp64_contractions_preserve_factors_and_final_constraints(self):
        cp = loadCupy()
        for K in (2, 3, 5, 8):
            X, W = fixture(K)
            p0, q0 = utils._factorALS(X, W, 2, 1e-4, np.random.default_rng(7))
            with patch.object(defaults, "INITIALIZATION_MARKERS", 1):
                p, q = gpu._factorALS(cp, np, utils, X, W, 2, 1e-4, np.random.default_rng(7))
            with self.subTest(K=K):
                # Weak K=8 factors amplify float32 rounding below the ALS tolerance
                tol = 2e-5 if K == 8 else 2e-6
                np.testing.assert_allclose(p, p0, atol=tol, rtol=1e-5)
                np.testing.assert_allclose(q, q0, atol=tol, rtol=1e-5)
                z = X.astype(float) @ W.astype(float).T
                s0 = np.sum((z - p0.astype(float) @ q0.astype(float).T) ** 2)
                s1 = np.sum((z - p.astype(float) @ q.astype(float).T) ** 2)
                np.testing.assert_allclose(s1, s0, atol=0, rtol=1e-6)
                self.assertEqual(p.dtype, np.float32)
                self.assertEqual(q.dtype, np.float32)
                for gl in (False, True):
                    pr, qr = utils._finishALS(p0, q0, gl)
                    pg, qg = utils._finishALS(p, q, gl)
                    np.testing.assert_allclose(pg, pr, atol=tol, rtol=1e-5)
                    np.testing.assert_allclose(qg, qr, atol=tol, rtol=1e-5)
                    np.testing.assert_allclose(qg.sum(axis=1), 1.0, atol=2e-15, rtol=0)
                    self.assertTrue(np.all(qg > 0))
        gpu._releaseCuda(cp)

    def test_initializer_gate_and_supplied_frequencies_in_both_formats(self):
        loadCupy()
        for gl in (False, True):
            for N in (52, 53):
                for supplied in (False, True):
                    rng = np.random.default_rng(37)
                    g = rng.integers(0, 3, size=(97, N), dtype=np.uint8)
                    if gl:
                        L = np.full((97, N, 3), 0.05, dtype=np.float32)
                        for a in range(3):
                            L[:, :, a][g == a] = 0.9
                        G = kernels.likelihoodData(L)
                    else:
                        G = packGenotypes(g)
                    G["freq"] = np.full(97, 0.49, dtype=np.float32)
                    G["freq"][:3] = [-1.0, 0.0, 1.0]
                    f = np.full(97, 0.38, dtype=np.float32) if supplied else None
                    if f is not None:
                        f[:3] = [-1.0, 0.0, 1.0]
                    original = G["freq"].copy()
                    expected = (G["freq"] if f is None else f).copy()
                    utils.prepareFrequencies(expected, False)
                    with (
                        patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 53),
                        patch.object(defaults, "INITIALIZATION_MARKERS", 97),
                        patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
                        patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                        patch.object(gpu, "_alsFit", wraps=gpu._alsFit) as als,
                        patch.object(gpu, "_randomSVD", wraps=gpu._randomSVD) as svd,
                        patch.object(gpu, "_svdFrequencies", side_effect=AssertionError("cache")),
                        patch.object(
                            utils, "prepareFrequencies", wraps=utils.prepareFrequencies
                        ) as prep,
                    ):
                        p, q = gpu.initializeUnsupervised(
                            G, 3, np.random.default_rng(7), strict=False, f=f
                        )
                        self.assertEqual(svd.call_count, int(N >= 53))
                        self.assertEqual(als.call_count, 1)
                        np.testing.assert_array_equal(prep.call_args.args[0], expected)
                    np.testing.assert_array_equal(G["freq"], original)
                    if f is not None:
                        np.testing.assert_array_equal(f[:3], [-1.0, 0.0, 1.0])
                    with self.subTest(gl=gl, N=N, supplied=supplied):
                        self.assertEqual(p.shape, (97, 3))
                        self.assertEqual(q.shape, (N, 3))
                        assertValid(p, q)
                        self.assertTrue(np.isfinite(kernels.loglikeMissing(G, p, q)))

    def test_rank_deficient_factors_use_the_cpu_qr_fallback(self):
        cp = loadCupy()
        X = np.zeros((101, 4), dtype=np.float32)
        W = np.ones((97, 4), dtype=np.float32)
        p0, q0 = utils._factorALS(X, W, 2, 1e-4, np.random.default_rng(11))
        with patch.object(defaults, "INITIALIZATION_MARKERS", 1):
            with patch.object(utils, "_alsQR", wraps=utils._alsQR) as qr:
                p, q = gpu._factorALS(cp, np, utils, X, W, 2, 1e-4, np.random.default_rng(11))
                self.assertGreater(qr.call_count, 0)
        np.testing.assert_allclose(p, p0, atol=1e-7, rtol=0)
        np.testing.assert_allclose(q, q0, atol=1e-7, rtol=0)
        gpu._releaseCuda(cp)

    def test_capacity_and_allocation_failure_preserve_cpu_rng(self):
        cp = loadCupy()
        X, W = fixture(3)
        p0, q0 = utils._factorALS(X, W, 2, 1e-4, np.random.default_rng(29))

        def fail(*args):
            args[-1].random(size=X.shape, dtype=np.float32)
            raise cp.cuda.memory.OutOfMemoryError(1, 1)

        for oom in (False, True):
            rng = np.random.default_rng(29)
            space = (64 << 30, 64 << 30) if oom else (0, 16 << 30)
            with patch.object(defaults, "INITIALIZATION_MARKERS", 1):
                with patch.object(cp.cuda.runtime, "memGetInfo", return_value=space):
                    with patch.object(gpu, "_alsFit", side_effect=fail) as fit:
                        p, q = gpu._factorALS(cp, np, utils, X, W, 2, 1e-4, rng)
                        self.assertEqual(fit.call_count, int(oom))
            with self.subTest(oom=oom):
                np.testing.assert_array_equal(p, p0)
                np.testing.assert_array_equal(q, q0)
        gpu._releaseCuda(cp)
