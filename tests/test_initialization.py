"""Regression tests for initialization, ALS, and packed SVD products."""

__author__ = "Jonas Meisner"

import os
import unittest
import weakref
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np
from helpers import assertSvd, assertValid, makeEmFixture, makeFixture, packGenotypes, svdProduct

from fastmixture2 import defaults, gpu, kernels, plink, shared, svd, utils

M, N, K, G, P, Q = makeFixture()


### Check unsupervised, supervised, and random initialization
class InitializationTest(unittest.TestCase):
    def test_initialization_logging_preserves_factors_rng_and_subset_summaries(self):
        for kind in ("packed", "likelihood"):
            g, _, _, _ = makeEmFixture(kind, 139, 87, 3)
            for m, n in ((139, 87), (43, 87), (43, 31)):
                with (
                    self.subTest(kind=kind, markers=m, samples=n),
                    patch.object(defaults, "INITIALIZATION_MARKERS", m),
                    patch.object(defaults, "INITIALIZATION_SAMPLES", n),
                    patch.object(defaults, "SVD_POWER_ITERATIONS", 2),
                    patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                ):
                    r0, r1 = np.random.default_rng(81), np.random.default_rng(81)
                    run = dict(iter=2, tole=1e-10, check=1, quiet=True, seed=81)
                    ref = utils.initializeUnsupervised(g, 3, r0, run=run.copy(), limit=512)
                    lines = []
                    run["log"] = lines.append
                    out = utils.initializeUnsupervised(g, 3, r1, run=run, limit=512)
                    for a, b in zip(out, ref, strict=True):
                        # SVD/ALS use float32 before the final float64 fit
                        np.testing.assert_allclose(a, b, atol=3e-6, rtol=0)
                    self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)
                    self.assertEqual(sum(x.startswith("ALS iterations:") for x in lines), 1)
                    self.assertEqual(
                        any(x.startswith("Subset refinement:") for x in lines), m < 139
                    )
                    self.assertEqual(any(x.startswith("Scratch:") for x in lines), m < 139)

    def test_gpu_initialization_shares_summaries_with_cpu_fallback(self):
        for kind in ("packed", "likelihood"):
            g, _, _, _ = makeEmFixture(kind, 43, 87, 3)
            f = np.empty(43, np.float32)
            kernels.estimateFreq(g, f)

            def svdMap(cp, np, tiles, s, k, power, rng):
                return utils.randomSVD(g, f, k, 43, defaults.svdMarkerChunk(87), power, rng, s)

            for minimum in (1, 88):
                lines, out = [], StringIO()
                with (
                    self.subTest(kind=kind, minimum=minimum),
                    redirect_stdout(out),
                    patch.object(defaults, "GPU_SVD_MIN_SAMPLES", minimum),
                    patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                    patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
                    patch.object(gpu, "_svdTiles", return_value={}),
                    patch.object(gpu, "_randomSVD", side_effect=svdMap) as svdMapCall,
                    patch.object(gpu, "_releaseCuda"),
                ):
                    run = dict(iter=0, log=lines.append)
                    p, q = gpu._initializeUnsupervised(
                        None, np, utils, g, 3, np.random.default_rng(81), True, f, run
                    )
                    self.assertEqual(svdMapCall.call_count, int(minimum == 1))
                    self.assertEqual(len(lines), 1)
                    self.assertEqual(sum(x.startswith("ALS iterations:") for x in lines), 1)
                    self.assertEqual(out.getvalue(), "")
                    assertValid(p, q)

    def test_als_logs_completed_sweeps_without_changing_results_or_rng(self):
        rng = np.random.default_rng(4621)
        X = rng.random((37, 3), dtype=np.float32)
        W = rng.random((19, 3), dtype=np.float32)
        for it, tol, count in ((0, 0.0, 0), (4, 0.0, 4), (4, float("inf"), 1)):
            with self.subTest(iterations=it, tolerance=tol):
                r0, r1 = np.random.default_rng(31), np.random.default_rng(31)
                expected = utils._factorALS(X, W, it, tol, r0)
                lines = []
                actual = utils._factorALS(X, W, it, tol, r1, log=lines.append)
                self.assertEqual(lines, [f"ALS iterations: {count}"])
                for a, b in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(a, b, atol=2 * np.finfo(np.float32).eps, rtol=0)
                self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)

    def test_random_initialization_is_seeded_and_bounded_without_scanning_data(self):
        class Endpoints:
            def random(self, size):
                return np.resize(np.array([0.0, 1.0, 1e-8]), size)

        for kind in ("packed", "likelihood"):
            g, _, _, _ = makeEmFixture(kind, 131, 129, 3)
            g["data"].flags.writeable = False
            x = g["data"].copy()
            for k in (1, 3, 128):
                with (
                    self.subTest(kind=kind, K=k),
                    patch.object(
                        kernels, "estimateFreq", side_effect=AssertionError("Scanned data")
                    ),
                    patch.object(utils, "randomSVD", side_effect=AssertionError("Ran SVD")),
                    patch.object(utils, "factorALS", side_effect=AssertionError("Ran ALS")),
                    patch.object(utils, "factorSubStream", side_effect=AssertionError("Ran ALS")),
                ):
                    p, q = utils.initializeRandom(g, k, np.random.default_rng(31))
                    p1, q1 = utils.initializeRandom(g, k, np.random.default_rng(31))
                    p2, q2 = utils.initializeRandom(g, k, np.random.default_rng(37))
                self.assertEqual(p.shape, (131, k))
                self.assertEqual(q.shape, (129, k))
                for a in (p, q):
                    self.assertEqual(a.dtype, np.float64)
                    self.assertTrue(a.flags.c_contiguous and a.flags.writeable)
                    self.assertFalse(np.shares_memory(a, g["data"]))
                self.assertFalse(np.shares_memory(p, q))
                assertValid(p, q)
                np.testing.assert_array_equal(p, p1)
                np.testing.assert_array_equal(q, q1)
                self.assertFalse(np.array_equal(p, p2))
                if k == 1:
                    np.testing.assert_array_equal(q, np.ones((129, 1)))
                    np.testing.assert_array_equal(q, q2)
                else:
                    self.assertFalse(np.array_equal(q, q2))
                if kind == "likelihood":
                    self.assertGreaterEqual(q.min(), 1e-5)
            np.testing.assert_array_equal(g["data"], x)

            small, _, _, _ = makeEmFixture(kind, 7, 5, 3)
            for k in (1, 3):
                p, q = utils.initializeRandom(small, k, Endpoints())
                assertValid(p, q)
                self.assertEqual((p.min(), p.max()), (1e-5, 1.0 - 1e-5))
                if k == 1:
                    np.testing.assert_array_equal(q, np.ones((5, 1)))
                if kind == "likelihood":
                    self.assertGreaterEqual(q.min(), 1e-5)

    def test_initialization_rejects_invalid_components_and_dimensions(self):
        for kind in ("packed", "likelihood"):
            for m, n, k in ((7, 5, 0), (131, 129, 129), (2, 7, 3), (7, 2, 3)):
                g, _, _, rng = makeEmFixture(kind, m, n, 3)
                with self.subTest(kind=kind, M=m, N=n, K=k), self.assertRaises(ValueError):
                    utils.initializeRandom(g, k, rng)
            for m, n in ((2, 7), (7, 2)):
                g, _, _, rng = makeEmFixture(kind, m, n, 3)
                with (
                    self.subTest(kind=kind, unsup=(m, n)),
                    patch.object(
                        kernels, "estimateFreq", side_effect=AssertionError("Scanned data")
                    ),
                    self.assertRaisesRegex(ValueError, "K exceeds the data matrix dimensions"),
                ):
                    utils.initializeUnsupervised(g, 3, rng, strict=False)

    def test_small_panel_svd_width_and_initialization(self):
        rng = np.random.default_rng(1)
        geno = rng.integers(0, 3, (8, 5), dtype=np.uint8)
        self.assertEqual(defaults.svdWidth(8, 5, 2), 4)
        p, q = utils.initializeUnsupervised(packGenotypes(geno), 3, rng)
        assertValid(p, q)

        # A zero oversampling direction requires the direct-SVD fallback
        rng = np.random.default_rng(4604)
        geno = rng.integers(0, 3, (4, 6), dtype=np.uint8)
        p, q = utils.initializeUnsupervised(packGenotypes(geno), 4, rng, strict=False)
        assertValid(p, q)

    def test_strict_initialization_rejects_empty_markers(self):
        geno = G.copy()
        geno[0] = 9
        packed = packGenotypes(geno)
        with self.assertRaises(ValueError):
            utils.initializeUnsupervised(packed, K, np.random.default_rng(31))
        with (
            patch.object(defaults, "ALS_MAX_ITERATIONS", 5),
            patch.object(defaults, "INITIALIZATION_MARKERS", 80),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
        ):
            p, q = utils.initializeUnsupervised(packed, K, np.random.default_rng(31), strict=False)
        assertValid(p, q)

    def test_marker_plans_are_stratified_unique_and_cover_large_indices(self):
        selected = utils.initializationMarkers(101, 23, np.random.default_rng(42), seed=42)
        lower = np.arange(23) * 101 // 23
        upper = (np.arange(23) + 1) * 101 // 23
        expected = np.random.default_rng([42, 101, 23, 0x534E5053]).integers(lower, upper)
        np.testing.assert_array_equal(selected, expected)
        np.testing.assert_array_equal(
            utils.initializationMarkers(23, 23, np.random.default_rng(42)), np.arange(23)
        )

        rng = np.random.default_rng(42)
        for m_all, m_sub in (
            (1, 1),
            (7, 11),
            (101, 23),
            (65_539, 31),
            (1_000_000, 50_000),
            (2**31 - 1, 50_000),
        ):
            s = utils.initializationMarkers(m_all, m_sub, rng, seed=42)
            self.assertEqual(s.dtype, np.uint32)
            self.assertEqual(s.size, min(m_all, m_sub))
            self.assertTrue(np.all(np.diff(s.astype(np.int64)) > 0))
            self.assertTrue(np.all(s < m_all))
            if m_sub >= m_all:
                np.testing.assert_array_equal(s, np.arange(m_all))
            else:
                edges = np.arange(m_sub + 1, dtype=np.int64) * m_all // m_sub
                self.assertTrue(np.all((s >= edges[:-1]) & (s < edges[1:])))
            np.testing.assert_array_equal(
                s, utils.initializationMarkers(m_all, m_sub, rng, seed=42)
            )
        a = utils.initializationMarkers(1_000_000, 50_000, rng, seed=42)
        b = utils.initializationMarkers(1_000_000, 50_000, rng, seed=43)
        self.assertFalse(np.array_equal(a, b))

        for m_all, m_sub in ((0, 5), (1 << 33, 5), (17, 0), (17, -1)):
            with self.subTest(M=m_all, m=m_sub), self.assertRaises(ValueError):
                utils.sampleMarkers(m_all, m_sub, rng)
        with self.assertRaisesRegex(ValueError, "signed 32-bit kernel limit"):
            utils.initializationMarkers(1 << 33, 10, np.random.default_rng(1))

        for m_all, m_sub in ((29, 5), (29, 29), (29, 53), (100_003, 50_000)):
            r0, r1 = np.random.default_rng(73), np.random.default_rng(73)
            n = min(m_all, m_sub)
            x = np.arange(n, dtype=np.int64)
            want = r1.integers(x * m_all // n, (x + 1) * m_all // n).astype(np.uint32)
            np.testing.assert_array_equal(utils.sampleMarkers(m_all, m_sub, r0), want)
            self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)

    def test_marker_selection_preserves_parent_generators(self):
        for cls in (np.random.PCG64, np.random.MT19937, np.random.Philox, np.random.SFC64):
            for seed in (None, 42):
                with self.subTest(generator=cls.__name__, seed=seed):
                    rng = np.random.Generator(cls(71))
                    rng.integers(0, 100, size=7)
                    ref = deepcopy(rng)
                    s = utils.initializationMarkers(101, 23, rng, seed)
                    if seed is None:
                        np.testing.assert_array_equal(
                            s, utils.sampleMarkers(101, 23, deepcopy(ref))
                        )
                    else:
                        rng.integers(0, 100, size=13)
                        ref.integers(0, 100, size=13)
                        np.testing.assert_array_equal(
                            s, utils.initializationMarkers(101, 23, rng, seed)
                        )
                    np.testing.assert_array_equal(
                        rng.integers(0, 100, size=31), ref.integers(0, 100, size=31)
                    )

    def test_svd_releases_scratch_before_final_factorization(self):
        center, factor, empty = utils._centeredChunk, utils.eigSVD, np.empty_like
        for kind in ("packed", "likelihood"):
            for power in (0, 1):
                g, _, _, _ = makeEmFixture(kind, 61, 43, 3)
                f = np.empty(61, dtype=np.float32)
                kernels.estimateFreq(g, f)
                refs = {}

                def alloc(a, *args, **kwargs):
                    out = empty(a, *args, **kwargs)
                    refs["Ht"] = weakref.ref(out)
                    return out

                def decode(g, x, *args):
                    refs["X"] = weakref.ref(x.base)
                    return center(g, x, *args)

                def eig(c, k=None):
                    if k is None:
                        refs["H"] = weakref.ref(c)
                    else:
                        self.assertEqual(set(refs), {"H", "Ht", "X"})
                        self.assertTrue(all(ref() is None for ref in refs.values()))
                    return factor(c, k)

                with (
                    self.subTest(kind=kind, power=power),
                    patch.object(np, "empty_like", new=alloc),
                    patch.object(utils, "_centeredChunk", new=decode),
                    patch.object(utils, "eigSVD", new=eig),
                ):
                    u, s, v = utils.randomSVD(g, f, 2, 61, 17, power, np.random.default_rng(37))
                self.assertEqual((u.shape, s.shape, v.shape), ((61, 2), (2,), (43, 2)))

    def test_cached_svd_matches_streamed_tiles_and_honors_the_budget(self):
        for kind in ("packed", "likelihood"):
            g_base, _, _, _ = makeEmFixture(kind, 137, 53, 3)
            for masked in (False, True):
                g = kernels.foldView(g_base, 1, 3, 317) if masked else g_base
                f = np.empty(137, np.float32)
                kernels.estimateFreq(g, f)
                for s in (None, np.arange(1, 137, 2, dtype=np.uint32)):
                    m, n = (137 if s is None else len(s)), 53
                    rank = defaults.svdWidth(m, n, 2)
                    cap = 4 * (m * n + rank * (m + 3 * n))
                    out = []
                    for budget in (cap - 1, cap):
                        with (
                            self.subTest(
                                kind=kind, masked=masked, subset=s is not None, cap=budget
                            ),
                            patch.object(defaults, "SVD_WORKSPACE_BYTES", budget),
                            patch.object(
                                utils, "_centeredChunk", wraps=utils._centeredChunk
                            ) as read,
                        ):
                            out.append(
                                utils.randomSVD(g, f, 2, m, 17, 2, np.random.default_rng(8437), s)
                            )
                            tiles = (m + 16) // 17
                            self.assertEqual(read.call_count, tiles if budget == cap else 4 * tiles)
                    assertSvd(*out)

    def test_svd_cache_allocation_failure_preserves_streamed_results(self):
        g, _, _, _ = makeEmFixture("packed", 137, 53, 3)
        f = np.empty(137, np.float32)
        kernels.estimateFreq(g, f)
        with patch.object(defaults, "SVD_WORKSPACE_BYTES", 0):
            ref = utils.randomSVD(g, f, 2, 137, 17, 2, np.random.default_rng(8441))
        empty, failed = np.empty, []

        def allocate(shape, *args, **kw):
            if shape == (137, 53):
                failed.append(shape)
                raise MemoryError("Cache allocation failed")
            return empty(shape, *args, **kw)

        with patch.object(np, "empty", side_effect=allocate):
            out = utils.randomSVD(g, f, 2, 137, 17, 2, np.random.default_rng(8441))
        self.assertEqual(failed, [(137, 53)])
        assertSvd(out, ref)

    def test_streamed_subsample_projection_matches_materialized_als(self):
        packed = packGenotypes(G)
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(packed, f)
        s = utils.initializationMarkers(M, 80, np.random.default_rng(37))
        U, S, V = utils.randomSVD(packed, f, K - 1, s.size, 31, 1, np.random.default_rng(37), s)
        X = G.astype(np.float32) - 2.0 * f[:, None]
        X[G == 9] = 0.0
        U1 = X @ (V * (1.0 / S))
        U1[s] = U
        p0, q0 = utils.factorSub(U, U1, S, V, f, s, 5, 1e-5, np.random.default_rng(41))
        p1, q1 = utils.factorSubStream(
            packed, U, S, V, f, s, 31, 5, 1e-5, np.random.default_rng(41)
        )
        # Tiled float32 BLAS products can round differently
        np.testing.assert_allclose(p1, p0, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(q1, q0, atol=3e-6, rtol=0.0)

    def test_supervised_initialization_accepts_read_only_genotypes(self):
        geno = packGenotypes(G[:17, :13])
        geno["data"].flags.writeable = False
        p = np.random.default_rng(43).uniform(0.1, 0.9, (17, K))
        y = np.tile(np.arange(1, K + 1, dtype=np.uint8), 5)[:13]
        kernels.initP(geno, p, y)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all((p >= 1e-05) & (p <= 1.0 - 1e-05)))

    def test_augmented_als_matches_direct_algebra(self):
        rng = np.random.default_rng(41)
        rank = K - 1
        z = rng.normal(size=(M, rank)).astype(np.float32)
        s = np.linspace(2.0, 1.0, rank, dtype=np.float32)
        v = rng.normal(size=(N, rank)).astype(np.float32)
        f = rng.uniform(0.1, 0.9, M).astype(np.float32)
        p_als, q_als = utils.factorALS(z, s, v, f, 5, 1e-4, np.random.default_rng(37))
        assertValid(p_als, q_als)

        q = rng.dirichlet(np.ones(K), N).astype(np.float32)
        x = np.empty((M, K), dtype=np.float32)
        x[:, :-1] = 0.5 * z
        x[:, -1] = f
        w = np.empty((N, K), dtype=np.float32)
        w[:, :-1] = v
        w[:, -1] = 1.0

        q64, z64, v64, f64 = (a.astype(np.float64) for a in (q, z, v, f))
        Qi = q64 @ np.linalg.pinv(q64.T @ q64)
        p_ref = (0.5 * (z64 @ (v64.T @ Qi)) + np.outer(f64, np.sum(Qi, axis=0))).astype(np.float32)
        utils.svd.projectP(p_ref)
        p_obs = utils._alsStep(q, x, w, svd.projectP)
        np.testing.assert_allclose(p_obs, p_ref, atol=2e-7, rtol=2e-7)

        q_obs = utils._alsStep(p_ref, w, x, svd.projectQ)
        factors = (z, np.full(rank, 0.5, dtype=np.float64), f)
        fused_p = utils._alsStep(q, factors, w, svd.projectP)
        fused_q = utils._alsStep(fused_p, w, factors, svd.projectQ)
        np.testing.assert_allclose(fused_p, p_ref, atol=2e-7, rtol=2e-7)

        # Promote each accepted P before forming its Q reference
        for name, p, q_out in (("augmented", p_ref, q_obs), ("fused", fused_p, fused_q)):
            with self.subTest(update=name):
                p64 = p.astype(np.float64)
                Pi = p64 @ np.linalg.pinv(p64.T @ p64)
                q_ref = 0.5 * (v @ (z.T @ Pi)) + f @ Pi
                np.clip(q_ref, 1e-5, 1.0 - 1e-5, out=q_ref)
                q_ref /= np.sum(q_ref, axis=1, keepdims=True)
                np.testing.assert_allclose(q_out, q_ref, atol=2e-7, rtol=2e-7)

    def test_als_rank_fallback_matches_double_precision_least_squares(self):
        rng = np.random.default_rng(8423)
        for eps in (1e-4, 1e-7, 0.0):
            with self.subTest(separation=eps):
                A = rng.uniform(0.1, 0.9, (137, 3)).astype(np.float32)
                A[:, 2] = A[:, 0] + eps * rng.normal(size=137).astype(np.float32)
                B = rng.normal(size=(137, 4)).astype(np.float32)
                ref = np.linalg.lstsq(
                    A.astype(np.float64), B.astype(np.float64), rcond=defaults.ALS_RCOND
                )[0]
                for chunk in (17, 8192):
                    C = utils._alsRegression(A, B, chunk)
                    self.assertEqual(C.dtype, np.float64)
                    np.testing.assert_allclose(C, ref, atol=1e-6, rtol=1e-6)
                    np.testing.assert_allclose(
                        A.astype(np.float64) @ C, A.astype(np.float64) @ ref, atol=2e-7, rtol=1e-6
                    )

        rng = np.random.default_rng(8429)
        p = rng.uniform(0.1, 0.9, (137, 3)).astype(np.float32)
        p[:, 2] = p[:, 0]
        X = rng.normal(size=(137, 3)).astype(np.float32)
        W = rng.normal(size=(19, 3)).astype(np.float32)
        ref = (
            W.astype(np.float64)
            @ np.linalg.lstsq(p.astype(np.float64), X.astype(np.float64), rcond=defaults.ALS_RCOND)[
                0
            ].T
        )
        np.clip(ref, 1e-5, 1.0 - 1e-5, out=ref)
        ref /= ref.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(utils._alsStep(p, W, X, svd.projectQ), ref, atol=2e-7, rtol=2e-7)


### Check bounded packed and likelihood initialization products against dense algebra
class SvdProductsTest(unittest.TestCase):
    def checkProduct(self, out, a, b, dtype):
        ref = a.astype(np.longdouble) @ b.astype(np.longdouble)
        if dtype == np.float64:
            np.testing.assert_allclose(out, ref, atol=1e-10, rtol=1e-12)
        else:
            # Bound dot-product rounding and the additional worker reduction
            unit = np.finfo(dtype).eps / 2
            steps = 2 * a.shape[1] + 32
            error = steps * unit / (1 - steps * unit)
            bound = error * (np.abs(a) @ np.abs(b.astype(float)))
            self.assertTrue(np.all(np.abs(out - ref) <= bound + 1e-7))

    def test_products_match_dense_algebra_at_byte_and_tile_tails(self):
        old = shared.getThreads()
        rng = np.random.default_rng(8751)
        m, k = 259, 7
        f = np.linspace(0, 1, m, dtype=np.float32)
        f[:4] = [0.0, -0.0, 1e-30, 1.0]
        idx = np.arange(m - 1, -1, -2, dtype=np.uint32)
        try:
            shared.setThreads(2)
            for n, direct in (
                (1_023, False),
                (1_024, False),
                (1_025, False),
                (2_051, False),
                (2_051, True),
            ):
                b = np.arange(m * ((n + 3) // 4), dtype=np.uint32).astype(np.uint8).reshape(m, -1)
                b.setflags(write=False)
                g = kernels.packedGenotypes(b, n)
                parts = plink.packedFiles((b[:63], b[63:128], b[128:]))
                for dtype in (np.float32, np.float64):
                    double = dtype == np.float64
                    ti = 1024 if double else 512
                    tile = (128 if double else 64) * ti
                    item = 8 if double else 4
                    limit = 2 * tile * item + n * k * item if direct else 64 << 20
                    for indexed in (False, True):
                        s = idx if indexed else None
                        size = len(idx) if indexed else m
                        x = np.empty((size, n), np.float32)
                        utils._centeredChunk(g, x, f, 0, s)
                        x = x.astype(float)
                        a0 = rng.normal(size=(size, k)).astype(dtype)
                        q = rng.normal(size=(n, k)).astype(dtype)
                        h = np.empty_like(q)
                        work = svd.packedWorkspace(size, n, k, double, 1 << 30, limit, True)
                        self.assertIsNotNone(work)
                        if direct:
                            self.assertEqual(
                                work.shape, (min(2, 1 + (size - 1) // (tile // ti)), tile)
                            )
                        for partitioned in (False, True):
                            data = {**g, "data": parts} if partitioned else g
                            for stage in (0, 1) if direct else (0, 1, 2):
                                a = a0.copy()
                                svd.packedProducts(
                                    kernels.nativeData(data),
                                    f,
                                    a,
                                    q,
                                    h if stage < 2 else None,
                                    work,
                                    stage,
                                    idx=s,
                                    rows=kernels.packedRows(data),
                                )
                                with self.subTest(
                                    N=n,
                                    direct=direct,
                                    dtype=dtype,
                                    indexed=indexed,
                                    stage=stage,
                                    partitioned=partitioned,
                                ):
                                    if stage > 0:
                                        self.checkProduct(a, x, q, dtype)
                                    else:
                                        np.testing.assert_array_equal(a, a0)
                                    if stage < 2:
                                        self.checkProduct(h, x.T, a, dtype)
        finally:
            shared.setThreads(old)

    def test_workspace_honors_budget_and_direct_slab_worker_team(self):
        for double in (False, True):
            with self.subTest(double=double):
                work = svd.packedWorkspace(
                    50_000, 63_000, 20, double, 512 << 20, 512 << 20, not double
                )
                self.assertIsNotNone(work)
                self.assertLess(work.nbytes, 512 << 20)
                with patch.object(np, "empty", side_effect=AssertionError("Unexpected allocation")):
                    self.assertIsNone(
                        svd.packedWorkspace(
                            7, 13, 3, double, 7 * 13 * (8 if double else 4), 512 << 20
                        )
                    )
                    self.assertIsNone(svd.packedWorkspace(50_000, 63_000, 20, double, 512 << 20, 1))
                    self.assertIsNone(svd.packedWorkspace(2**31 - 1, 5, 2, double, 1, 1))

        old = shared.getThreads()
        limit = 512 << 20
        svd.packedWorkspace(128, 1024, 20, False, limit, limit, True)
        try:
            shared.setThreads(32)
            with patch.object(np, "empty", return_value=None) as empty:
                svd.packedWorkspace(50_000, 504_000, 20, False, limit, limit, True)
            empty.assert_called_once()
            workers, width = empty.call_args.args[0]
            raw_lim = os.environ.get("OMP_THREAD_LIMIT")
            want = min(32, max(1, int(raw_lim))) if raw_lim and raw_lim.isdigit() else 32
            self.assertEqual((workers, width), (want, 64 * 512))
            self.assertLess(4 * width * workers, limit)
        finally:
            shared.setThreads(old)

    def test_projection_matches_dense_reference_and_allele_flips(self):
        rng = np.random.default_rng(8753)
        m, n, k = 513, 2_051, 5
        g = rng.integers(0, 3, (m, n), dtype=np.uint8)
        g[::7, ::11] = 9
        data = packGenotypes(g)
        f = np.empty(m, np.float32)
        kernels.estimateFreq(data, f)
        q = rng.dirichlet(np.ones(k), n)
        q.setflags(write=False)
        x = g.astype(np.float32) - 2 * f[:, None]
        x[g == 9] = 0.0
        ref = x.astype(float) @ np.ascontiguousarray(utils._projectCoef(q).T)
        ref *= 0.5
        ref += f[:, None]
        np.clip(ref, 1e-5, 1 - 1e-5, out=ref)
        with patch.object(svd, "packedProducts", wraps=svd.packedProducts) as apply:
            p = utils._projectP(data, f, q)
            self.assertEqual(apply.call_count, 1)
        flip = np.where(g == 9, 9, 2 - g).astype(np.uint8)
        p1 = utils._projectP(packGenotypes(flip), 1 - f, q)
        np.testing.assert_allclose(p, ref, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(p1, 1 - p, atol=3e-6, rtol=0)

    def test_tiled_svd_matches_streamed_reference_on_separated_components(self):
        rng = np.random.default_rng(8752)
        m, n, k = 4_097, 2_051, 3
        p = rng.uniform(0.05, 0.95, (m, k))
        q = rng.dirichlet(np.full(k, 0.05), n)
        g = rng.binomial(2, p @ q.T).astype(np.uint8)
        g[::7, ::11] = 9
        data = packGenotypes(g)
        f = np.empty(m, np.float32)
        kernels.estimateFreq(data, f)
        with patch.object(defaults, "SVD_WORKSPACE_BYTES", 16 << 20):
            chunk = defaults.svdMarkerChunk(n)
            with patch.object(svd, "packedProducts", wraps=svd.packedProducts) as apply:
                out = utils.randomSVD(data, f, 2, m, chunk, 2, np.random.default_rng(43))
                self.assertEqual(apply.call_count, 4)
            with patch.object(svd, "packedWorkspace", return_value=None):
                ref = utils.randomSVD(data, f, 2, m, chunk, 2, np.random.default_rng(43))
        u, s, v = out
        u0, s0, v0 = ref
        sign = np.where(np.sum(v * v0, axis=0) < 0, -1, 1)
        for a, b in ((s, s0), (u * sign, u0), (v * sign, v0)):
            np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(
            svdProduct((u[:31], s, v[:65])),
            svdProduct((u0[:31], s0, v0[:65])),
            atol=2e-6,
            rtol=2e-6,
        )

    def test_likelihood_products_and_projection_match_dense_algebra(self):
        old = shared.getThreads()
        rng = np.random.default_rng(8755)
        m, n, k = 259, 2_051, 7
        L = rng.uniform(0.01, 1.0, (m, n, 3)).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        L[::7, ::11] = np.float32(1 / 3)
        L[1] = np.float32(1 / 3)
        L.setflags(write=False)
        data = kernels.likelihoodData(L)
        f = np.empty(m, np.float32)
        kernels.estimateFreq(data, f)
        idx = np.arange(m - 1, -1, -2, dtype=np.uint32)
        try:
            shared.setThreads(2)
            for dtype in (np.float32, np.float64):
                double = dtype == np.float64
                tile = (128 if double else 64) * (1024 if double else 512)
                item = 8 if double else 4
                for direct in (False, True):
                    limit = 2 * tile * item + n * k * item if direct else 64 << 20
                    for indexed in (False, True):
                        s = idx if indexed else None
                        size = len(idx) if indexed else m
                        x = np.empty((size, n), np.float32)
                        utils._centeredChunk(data, x, f, 0, s)
                        x = x.astype(float)
                        a0 = rng.normal(size=(size, k)).astype(dtype)
                        q = rng.normal(size=(n, k)).astype(dtype)
                        h = np.empty_like(q)
                        work = svd.packedWorkspace(size, n, k, double, 1 << 30, limit, True)
                        self.assertIsNotNone(work)
                        for stage in (0, 1) if direct else (0, 1, 2):
                            a = a0.copy()
                            svd.packedProducts(
                                None, f, a, q, h if stage < 2 else None, work, stage, idx=s, L=L
                            )
                            with self.subTest(
                                dtype=dtype, direct=direct, indexed=indexed, stage=stage
                            ):
                                if stage > 0:
                                    self.checkProduct(a, x, q, dtype)
                                else:
                                    np.testing.assert_array_equal(a, a0)
                                if stage < 2:
                                    self.checkProduct(h, x.T, a, dtype)
        finally:
            shared.setThreads(old)
        q = rng.dirichlet(np.ones(5), n)
        x = np.empty((m, n), np.float32)
        utils._centeredChunk(data, x, f, 0)
        ref = x.astype(float) @ np.ascontiguousarray(utils._projectCoef(q).T)
        ref *= 0.5
        ref += f[:, None]
        np.clip(ref, 1e-5, 1 - 1e-5, out=ref)
        with patch.object(svd, "packedProducts", wraps=svd.packedProducts) as apply:
            p = utils._projectP(data, f, q)
            self.assertEqual(apply.call_count, 1)
        np.testing.assert_allclose(p, ref, atol=2e-6, rtol=1e-6)
        with patch.object(defaults, "SVD_WORKSPACE_BYTES", 1 << 20):
            chunk = defaults.svdMarkerChunk(n)
            with patch.object(svd, "packedProducts", wraps=svd.packedProducts) as apply:
                out = utils.randomSVD(data, f, 2, m, chunk, 2, np.random.default_rng(43))
                self.assertEqual(apply.call_count, 4)
            with patch.object(svd, "packedWorkspace", return_value=None):
                ref_svd = utils.randomSVD(data, f, 2, m, chunk, 2, np.random.default_rng(43))
        u, s, v = out
        u0, s0, v0 = ref_svd
        sign = np.where(np.sum(v * v0, axis=0) < 0, -1, 1)
        for a, b in ((s, s0), (u * sign, u0), (v * sign, v0)):
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)

    def test_packed_products_stage1_accepts_none_a_and_matches_explicit_a(self):
        rng = np.random.default_rng(8761)
        m, n, k = 257, 1_031, 7
        g = rng.integers(0, 3, (m, n), dtype=np.uint8)
        g[::9, ::13] = 9
        packed = packGenotypes(g)
        L = rng.uniform(0.01, 1.0, (m, n, 3)).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        L[::9, ::13] = np.float32(1 / 3)
        gl = kernels.likelihoodData(L)
        idx = np.arange(m - 1, -1, -2, dtype=np.uint32)
        old = shared.getThreads()
        try:
            shared.setThreads(2)
            for data, is_gl in ((packed, False), (gl, True)):
                f = np.empty(m, np.float32)
                kernels.estimateFreq(data, f)
                B = None if is_gl else kernels.nativeData(data)
                L_arg = L if is_gl else None
                for dtype in (np.float32, np.float64):
                    double = dtype == np.float64
                    for s in (None, idx):
                        size = m if s is None else len(s)
                        q = rng.normal(size=(n, k)).astype(dtype)
                        a = np.empty((size, k), dtype=dtype)
                        h_ref = np.empty((n, k), dtype=dtype)
                        h_no_a = np.empty((n, k), dtype=dtype)
                        work = svd.packedWorkspace(size, n, k, double, 1 << 30, 64 << 20, True)
                        svd.packedProducts(B, f, a, q, h_ref, work, 1, idx=s, L=L_arg)
                        svd.packedProducts(B, f, None, q, h_no_a, work, 1, idx=s, L=L_arg)
                        tol = 2e-5 if dtype == np.float32 else 2e-11
                        np.testing.assert_allclose(h_no_a, h_ref, atol=tol, rtol=tol)

            # Direct mode and non-stage-1 calls reject A=None
            f = np.empty(m, np.float32)
            kernels.estimateFreq(packed, f)
            q = rng.normal(size=(n, k)).astype(np.float32)
            h = np.empty((n, k), dtype=np.float32)
            direct_work = svd.packedWorkspace(m, n, k, False, 1 << 30, 64 * 512 * 4 * 2, True)
            with self.assertRaisesRegex(ValueError, "explicit A"):
                svd.packedProducts(kernels.nativeData(packed), f, None, q, h, direct_work, 1)
            tiled_work = svd.packedWorkspace(m, n, k, False, 1 << 30, 64 << 20, True)
            with self.assertRaises(ValueError):
                svd.packedProducts(kernels.nativeData(packed), f, None, q, h, tiled_work, 0)
            with self.assertRaises(ValueError):
                svd.packedProducts(kernels.nativeData(packed), f, None, q, None, tiled_work, 2)
        finally:
            shared.setThreads(old)

    def test_gram64_and_eig_svd_preserve_fp64_gram_precision_on_fp32(self):
        rng = np.random.default_rng(8765)
        for dtype in (np.float32, np.float64):
            for shape in ((0, 5), (17, 4), (1024, 16)):
                C = np.ascontiguousarray(rng.standard_normal(shape), dtype=dtype)
                got = svd.gram64(C)
                ref = C.astype(np.float64).T @ C.astype(np.float64)
                self.assertEqual(got.dtype, np.float64)
                np.testing.assert_allclose(got, ref, atol=1e-11, rtol=1e-12)

        # Ill-conditioned FP32 matrix (cond=1e4) stays on the Gram route without SVD fallback
        Q1, _ = np.linalg.qr(rng.standard_normal((1024, 8)))
        Q2, _ = np.linalg.qr(rng.standard_normal((8, 8)))
        S_true = np.geomspace(1.0, 1e-4, 8)
        X = np.ascontiguousarray((Q1 * S_true) @ Q2.T, dtype=np.float32)
        with patch.object(np.linalg, "svd", side_effect=AssertionError("Fell back to SVD")):
            U, S, V = utils.eigSVD(X, 8)
        self.assertEqual((U.dtype, S.dtype, V.dtype), (np.float32, np.float32, np.float32))
        np.testing.assert_allclose(S, S_true, atol=2e-6, rtol=5e-4)
        np.testing.assert_allclose(U.T @ U, np.eye(8), atol=2e-4, rtol=0)
        np.testing.assert_allclose(V.T @ V, np.eye(8), atol=1e-5, rtol=0)

    def test_eig_svd_detects_rank_deficiency_and_nonfinite_inputs(self):
        rng = np.random.default_rng(8766)
        for dtype in (np.float32, np.float64):
            A = rng.standard_normal((200, 2))
            B = rng.standard_normal((2, 10))
            C = np.ascontiguousarray(A @ B, dtype=dtype)
            with self.assertRaisesRegex(ValueError, "rank deficient"):
                utils.eigSVD(C, 5)
            # Full thin SVD (K=None) falls back cleanly and keeps orthonormal factors
            U, S, V = utils.eigSVD(C)
            np.testing.assert_allclose(U.T @ U, np.eye(10), atol=1e-4, rtol=0)
            np.testing.assert_allclose(V.T @ V, np.eye(10), atol=1e-4, rtol=0)
            self.assertLess(float(S[2]) / float(S[0]), 1e-6)
        # NaN eigenvalues must trigger fallback rather than bypassing the guard
        X = np.ascontiguousarray(rng.standard_normal((64, 4)), dtype=np.float64)
        X[0, 0] = np.nan
        with self.assertRaises((ValueError, np.linalg.LinAlgError)):
            utils.eigSVD(X, 2)


if __name__ == "__main__":
    unittest.main()
