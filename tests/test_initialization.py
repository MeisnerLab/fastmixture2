"""Regression tests for initialization."""

__author__ = "Jonas Meisner"

import unittest
import weakref
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np
from helpers import assertSvd, assertValid, makeEmFixture, makeFixture, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels, svd, utils

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check initialization
class InitializationTest(unittest.TestCase):
    def test_progress_is_throttled_and_kept_only_in_the_log(self):
        lines, out = [], StringIO()
        with (
            redirect_stdout(out),
            patch.object(functions, "time", side_effect=(0.0, 1.0, 6.0, 6.1, 6.2)),
        ):
            report = functions.initializationProgress(lines.append)
            report("SVD passes", 0, 10)
            report("SVD passes", 1, 10)
            report("SVD passes", 2, 10)
            report("SVD passes", 10, 10)
            report("ALS")
        self.assertEqual(
            lines, ["SVD passes: 0/10", "SVD passes: 2/10", "SVD passes: 10/10", "ALS"]
        )
        self.assertEqual(out.getvalue(), "")

    def test_initialization_progress_preserves_factors_rng_and_subset_stages(self):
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
                    seen = []
                    run["progress"] = lambda *args: seen.append(args)
                    out = utils.initializeUnsupervised(g, 3, r1, run=run, limit=512)
                    for a, b in zip(out, ref, strict=True):
                        # SVD/ALS use float32 before the final float64 fit
                        np.testing.assert_allclose(a, b, atol=3e-6, rtol=0)
                    self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)
                    names = [x[0] for x in seen]
                    self.assertEqual(sum(x.startswith("ALS iterations:") for x in names), 1)
                    for name in (
                        "Allele frequencies",
                        "SVD setup",
                        "SVD range",
                        "SVD passes",
                        "SVD factors",
                        "ALS",
                    ):
                        self.assertIn(name, names)
                    self.assertEqual("Subset copy" in names, m < 139)
                    self.assertEqual("Full-marker projection" in names, m < 139)
                    self.assertEqual("Sample projection" in names, n < 87)
                    if m < 139:
                        self.assertIn(("Subset copy", m, m), seen)
                        self.assertIn("Subset SQP", names)
                    else:
                        self.assertFalse(any(x.startswith("Scratch:") for x in names))

    def test_gpu_initialization_forwards_shared_progress_with_and_without_cpu_fallback(self):
        for kind in ("packed", "likelihood"):
            g, _, _, _ = makeEmFixture(kind, 43, 87, 3)
            f = np.empty(43, np.float32)
            kernels.estimateFreq(g, f)

            def svdMap(cp, np, tiles, s, k, power, rng, **kw):
                return utils.randomSVD(
                    g, f, k, 43, defaults.svdMarkerChunk(87), power, rng, s, **kw
                )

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
                    run = dict(
                        iter=0,
                        log=lines.append,
                        progress=functions.initializationProgress(lines.append),
                    )
                    p, q = gpu._initializeUnsupervised(
                        None, np, utils, g, 3, np.random.default_rng(81), True, f, run
                    )
                    self.assertEqual(svdMapCall.call_count, int(minimum == 1))
                    self.assertIn("SVD passes: 1/1", lines)
                    self.assertIn("ALS", lines)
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

    def test_random_initialization_handles_endpoint_draws(self):
        class Random:
            def random(self, size):
                return np.resize(np.array([0.0, 1.0, 1e-8]), size)

        for kind in ("packed", "likelihood"):
            g, _, _, _ = makeEmFixture(kind, 7, 5, 3)
            for k in (1, 3):
                with self.subTest(kind=kind, K=k):
                    p, q = utils.initializeRandom(g, k, Random())
                    assertValid(p, q)
                    self.assertEqual(p.min(), 1e-5)
                    self.assertEqual(p.max(), 1.0 - 1e-5)
                    if k == 1:
                        np.testing.assert_array_equal(q, np.ones((5, 1)))
                    if kind == "likelihood":
                        self.assertGreaterEqual(q.min(), 1e-5)

    def test_random_initialization_rejects_invalid_components_and_dimensions(self):
        for kind in ("packed", "likelihood"):
            for m, n, k in ((7, 5, 0), (131, 129, 129), (2, 7, 3), (7, 2, 3)):
                g, _, _, rng = makeEmFixture(kind, m, n, 3)
                with self.subTest(kind=kind, M=m, N=n, K=k), self.assertRaises(ValueError):
                    utils.initializeRandom(g, k, rng)

    def test_initialization_rejects_k_exceeding_data_dimensions(self):
        for kind in ("packed", "likelihood"):
            for m, n in ((2, 7), (7, 2)):
                G, _, _, rng = makeEmFixture(kind, m, n, 3)
                with (
                    self.subTest(kind=kind, M=m, N=n),
                    patch.object(
                        kernels, "estimateFreq", side_effect=AssertionError("Scanned data")
                    ),
                    self.assertRaisesRegex(ValueError, "K exceeds the data matrix dimensions"),
                ):
                    utils.initializeUnsupervised(G, 3, rng, strict=False)

    def test_small_panel_svd_width_and_initialization(self):
        rng = np.random.default_rng(1)
        geno = rng.integers(0, 3, (8, 5), dtype=np.uint8)
        self.assertEqual(defaults.svdWidth(8, 5, 2), 4)
        p, q = utils.initializeUnsupervised(packGenotypes(geno), 3, rng)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all(np.isfinite(q)))
        assertValid(p, q)

        # A zero oversampling direction requires the direct-SVD fallback
        rng = np.random.default_rng(4604)
        geno = rng.integers(0, 3, (4, 6), dtype=np.uint8)
        p, q = utils.initializeUnsupervised(packGenotypes(geno), 4, rng, strict=False)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all(np.isfinite(q)))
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

    def test_initialization_markers_are_stratified_and_unique(self):
        M = 101
        subset = 23
        selected = utils.initializationMarkers(M, subset, np.random.default_rng(42), seed=42)
        lower = np.arange(subset) * M // subset
        upper = (np.arange(subset) + 1) * M // subset
        self.assertEqual(selected.shape, (subset,))
        self.assertEqual(np.unique(selected).shape, (subset,))
        self.assertTrue(np.all(selected >= lower))
        self.assertTrue(np.all(selected < upper))
        draw = np.random.default_rng([42, M, subset, 0x534E5053])
        expected = draw.integers(lower, upper)
        np.testing.assert_array_equal(selected, expected)
        np.testing.assert_array_equal(
            utils.initializationMarkers(subset, subset, np.random.default_rng(42)),
            np.arange(subset),
        )

    def test_marker_plans_cover_small_panels_tails_and_large_indices(self):
        for M, m in (
            (1, 1),
            (7, 11),
            (101, 23),
            (65_539, 31),
            (1_000_000, 50_000),
            (2**31 - 1, 50_000),
        ):
            rng = np.random.default_rng(42)
            s = utils.initializationMarkers(M, m, rng, seed=42)
            self.assertEqual(s.dtype, np.uint32)
            self.assertEqual(s.size, min(M, m))
            self.assertTrue(np.all(np.diff(s.astype(np.int64)) > 0))
            self.assertTrue(np.all(s < M))
            if m >= M:
                np.testing.assert_array_equal(s, np.arange(M))
            else:
                edges = np.arange(m + 1, dtype=np.int64) * M // m
                self.assertTrue(np.all((s >= edges[:-1]) & (s < edges[1:])))
            np.testing.assert_array_equal(s, utils.initializationMarkers(M, m, rng, seed=42))
        a = utils.initializationMarkers(1_000_000, 50_000, rng, seed=42)
        b = utils.initializationMarkers(1_000_000, 50_000, rng, seed=43)
        self.assertFalse(np.array_equal(a, b))
        for M, m in ((0, 5), (1 << 33, 5), (17, 0), (17, -1)):
            with self.subTest(M=M, m=m), self.assertRaises(ValueError):
                utils.sampleMarkers(M, m, rng)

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

    def test_shared_sampler_preserves_restart_draws(self):
        for M, m in ((29, 5), (29, 29), (29, 53), (100_003, 50_000)):
            rng, ref = np.random.default_rng(73), np.random.default_rng(73)
            n = min(M, m)
            x = np.arange(n, dtype=np.int64)
            expected = ref.integers(x * M // n, (x + 1) * M // n).astype(np.uint32)
            np.testing.assert_array_equal(utils.sampleMarkers(M, m, rng), expected)
            self.assertEqual(rng.bit_generator.state, ref.bit_generator.state)

    def test_subsampled_initialization_returns_genome_wide_parameters(self):
        with (
            patch.object(defaults, "ALS_MAX_ITERATIONS", 5),
            patch.object(defaults, "INITIALIZATION_MARKERS", 80),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
        ):
            p, q = utils.initializeUnsupervised(packGenotypes(G), K, np.random.default_rng(31))
        self.assertEqual(p.shape, (M, K))
        self.assertEqual(q.shape, (N, K))
        assertValid(p, q)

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
                self.assertEqual(u.shape, (61, 2))
                self.assertEqual(s.shape, (2,))
                self.assertEqual(v.shape, (43, 2))

    def test_cached_svd_matches_streamed_tiles_and_honors_the_budget(self):
        for kind in ("packed", "likelihood"):
            G, _, _, _ = makeEmFixture(kind, 137, 53, 3)
            for masked in (False, True):
                g = kernels.foldView(G, 1, 3, 317) if masked else G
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
        G, _, _, _ = makeEmFixture("packed", 137, 53, 3)
        f = np.empty(137, np.float32)
        kernels.estimateFreq(G, f)
        with patch.object(defaults, "SVD_WORKSPACE_BYTES", 0):
            ref = utils.randomSVD(G, f, 2, 137, 17, 2, np.random.default_rng(8441))
        empty, failed = np.empty, []

        def allocate(shape, *args, **kw):
            if shape == (137, 53):
                failed.append(shape)
                raise MemoryError("Cache allocation failed")
            return empty(shape, *args, **kw)

        with patch.object(np, "empty", side_effect=allocate):
            out = utils.randomSVD(G, f, 2, 137, 17, 2, np.random.default_rng(8441))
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
        np.testing.assert_allclose(p1, p0, atol=2 * np.finfo(np.float32).eps, rtol=0.0)
        np.testing.assert_allclose(q1, q0, atol=3e-6, rtol=0.0)

    def test_hoisted_als_scaling_matches_per_tile_float64_conversion(self):
        packed = packGenotypes(G)
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(packed, f)
        s = utils.initializationMarkers(M, 80, np.random.default_rng(37))
        U, S, V = utils.randomSVD(packed, f, K - 1, s.size, 31, 1, np.random.default_rng(37), s)
        X = G.astype(np.float32) - 2.0 * f[:, None]
        X[G == 9] = 0.0
        U1 = X @ (V * (1.0 / S))
        U1[s] = U
        block, normal = utils._alsBlock, utils._alsNormal

        def oldBlock(X, b, e):
            if not isinstance(X, tuple):
                return block(X, b, e)
            u, _, f = X
            out = np.empty((e - b, u.shape[1] + 1), dtype=np.float64)
            out[:, :-1] = u[b:e].astype(np.float64) * (0.5 * S.astype(np.float64))
            out[:, -1] = f[b:e]
            return out

        for qr in (False, True):
            for stream in (False, True):

                def fit():
                    rng = np.random.default_rng(41)
                    if stream:
                        return utils.factorSubStream(packed, U, S, V, f, s, 31, 5, 1e-5, rng)
                    return utils.factorSub(U, U1, S, V, f, s, 5, 1e-5, rng)

                with (
                    self.subTest(qr=qr, streamed=stream),
                    patch.object(
                        utils, "_alsNormal", side_effect=(lambda *_: None) if qr else normal
                    ),
                ):
                    with patch.object(utils, "_alsBlock", side_effect=oldBlock):
                        p0, q0 = fit()
                    p1, q1 = fit()
                    np.testing.assert_allclose(p1, p0, atol=4 * np.finfo(np.float32).eps, rtol=0)
                    np.testing.assert_allclose(q1, q0, atol=4 * np.finfo(np.float32).eps, rtol=0)

    def test_supervised_initialization_accepts_read_only_genotypes(self):
        geno = packGenotypes(G[:17, :13])
        geno["data"].flags.writeable = False
        p = np.random.default_rng(43).uniform(0.1, 0.9, (17, K))
        y = np.tile(np.arange(1, K + 1, dtype=np.uint8), 5)[:13]
        kernels.initP(geno, p, y)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all((p >= 1e-05) & (p <= 1.0 - 1e-05)))

    def test_projected_als_preserves_parameter_domains(self):
        rng = np.random.default_rng(37)
        rank = K - 1
        u = rng.normal(size=(M, rank)).astype(np.float32)
        s = np.linspace(2.0, 1.0, rank, dtype=np.float32)
        v = rng.normal(size=(N, rank)).astype(np.float32)
        f = rng.uniform(0.1, 0.9, M).astype(np.float32)
        p, q = utils.factorALS(u, s, v, f, 5, 1e-4, rng)
        assertValid(p, q)

    def test_augmented_als_matches_direct_algebra(self):
        rng = np.random.default_rng(41)
        rank = K - 1
        z = rng.normal(size=(M, rank)).astype(np.float32)
        v = rng.normal(size=(N, rank)).astype(np.float32)
        f = rng.uniform(0.1, 0.9, M).astype(np.float32)
        q = rng.dirichlet(np.ones(K), N).astype(np.float32)
        x = np.empty((M, K), dtype=np.float32)
        x[:, :-1] = 0.5 * z
        x[:, -1] = f
        w = np.empty((N, K), dtype=np.float32)
        w[:, :-1] = v
        w[:, -1] = 1.0

        q64, z64, v64, f64 = (a.astype(np.float64) for a in (q, z, v, f))
        QQ = q64.T @ q64
        Qi = q64 @ np.linalg.pinv(QQ)
        p_ref = 0.5 * (z64 @ (v64.T @ Qi)) + np.outer(f64, np.sum(Qi, axis=0))
        p_ref = p_ref.astype(np.float32)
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
                PP = p64.T @ p64
                Pi = p64 @ np.linalg.pinv(PP)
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

    def test_als_q_matches_double_precision_reference_with_collinear_components(self):
        rng = np.random.default_rng(8429)
        P = rng.uniform(0.1, 0.9, (137, 3)).astype(np.float32)
        P[:, 2] = P[:, 0]
        X = rng.normal(size=(137, 3)).astype(np.float32)
        W = rng.normal(size=(19, 3)).astype(np.float32)
        ref = (
            W.astype(np.float64)
            @ np.linalg.lstsq(P.astype(np.float64), X.astype(np.float64), rcond=defaults.ALS_RCOND)[
                0
            ].T
        )
        np.clip(ref, 1e-5, 1.0 - 1e-5, out=ref)
        ref /= ref.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(utils._alsStep(P, W, X, svd.projectQ), ref, atol=2e-7, rtol=2e-7)


if __name__ == "__main__":
    unittest.main()
