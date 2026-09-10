"""Regression tests for initialization."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import assertValid, makeFixture, packGenotypes

from fastmixture2 import defaults, kernels, shared, utils

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check initialization
class InitializationTest(unittest.TestCase):
    def test_small_panel_svd_width_and_initialization(self):
        rng = np.random.default_rng(1)
        geno = rng.integers(0, 3, (8, 5), dtype=np.uint8)
        self.assertEqual(defaults.svdWidth(8, 5, 2), 4)
        p, q = utils.initializeUnsupervised(geno, 3, rng)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all(np.isfinite(q)))
        assertValid(p, q)

        # A zero oversampling direction must use the stable direct-SVD fallback
        rng = np.random.default_rng(4604)
        geno = rng.integers(0, 3, (4, 6), dtype=np.uint8)
        p, q = utils.initializeUnsupervised(geno, 4, rng, strict=False)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all(np.isfinite(q)))
        assertValid(p, q)

    def test_strict_initialization_rejects_empty_markers(self):
        geno = G.copy()
        geno[0] = 9
        packed = packGenotypes(geno)
        for data in (geno, packed):
            with self.assertRaises(ValueError):
                utils.initializeUnsupervised(data, K, np.random.default_rng(31))
        with patch.object(defaults, "ALS_MAX_ITERATIONS", 5):
            p, q = utils.initializeUnsupervised(
                packed,
                K,
                np.random.default_rng(31),
                strict=False,
                marker_count=80,
                power_iterations=1,
            )
        assertValid(p, q)

    def test_initialization_markers_are_stratified_and_unique(self):
        marker_count = 101
        subset = 23
        selected = utils.initializationMarkers(marker_count, subset)
        lower = np.arange(subset) * marker_count // subset
        upper = (np.arange(subset) + 1) * marker_count // subset
        self.assertEqual(selected.shape, (subset,))
        self.assertEqual(np.unique(selected).shape, (subset,))
        self.assertTrue(np.all(selected >= lower))
        self.assertTrue(np.all(selected < upper))
        expected = ((2 * np.arange(subset) + 1) * marker_count) // (2 * subset)
        np.testing.assert_array_equal(selected, expected)
        np.testing.assert_array_equal(
            utils.initializationMarkers(subset, subset), np.arange(subset)
        )

    def test_subsampled_initialization_returns_genome_wide_parameters(self):
        with patch.object(defaults, "ALS_MAX_ITERATIONS", 5):
            p, q = utils.initializeUnsupervised(
                packGenotypes(G), K, np.random.default_rng(31), marker_count=80, power_iterations=1
            )
        self.assertEqual(p.shape, (M, K))
        self.assertEqual(q.shape, (N, K))
        assertValid(p, q)

    def test_streamed_subsample_projection_matches_materialized_als(self):
        f = np.empty(M, dtype=np.float32)
        shared.estimateFreq(G, f)
        s = utils.initializationMarkers(M, 80)
        U, S, V = utils.randomSVD(G, f, K - 1, s.size, 31, 1, np.random.default_rng(37), s)
        U1 = utils.projectSVD(G, S, V, f, 31)
        U1[s] = U
        p0, q0 = utils.factorSub(U, U1, S, V, f, s, 5, 1e-5, np.random.default_rng(41))
        p1, q1 = utils.factorSubStream(G, U, S, V, f, s, 31, 5, 1e-5, np.random.default_rng(41))
        # Tiled BLAS products can round differently at float32 precision.
        np.testing.assert_allclose(p1, p0, atol=2 * np.finfo(np.float32).eps, rtol=0.0)
        np.testing.assert_allclose(q1, q0, atol=3e-6, rtol=0.0)

    def test_supervised_initialization_accepts_read_only_genotypes(self):
        geno = G[:17, :13].copy()
        geno.flags.writeable = False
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
        covariance_q = q64.T @ q64
        inverse_q = q64 @ np.linalg.pinv(covariance_q)
        expected_p = 0.5 * (z64 @ (v64.T @ inverse_q)) + np.outer(f64, np.sum(inverse_q, axis=0))
        expected_p = expected_p.astype(np.float32)
        utils.svd.projectP(expected_p)
        actual_p = utils._alsP(q, x, w)
        np.testing.assert_allclose(actual_p, expected_p, atol=2e-7, rtol=2e-7)

        actual_q = utils._alsQ(expected_p, x, w)
        fused_p, fused_q = utils._fullALS(q, z, np.ones(rank, dtype=np.float32), w, f)
        np.testing.assert_allclose(fused_p, expected_p, atol=2e-7, rtol=2e-7)

        # Use the same P for each Q reference and evaluate it in float64.
        # Double-precision contractions keep this ill-conditioned fixture accurate.
        for name, p, result_q in (("augmented", expected_p, actual_q), ("fused", fused_p, fused_q)):
            with self.subTest(update=name):
                reference_p = p.astype(np.float64)
                covariance_p = reference_p.T @ reference_p
                inverse_p = reference_p @ np.linalg.pinv(covariance_p)
                expected_q = 0.5 * (v @ (z.T @ inverse_p)) + f @ inverse_p
                np.clip(expected_q, 1e-5, 1.0 - 1e-5, out=expected_q)
                expected_q /= np.sum(expected_q, axis=1, keepdims=True)
                np.testing.assert_allclose(result_q, expected_q, atol=2e-7, rtol=2e-7)


if __name__ == "__main__":
    unittest.main()
