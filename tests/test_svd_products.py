"""Check bounded packed initialization products against dense algebra."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import packGenotypes, svdProduct

from fastmixture2 import defaults, kernels, plink, svd, utils


### Cover decoding, both BLAS precisions and worker reductions
class SvdProductsTest(unittest.TestCase):
    def test_products_match_dense_algebra_at_byte_and_tile_tails(self):
        rng = np.random.default_rng(8751)
        for n in (1_023, 1_024, 1_025, 2_051):
            m, k = 259, 7
            b = np.arange(m * ((n + 3) // 4), dtype=np.uint32).astype(np.uint8)
            b = b.reshape(m, -1)
            b.setflags(write=False)
            g = kernels.packedGenotypes(b, n)
            f = np.linspace(0, 1, m, dtype=np.float32)
            f[:4] = [0.0, -0.0, 1e-30, 1.0]
            idx = np.arange(m - 1, -1, -2, dtype=np.uint32)
            for dtype in (np.float32, np.float64):
                for indexed in (False, True):
                    s = idx if indexed else None
                    size = len(idx) if indexed else m
                    x = np.empty((size, n), np.float32)
                    utils._centeredChunk(g, x, f, 0, s)
                    x = x.astype(float)
                    a0 = rng.normal(size=(size, k)).astype(dtype)
                    q = rng.normal(size=(n, k)).astype(dtype)
                    h = np.empty_like(q)
                    work = svd.packedWorkspace(
                        size, n, k, dtype == np.float64, 1 << 30, 64 << 20, True
                    )
                    self.assertIsNotNone(work)
                    parts = plink.packedFiles((b[:63], b[63:128], b[128:]))
                    for partitioned in (False, True):
                        data = {**g, "data": parts} if partitioned else g
                        for stage in (0, 1, 2):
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

    def checkProduct(self, out, a, b, dtype):
        ref = a.astype(np.longdouble) @ b.astype(np.longdouble)
        if dtype == np.float64:
            np.testing.assert_allclose(out, ref, atol=2e-11, rtol=2e-13)
        else:
            # Bound dot-product rounding and the additional worker reduction
            unit = np.finfo(dtype).eps / 2
            steps = 2 * a.shape[1] + 32
            error = steps * unit / (1 - steps * unit)
            bound = error * (np.abs(a) @ np.abs(b.astype(float)))
            self.assertTrue(np.all(np.abs(out - ref) <= bound + 1e-7))

    def test_workspace_honors_the_budget_and_preserves_small_dense_paths(self):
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
        np.testing.assert_allclose(p, ref, atol=3e-13, rtol=3e-13)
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
