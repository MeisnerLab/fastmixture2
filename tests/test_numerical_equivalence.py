"""Numerical equivalence of CPU and CUDA kernels."""

__author__ = "Jonas Meisner"

import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
from helpers import loadCupy, makeFixture, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels, shared, sqp, utils


### Check native arithmetic and bounded initialization
class CpuEquivalenceTest(unittest.TestCase):
    def test_likelihood_statistics_match_dense_derivatives(self):
        rng = np.random.default_rng(701)
        m, n = 19, 23
        x = rng.uniform(0.01, 1.0, (m, n, 3)).astype(np.float32)
        x /= x.sum(axis=2, keepdims=True)
        x[::5, ::3] = np.float32(1 / 3)
        l0, l1, l2 = np.moveaxis(x.astype(float), 2, 0)
        a = l0 - 2 * l1 + l2
        flat = (l0 == l1) & (l0 == l2)
        for k in range(2, 18):
            p = rng.uniform(0.1, 0.9, (m, k))
            q = rng.dirichlet(np.ones(k), n)
            h = p @ q.T
            u = 1 - h
            den = l0 * u * u + 2 * l1 * h * u + l2 * h * h
            s = (2 * (l1 - l0) + 2 * a * h) / den
            w = s * s - 2 * a / den
            s[flat] = w[flat] = 0.0
            hp, gp, po = np.empty((m, k, k)), np.empty_like(p), np.empty_like(p)
            hq, gq, qo = np.empty((n, k, k)), np.empty_like(q), np.empty_like(q)
            with self.subTest(K=k):
                sqp.updateLikelihoodP(x, q, p, po, hp, gp, 0.02)
                np.testing.assert_allclose(gp, s @ q, atol=2e-13, rtol=2e-13)
                np.testing.assert_allclose(
                    hp, np.einsum("mn,nk,nl->mkl", w, q, q), atol=2e-13, rtol=2e-13
                )
                for fn in (sqp.updateLikelihoodQ, sqp.updateLikelihoodQStream):
                    fn(x, q, qo, p, hq, gq, functions.simplexBasis(k), 0.02)
                    np.testing.assert_allclose(gq, s.T @ p, atol=2e-13, rtol=2e-13)
                    np.testing.assert_allclose(
                        hq, np.einsum("mn,mk,ml->nkl", w, p, p), atol=2e-13, rtol=2e-13
                    )

    def test_likelihood_scores_match_extended_precision_across_tiles(self):
        rng = np.random.default_rng(703)
        for k in (3, 16, 17):
            for n in (1, 31, 64, 511, 512, 513, 1_027):
                m = 17
                p = rng.uniform(1e-5, 1 - 1e-5, (m, k))
                p[0], p[1] = 1e-5, 1 - 1e-5
                q = np.eye(k)[np.arange(n) % k]
                x = rng.uniform(0.01, 1.0, (m, n, 3)).astype(np.float32)
                x /= x.sum(axis=2, keepdims=True)
                x[::5, ::3] = np.float32(1 / 3)
                x[0, ::2], x[1, ::2] = (0, 0, 1), (1, 0, 0)
                g = kernels.likelihoodData(x)
                h = p.astype(np.longdouble) @ q.astype(np.longdouble).T
                h = np.clip(h, 1e-5, 1 - 1e-5)
                l0, l1, l2 = np.moveaxis(x.astype(np.longdouble), 2, 0)
                den = l0 * (1 - h) ** 2 + 2 * l1 * h * (1 - h) + l2 * h ** 2
                flat = (l0 == l1) & (l0 == l2)
                den[flat] = l0[flat]
                for fold in (False, True):
                    mask = np.zeros((m, n), dtype=np.uint8)
                    if fold:
                        shared.maskFold(mask, 1, 4, 71)
                    ref = float(np.log(den[mask != 9]).sum())
                    data = kernels.foldView(g, 1, 4, 71) if fold else g
                    with self.subTest(K=k, N=n, fold=fold):
                        obs = kernels.loglike(data, p, q)
                        self.assertLessEqual(abs(obs - ref), 64 * np.finfo(float).eps * abs(ref))

    def test_cached_als_matches_tiled_promotion(self):
        rng = np.random.default_rng(712)
        x = rng.normal(size=(8_203, 5)).astype(np.float32)
        w = rng.normal(size=(71, 5)).astype(np.float32)
        out = []
        for cap in (0, defaults.ALS_CACHE_BYTES):
            with patch.object(defaults, "ALS_CACHE_BYTES", cap):
                out.append(utils._factorALS(x, w, 12, 0.0, np.random.default_rng(41)))
        for a, b in zip(*out, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_full_svd_matches_identity_marker_selection(self):
        rng = np.random.default_rng(721)
        g = rng.integers(0, 3, (137, 53), dtype=np.uint8)
        g[::13, ::7] = 9
        for data in (g, packGenotypes(g)):
            f = np.empty(g.shape[0], dtype=np.float32)
            kernels.estimateFreq(data, f)
            out = [
                utils.randomSVD(data, f, 3, 137, 31, 2, np.random.default_rng(51), s)
                for s in (None, np.arange(137, dtype=np.uint32))
            ]
            for a, b in zip(*out, strict=True):
                np.testing.assert_array_equal(a, b)


### Compare CUDA proposals and scores with independent CPU calculations
class CudaEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp = loadCupy()

    def test_async_tile_schedule_is_bounded_and_preserves_partial_rows(self):
        cp = self.cp
        d = {
            "cp": cp,
            "np": np,
            "M": 1_000_000,
            "chunk": 3,
            "G_host": np.broadcast_to(np.arange(3, dtype=np.uint8), (1_000_000, 3)),
            "B": tuple(cp.empty((3, 3), dtype=cp.uint8) for _ in range(2)),
            "B_host": tuple(np.empty((3, 3), dtype=np.uint8) for _ in range(2)),
            "copy_stream": cp.cuda.Stream(non_blocking=True),
            "copy_done": (cp.cuda.Event(), cp.cuda.Event()),
            "compute_done": (cp.cuda.Event(), cp.cuda.Event()),
            "tile_copied": [False, False],
            "tile_used": [False, False],
        }

        # A virtual panel tests scheduler memory with only three backing bytes.
        tracemalloc.start()
        tiles = gpu._asyncDeviceTiles(d)
        try:
            b, e, m, x = next(tiles)
            peak = tracemalloc.get_traced_memory()[1]
            self.assertEqual((b, e, m), (0, 3, 3))
            self.assertLess(peak, 4 << 20)
            np.testing.assert_array_equal(x.get(), d["G_host"][:3])
        finally:
            tiles.close()
            tracemalloc.stop()
        d["M"] = 11
        d["G_host"] = np.arange(33, dtype=np.uint8).reshape(11, 3)
        for start in (0, 3):
            rows = [x.get() for _, _, _, x in gpu._asyncDeviceTiles(d, start)]
            np.testing.assert_array_equal(np.concatenate(rows), d["G_host"][start:])

    def test_em_rescue_matches_native_maps_and_transfers_only_needed_proposals(self):
        cp = self.cp
        _, n, k, g, p, q, _ = makeFixture()
        g[::13, ::7] = 9
        g = packGenotypes(g)
        for fixed in (False, True):
            for supervised in (False, True) if not fixed else (False,):
                y = np.arange(n, dtype=np.uint8) % (k + 1) if supervised else None
                d = gpu._residentBackend(cp, np, g, p, q, fixed=fixed)
                gpu._prepareOptimizer(d, y, fixed)
                p1, p2, q1, q2 = (d[key] for key in ("p1", "p2", "q1", "q2"))
                for i in range(3):
                    a, b = p.copy(), np.roll(q, i, axis=1).copy()
                    if not fixed:
                        a *= 1 - i / 10
                    d["P"].set(a)
                    d["Q"].set(b)
                    x, z, t = np.empty_like(b), np.empty_like(b), np.zeros_like(b)
                    if fixed:
                        functions.qQuasi(g, a, b, t, x, z)
                    else:
                        c, e = np.empty_like(a), np.empty_like(a)
                        functions.quasi(g, a, b, t, c, e, x, z, y)
                        p2.fill(-1)
                    q2.fill(-1)

                    # Accept acceleration without overwriting the second device proposal.
                    with patch.object(cp, "asnumpy", wraps=cp.asnumpy) as copy:
                        gpu._cpuEmProposal(
                            d, g, p, d["P"], d["Q"], p1, p2, q1, q2, -1e100, y, fixed
                        )
                    self.assertEqual(copy.call_count, 1 if fixed else 2)

                    # Parallel QN reductions can differ in the last few bits.
                    np.testing.assert_allclose(q1.get(), b, atol=2e-14, rtol=0)
                    np.testing.assert_array_equal(q2.get(), -1)
                    if not fixed:
                        np.testing.assert_allclose(p1.get(), a, atol=2e-14, rtol=0)
                        np.testing.assert_array_equal(p2.get(), -1)

                    # Reject acceleration to exercise transfer of the second EM map.
                    gpu._cpuEmProposal(d, g, p, d["P"], d["Q"], p1, p2, q1, q2, 0.0, y, fixed)
                    np.testing.assert_allclose(q1.get(), b, atol=2e-14, rtol=0)
                    np.testing.assert_allclose(q2.get(), z, atol=2e-14, rtol=0)
                    if fixed:
                        np.testing.assert_array_equal(d["P"].get(), p)
                    else:
                        np.testing.assert_allclose(p1.get(), a, atol=2e-14, rtol=0)
                        np.testing.assert_allclose(p2.get(), e, atol=2e-14, rtol=0)

    def test_called_likelihood_at_parameter_bounds(self):
        cp = self.cp
        rng = np.random.default_rng(735)
        for k in (3, 5, 7, 16):
            m, n = 79, 67
            p = rng.uniform(1e-5, 1 - 1e-5, (m, k))
            p[::3] = 1e-5
            p[1::3] = 1 - 1e-5

            # Isolate log accuracy from dot-product rounding near P = 1.
            q = np.eye(k)[np.arange(n) % k]
            g = rng.integers(0, 3, (m, n), dtype=np.uint8)
            g[::13, ::7] = 9
            packed = packGenotypes(g)
            h = p.astype(np.longdouble) @ q.astype(np.longdouble).T
            mask = g != 9
            d = g[mask].astype(np.longdouble)
            ref = float(np.sum(d * np.log(h[mask]) + (2 - d) * np.log1p(-h[mask])))
            tol = 64 * np.finfo(float).eps * abs(ref)
            for stream in (False, True):
                with self.subTest(K=k, streamed=stream):
                    if stream:
                        b = gpu._streamedBackend(
                            cp,
                            np,
                            packed,
                            p,
                            q,
                            max_bytes=packed["data"].shape[1] * 11,
                            exact=True,
                            prefetch=False,
                        )
                    else:
                        b = gpu._residentBackend(cp, np, packed, p, q)
                    obs = b["likelihood"](b, b["P"], b["Q"])
                    self.assertLessEqual(abs(obs - ref), tol)

    def test_device_qn_matches_native_interior_maps(self):
        cp = self.cp
        rng = np.random.default_rng(741)
        for k in (3, 7):
            p = rng.uniform(0.1, 0.9, (20_003, k))
            p1, p2 = p + 0.01, p + 0.019
            q = rng.dirichlet(np.ones(k), 73)
            q1 = 0.98 * q + 0.02 / k
            q2 = 0.97 * q + 0.03 / k
            q[:k] = q1[:k] = q2[:k] = np.eye(k)
            for flat in (False, True):
                a, b = (p, p) if flat else (p1, p2)
                x, y = (q, q) if flat else (q1, q2)
                pr, qr = p.copy(), q.copy()
                kernels.jumpP(pr, a, b)
                kernels.jumpQ(qr, x, y)
                pd, qd, ad, bd, xd, yd = map(cp.asarray, (p, q, a, b, x, y))
                po, qo = cp.empty_like(pd), cp.empty_like(qd)
                gpu._qnPair(cp, po, pd, ad, bd, qo, qd, xd, yd)
                np.testing.assert_allclose(po.get(), pr, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(qo.get(), qr, atol=1e-12, rtol=1e-12)
                gpu._qnQ(cp, qo, qd, xd, yd)
                np.testing.assert_allclose(qo.get(), qr, atol=1e-12, rtol=1e-12)
                expected = np.clip(np.eye(k), 1e-5, 1.0 - 1e-5)
                expected /= expected.sum(axis=1, keepdims=True)
                np.testing.assert_allclose(qo.get()[:k], expected, atol=1e-15, rtol=0.0)

    def test_fused_zal_secants_and_reduced_gram_match_cpu(self):
        cp = self.cp
        rng = np.random.default_rng(749)
        for fixed in (False, True):
            p = rng.uniform(0.1, 0.9, (0 if fixed else 4_103, 5))
            q = rng.dirichlet(np.ones(5), 71)
            pd, qd = cp.asarray(p), cp.asarray(q)
            z = functions.zalState(pd, qd, lib=cp)
            for i in range(5):
                a, b = p + rng.normal(0, 0.01, p.shape), p + rng.normal(0, 0.02, p.shape)
                x, y = q + rng.normal(0, 0.01, q.shape), q + rng.normal(0, 0.02, q.shape)
                ad, bd, xd, yd = map(cp.asarray, (a, b, x, y))
                j = z["i"]
                gpu._zalExtrapolate(cp, pd, qd, ad, bd, xd, yd, z)
                for key, ref in (("up", a - p), ("vp", b - a), ("uq", x - q), ("vq", y - x)):
                    np.testing.assert_array_equal(z[key][j].get(), ref.astype(np.float32))
                n = min(i + 1, 3)
                u = [z[key][:n].reshape(n, -1) for key in ("up", "vp", "uq", "vq")]
                ar, br = functions._zalProducts(*(v.get() for v in u), j)
                ao, bo = gpu._zalProducts(cp, *u, j)
                np.testing.assert_allclose(ao, ar, atol=1e-11, rtol=1e-12)
                np.testing.assert_allclose(bo, br, atol=1e-11, rtol=1e-12)

    def test_full_device_svd_matches_identity_marker_selection(self):
        cp = self.cp
        rng = np.random.default_rng(753)
        g = rng.integers(0, 3, (137, 53), dtype=np.uint8)
        packed = packGenotypes(g)
        f = np.empty(137, dtype=np.float32)
        kernels.estimateFreq(packed, f)
        tiles = gpu._svdTiles(cp, np, packed, f, 4, 16 << 20)
        out = [
            gpu._randomSVD(cp, np, tiles, s, 3, 2, np.random.default_rng(51))
            for s in (None, np.arange(137, dtype=np.uint32))
        ]
        for a, b in zip(*out, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_full_svd_projection_uses_bounded_device_tiles(self):
        cp = self.cp
        rng = np.random.default_rng(754)
        g = rng.integers(0, 3, (137, 53), dtype=np.uint8)
        packed = packGenotypes(g)
        f = np.empty(137, dtype=np.float32)
        kernels.estimateFreq(packed, f)
        tiles = gpu._svdTiles(cp, np, packed, f, 4, 6 << 10)
        self.assertLess(tiles["chunk"], 137)
        S = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        V = rng.standard_normal((53, 3), dtype=np.float32)
        A = cp.asarray(np.ascontiguousarray(V * (1.0 / S)))
        ref = np.concatenate([cp.matmul(X, A).get() for _, _, X in gpu._svdRows(tiles)])
        empty = cp.empty

        def bounded(shape, *args, **kwargs):
            self.assertNotEqual(tuple(shape), (137, 3))
            return empty(shape, *args, **kwargs)

        with patch.object(cp, "empty", side_effect=bounded):
            out = gpu._projectSVD(cp, np, tiles, S, V)
        np.testing.assert_array_equal(out, ref)


if __name__ == "__main__":
    unittest.main()
