"""Numerical equivalence of CPU and CUDA kernels."""

__author__ = "Jonas Meisner"

import tracemalloc
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
from helpers import assertSvd, cpuSqp, cudaSession, foldMask, makeFixture, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels, shared, sqp, svd, utils


### Check a repeated SVD cutoff without choosing one of its valid bases
def checkSpectrum(test, fit):
    for dtype in (np.float32, np.float64):
        a = 0.5 * np.array(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=dtype
        )
        s = np.array([8, 4, 4, 2], dtype=dtype)
        c = (a * s) @ a.T
        ref = c.astype(float)
        for k in (2, 3, None):
            with test.subTest(dtype=dtype, rank=k):
                n = len(s) if k is None else k
                u, d, v = (x.astype(float) for x in fit(c, k))
                np.testing.assert_allclose(d, s[:n], atol=2e-6, rtol=2e-6)
                np.testing.assert_allclose(u.T @ u, np.eye(n), atol=2e-6, rtol=2e-6)
                np.testing.assert_allclose(v.T @ v, np.eye(n), atol=2e-6, rtol=2e-6)
                np.testing.assert_allclose((ref @ v) / d, u, atol=2e-6, rtol=2e-6)
                np.testing.assert_allclose((ref.T @ u) / d, v, atol=2e-6, rtol=2e-6)
                error = ref - (u * d) @ v.T
                expected = np.linalg.norm(s[n:].astype(float)) / np.sqrt(c.size)
                np.testing.assert_allclose(
                    np.linalg.norm(error) / np.sqrt(c.size), expected, atol=2e-6, rtol=2e-6
                )


### Check native arithmetic and bounded initialization
class CpuEquivalenceTest(unittest.TestCase):
    def test_repeated_svd_cutoff_preserves_spectrum_and_optimal_residual(self):
        checkSpectrum(self, utils.eigSVD)

    def test_called_and_weighted_scores_match_extended_precision_across_tiles(self):
        rng = np.random.default_rng(711)
        for k in (3, 17):
            for n in (1, 63, 64, 65, 513, 65_537):
                m = 7
                p = rng.uniform(1e-5, 1 - 1e-5, (m, k))
                p[0], p[1] = 1e-5, 1 - 1e-5
                q = rng.dirichlet(np.ones(k), n)
                g = rng.integers(0, 3, (m, n), dtype=np.uint8)
                h = p.astype(np.longdouble) @ q.astype(np.longdouble).T
                for missing in (False, True):
                    if missing:
                        g[::3, ::7] = 9
                    obs = g != 9
                    d = g[obs]
                    terms = np.zeros_like(h)
                    terms[obs] = d * np.log(h[obs]) + (2 - d) * np.log1p(-h[obs])
                    ref = terms.sum()
                    unit = np.finfo(float).eps / 2
                    dot = 2 * k * unit / (1 - 2 * k * unit)
                    dh = dot * h[obs]
                    err = np.sum(
                        -d * np.log1p(-dh / h[obs]) - (2 - d) * np.log1p(-dh / (1 - h[obs]))
                    )
                    steps = (2 * n + m) * unit
                    acc = steps / (1 - steps)
                    tol = 1e-8 + (1e-12 + acc) * abs(ref) + (1 + acc) * err
                    like = kernels.loglikeMissing if missing else kernels.loglike
                    with self.subTest(K=k, N=n, missing=missing):
                        self.assertLessEqual(abs(like(packGenotypes(g), p, q) - ref), tol)
                        np.testing.assert_allclose(
                            like(packGenotypes(g[2:]), p[2:], q),
                            terms[2:].sum(),
                            atol=1e-8,
                            rtol=1e-12,
                        )

        rng = np.random.default_rng(709)
        for k in (3, 17):
            for n in (31, 65, 513, 1_027):
                m = 19
                p = rng.uniform(1e-5, 1 - 1e-5, (m, k))
                p[0], p[1] = 1e-5, 1 - 1e-5
                q = rng.dirichlet(np.ones(k), n)
                g = rng.integers(0, 3, (m, n), dtype=np.uint8)
                g[::3, ::7] = 9
                u = np.arange(0, m, 2, dtype=np.uint32)
                w = rng.integers(1, 5, u.size, dtype=np.uint32)
                h = np.clip(p.astype(np.longdouble) @ q.astype(np.longdouble).T, 1e-5, 1 - 1e-5)
                for fold in (False, True):
                    mask = foldMask(g.shape, 1, 5, 42) if fold else np.zeros(g.shape, dtype=bool)
                    obs = (g != 9) & ~mask
                    d = np.where(obs, g, 0)
                    ll = np.where(obs, d * np.log(h) + (2 - d) * np.log(1 - h), 0)
                    ref = np.sum(ll[u] * w[:, None], dtype=np.longdouble)
                    data = packGenotypes(g)
                    if fold:
                        data = kernels.foldView(data, 1, 5, 42)
                    with self.subTest(weighted=True, K=k, N=n, fold=fold):
                        got = kernels.loglikeWeighted(data, p, q, u, w)
                        np.testing.assert_allclose(got, ref, atol=1e-8, rtol=1e-12)

    def test_grouped_called_scores_preserve_tiny_products(self):
        for n in (64, 513, 65_537):
            q = np.ones((n, 1))
            for h in (1e-160, 1e-12, 1e-5, 1 - 1e-5, 1 - 1e-12):
                p = np.array([[h]])
                for call in (0, 2):
                    g = np.full((1, n), call, dtype=np.uint8)
                    for missing in (False, True):
                        if missing:
                            g[:, ::7] = 9
                        d = g[g != 9]
                        ref = np.sum(
                            d * np.log(np.longdouble(h)) + (2 - d) * np.log1p(-np.longdouble(h)),
                            dtype=np.longdouble,
                        )
                        like = kernels.loglikeMissing if missing else kernels.loglike
                        with self.subTest(N=n, h=h, call=call, missing=missing):
                            np.testing.assert_allclose(
                                like(packGenotypes(g), p, q),
                                ref,
                                atol=1e-14 if h > 0.5 and call == 2 else 1e-8,
                                rtol=1e-12,
                            )

    def test_grouped_called_scores_cover_bytes_fold_masks_and_block_tails(self):
        recode = np.array([2, 9, 1, 0], dtype=np.uint8)
        for n in (63, 64, 65, 16_383, 16_384, 16_385):
            width = (n + 3) // 4
            raw = np.full(7 * width + 2, 0x55, dtype=np.uint8)
            b = raw[1:-1].reshape(7, width)
            b[:] = np.arange(b.size, dtype=np.uint32).reshape(b.shape) % 256
            b.flags.writeable = False
            g = recode[(b[:, np.arange(n) >> 2] >> (2 * (np.arange(n) & 3))) & 3]
            p = np.array([[1e-5], [1 - 1e-5], [1e-160], [0.75], [0.5], [0.01], [0.99]])
            q = np.ones((n, 1))
            data = kernels.packedGenotypes(b, n)
            for fold in (False, True):
                mask = foldMask(g.shape, 1, 5, 73) if fold else np.zeros(g.shape, dtype=bool)
                obs = (g != 9) & ~mask
                h = np.broadcast_to(p.astype(np.longdouble), g.shape)
                ref = np.sum(
                    g[obs] * np.log(h[obs]) + (2 - g[obs]) * np.log1p(-h[obs]), dtype=np.longdouble
                )
                view = kernels.foldView(data, 1, 5, 73) if fold else data
                with self.subTest(N=n, fold=fold):
                    np.testing.assert_allclose(
                        kernels.loglikeMissing(view, p, q), ref, atol=1e-8, rtol=1e-12
                    )
                    np.testing.assert_array_equal(raw[[0, -1]], 0x55)

    def test_sqp_p_step_matches_dense_quadratic_solution(self):
        rng = np.random.default_rng(699)
        for k in (2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128):
            q = np.vstack((np.eye(k), rng.dirichlet(np.ones(k), k + 3)))
            p = rng.uniform(0.43, 0.47, (5, k))
            g = np.ones((5, q.shape[0]), dtype=np.uint8)
            p[-2], p[-1] = 0.3, 0.7
            g[-2], g[-1] = 0, 2
            h = p @ q.T
            s = g / h - (2 - g) / (1 - h)
            w = g / h**2 + (2 - g) / (1 - h) ** 2
            ref = np.empty_like(p)
            for j in range(p.shape[0]):
                ref[j] = p[j] + np.linalg.solve(q.T @ (w[j, :, None] * q), s[j] @ q)
            np.clip(ref, 1e-5, 1 - 1e-5, out=ref)
            with self.subTest(K=k):
                data = packGenotypes(g)
                out = np.empty_like(p)
                hp, gp = np.empty((5, k, k)), np.empty_like(p)
                cpuSqp(data["data"], p, q, out, hp, gp, q_side=False, samples=q.shape[0])
                np.testing.assert_allclose(out, ref, atol=5e-12, rtol=5e-12)

    def test_sqp_statistics_match_dense_derivatives_for_both_inputs(self):
        rng = np.random.default_rng(700)
        m, n = 19, 23
        g = rng.integers(0, 3, (m, n), dtype=np.uint8)
        g[::5, ::3] = 9
        data = packGenotypes(g)["data"]
        for k in range(2, 18):
            p = rng.uniform(0.1, 0.9, (m, k))
            q = rng.dirichlet(np.ones(k), n)
            h = p @ q.T
            for f in (-1, 1):
                obs = (g != 9) & ~foldMask(g.shape, f, 4, 73)
                d = np.where(obs, g, 0)
                s = np.where(obs, d / h - (2 - d) / (1 - h), 0)
                w = np.where(obs, d / h**2 + (2 - d) / (1 - h) ** 2, 0)
                state = functions.sqpState(p, q, m, n)
                pool, work = state["blas"]
                hp, gp = state["hp"][:14], state["gp"][:14]
                hq, gq = state["hq"][:13], state["gq"][:13]
                po, qo = np.empty_like(p[3:17]), np.empty_like(q[2:15])
                with self.subTest(gl=False, K=k, fold=f), pool.limit(limits=1, user_api="blas"):
                    sqp.updateBlas(
                        data,
                        None,
                        p,
                        q[2:15],
                        qo,
                        hq,
                        gq,
                        state["B"],
                        work,
                        True,
                        False,
                        n,
                        n0=2,
                        fold=f,
                        folds=4,
                        seed=73,
                    )
                    np.testing.assert_allclose(gq, (s.T @ p)[2:15], atol=2e-11, rtol=2e-12)
                    np.testing.assert_allclose(
                        hq, np.einsum("mn,mk,ml->nkl", w, p, p)[2:15], atol=2e-11, rtol=2e-12
                    )
                    sqp.updateBlas(
                        data[3:17],
                        None,
                        p[3:17],
                        q,
                        po,
                        hp,
                        gp,
                        state["B"],
                        work,
                        False,
                        False,
                        n,
                        m0=3,
                        fold=f,
                        folds=4,
                        seed=73,
                    )
                    np.testing.assert_allclose(gp, (s @ q)[3:17], atol=2e-11, rtol=2e-12)
                    np.testing.assert_allclose(
                        hp, np.einsum("mn,nk,nl->mkl", w, q, q)[3:17], atol=2e-11, rtol=2e-12
                    )

        rng = np.random.default_rng(701)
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
            with self.subTest(gl=True, K=k):
                cpuSqp(x, p, q, po, hp, gp, q_side=False, gl=True)
                np.testing.assert_allclose(gp, s @ q, atol=2e-11, rtol=2e-12)
                np.testing.assert_allclose(
                    hp, np.einsum("mn,nk,nl->mkl", w, q, q), atol=2e-11, rtol=2e-12
                )
                cpuSqp(x, p, q, qo, hq, gq, q_side=True, gl=True)
                np.testing.assert_allclose(gq, s.T @ p, atol=2e-11, rtol=2e-12)
                np.testing.assert_allclose(
                    hq, np.einsum("mn,mk,ml->nkl", w, p, p), atol=2e-11, rtol=2e-12
                )

    def test_likelihood_scores_match_extended_precision_and_tiny_terms(self):
        x0 = np.full((3, 513, 3), np.float32(1e-36))
        p0, q0 = np.full((3, 3), 0.5), np.full((513, 3), 1 / 3)
        ref0 = x0.shape[0] * x0.shape[1] * np.log(np.longdouble(x0[0, 0, 0]))
        np.testing.assert_allclose(
            shared.loglikeLikelihood(x0, p0, q0), ref0, atol=1e-8, rtol=1e-12
        )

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
                x[2::4, ::7] = (1e-38, 0, 1)
                g = kernels.likelihoodData(x)
                h = np.clip(p.astype(np.longdouble) @ q.astype(np.longdouble).T, 1e-5, 1 - 1e-5)
                l0, l1, l2 = np.moveaxis(x.astype(np.longdouble), 2, 0)
                den = l0 * (1 - h) ** 2 + 2 * l1 * h * (1 - h) + l2 * h**2
                flat = (l0 == l1) & (l0 == l2)
                den[flat] = l0[flat]
                for fold in (False, True):
                    mask = foldMask((m, n), 1, 4, 71) if fold else np.zeros((m, n), dtype=bool)
                    ref = float(np.log(den[~mask]).sum())
                    data = kernels.foldView(g, 1, 4, 71) if fold else g
                    with self.subTest(K=k, N=n, fold=fold):
                        obs = kernels.loglike(data, p, q)
                        self.assertLessEqual(abs(obs - ref), 512 * np.finfo(float).eps * abs(ref))
                        u = np.array([16, 0, 5, 5, 8], dtype=np.uint32)
                        w = np.array([0, 2, 7, 1, 3], dtype=np.uint32)
                        row = np.where(~mask, np.log(den), 0).sum(axis=1)
                        ref = float(row[u] @ w.astype(np.longdouble))
                        obs = kernels.loglikeWeighted(data, p, q, u, w)
                        self.assertLessEqual(abs(obs - ref), 512 * np.finfo(float).eps * abs(ref))

    def test_cached_als_matches_tiled_promotion(self):
        rng = np.random.default_rng(712)
        x = rng.normal(size=(8_203, 5)).astype(np.float32)
        w = rng.normal(size=(71, 5)).astype(np.float32)
        out = []
        for cap in (0, defaults.ALS_CACHE_BYTES):
            with patch.object(defaults, "ALS_CACHE_BYTES", cap):
                out.append(utils._factorALS(x, w, 12, 0.0, np.random.default_rng(41)))
        for a, b in zip(*out, strict=True):
            np.testing.assert_allclose(a, b, atol=4 * np.finfo(np.float32).eps, rtol=0)

    def test_fused_als_kernels_match_dense_float64_contractions(self):
        rng = np.random.default_rng(713)
        for m in (0, 517):
            for dtype in (np.float32, np.float64):
                x = rng.normal(size=(m, 9)).astype(dtype)
                a = rng.uniform(0.05, 0.95, (m, 7)).astype(dtype)
                aa, ab = svd.alsGram(a, x)
                np.testing.assert_allclose(
                    aa, a.astype(float).T @ a.astype(float), atol=1e-10, rtol=1e-12
                )
                np.testing.assert_allclose(
                    ab, a.astype(float).T @ x.astype(float), atol=1e-10, rtol=1e-12
                )
                c = np.ascontiguousarray(rng.normal(size=(7, 9)), dtype=np.float64)
                prev = rng.uniform(0.05, 0.95, (m, 7)).astype(np.float32)
                for q_side in (False, True):
                    for gram in (False, True):
                        out = np.empty((m, 7), dtype=np.float32)
                        ga, gb, rmse = svd.alsUpdate(x, c, out, prev, q_side, gram)
                        ref = (x.astype(float) @ c.T).astype(np.float32)
                        if q_side:
                            svd.projectQ(ref)
                        else:
                            svd.projectP(ref)
                        np.testing.assert_allclose(out, ref, atol=4e-6, rtol=0)
                        if m:
                            np.testing.assert_allclose(
                                rmse, svd.rmseQ(out, prev), atol=1e-6, rtol=1e-6
                            )
                        else:
                            self.assertEqual(rmse, 0.0)
                        if gram:
                            np.testing.assert_allclose(
                                ga, out.astype(float).T @ out.astype(float), atol=1e-10, rtol=1e-12
                            )
                            np.testing.assert_allclose(
                                gb, out.astype(float).T @ x.astype(float), atol=1e-10, rtol=1e-12
                            )
                        else:
                            self.assertIsNone(ga)
                            self.assertIsNone(gb)

    def test_finish_project_p_and_simd_gl_counts_and_fold_bounds(self):
        rng = np.random.default_rng(761)
        P = rng.normal(scale=0.8, size=(129, 7))
        f = rng.uniform(0.05, 0.95, 129).astype(np.float32)
        ref = np.clip(0.5 * P + f[:, None], 1e-5, 1.0 - 1e-5)
        got = P.copy()
        svd.finishProjectP(got, f)
        np.testing.assert_allclose(got, ref, atol=1e-15, rtol=0)
        svd.finishProjectP(np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.float32))
        svd.finishProjectP(np.empty((4, 0), dtype=np.float64), np.empty(4, dtype=np.float32))

        for n in (0, 1, 7, 15, 16, 17, 63, 64, 65, 131):
            gl = rng.uniform(0.05, 1.0, (9, n, 3)).astype(np.float32)
            if n > 0:
                gl[0, :, :] = 1.0 / 3.0
                gl[1, 0, :] = np.nan
                if n > 5:
                    gl[2, 5, :] = 0.25
            info = ~((gl[:, :, 0] == gl[:, :, 1]) & (gl[:, :, 1] == gl[:, :, 2]))
            counts = np.empty(9, dtype=np.uint32)
            shared.informativeMarkerCounts(None, gl, counts, n)
            np.testing.assert_array_equal(counts, info.sum(axis=1))
            self.assertEqual(shared.informativeLikelihoodCount(gl, -1, 0, 0), int(info.sum()))
            w = np.arange(1, 10, dtype=np.uint32)
            idx = np.arange(9, dtype=np.uint32)
            self.assertEqual(
                shared.informativeWeightedCount(None, gl, idx, w, n, -1, 0, 0),
                int((info.sum(axis=1) * w).sum()),
            )
            if n > 0:
                for folds in (1, 2, 3, 5):
                    fold = folds - 1
                    mask = foldMask((9, n), fold, folds, 91)
                    keep = info & ~mask
                    self.assertEqual(
                        shared.informativeLikelihoodCount(gl, fold, folds, 91), int(keep.sum())
                    )
                    self.assertEqual(
                        shared.informativeWeightedCount(None, gl, idx, w, n, fold, folds, 91),
                        int((keep.sum(axis=1) * w).sum()),
                    )

    def test_full_svd_matches_identity_marker_selection(self):
        rng = np.random.default_rng(721)
        g = rng.integers(0, 3, (137, 53), dtype=np.uint8)
        g[::13, ::7] = 9
        data = packGenotypes(g)
        f = np.empty(g.shape[0], dtype=np.float32)
        kernels.estimateFreq(data, f)
        out = [
            utils.randomSVD(data, f, 3, 137, 31, 2, np.random.default_rng(51), s)
            for s in (None, np.arange(137, dtype=np.uint32))
        ]
        assertSvd(*out)

    def test_native_nan_consistency_and_input_guards(self):
        rng = np.random.default_rng(733)
        # NaN in genotype likelihoods propagates identically across SIMD and scalar tail lanes
        for n in (5, 9, 17):
            gl = np.full((2, n, 3), 0.25, dtype=np.float32)
            gl[:, :, 0] = 0.5
            p = np.full((2, 3), 0.4)
            q = np.full((n, 3), 1.0 / 3.0)
            for idx in (0, n - 1):
                bad = gl.copy()
                bad[0, idx, 0] = np.nan
                self.assertTrue(np.isnan(shared.loglikeLikelihood(bad, p, q)))
                res = np.zeros(2)
                shared.likelihoodFold(bad, p, q, res, 0, 1, 0)
                self.assertTrue(np.isnan(res[0]))

        # GL EM SIMD and scalar lanes propagate NaN instead of producing ~1e300 garbage
        m, n, k = 64, 17, 5
        gl = np.tile(np.array([0.6, 0.3, 0.1], dtype=np.float32), (m, n, 1))
        gl[0, 0, 0] = np.nan
        gl[1, n - 1, 2] = np.nan
        p = rng.uniform(0.1, 0.9, (m, k))
        q = rng.dirichlet(np.ones(k), n)
        state = sqp.emWorkspace(k, m, n, False, defaults.SQP_BLAS_WORKSPACE_BYTES)
        self.assertIsNotNone(state)
        _, work, sums, qc = state
        p1, t_buf = np.empty_like(p), np.zeros_like(q)
        sqp.updateEm(None, gl, p, p1, q, t_buf, work, sums, qc)
        self.assertTrue(np.all(np.isnan(t_buf[0])))
        self.assertTrue(np.all(np.isnan(t_buf[n - 1])))

        # Packed deviance distinguishes +Inf boundary values from NaN and exercises batch flushes
        n_big = 260
        g_big = packGenotypes(np.full((2, n_big), 2, dtype=np.uint8))["data"]
        p_ok = np.full((2, 2), 0.4)
        q_big = np.full((n_big, 2), 0.5)
        res_ok = np.zeros(2)
        shared.devianceFoldPacked(g_big, p_ok, q_big, res_ok, n_big, 0, 1, 0)
        self.assertTrue(np.isfinite(res_ok[0]))
        self.assertEqual(int(res_ok[1]), 2 * n_big)
        p_zero = np.zeros((2, 2))
        res_inf = np.zeros(2)
        shared.devianceFoldPacked(g_big, p_zero, q_big, res_inf, n_big, 0, 1, 0)
        self.assertTrue(np.isposinf(res_inf[0]))

        # Native defensive guards reject aliasing, empty inputs, and malformed buffers
        buf = np.zeros((10, 2), dtype=np.float32)
        c_mat = np.eye(2, dtype=np.float64)
        with self.assertRaises(ValueError):
            svd.alsUpdate(buf[:8], c_mat, buf[2:], gram=False)
        with self.assertRaises(ValueError):
            svd.alsUpdate(np.zeros((8, 2), dtype=np.float32), c_mat, buf[:8], prev=buf[2:])
        self.assertEqual(svd.rmseQ(np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)), 0.0)
        z1 = np.zeros((1, 4), dtype=np.float32)
        z0 = np.zeros((1, 0), dtype=np.float32)
        self.assertFalse(shared.zalProducts(z1, z0, z1, z1, np.zeros((1, 1)), np.zeros(1), 0))
        with self.assertRaises(ValueError):
            sqp.prefetch(None, None, True, 4, 0, 1, 0, 4, 4096)
        with self.assertRaises(ValueError):
            sqp.prefetch(None, None, False, 4, 0, 1, 0, 4, 4096)
        # Fixed scored workspace fits mixed float32 buffers without shortfall
        _, w_fix = sqp.blasWorkspace(4, 64, 64, True, score=True)
        need_f32 = 2 * 64 * 64 + 64 * 4 + 128 * (4 * 5 // 2)
        free_dbl = w_fix.shape[1] - 64 * (4 * 5 // 2 + 4) - 64 * 4
        self.assertGreaterEqual(2 * (free_dbl - 2 * 64 * 64), need_f32)


### Compare CUDA proposals and scores with independent CPU calculations
class CudaEquivalenceTest(unittest.TestCase):
    def test_repeated_svd_cutoff_preserves_spectrum_and_optimal_residual(self):
        with cudaSession() as cp:
            checkSpectrum(
                self, lambda x, k: tuple(a.get() for a in gpu._eigSVD(cp, cp.asarray(x), k))
            )

    def test_native_called_derivatives_preserve_fp64_at_probability_bounds(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(21731)
            m, n, k = 257, 137, 5
            p = rng.uniform(0.1, 0.9, (m, k))
            p[0], p[1], p[2], p[3], p[4] = 0, 1, 1e-5, 1 - 1e-5, 0.5
            q = np.eye(k)[np.arange(n) % k]
            x = rng.integers(0, 3, (m, n), dtype=np.uint8)
            x[::17, ::11], x[:, 7] = 9, 9
            G = packGenotypes(x)
            block, mem, _ = gpu._kernelConfiguration(k)
            kern, _ = gpu._compileKernels(cp, k, block, ("accumulate_q_packed",))
            g, h = cp.zeros((n, k)), cp.zeros((n, k * (k + 1) // 2))
            kern["accumulate_q_packed"](
                (n,),
                (block,),
                (
                    cp.asarray(G["data"]),
                    np.int32(m),
                    np.int32(n),
                    np.int32(G["data"].shape[1]),
                    cp.asarray(p),
                    cp.asarray(q),
                    g,
                    h,
                ),
                shared_mem=mem,
            )
            a = p.astype(np.longdouble)
            f = np.clip(
                a @ q.astype(np.longdouble).T, np.longdouble(1e-10), np.longdouble(1 - 1e-10)
            )
            d = np.where(x == 9, 0, x).astype(np.longdouble)
            s = np.where(x == 9, 0, d / f - (2 - d) / (1 - f))
            w = np.where(x == 9, 0, d / (f * f) + (2 - d) / ((1 - f) ** 2))
            i, j = np.triu_indices(k)
            gr, hr = s.T @ a, w.T @ (a[:, i] * a[:, j])
            eps = np.finfo(float).eps
            np.testing.assert_array_less(abs(g.get() - gr), 64 * eps * (abs(s).T @ abs(a)) + 1e-10)
            np.testing.assert_array_less(abs(h.get() - hr), 64 * eps * abs(hr) + 1e-10)
            np.testing.assert_array_equal(g.get()[7], 0)
            np.testing.assert_array_equal(h.get()[7], 0)

    def test_grouped_scores_match_cpu_at_bounds_and_partial_groups(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(711)
            k, m = 3, 7
            block, _, mem = gpu._kernelConfiguration(k)
            kern, _ = gpu._compileKernels(
                cp, k, block, ("packed_loglike", "likelihood_loglike"), gl=True, opt=True
            )
            for n in (31, 128, 257, 1_024, 1_027):
                p = rng.uniform(1e-5, 1 - 1e-5, (m, k))
                p[0], p[1] = 1e-5, 1 - 1e-5
                q = rng.dirichlet(np.ones(k), n)
                g = rng.integers(0, 3, (m, n), dtype=np.uint8)
                g[::2, ::7] = 9
                data = packGenotypes(g)
                out = cp.empty(m, dtype=cp.float64)
                dp, dq = cp.asarray(p), cp.asarray(q)
                dims = tuple(np.int32(i) for i in (m, n, data["data"].shape[1]))
                kern["packed_loglike"](
                    (m,), (block,), (cp.asarray(data["data"]), *dims, dp, dq, out), shared_mem=mem
                )
                with self.subTest(N=n, input="called"):
                    np.testing.assert_allclose(
                        cp.sum(out).get(), kernels.loglikeMissing(data, p, q), atol=1e-8, rtol=1e-12
                    )
                x = rng.uniform(0, 1, (m, n, 3)).astype(np.float32)
                x /= x.sum(axis=2, keepdims=True)
                x[::3, ::5] = np.float32(1 / 3)
                x[0, ::2], x[1, ::2] = (0, 0, 1), (1, 0, 0)
                x[2] = np.float32(1e-36)
                kern["likelihood_loglike"](
                    (m,), (block,), (cp.asarray(x), *dims[:2], dp, dq, out), shared_mem=mem
                )
                with self.subTest(N=n, input="likelihood"):
                    np.testing.assert_allclose(
                        cp.sum(out).get(), shared.loglikeLikelihood(x, p, q), atol=1e-8, rtol=1e-12
                    )

    def test_packed_scores_cover_product_limits_group_tails_and_allele_flips(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(21720)
            for K in (1, 5, 10, 16, 128):
                block, _, mem = gpu._kernelConfiguration(K)
                kern, _ = gpu._compileKernels(cp, K, block, ("packed_loglike",))
                for N in (31, 15 * block - 1, 15 * block, 15 * block + 1, 4099):
                    P = rng.uniform(0.1, 0.9, (8, K))
                    P[0], P[1], P[2], P[3], P[4] = 1e-5, 1 - 1e-5, 0, 1, 0.5
                    Q = np.zeros((N, K))
                    j = np.arange(N) % K
                    Q[np.arange(N), j] = 1
                    x = rng.integers(0, 3, (8, N), dtype=np.uint8)
                    x[0], x[1], x[2], x[3], x[4], x[5] = 2, 0, 2, 0, 1, 9
                    x[6, ::7] = 9
                    for flip in (False, True):
                        p = np.ascontiguousarray(1 - P if flip else P)
                        g = np.where(x == 9, 9, 2 - x).astype(np.uint8) if flip else x
                        G = packGenotypes(g)
                        h = np.clip(p[:, j], 1e-10, 1 - 1e-10)
                        v = np.where(g == 0, (1 - h) ** 2, np.where(g == 2, h * h, h * (1 - h)))
                        v[g == 9] = 1
                        ref = np.log(v).sum(axis=1)
                        out = cp.empty(8, dtype=cp.float64)
                        kern["packed_loglike"](
                            (8,),
                            (block,),
                            (
                                cp.asarray(G["data"]),
                                np.int32(8),
                                np.int32(N),
                                np.int32(G["data"].shape[1]),
                                cp.asarray(p),
                                cp.asarray(Q),
                                out,
                            ),
                            shared_mem=mem,
                        )
                        got = out.get()
                        with self.subTest(K=K, N=N, flipped=flip):
                            self.assertTrue(np.isfinite(got).all())
                            self.assertEqual(got[5], 0)
                            np.testing.assert_allclose(got, ref, atol=1e-8, rtol=1e-12)
                            np.testing.assert_allclose(got.sum(), ref.sum(), atol=1e-8, rtol=1e-12)
                            s = np.array([0, 1, 4, 5, 6, 7])
                            sub = kernels.packedGenotypes(np.ascontiguousarray(G["data"][s]), N)
                            cpu = kernels.loglikeMissing(sub, np.ascontiguousarray(p[s]), Q)
                            np.testing.assert_allclose(got[s].sum(), cpu, atol=1e-8, rtol=1e-12)

    def test_async_tile_schedule_is_bounded_and_preserves_partial_rows(self):
        with cudaSession() as cp:
            d = {
                "cp": cp,
                "np": np,
                "M": 1_000_000,
                "chunk": 3,
                "G_host": np.broadcast_to(np.arange(3, dtype=np.uint8), (1_000_000, 3)),
                "B": tuple(cp.empty((3, 3), dtype=cp.uint8) for _ in range(2)),
                "B_host": tuple(np.empty((3, 3), dtype=cp.uint8) for _ in range(2)),
                "copy_stream": cp.cuda.Stream(non_blocking=True),
                "copy_done": (cp.cuda.Event(), cp.cuda.Event()),
                "compute_done": (cp.cuda.Event(), cp.cuda.Event()),
                "tile_copied": [False, False],
                "tile_used": [False, False],
            }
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
        with cudaSession() as cp:
            _, n, k, g, p, q = makeFixture()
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
                            functions.quasi(g, a, b, t, None, None, x, z)
                        else:
                            c, e = np.empty_like(a), np.empty_like(a)
                            functions.quasi(g, a, b, t, c, e, x, z, y)
                            p2.fill(-1)
                        q2.fill(-1)
                        with patch.object(cp, "asnumpy", wraps=cp.asnumpy) as copy:
                            gpu._cpuEmProposal(
                                d, g, p, d["P"], d["Q"], p1, p2, q1, q2, -1e100, y, fixed
                            )
                        self.assertEqual(copy.call_count, 1 if fixed else 2)
                        np.testing.assert_allclose(q1.get(), b, atol=2e-14, rtol=0)
                        np.testing.assert_array_equal(q2.get(), -1)
                        if not fixed:
                            np.testing.assert_allclose(p1.get(), a, atol=2e-14, rtol=0)
                            np.testing.assert_array_equal(p2.get(), -1)
                        gpu._cpuEmProposal(d, g, p, d["P"], d["Q"], p1, p2, q1, q2, 0.0, y, fixed)
                        np.testing.assert_allclose(q1.get(), b, atol=2e-14, rtol=0)
                        np.testing.assert_allclose(q2.get(), z, atol=2e-14, rtol=0)
                        if fixed:
                            np.testing.assert_array_equal(d["P"].get(), p)
                        else:
                            np.testing.assert_allclose(p1.get(), a, atol=2e-14, rtol=0)
                            np.testing.assert_allclose(p2.get(), e, atol=2e-14, rtol=0)

    def test_called_likelihood_at_parameter_bounds(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(735)
            for k in (3, 5, 7, 16):
                m, n = 79, 67
                p = rng.uniform(1e-5, 1 - 1e-5, (m, k))
                p[::3] = 1e-5
                p[1::3] = 1 - 1e-5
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
        with cudaSession() as cp:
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
                    gpu._qn(cp, qd, xd, yd, qo, pd, ad, bd, po)
                    np.testing.assert_allclose(po.get(), pr, atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(qo.get(), qr, atol=1e-12, rtol=1e-12)
                    gpu._qn(cp, qd, xd, yd, qo)
                    np.testing.assert_allclose(qo.get(), qr, atol=1e-12, rtol=1e-12)
                    expected = np.clip(np.eye(k), 1e-5, 1.0 - 1e-5)
                    expected /= expected.sum(axis=1, keepdims=True)
                    np.testing.assert_allclose(qo.get()[:k], expected, atol=1e-15, rtol=0.0)

    def test_fused_zal_ring_matches_standalone_products_and_corrections(self):
        with cudaSession() as cp:
            keys = ("up", "vp", "uq", "vq")
            solve = gpu._zalSolve

            def same(a, b):
                np.testing.assert_array_equal(a, b)
                self.assertEqual(a.dtype, b.dtype)
                self.assertEqual(a.tobytes(), b.tobytes())

            for k, depth, fixed, weighted, kind, mixed in product(
                (1, 3, 128),
                (1, 2, 3),
                (False, True),
                (False, True),
                ("regular", "zero", "singular"),
                (False, True),
            ):
                with self.subTest(
                    K=k, depth=depth, fixed=fixed, weighted=weighted, kind=kind, mixed=mixed
                ):
                    rng = np.random.default_rng(749)
                    p = rng.uniform(0.1, 0.9, (0 if fixed else 263, k))
                    q = rng.dirichlet(np.ones(k), 259)
                    w = rng.integers(0, 9, 263, dtype=np.uint32) if weighted else None
                    wd = None if w is None else cp.asarray(w)
                    pd, qd = cp.asarray(p), cp.asarray(q)
                    h = functions.zalState(p, q, depth=depth)
                    z = functions.zalState(pd, qd, depth=depth, lib=cp)
                    for key in keys:
                        h[key].fill(0)
                        z[key].fill(0)
                    for _ in range(2 if kind != "regular" else 2 * depth):
                        if kind == "regular":
                            a, b = (p + rng.normal(0, s, p.shape) for s in (0.003, 0.006))
                            x, y = (q + rng.normal(0, s, q.shape) for s in (0.001, 0.002))
                        elif kind == "zero":
                            a, b, x, y = p.copy(), p.copy(), q.copy(), q.copy()
                        else:
                            u = np.where(p > 0.5, -(2.0**-16), 2.0**-16)
                            v = np.where(q > 0.5, -(2.0**-16), 2.0**-16)
                            a, b, x, y = p + u, p + 2 * u, q + v, q + 2 * v
                        j, n = h["i"], min(h["n"] + 1, depth)
                        for key, v in zip(keys, (a - p, b - a, x - q, y - x), strict=True):
                            h[key][j] = v.astype(np.float32)
                        if weighted and not fixed:
                            h["up"][j][w == 0] = 0.0
                            h["vp"][j][w == 0] = 0.0
                        h["i"], h["n"] = (j + 1) % depth, n
                        u = [h[key][:n].reshape(n, -1) for key in keys]
                        ud = [cp.asarray(v) for v in u]
                        ar, br = functions._zalProducts(*u, j, w)
                        if mixed:
                            ar, br = np.zeros((n, n), np.longdouble), np.zeros(n, np.longdouble)
                            for up, vp, wt in (
                                (u[0], u[1], np.repeat(w, k) if w is not None and not fixed else 1),
                                (u[2], u[3], 1),
                            ):
                                d = (up - vp).astype(np.longdouble)
                                r = up.astype(np.longdouble) + d
                                ar += (r * wt) @ d.T
                                br -= (r * wt) @ up[j].astype(np.longdouble)
                        A, rhs = gpu._zalProducts(cp, *ud, j, wd, k, mixed=mixed)
                        np.testing.assert_allclose(A, ar, atol=1e-11, rtol=1e-12)
                        np.testing.assert_allclose(rhs, br, atol=1e-11, rtol=1e-12)
                        ref = solve(A.copy(), rhs.copy())
                        if kind == "regular":
                            self.assertIsNotNone(ref)

                        def check(A0, b0):
                            same(A0, A)
                            same(b0, rhs)
                            got = solve(A0, b0)
                            if ref is None:
                                self.assertIsNone(got)
                            else:
                                same(got, ref)
                            return got

                        ad, bd, xd, yd = map(cp.asarray, (a, b, x, y))
                        pr, qr = cp.asarray(a), cp.asarray(x)
                        base = cp.full_like(pd, -1), cp.full_like(qd, -1)
                        with patch.object(gpu, "_zalSolve", side_effect=check) as call:
                            ok = gpu._zalExtrapolate(
                                cp, pd, qd, ad, bd, xd, yd, z, wd, base, mixed=mixed
                            )
                        call.assert_called_once()
                        self.assertEqual(ok, ref is not None)
                        if ref is None:
                            functions.zalRestart(h)
                            for v in base:
                                np.testing.assert_array_equal(v.get(), -1)
                        else:
                            cd = cp.asarray(ref)
                            gpu._zalCorrect(cp, pr, ud[1], cd)
                            gpu._zalCorrect(cp, qr, ud[3], cd, nrm=True)
                            same(base[0].get(), a)
                            same(base[1].get(), x)
                        for key in ("d", "i", "n"):
                            self.assertEqual(z[key], h[key])
                        for key in keys:
                            same(z[key].get(), h[key])
                        for v, r in ((ad, pr), (bd, b), (xd, qr), (yd, y)):
                            same(v.get(), r.get() if hasattr(r, "get") else r)
                        same(pd.get(), p)
                        same(qd.get(), q)

    def test_full_device_svd_and_bounded_projection(self):
        with cudaSession() as cp:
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
            assertSvd(*out)

            # Bounded device tiles never materialize full (M, K) projection on device
            tiles_sm = gpu._svdTiles(cp, np, packed, f, 4, 6 << 10)
            self.assertLess(tiles_sm["chunk"], 137)
            S = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            V = np.random.default_rng(754).standard_normal((53, 3), dtype=np.float32)
            A = cp.asarray(np.ascontiguousarray(V * (1.0 / S)))
            with gpu._cublasDefault(cp):
                ref = np.concatenate([cp.matmul(X, A).get() for _, _, X in gpu._svdRows(tiles_sm)])
            empty = cp.empty

            def bounded(shape, *args, **kwargs):
                self.assertNotEqual(tuple(shape), (137, 3))
                return empty(shape, *args, **kwargs)

            with patch.object(cp, "empty", side_effect=bounded):
                proj = gpu._projectSVD(cp, np, tiles_sm, S, V)
            np.testing.assert_array_equal(proj, ref)

    def test_gpu_coalesced_q32_decode_outer_and_fused_match_reference(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(762)
            # decode_centered_packed matches CPU for divisible-by-4 and tail sample counts
            for n in (64, 67):
                g = rng.integers(0, 3, (40, n), dtype=np.uint8)
                g[0, 0] = 9
                packed = packGenotypes(g)
                f = rng.uniform(0.05, 0.95, 40).astype(np.float32)
                tiles = gpu._svdTiles(cp, np, packed, f, 3, 1 << 20)
                dev = gpu._svdCenter(tiles, cp.asarray(packed["data"]), cp.asarray(f)).get()
                ref = np.empty((40, n), dtype=np.float32)
                svd.plinkChunkPacked(packed["data"], ref, f, n, 0)
                np.testing.assert_array_equal(dev, ref)

            # Half-warp outer32 matches exact upper products including odd row counts
            for k in (4, 8, 12, 16):
                kern, _ = gpu._compileKernels(cp, k, 128, ("outer32",), gl=False)
                for n in (13, 37):
                    x = rng.uniform(0.05, 0.95, (n, k)).astype(np.float32)
                    xd = cp.asarray(x)
                    zd = cp.empty((n, k * (k + 1) // 2), dtype=cp.float32)
                    kern["outer32"](((n + 7) // 8,), (128,), (np.int32(n), xd, zd))
                    ii, jj = np.triu_indices(k)
                    np.testing.assert_array_equal(zd.get(), x[:, ii] * x[:, jj])

            # Coalesced K <= 3 FP32 Q-side matches sqp_native<float> with and without frozen tails
            for gl in (False, True):
                for k in (2, 3):
                    m, n = 300, 41
                    p = rng.uniform(0.1, 0.9, (m, k))
                    q = rng.dirichlet(np.ones(k), n)
                    if gl:
                        raw = rng.uniform(0.05, 1.0, (m, n, 3)).astype(np.float32)
                        raw /= raw.sum(axis=-1, keepdims=True)
                        raw[0, 0, :] = 1.0 / 3.0
                        data = kernels.likelihoodData(raw)
                    else:
                        g = rng.integers(0, 3, (m, n), dtype=np.uint8)
                        g[0, 0] = 9
                        data = packGenotypes(g)
                    for stream in (False, True):
                        D = (
                            gpu._makeStreamedBackend(
                                cp, np, data, p, q, max_bytes=data["data"].nbytes, gl=gl, mixed=True
                            )
                            if stream
                            else gpu._makeResidentBackend(cp, np, data, p, q, gl=gl, mixed=True)
                        )
                        self.assertIsNotNone(D["q32"])
                        gpu._prepareSupervision(D, q[-5:])
                        pd, qd = cp.asarray(p), cp.asarray(q)
                        o1, o2 = cp.empty_like(qd), cp.empty_like(qd)
                        fn = gpu._streamedQMap if stream else gpu._residentQMap
                        fn(D, pd, qd, o1, True)
                        q32_saved = D["q32"]
                        D["q32"] = None
                        fn(D, pd, qd, o2, True)
                        D["q32"] = q32_saved
                        with self.subTest(gl=gl, K=k, stream=stream):
                            np.testing.assert_allclose(o1.get(), o2.get(), atol=5e-6, rtol=1e-5)
                            np.testing.assert_array_equal(o1.get()[-5:], q[-5:])
                        gpu._releaseMixed(D)
                        self.assertIsNone(D["q32"])

            # Fused SPAN=256 Q-side (K=6, 9) matches exact float64 reference
            for k in (6, 9):
                m, n = 2048, 1024
                g = rng.integers(0, 3, (m, n), dtype=np.uint8)
                packed = packGenotypes(g)
                p = rng.uniform(0.1, 0.9, (m, k))
                q = rng.dirichlet(np.ones(k), n)
                D = gpu._residentBackend(cp, np, packed, p, q, mixed=True)
                pd, qd = cp.asarray(p), cp.asarray(q)
                qo, q_ref = cp.empty_like(qd), cp.empty_like(qd)
                gpu._residentQMap(D, pd, qd, qo, True)
                gpu._residentQMap(D, pd, qd, q_ref, False)
                with self.subTest(fused_K=k):
                    np.testing.assert_allclose(qo.get(), q_ref.get(), atol=5e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
