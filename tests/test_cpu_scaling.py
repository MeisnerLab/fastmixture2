"""Regression tests for tiled CPU kernels."""

__author__ = "Jonas Meisner"

import ctypes as ct
import mmap
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import _unpack, assertValid, cpuSqp, foldMask, makeEmFixture, packGenotypes, sharedAls

from fastmixture2 import defaults, functions, kernels, plink, shared, sqp, utils


### Compare tiled CPU maps across storage layouts
class CpuScalingTest(unittest.TestCase):
    def test_called_q_splits_match_float64_statistics_and_scores(self):
        rng = np.random.default_rng(1729)
        m, n, k = 193, 1027, 5
        x = rng.integers(0, 3, (m, n + 3), dtype=np.uint8)
        x[17], x[:, 10] = 9, 9
        p = rng.uniform(0.15, 0.85, (m, k))
        q = rng.dirichlet(np.ones(k), n)
        p.flags.writeable = q.flags.writeable = False
        G = packGenotypes(x)
        parts = plink.packedFiles((G["data"][:71], G["data"][71:]))
        B = functions.simplexBasis(k)
        d = x[:, 3:]
        h0 = p @ q.T
        empty = np.empty
        for fold in (-1, 1):
            keep = d != 9
            if fold >= 0:
                keep &= ~foldMask((m, n + 3), fold, 3, 71)[:, 3:]
            a = np.where(keep, d / h0, 0)
            b = np.where(keep, (2.0 - d) / (1 - h0), 0)
            rg = (a - b).T @ p
            rh = np.einsum("ji,jk,jl->ikl", a / h0 + b / (1 - h0), p, p)
            expected = np.where(keep, d * np.log(h0) + (2.0 - d) * np.log1p(-h0), 0).sum()
            for score in (False, True):
                for partitioned in (False, True):
                    X = {**G, "data": parts} if partitioned else G
                    with self.subTest(partitioned=partitioned, fold=fold, score=score):
                        out = np.empty_like(q)
                        h, g = np.empty((n, k, k)), np.empty_like(q)
                        pool, work = sqp.blasWorkspace(k, m, n, fixed=True, score=score)
                        sizes = []

                        def allocate(*args, **kw):
                            a = empty(*args, **kw)
                            sizes.append(a.nbytes)
                            return a

                        with (
                            pool.limit(limits=1, user_api="blas"),
                            patch.object(np, "empty", side_effect=allocate),
                        ):
                            ll = sqp.updateBlas(
                                kernels.nativeData(X),
                                None,
                                p,
                                q,
                                out,
                                h,
                                g,
                                B,
                                work,
                                True,
                                False,
                                n + 3,
                                n0=3,
                                fold=fold,
                                folds=3,
                                seed=71,
                                score=score,
                                rows=kernels.packedRows(X),
                            )
                        self.assertLessEqual(work.nbytes + sum(sizes), 64 << 20)
                        np.testing.assert_allclose(g, rg, atol=2e-9, rtol=2e-12)
                        np.testing.assert_allclose(h, rh, atol=2e-9, rtol=2e-12)
                        assertValid(p, out)
                        if score:
                            self.assertAlmostEqual(ll, expected, delta=2e-7)
                        if not partitioned:
                            ref = out.copy()
                        else:
                            np.testing.assert_allclose(out, ref, atol=2e-10, rtol=2e-10)

    def test_likelihood_q_splits_preserve_signed_statistics(self):
        G, p, q, _ = makeEmFixture("likelihood", 193, 1030, 5)
        L = G["data"]
        L[1], L[2] = (0.5, 0.0, 0.5), (0.0, 1.0, 0.0)
        L[17], L[:, 10] = np.float32(1 / 3), np.float32(1 / 3)
        L[3, 3] = (1.0, 1e-30, 0.0)
        q = q[3:].copy()
        L.flags.writeable = p.flags.writeable = q.flags.writeable = False
        n, k = q.shape
        pool, work = sqp.blasWorkspace(k, len(p), n, fixed=True)
        B = functions.simplexBasis(k)
        l0, l1, l2 = L[:, 3:].astype(float).transpose(2, 0, 1)
        h = p @ q.T
        a, u = l0 - 2 * l1 + l2, 1 - h
        den = l0 * u**2 + 2 * l1 * h * u + l2 * h**2
        s = (2 * (l1 - l0) + 2 * a * h) / den
        w = s**2 - 2 * a / den
        self.assertTrue(np.any(w < 0))
        for fold in (-1, 1):
            keep = ~foldMask((len(p), n + 3), fold, 3, 71)[:, 3:]
            rg = np.where(keep, s, 0).T @ p
            rh = np.einsum("ji,jk,jl->ikl", np.where(keep, w, 0), p, p)
            ref = None
            for split in (False, True):
                with self.subTest(fold=fold, split=split), pool.limit(limits=1, user_api="blas"):
                    out, H, g = np.empty_like(q), np.empty((n, k, k)), np.empty_like(q)
                    sqp.updateBlas(
                        None,
                        L,
                        p,
                        q,
                        out,
                        H,
                        g,
                        B,
                        work,
                        True,
                        True,
                        n + 3,
                        n0=3,
                        fold=fold,
                        folds=3,
                        seed=71,
                        split=split,
                    )
                    np.testing.assert_allclose(g, rg, atol=2e-9, rtol=2e-12)
                    np.testing.assert_allclose(H, rh, atol=2e-9, rtol=2e-12)
                    assertValid(p, out)
                    if ref is None:
                        ref = out
                    else:
                        np.testing.assert_allclose(out, ref, atol=2e-10, rtol=2e-10)

    def test_q_allocation_failure_preserves_statistics(self):
        for kind in ("packed", "likelihood"):
            G, p, q, _ = makeEmFixture(kind, 193, 1027, 5)
            gl = kernels.isLikelihood(G)
            data = (None, G["data"]) if gl else (G["data"], None)
            pool, work = sqp.blasWorkspace(5, len(p), len(q), fixed=True)
            B = functions.simplexBasis(5)
            ref = np.empty_like(q), np.empty((len(q), 5, 5)), np.empty_like(q)
            out = np.empty_like(q), np.empty((len(q), 5, 5)), np.empty_like(q)
            empty = np.empty
            failed = []

            def allocate(shape, *args, **kw):
                if isinstance(shape, tuple) and len(shape) == 2 and shape[1] > work.shape[1]:
                    failed.append(shape)
                    raise MemoryError
                return empty(shape, *args, **kw)

            with self.subTest(kind=kind), pool.limit(limits=1, user_api="blas"):
                sqp.updateBlas(*data, p, q, *ref, B, work, True, gl, len(q))
                with patch.object(np, "empty", side_effect=allocate):
                    sqp.updateBlas(*data, p, q, *out, B, work, True, gl, len(q))
                self.assertLessEqual(len(failed), 1)
                for a, b in zip(out, ref):
                    np.testing.assert_allclose(a, b, atol=2e-9, rtol=2e-10)

    def test_initialization_keeps_original_q_grid(self):
        rng = np.random.default_rng(1731)
        m, n, k = 277, 129, 3
        p = rng.uniform(0.15, 0.85, (m, k))
        q = rng.dirichlet(np.ones(k), n)
        x = rng.binomial(2, p @ q.T).astype(np.uint8)
        x[rng.random(x.shape) < 0.08] = 9
        L = np.stack([1.0 + 99.0 * (x == j) for j in range(3)], axis=2).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        original = sqp.updateBlas

        def narrow(*args, **kw):
            kw["split"] = False
            return original(*args, **kw)

        def checkGrid(*args, **kw):
            if args[9]:
                self.assertFalse(kw["split"])
            return original(*args, **kw)

        run = dict(seed=17, iter=3, tole=1e-10, check=1, quiet=True)
        for G in (packGenotypes(x), kernels.likelihoodData(L)):
            with (
                self.subTest(likelihood=kernels.isLikelihood(G)),
                patch.object(defaults, "INITIALIZATION_MARKERS", 193),
                patch.object(utils, "factorALS", side_effect=sharedAls()),
            ):
                with patch.object(sqp, "updateBlas", side_effect=narrow):
                    ref = utils.initializeUnsupervised(
                        G, k, np.random.default_rng(17), run=run.copy()
                    )
                with patch.object(sqp, "updateBlas", side_effect=checkGrid):
                    out = utils.initializeUnsupervised(
                        G, k, np.random.default_rng(17), run=run.copy()
                    )
                for a, b in zip(out, ref):
                    np.testing.assert_allclose(a, b, atol=8 * np.finfo(float).eps, rtol=0)

    def test_q_grid_selection_matches_fitting_stage(self):
        for kind in ("packed", "likelihood"):
            G, p, q, _ = makeEmFixture(kind, 193, 137, 5)
            fit = functions.likelihoodRun if kernels.isLikelihood(G) else functions.sqpRun
            nrm = np.full(len(q), 2.0 * len(p))
            for cap in (192, 193):
                for subset in (False, True):
                    for fixed in (False, True):
                        with (
                            self.subTest(kind=kind, cap=cap, subset=subset, fixed=fixed),
                            patch.object(defaults, "INITIALIZATION_MARKERS", cap),
                            patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update,
                        ):
                            run = dict(iter=1, tole=1e-10, check=1, quiet=True)
                            fit(G, p.copy(), q.copy(), nrm, None, run, fixed=fixed, subset=subset)
                            calls = [c for c in update.call_args_list if c.args[9]]
                            self.assertTrue(calls)
                            self.assertTrue(
                                all(
                                    c.kwargs["split"] == (cap < len(p) and not subset)
                                    for c in calls
                                )
                            )

    def test_supervised_shards_skip_fixed_boundaries(self):
        rng = np.random.default_rng(928)
        p = rng.uniform(0.1, 0.9, (17, 3))
        q = rng.dirichlet(np.ones(3), 19)
        y = np.zeros(19, np.uint8)
        y[:3], y[-4:] = 1, 2
        kernels.superQ(q, y)
        x = rng.integers(0, 3, (17, 19), dtype=np.uint8)
        L = np.stack([1.0 + 9.0 * (x == k) for k in range(3)], axis=2).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        for g in (packGenotypes(x), kernels.likelihoodData(L)):
            ref, out = np.empty_like(q), np.empty_like(q)
            S = functions.sqpState(p, q, n_chunk=16, fixed=True)
            functions.sqpMap(g, p, q, None, ref, S)
            kernels.superQ(ref, y)
            with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update:
                functions.sqpMap(g, p, q, None, out, S, y)
            self.assertEqual(sum(call.args[3].shape[0] for call in update.call_args_list), 12)
            np.testing.assert_allclose(out, ref, atol=2e-10, rtol=2e-10)

    def test_wider_default_shards_preserve_called_and_likelihood_maps(self):
        rng = np.random.default_rng(927)
        m, n, k = 41, 16_401, 5
        p = rng.uniform(0.1, 0.9, (m, k))
        q = rng.dirichlet(np.ones(k), n)
        x = rng.integers(0, 3, (m, n), dtype=np.uint8)
        L = np.full((m, n, 3), 0.025, dtype=np.float32)
        np.put_along_axis(L, x[..., None], 0.95, axis=2)
        L[0], L[:, 7] = np.float32(1 / 3), np.float32(1 / 3)
        x[0], x[:, 7] = 9, 9
        for g in (packGenotypes(x), kernels.likelihoodData(L)):
            for fixed in (False, True):
                for score in (False,) if kernels.isLikelihood(g) else (False, True):
                    with self.subTest(likelihood=kernels.isLikelihood(g), fixed=fixed, score=score):
                        pr, qr = None if fixed else np.empty_like(p), np.empty_like(q)
                        pn, qn = None if fixed else np.empty_like(p), np.empty_like(q)
                        ref = functions.sqpState(p, q, n_chunk=4096, fixed=fixed)
                        cur = functions.sqpState(p, q, fixed=fixed, score=score)
                        self.assertEqual(cur["n"], 16_384)
                        functions.sqpMap(g, p, q, pr, qr, ref)
                        ll = functions.sqpMap(g, p, q, pn, qn, cur, score=score)
                        if not fixed:
                            np.testing.assert_allclose(pn, pr, atol=2e-10, rtol=2e-10)
                        np.testing.assert_allclose(qn, qr, atol=2e-10, rtol=2e-10)
                        assertValid(p if fixed else pn, qn)
                        if score:
                            self.assertAlmostEqual(ll, kernels.loglikeMissing(g, p, q), delta=2e-8)

    def test_full_likelihood_em_matches_extended_precision_posteriors(self):
        m, n = 43, 137
        tiny = np.nextafter(np.float32(0), np.float32(1))
        flat = np.float32(1 / 3)
        edge = np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [flat] * 3,
                [tiny] * 3,
                [1, tiny, 0],
                [tiny, 0, 1],
                [0, tiny, 1],
                [tiny, tiny, 0],
                [tiny, 0, tiny],
                [0.49, 0.02, 0.49],
                [flat, np.nextafter(flat, np.float32(1)), flat],
            ],
            dtype=np.float32,
        )
        L = edge[np.arange(m * n).reshape(m, n) % len(edge)]
        L[4] = edge[-1]
        L[3], L[:, -1] = flat, flat
        L.flags.writeable = False
        G = kernels.likelihoodData(L, check=False)
        ids = np.array([0, 1, 2, 3, 4, *range(5, m, 2)], dtype=np.uint32)
        weights = np.arange(ids.size, dtype=np.uint32) % 4
        lo, hi = np.longdouble(1e-5), np.longdouble(1.0 - 1e-5)
        x = L.astype(np.longdouble)
        informative = np.any(x != x[..., :1], axis=2)
        for k in (1, 2, 3, 4, 5, 6, 7, 8, 17, 128):
            rng = np.random.default_rng(1709 + k)
            P = rng.uniform(0.05, 0.95, (m, k))
            P[0], P[1] = float(lo), float(hi)
            P[2] = np.where(np.arange(k) % 2, float(lo), float(hi))
            Q = rng.dirichlet(np.ones(k), n)
            Q[:k] = np.eye(k)
            p, q = P.astype(np.longdouble), Q.astype(np.longdouble)
            h = np.clip(p @ q.T, lo, hi)
            z = 1 - h
            mass = np.stack((x[..., 0] * z**2, 2 * x[..., 1] * h * z, x[..., 2] * h**2))
            post = mass / mass.sum(axis=0)
            a = (post[1] + 2 * post[2]) / h
            b = (2 * post[0] + post[1]) / z
            initial = rng.random(Q.shape) * 0.25
            P.flags.writeable = Q.flags.writeable = False
            for masked in (False, True):
                X = kernels.foldView(G, 1, 3, 1881) if masked else G
                keep = informative.copy()
                if masked:
                    keep &= ~foldMask((m, n), 1, 3, 1881)
                aa, bb = np.where(keep, a, 0), np.where(keep, b, 0)
                pa, pb = aa @ q, bb @ q
                den = p * pa + (1 - p) * pb
                expected = np.divide(p * pa, den, out=p.copy(), where=den > 0)
                expected = np.clip(expected, lo, hi)
                for weighted in (False, True):
                    u, w = (ids, weights) if weighted else (np.arange(m), np.ones(m))
                    active = u[w > 0]
                    ref_p = p.copy()
                    ref_p[active] = expected[active]
                    wp = w[:, None] * p[u]
                    ref_t = initial + aa[u].T @ wp + bb[u].T @ (w[:, None] - wp)
                    for threshold in (10**9, 0):
                        with self.subTest(
                            K=k, masked=masked, weighted=weighted, tiled=threshold == 0
                        ):
                            P1, T = P.copy(), initial.copy()
                            with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                                if weighted:
                                    kernels.batchW(X, P, P1, Q, T, ids, weights)
                                else:
                                    kernels.accelP(X, P, P1, Q, T)

                            # Normalize posteriors independently of the kernel's allele ratios
                            np.testing.assert_allclose(P1, ref_p, atol=3e-12, rtol=3e-12)
                            np.testing.assert_allclose(T, ref_t, atol=2e-9, rtol=3e-12)
                            np.testing.assert_array_equal(P1[3], P[3])
                            np.testing.assert_array_equal(T[-1], initial[-1])
                            if weighted:
                                np.testing.assert_array_equal(
                                    P1[ids[weights == 0]], P[ids[weights == 0]]
                                )
                            np.testing.assert_array_equal(P, p.astype(float))
                            np.testing.assert_array_equal(Q, q.astype(float))

    def test_tiled_em_preserves_repeated_updates_with_unbalanced_missingness(self):
        rng = np.random.default_rng(712)
        m, n, k = 389, 137, 5
        x = rng.integers(0, 3, (m, n), dtype=np.uint8)
        L = np.full((m, n, 3), 0.025, np.float32)
        np.put_along_axis(L, x[..., None], 0.95, axis=2)
        x[:, :68], x[127] = 9, 9
        L[:, :68], L[127] = np.float32(1 / 3), np.float32(1 / 3)
        P = rng.uniform(0.1, 0.9, (m, k))
        Q = rng.dirichlet(np.ones(k), n)
        t0 = rng.random(Q.shape)
        for G in (packGenotypes(x), kernels.likelihoodData(L)):
            for fixed in (False, True):
                fn = kernels.stepQ if fixed else kernels.accelP
                pr, tr = P.copy(), t0.copy()
                with patch.object(defaults, "EM_TILED_MIN_SAMPLES", 10**9):
                    fn(G, *(P, Q, tr) if fixed else (P, pr, Q, tr))
                with patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0):
                    for _ in range(3):
                        p, t = P.copy(), t0.copy()
                        fn(G, *(P, Q, t) if fixed else (P, p, Q, t))
                        np.testing.assert_allclose(p, pr, atol=1e-12, rtol=2e-13)
                        np.testing.assert_allclose(t, tr, atol=1e-10, rtol=2e-13)

    def test_tiled_em_matches_marker_reduction(self):
        for K in (2, 5, 10, 16, 17, 64, 128):
            with self.subTest(K=K):
                for kind in ("packed", "likelihood"):
                    with self.subTest(kind=kind):
                        G, P, Q, rng = makeEmFixture(kind, 259, 73, K)
                        ids = rng.permutation(P.shape[0]).astype(np.uint32)[:139]
                        weights = rng.integers(1, 5, ids.shape, dtype=np.uint32)
                        for masked in (False, True):
                            X = kernels.foldView(G, 0, 5, 1881) if masked else G
                            for fn in ("accelP", "batchW", "stepQ", "stepBatchW"):
                                initial = rng.random(Q.shape)
                                results = []
                                for threshold in (10**9, 0):
                                    p1, t = P.copy(), initial.copy()
                                    args = [P, Q, t] if fn.startswith("step") else [P, p1, Q, t]
                                    if "batch" in fn.lower():
                                        args.append(ids)
                                    if fn.endswith("W"):
                                        args.append(weights)
                                    with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                                        getattr(kernels, fn)(X, *args)
                                    results.append((p1, t))
                                np.testing.assert_allclose(
                                    results[0][0], results[1][0], atol=1e-12, rtol=2e-13
                                )
                                np.testing.assert_allclose(
                                    results[0][1], results[1][1], atol=1e-10, rtol=2e-13
                                )

    def test_fixed_likelihood_em_matches_stable_posterior_weights(self):
        m, n = 43, 137
        tiny = np.nextafter(np.float32(0), np.float32(1))
        edge = np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 0],
                [1 / 3] * 3,
                [tiny] * 3,
                [1, tiny, 0],
                [tiny, 0, 1],
                [0, tiny, 1],
                [tiny, tiny, 0],
                [tiny, 0, tiny],
                [0.49, 0.02, 0.49],
            ],
            dtype=np.float32,
        )
        L = edge[np.arange(m * n).reshape(m, n) % len(edge)]
        L[3], L[:, -1] = np.float32(1 / 3), np.float32(1 / 3)
        L.flags.writeable = False
        G = kernels.likelihoodData(L, check=False)
        ids = np.array([0, 1, *range(3, m, 2)], dtype=np.uint32)
        weights = np.arange(ids.size, dtype=np.uint32) % 4
        for k in (3, 17, 128):
            rng = np.random.default_rng(709 + k)
            P = rng.uniform(0.05, 0.95, (m, k))
            P[0], P[1] = 1e-5, 1.0 - 1e-5
            P[2] = np.where(np.arange(k) % 2, 1e-5, 1.0 - 1e-5)
            Q = rng.dirichlet(np.ones(k), n)
            Q[:k] = np.eye(k)
            p, q, x = P.astype(np.longdouble), Q.astype(np.longdouble), L.astype(np.longdouble)
            h = np.clip(p @ q.T, np.longdouble(1e-5), np.longdouble(1.0 - 1e-5))
            z = 1 - h
            w0, w1, w2 = x[..., 0] * z * z, 2 * x[..., 1] * h * z, x[..., 2] * h * h
            flat = np.all(x == x[..., :1], axis=2)
            den = np.where(flat, 1, w0 + w1 + w2)
            a, b = (w1 + 2 * w2) / (den * h), (2 * w0 + w1) / (den * z)
            a[flat], b[flat] = 0, 0
            initial = rng.random(Q.shape) * 0.25
            P.flags.writeable = Q.flags.writeable = False
            for masked in (False, True):
                X = kernels.foldView(G, 1, 3, 1881) if masked else G
                keep = ~foldMask((m, n), 1, 3, 1881) if masked else np.ones((m, n), bool)
                aa, bb = np.where(keep, a, 0), np.where(keep, b, 0)
                for weighted in (False, True):
                    u, w = (ids, weights) if weighted else (np.arange(m), np.ones(m))
                    wp = w[:, None] * p[u]
                    ref = initial + aa[u].T @ wp + bb[u].T @ (w[:, None] - wp)
                    first = None
                    for threshold in (10**9, 0):
                        for rep in range(3):
                            with self.subTest(
                                K=k,
                                masked=masked,
                                weighted=weighted,
                                tiled=threshold == 0,
                                repetition=rep,
                            ):
                                T = initial.copy()
                                with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                                    if weighted:
                                        kernels.stepBatchW(X, P, Q, T, ids, weights)
                                    else:
                                        kernels.stepQ(X, P, Q, T)

                                # The oracle retains precision in complements near the bounds
                                np.testing.assert_allclose(T, ref, atol=2e-9, rtol=5e-12)
                                if first is None:
                                    first = T.copy()
                                else:
                                    np.testing.assert_allclose(T, first, atol=1e-10, rtol=2e-13)
                                np.testing.assert_array_equal(P, p.astype(float))
                                np.testing.assert_array_equal(Q, q.astype(float))

    def test_tiled_em_handles_readonly_storage_and_both_tile_tails(self):
        for kind in ("packed", "likelihood"):
            with self.subTest(kind=kind):
                with tempfile.TemporaryDirectory() as dr:
                    tmp_path = Path(dr)
                    G, P, Q, _ = makeEmFixture(kind, 259, 16417, 16)
                    data = G["data"]
                    np.save(tmp_path / "data.npy", data)
                    mapped = np.load(tmp_path / "data.npy", mmap_mode="r")
                    for masked in (False, True):
                        X = {**G, "data": mapped, "mapped": True}
                        if masked:
                            X = kernels.foldView(X, 1, 3, 1881)
                        results = []
                        for threshold in (10**9, 0):
                            p, t = P.copy(), np.zeros_like(Q)
                            with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                                kernels.accelP(X, P, p, Q, t)
                            results.append((p, t))
                        np.testing.assert_allclose(
                            results[0][0], results[1][0], atol=1e-12, rtol=2e-13
                        )
                        np.testing.assert_allclose(
                            results[0][1], results[1][1], atol=1e-10, rtol=2e-13
                        )

    def test_tiled_likelihood_em_preserves_sample_offsets(self):
        G, P, Q, rng = makeEmFixture("likelihood", 9, 65_553, 3)
        ids = np.array([8, 0, 5, 2], dtype=np.uint32)
        weights = np.array([2, 0, 3, 1], dtype=np.uint32)
        initial = rng.random(Q.shape) * 0.25
        G["data"].flags.writeable = P.flags.writeable = Q.flags.writeable = False
        for weighted in (False, True):
            with self.subTest(weighted=weighted):
                results = []
                for threshold in (10**9, 0):
                    p, t = P.copy(), initial.copy()
                    with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                        if weighted:
                            kernels.batchW(G, P, p, Q, t, ids, weights)
                        else:
                            kernels.accelP(G, P, p, Q, t)
                    results.append((p, t))
                np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-12, rtol=2e-13)
                np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-10, rtol=2e-13)
                if weighted:
                    np.testing.assert_array_equal(
                        results[1][0][ids[weights == 0]], P[ids[weights == 0]]
                    )

    def test_likelihood_fold_counts_exclude_flat_entries(self):
        M, N, folds, seed = 41, 19, 3, 1881
        L = np.full((M, N, 3), np.float32(1 / 3), dtype=np.float32)
        L[0, ::3] = (0.8, 0.1, 0.1)
        L[-1, 1::3] = (0.8, 0.1, 0.1)
        informative = np.any(L != np.float32(1 / 3), axis=2)
        for fold in range(folds):
            training = ~foldMask((M, N), fold, folds, seed)
            expected = 2.0 * (informative & training).sum(axis=0)
            actual = np.empty(N)
            shared.countLikelihoodFold(L, actual, fold, folds, seed)
            np.testing.assert_array_equal(actual, expected)

    def test_tiled_likelihood_em_retains_empty_training_marker(self):
        G = kernels.likelihoodData(np.array([[[0.8, 0.1, 0.1]]], dtype=np.float32))
        P = np.array([[0.2, 0.4, 0.7]])
        Q = np.array([[0.2, 0.3, 0.5]])
        for fold in range(3):
            X, count = kernels.maskFold(G, fold, 3, 1881)
            if count[0] != 0:
                continue
            p, t = P.copy(), np.ones_like(Q)
            with patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0):
                kernels.accelP(X, P, p, Q, t)
                kernels.stepQ(X, P, Q, t)
            np.testing.assert_array_equal(p, P)
            np.testing.assert_array_equal(t, 1.0)
            break
        else:
            self.fail("Expected one fold to hold out the only observation")


### Check BLAS statistics, workspaces and threading
class BlasTest(unittest.TestCase):
    def test_wide_called_tiles_match_reference_with_two_threads(self):
        from fastmixture2.main import setThreads

        old = int(os.environ.get("OMP_NUM_THREADS", "1"))
        rng = np.random.default_rng(9021)
        m, n, k = 193, 1031, 3
        x = rng.integers(0, 3, (m, n + 3), dtype=np.uint8)
        x[::5, ::11] = 9
        g = packGenotypes(x)
        p = rng.uniform(0.2, 0.8, (m, k))
        q = rng.dirichlet(np.ones(k), n)
        h = p @ q.T
        obs = x[:, 3:] != 9
        d = np.where(obs, x[:, 3:], 0)
        s = np.where(obs, d / h - (2 - d) / (1 - h), 0)
        w = np.where(obs, d / h**2 + (2 - d) / (1 - h) ** 2, 0)
        ref_g = s.T @ p
        ref_h = np.einsum("ji,jk,jl->ikl", w, p, p)
        ref_l = np.sum(np.where(obs, d * np.log(h) + (2 - d) * np.log1p(-h), 0))
        try:
            setThreads(2)
            for scored in (False, True):
                out = np.empty_like(q)
                hh, gg = np.empty((n, k, k)), np.empty_like(q)
                ll = cpuSqp(g["data"], p, q, out, hh, gg, True, samples=n + 3, n0=3, score=scored)
                with self.subTest(scored=scored):
                    np.testing.assert_allclose(gg, ref_g, atol=3e-13, rtol=3e-13)
                    np.testing.assert_allclose(hh, ref_h, atol=3e-13, rtol=3e-13)
                    if scored:
                        np.testing.assert_allclose(ll, ref_l, atol=2e-8, rtol=2e-13)
        finally:
            setThreads(old)

    def test_mapped_read_ahead_preserves_maps_and_unsupported_fallback(self):
        for kind in ("packed", "likelihood"):
            G, P, Q, _ = makeEmFixture(kind, 139, 137, 5)
            gl = kernels.isLikelihood(G)
            if gl:
                G["data"][0], G["data"][1] = (0.5, 0.0, 0.5), np.float32(1 / 3)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "data.npy"
                np.save(path, G["data"])
                raw = np.load(path, mmap_mode="r")
                X = (
                    kernels.likelihoodData(raw, mapped=True, check=False)
                    if gl
                    else kernels.packedGenotypes(raw, len(Q), mapped=True)
                )
                if not gl:
                    X = {**X, "data": plink.packedFiles((raw[:71], raw[71:]))}
                for fold in (False, True):
                    H = kernels.foldView(X, 1, 3, 71) if fold else X
                    for fixed in (False, True):
                        for score in (False,) if gl else (False, True):
                            ref = None
                            for enabled in (False, sqp.PREFETCH):
                                S = functions.sqpState(P, Q, 31, 43, score=score)
                                p, q = np.empty_like(P), np.empty_like(Q)
                                with (
                                    self.subTest(
                                        kind=kind,
                                        fold=fold,
                                        fixed=fixed,
                                        score=score,
                                        enabled=enabled,
                                    ),
                                    patch.object(
                                        defaults, "CPU_READAHEAD_BYTES", 2 * mmap.PAGESIZE
                                    ),
                                    patch.object(sqp, "PREFETCH", enabled),
                                    patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update,
                                    patch.object(
                                        shared, "prefaultPacked", wraps=shared.prefaultPacked
                                    ) as touch,
                                ):
                                    ll = functions.sqpMap(
                                        H, P, Q, None if fixed else p, q, S, score=score
                                    )
                                    calls = [c for c in update.call_args_list if c.args[9]]
                                    self.assertTrue(calls)
                                    expected = defaults.CPU_READAHEAD_BYTES if enabled else 0
                                    self.assertTrue(
                                        all(c.kwargs["ahead"] == expected for c in calls)
                                    )
                                    self.assertEqual(touch.call_count, 0 if gl or enabled else 4)
                                    if ref is None:
                                        ref = p, q, ll
                                    if not fixed:
                                        np.testing.assert_allclose(p, ref[0], atol=2e-12, rtol=0)
                                    np.testing.assert_allclose(q, ref[1], atol=2e-12, rtol=0)
                                    if score:
                                        self.assertAlmostEqual(ll, ref[2], delta=2e-9)

    def test_prefetch_bounds_cover_packed_partitions_and_gl_offsets(self):
        for kind in ("packed", "likelihood"):
            G, _, Q, _ = makeEmFixture(kind, 17, 1031, 5)
            gl = kernels.isLikelihood(G)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "data.npy"
                np.save(path, G["data"])
                raw = np.load(path, mmap_mode="r")
                X = (
                    kernels.likelihoodData(raw, mapped=True, check=False)
                    if gl
                    else kernels.packedGenotypes(
                        plink.packedFiles((raw[:7], raw[7:])), len(Q), mapped=True
                    )
                )
                args = (None if gl else kernels.nativeData(X), raw if gl else None, gl, len(Q))
                for b, e in ((0, 17), (6, 9), (17, 17)):
                    for lo, hi in ((0, 1031), (3, 9), (1027, 1031), (3, 3)):
                        for cap in (0, mmap.PAGESIZE - 1, mmap.PAGESIZE, 2 * mmap.PAGESIZE):
                            used = sqp.prefetch(
                                *args, b, e, lo, hi, cap, rows=kernels.packedRows(X)
                            )
                            self.assertGreaterEqual(used, 0)
                            self.assertLessEqual(used, cap)
                            if b == e or lo == hi or cap < mmap.PAGESIZE or not sqp.PREFETCH:
                                self.assertEqual(used, 0)
                for b, e, lo, hi, cap in (
                    (-1, 1, 0, 1, 4096),
                    (0, 18, 0, 1, 4096),
                    (0, 1, -1, 1, 4096),
                    (0, 1, 0, 1032, 4096),
                    (0, 1, 0, 1, -1),
                ):
                    with self.assertRaises(ValueError):
                        sqp.prefetch(*args, b, e, lo, hi, cap, rows=kernels.packedRows(X))
                np.testing.assert_array_equal(raw, G["data"])

    def test_mapped_q_prefault_preserves_maps_and_skips_other_storage(self):
        G, P, Q, _ = makeEmFixture("packed", 139, 137, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "packed.bin"
            path.write_bytes(G["data"].tobytes())
            raw = np.memmap(path, np.uint8, "r", shape=G["data"].shape)
            G = kernels.packedGenotypes(raw, Q.shape[0], mapped=True)
            S = functions.sqpState(P, Q, 31, 43)
            S["split"] = False
            p, q, pr, qr = (np.empty_like(P), np.empty_like(Q), np.empty_like(P), np.empty_like(Q))
            with patch.object(shared, "prefaultPacked"):
                functions.sqpMap(G, P, Q, pr, qr, S)
            with patch.object(shared, "prefaultPacked", wraps=shared.prefaultPacked) as touch:
                functions.sqpMap(G, P, Q, p, q, S)
                self.assertEqual(
                    [(x.args[1], x.args[2]) for x in touch.call_args_list],
                    [(0, 43), (43, 86), (86, 129), (129, 137)],
                )
                np.testing.assert_array_equal(p, pr)
                np.testing.assert_array_equal(q, qr)
                touch.reset_mock()
                full = functions.sqpState(P, Q, 31, Q.shape[0])
                functions.sqpMap(G, P, Q, p, q, full)
                touch.assert_not_called()
                markers = np.arange(P.shape[0], dtype=np.uint32)
                weights = np.ones(markers.size, dtype=np.uint32)
                functions.sqpMap(G, P, Q, p, q, S, markers=markers, weights=weights)
                touch.assert_not_called()
                for mapped, writable in ((False, False), (True, True)):
                    X = G["data"].copy()
                    X.flags.writeable = writable
                    H = kernels.packedGenotypes(X, Q.shape[0], mapped=mapped)
                    functions.sqpMap(H, P, Q, p, q, S)
                    touch.assert_not_called()
                H, a, b, _ = makeEmFixture("likelihood", 139, 137, 5)
                with patch.object(sqp, "updateBlas"):
                    functions.sqpMap(H, a, b, p, q, S)
                touch.assert_not_called()
                scored = functions.sqpState(P, Q, 31, 43, score=True)
                functions._sqpScore(G, P, Q, scored)
                touch.reset_mock()
                functions.sqpMap(G, P, Q, p, q, scored)
                touch.assert_not_called()

    def test_packed_prefault_covers_partitioned_rows_and_wide_sample_windows(self):
        rng = np.random.default_rng(1861)
        B = rng.integers(0, 256, (17, 20_003), dtype=np.uint8)
        B.flags.writeable = False
        X = plink.packedFiles((B[:1], B[1:9], B[9:]))
        for b, e in ((0, 1), (3, 4), (3, 4099), (11, 80_009)):
            shared.prefaultPacked(B, b, e)
            shared.prefaultPacked(None, b, e, rows=X["rows"])
        np.testing.assert_array_equal(np.vstack(X["parts"]), B)

    def test_q_advice_restores_normal_before_p_and_after_failure(self):
        G, P, Q, _ = makeEmFixture("packed", 43, 37, 5)
        S = functions.sqpState(P, Q, 17, 13)
        p, q, pr, qr = np.empty_like(P), np.empty_like(Q), np.empty_like(P), np.empty_like(Q)
        with patch.object(plink, "mappedAdvice"):
            functions.sqpMap(G, P, Q, pr, qr, S)
        events = []
        fn = sqp.updateBlas

        def advise(X, lib, name):
            self.assertIs(X, G["data"])
            self.assertIs(lib, np)
            events.append(name)

        def update(*args, **kwargs):
            events.append("q" if args[9] else "p")
            return fn(*args, **kwargs)

        with (
            patch.object(plink, "mappedAdvice", side_effect=advise),
            patch.object(sqp, "updateBlas", side_effect=update),
        ):
            functions.sqpMap(G, P, Q, p, q, S)
            self.assertEqual(events, ["MADV_RANDOM", "q", "q", "q", "MADV_NORMAL", "p", "p", "p"])
            np.testing.assert_allclose(p, pr, atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(q, qr, atol=2e-12, rtol=2e-12)
            S = functions.sqpState(P, Q, 17, 13, score=True)
            functions._sqpScore(G, P, Q, S)
            events.clear()
            functions.sqpMap(G, P, Q, p, q, S)
            self.assertEqual(events, ["p", "p", "p"])
            events.clear()
            full = functions.sqpState(P, Q, 17, Q.shape[0])
            functions.sqpMap(G, P, Q, p, q, full)
            self.assertEqual(events, ["q", "p", "p", "p"])

        def fail(*args, **kwargs):
            events.append("q")
            raise RuntimeError("statistics failed")

        events.clear()
        with (
            patch.object(plink, "mappedAdvice", side_effect=advise),
            patch.object(sqp, "updateBlas", side_effect=fail),
            self.assertRaisesRegex(RuntimeError, "statistics failed"),
        ):
            functions.sqpMap(G, P, Q, p, q, S)
        self.assertEqual(events, ["MADV_RANDOM", "q", "MADV_NORMAL"])

    def test_outer_products_are_fresh_and_match_allocation_fallback(self):
        for kind in ("packed", "likelihood"):
            for k in (1, 2, 5, 10, 16, 32, 64, 128):
                G, P, Q, _ = makeEmFixture(kind, 139, 137, k)
                G["data"].flags.writeable = False
                gl = kernels.isLikelihood(G)
                data = (None, G["data"]) if gl else (G["data"], None)
                pool, work = sqp.blasWorkspace(k, P.shape[0], Q.shape[0])
                B = functions.simplexBasis(k)
                for q_side in (False, True):
                    args = B, work, q_side, gl, Q.shape[0]
                    shape = Q.shape if q_side else P.shape
                    out, ref = np.empty(shape), np.empty(shape)
                    H, H0 = np.empty((*shape, k)), np.empty((*shape, k))
                    g, g0 = np.empty(shape), np.empty(shape)
                    for changed in (False, True):
                        if changed:
                            P[:] = 1.0 - P
                            Q[:] = np.roll(Q, 1, axis=1)
                        P.flags.writeable = Q.flags.writeable = False
                        with (
                            self.subTest(kind=kind, K=k, q_side=q_side, changed=changed),
                            pool.limit(limits=1, user_api="blas"),
                        ):
                            with patch.object(np, "empty", wraps=np.empty) as alloc:
                                sqp.updateBlas(*data, P, Q, out, H, g, *args, split=False)
                            nr = P.shape[0] if q_side else Q.shape[0]
                            size = nr * k * (k + 1) // 2 * 8
                            cached = (not q_side or k >= 16) and work.nbytes + size <= 64 << 20
                            self.assertEqual(alloc.call_count, int(cached))
                            if cached:
                                self.assertEqual(alloc.call_args.args[0], (nr, k * (k + 1) // 2))
                            with patch.object(np, "empty", side_effect=MemoryError):
                                sqp.updateBlas(*data, P, Q, ref, H0, g0, *args, split=False)
                            np.testing.assert_allclose(H, H0, atol=3e-12, rtol=3e-12)
                            np.testing.assert_allclose(g, g0, atol=3e-12, rtol=3e-12)
                            np.testing.assert_allclose(out, ref, atol=3e-12, rtol=3e-12)
                        P.flags.writeable = Q.flags.writeable = True

    def test_outer_products_respect_worker_memory_and_weighted_rows(self):
        for kind in ("packed", "likelihood"):
            for k in (5, 16):
                G, P, Q, _ = makeEmFixture(kind, 139, 137, k)
                gl = kernels.isLikelihood(G)
                data = (None, G["data"]) if gl else (G["data"], None)
                pool, work = sqp.blasWorkspace(k, P.shape[0], Q.shape[0])
                B = functions.simplexBasis(k)
                wide = np.empty((work.shape[0], (64 << 20) // (8 * work.shape[0]) + 1))
                ids = np.arange(0, P.shape[0], 2, dtype=np.uint32)
                weights = np.arange(ids.size, dtype=np.uint32) % 3
                p = P.copy()
                for q_side in (False, True):
                    P = p.copy()
                    shape = Q.shape if q_side else P.shape
                    out, ref = np.empty(shape), np.empty(shape)
                    H, H0 = np.empty((*shape, k)), np.empty((*shape, k))
                    g, g0 = np.empty(shape), np.empty(shape)
                    with (
                        self.subTest(kind=kind, K=k, q_side=q_side),
                        pool.limit(limits=1, user_api="blas"),
                    ):
                        sqp.updateBlas(*data, P, Q, ref, H0, g0, B, work, q_side, gl, Q.shape[0])
                        with patch.object(np, "empty", side_effect=AssertionError("Cache budget")):
                            sqp.updateBlas(*data, P, Q, out, H, g, B, wide, q_side, gl, Q.shape[0])
                        np.testing.assert_allclose(H, H0, atol=3e-12, rtol=3e-12)
                        np.testing.assert_allclose(g, g0, atol=3e-12, rtol=3e-12)
                        np.testing.assert_allclose(out, ref, atol=3e-12, rtol=3e-12)
                        P[ids[weights == 0]] = np.nan
                        P.flags.writeable = Q.flags.writeable = False
                        for cached in (True, False):
                            with patch.object(
                                np,
                                "empty",
                                wraps=np.empty,
                                side_effect=None if cached else MemoryError,
                            ) as alloc:
                                sqp.updateBlas(
                                    *data,
                                    P,
                                    Q,
                                    out,
                                    H,
                                    g,
                                    B,
                                    work,
                                    q_side,
                                    gl,
                                    Q.shape[0],
                                    markers=ids,
                                    weights=weights,
                                )
                            self.assertEqual(alloc.call_count, int(not q_side))
                            active = np.arange(Q.shape[0]) if q_side else ids[weights > 0]
                            self.assertTrue(np.isfinite(out[active]).all())
                            if cached:
                                ref[:], H0[:], g0[:] = out, H, g
                            else:
                                np.testing.assert_allclose(
                                    H[active], H0[active], atol=3e-12, rtol=3e-12
                                )
                                np.testing.assert_allclose(
                                    g[active], g0[active], atol=3e-12, rtol=3e-12
                                )
                                np.testing.assert_allclose(
                                    out[active], ref[active], atol=3e-12, rtol=3e-12
                                )
                        P.flags.writeable = Q.flags.writeable = True

    def test_large_p_product_cache_is_bounded_exact_and_fresh(self):
        for kind in ("packed", "likelihood"):
            for k, n in ((64, 4099), (128, 1031)):
                G, P, Q, _ = makeEmFixture(kind, 67, n, k)
                G["data"].flags.writeable = False
                gl = kernels.isLikelihood(G)
                data = (None, G["data"]) if gl else (G["data"], None)
                pool, work = sqp.blasWorkspace(k, len(P), n, limit=512 << 20)
                B = functions.simplexBasis(k)
                ids = np.arange(len(P), dtype=np.uint32)
                weights = ids % 4
                P[weights == 0] = np.nan
                P.flags.writeable = False
                active = weights > 0
                for changed in (False, True):
                    if changed:
                        Q = np.roll(Q, 1, axis=1)
                    Q.flags.writeable = False
                    ref = None
                    for limit in (64 << 20, 512 << 20, work.nbytes):
                        out = P.copy()
                        H, g = np.full((len(P), k, k), np.nan), np.full_like(P, np.nan)
                        with (
                            self.subTest(kind=kind, K=k, changed=changed, limit=limit),
                            pool.limit(limits=1, user_api="blas"),
                            patch.object(np, "empty", wraps=np.empty) as alloc,
                        ):
                            sqp.updateBlas(
                                *data,
                                P,
                                Q,
                                out,
                                H,
                                g,
                                B,
                                work,
                                False,
                                gl,
                                n,
                                markers=ids,
                                weights=weights,
                                limit=limit,
                                fold=1,
                                folds=3,
                                seed=71,
                            )
                        self.assertEqual(alloc.call_count, int(limit == 512 << 20))
                        if alloc.call_count:
                            shape = alloc.call_args.args[0]
                            self.assertEqual(shape, (n, k * (k + 1) // 2))
                            self.assertLessEqual(work.nbytes + np.prod(shape) * 8, limit)
                        values = out[active], H[active], g[active]
                        for a in values:
                            self.assertTrue(np.isfinite(a).all())
                        if ref is None:
                            ref = tuple(a.copy() for a in values)
                        else:
                            for a, b in zip(values, ref, strict=True):
                                np.testing.assert_allclose(a, b, atol=3e-12, rtol=3e-12)
                        np.testing.assert_array_equal(out[~active], P[~active])

    def test_maps_select_product_budgets_without_changing_projection(self):
        for kind in ("packed", "likelihood"):
            for k in (5, 32, 64):
                G, P, Q, _ = makeEmFixture(kind, 67, 73, k)
                for fixed in (False, True):
                    S = functions.sqpState(P[:0] if fixed else P, Q, 17, 13, fixed=fixed)
                    out = None if fixed else np.empty_like(P)
                    with (
                        self.subTest(kind=kind, K=k, fixed=fixed),
                        patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update,
                    ):
                        functions.sqpMap(G, P, Q, out, np.empty_like(Q), S)
                    calls = [c for c in update.call_args_list if not c.args[9]]
                    self.assertEqual(bool(calls), not fixed)
                    for c in calls:
                        limit = 512 << 20 if k >= 64 else 64 << 20
                        self.assertEqual(c.kwargs["limit"], limit)

    def test_single_tile_skips_unused_product_cache(self):
        for k in (5, 16):
            for q_side in (False, True):
                m, n = (139, 7) if q_side else (63, 137)
                G, P, Q, _ = makeEmFixture("packed", m, n, k)
                pool, work = sqp.blasWorkspace(k, m, n)
                B = functions.simplexBasis(k)
                shape = Q.shape if q_side else P.shape
                out, H, g = np.empty(shape), np.empty((*shape, k)), np.empty(shape)
                with (
                    self.subTest(K=k, q_side=q_side),
                    pool.limit(limits=1, user_api="blas"),
                    patch.object(np, "empty", side_effect=AssertionError("Unused cache")),
                ):
                    sqp.updateBlas(G["data"], None, P, Q, out, H, g, B, work, q_side, False, n)
                self.assertTrue(np.isfinite(out).all())

    def test_balanced_q_tiles_preserve_sharded_scores_and_statistics(self):
        for n in (157, 626, 2504):
            G, P, Q, _ = makeEmFixture("packed", 131, n, 5)
            G["data"].flags.writeable = False
            pool, work = sqp.blasWorkspace(5, 131, n, fixed=True, score=True)
            B = functions.simplexBasis(5)
            result = []
            for c in (n, 53):
                out, H, g = np.empty_like(Q), np.empty((n, 5, 5)), np.empty_like(Q)
                ll = 0.0
                with pool.limit(limits=1, user_api="blas"):
                    for b in range(0, n, c):
                        e = min(b + c, n)
                        ll += sqp.updateBlas(
                            G["data"],
                            None,
                            P,
                            Q[b:e],
                            out[b:e],
                            H[b:e],
                            g[b:e],
                            B,
                            work,
                            True,
                            False,
                            n,
                            n0=b,
                            score=True,
                        )
                result.append((out, H, g))
                np.testing.assert_allclose(
                    ll, kernels.loglikeMissing(G, P, Q), atol=2e-8, rtol=2e-13
                )
            for a, b in zip(*result, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-10)

    def test_all_components_and_panel_sizes_use_blas(self):
        for k in (2, 3, 4, 5, 6, 7, 8, 16, 128):
            for n in (1, 33, 63, 64, 137, 256):
                for fixed in (False, True):
                    with self.subTest(K=k, N=n, fixed=fixed):
                        p, q = np.empty((19, k)), np.empty((n, k))
                        S = functions.sqpState(p, q, fixed=fixed)
                        self.assertIsNotNone(S["blas"])
                        self.assertEqual(S["hp"] is None, fixed)
                        self.assertLessEqual(
                            S["blas"][1].nbytes, defaults.SQP_MARKER_WORKSPACE_BYTES
                        )

    def test_scratch_is_bounded_independently_of_panel_size(self):
        limit = 20 << 20
        for k in (8, 32, 128):
            for fixed in (False, True):
                with self.subTest(K=k, fixed=fixed):
                    _, small = sqp.blasWorkspace(k, 513, 1_021, fixed, limit)
                    _, large = sqp.blasWorkspace(k, 10_000_000, 1_000_000, fixed, limit)
                    self.assertLessEqual(large.nbytes, limit)
                    self.assertEqual(small.shape[1], large.shape[1])
                    _, full = sqp.blasWorkspace(k, 2**31 - 1, 2**31 - 1, fixed, limit)
                    self.assertLessEqual(full.nbytes, limit)
                    self.assertEqual(large.shape, full.shape)
        with self.assertRaises(ValueError):
            sqp.blasWorkspace(128, 513, 1_021, limit=1)
        for k, m, n in ((0, 19, 23), (129, 19, 23), (8, -1, 23), (8, 19, 0)):
            with self.assertRaises(ValueError):
                sqp.blasWorkspace(k, m, n)

    def test_statistics_match_float64_shards_masks_and_tile_tails(self):
        for k in (1, 2, 3, 4, 5, 6, 7, 8, 17, 32, 128):
            for kind in ("packed", "likelihood"):
                G, P, Q, _ = makeEmFixture(kind, 259, 269, k)
                gl = kernels.isLikelihood(G)
                h = np.clip(P @ Q.T, 1e-5 if gl else 1e-10, 1 - (1e-5 if gl else 1e-10))
                if gl:
                    l0, l1, l2 = G["data"].astype(float).transpose(2, 0, 1)
                    a, u = l0 - 2 * l1 + l2, 1 - h
                    den = np.maximum(l0 * u**2 + 2 * l1 * h * u + l2 * h**2, 1e-300)
                    s = (2 * (l1 - l0) + 2 * a * h) / den
                    w = s**2 - 2 * a / den
                    obs = (l0 != l1) | (l1 != l2)
                else:
                    d = _unpack(G).astype(float)
                    s = d / h - (2 - d) / (1 - h)
                    w = d / h**2 + (2 - d) / (1 - h) ** 2
                    obs = d != 9
                for masked in (False, True):
                    f = 1 if masked else -1
                    keep = obs & ~foldMask(h.shape, f, 3, 1881)
                    z, t = np.where(keep, s, 0), np.where(keep, w, 0)
                    data = G["data"]
                    data.flags.writeable = False
                    for q_side in (False, True):
                        with self.subTest(K=k, kind=kind, masked=masked, q_side=q_side):
                            p, q = (P, Q[3:264]) if q_side else (P[5:254], Q)
                            rows = slice(3, 264) if q_side else slice(5, 254)
                            x = P if q_side else Q
                            g_ref = ((z.T if q_side else z) @ x)[rows]
                            h_ref = np.einsum(
                                "ij,jk,jl->ikl", (t.T if q_side else t)[rows], x, x, optimize=True
                            )
                            out = np.empty_like(q if q_side else p)
                            H, grad = np.empty((out.shape[0], k, k)), np.empty_like(out)
                            cpuSqp(
                                data if q_side else data[5:254],
                                p,
                                q,
                                out,
                                H,
                                grad,
                                q_side=q_side,
                                gl=gl,
                                samples=269,
                                n0=3 if q_side else 0,
                                m0=0 if q_side else 5,
                                fold=f,
                                folds=3,
                                seed=1881,
                            )
                            np.testing.assert_allclose(H, h_ref, atol=2e-10, rtol=2e-12)
                            np.testing.assert_allclose(grad, g_ref, atol=2e-11, rtol=2e-12)

    def test_called_statistics_cover_packed_bytes_offsets_and_scored_tails(self):
        m, samples = 67, 132
        b = (samples + 3) // 4
        data = np.empty(m * b + 1, np.uint8)[1:].reshape(m, b)
        data[:] = np.arange(m * b).reshape(m, b).astype(np.uint8)
        data[-1] = 0x55
        data.flags.writeable = False
        cols = np.arange(samples)
        codes = (data[:, cols // 4] >> (2 * (cols % 4))) & 3
        d = np.array([2, 9, 1, 0])[codes].astype(float)
        rng = np.random.default_rng(849)
        for k in (1, 3):
            P = rng.uniform(0.1, 0.9, (m, k))
            Q = rng.dirichlet(np.ones(k), samples)
            if k == 1:
                P[:2, 0] = (5e-11, 1.0 - 5e-11)
            P.flags.writeable = Q.flags.writeable = False
            B = functions.simplexBasis(k)
            sizes = (129,) if k == 1 else (1, 3, 4, 5, 7, 8, 9, 63, 64, 65, 127, 128, 129)
            for start, n in enumerate(sizes):
                n0 = start % 4
                q = Q[n0 : n0 + n]
                x = d[:, n0 : n0 + n]
                h = P @ q.T
                r = np.clip(h, 1e-10, 1.0 - 1e-10)
                s = np.where(x == 9, 0.0, x / r - (2.0 - x) / (1.0 - r))
                w = np.where(x == 9, 0.0, x / r**2 + (2.0 - x) / (1.0 - r) ** 2)
                v = np.where(x > 0, h, 1.0 - h) * np.where(x > 1, h, 1.0 - h)
                ref = np.log(np.where(x == 9, 1.0, v)).sum()
                for q_side, score in ((False, False), (True, False), (True, True)):
                    with self.subTest(K=k, n0=n0, N=n, q_side=q_side, score=score):
                        a, z = (P, q) if q_side else (q, P)
                        ref_h = np.einsum("ij,jk,jl->ikl", w.T if q_side else w, a, a)
                        ref_g = (s.T if q_side else s) @ a
                        H = np.empty((z.shape[0], k, k))
                        grad = np.empty_like(z)
                        pool, work = sqp.blasWorkspace(k, m, n, fixed=q_side, score=score)
                        with pool.limit(limits=1, user_api="blas"):
                            ll = sqp.updateBlas(
                                data,
                                None,
                                P,
                                q,
                                np.empty_like(z),
                                H,
                                grad,
                                B,
                                work,
                                q_side,
                                False,
                                samples,
                                n0=n0,
                                score=score,
                            )
                        np.testing.assert_allclose(H, ref_h, atol=2e-10, rtol=2e-12)
                        np.testing.assert_allclose(grad, ref_g, atol=2e-10, rtol=2e-12)
                        if score:
                            np.testing.assert_allclose(ll, ref, atol=2e-8, rtol=2e-13)
                        else:
                            self.assertIsNone(ll)

    def test_called_statistics_match_float64_algebra_at_clipped_bounds(self):
        for k in (2, 8):
            G, P, Q, _ = makeEmFixture("packed", 131, 137, k)
            G = _unpack(G)
            P[:4] = np.array([0.0, 1e-12, 1.0 - 1e-12, 1.0])[:, None]
            Q[:k] = np.eye(k)
            G[:4] = np.arange(Q.shape[0]) % 3
            G[4] = 9
            G[:, 9] = 9
            h = np.clip(P @ Q.T, 1e-10, 1.0 - 1e-10)
            d = G.astype(np.float64)
            s = np.where(G == 9, 0.0, d / h - (2.0 - d) / (1.0 - h))
            w = np.where(G == 9, 0.0, d / h**2 + (2.0 - d) / (1.0 - h) ** 2)
            pool, work = sqp.blasWorkspace(k, P.shape[0], Q.shape[0])
            B = functions.simplexBasis(k)
            L = np.empty((0, 0, 3), np.float32)
            g = packGenotypes(G)["data"]
            for q_side in (False, True):
                with self.subTest(K=k, q_side=q_side):
                    x = P if q_side else Q
                    a = Q if q_side else P
                    z = w.T if q_side else w
                    ref_h = np.einsum("ij,jk,jl->ikl", z, x, x)
                    ref_g = (s.T if q_side else s) @ x
                    H = np.empty((a.shape[0], k, k))
                    grad = np.empty_like(a)
                    with pool.limit(limits=1, user_api="blas"):
                        sqp.updateBlas(
                            g,
                            L,
                            P,
                            Q,
                            np.empty_like(a),
                            H,
                            grad,
                            B,
                            work,
                            q_side,
                            False,
                            Q.shape[0],
                        )
                    np.testing.assert_allclose(H, ref_h, atol=2e-10, rtol=2e-12)
                    np.testing.assert_allclose(grad, ref_g, atol=2e-10, rtol=2e-12)
                    i = 9 if q_side else 4
                    np.testing.assert_array_equal(H[i], 0.0)
                    np.testing.assert_array_equal(grad[i], 0.0)

    def test_signed_likelihood_statistics_match_float64_algebra_with_fold_masks(self):
        for k in (3, 8):
            G, P, Q, _ = makeEmFixture("likelihood", 73, 141, k)
            L = G["data"]
            P[0] = 0.5
            L[0] = [0.49, 0.02, 0.49]
            pool, work = sqp.blasWorkspace(k, P.shape[0], Q.shape[0])
            B = functions.simplexBasis(k)
            for masked in (False, True):
                f = 1 if masked else -1
                h = np.clip(P @ Q.T, 1e-5, 1.0 - 1e-5)
                u = 1.0 - h
                l0, l1, l2 = L.astype(np.float64).transpose(2, 0, 1)
                a = l0 - 2.0 * l1 + l2
                den = np.maximum(l0 * u**2 + 2.0 * l1 * h * u + l2 * h**2, 1e-300)
                s = (2.0 * (l1 - l0) + 2.0 * a * h) / den
                w = s**2 - 2.0 * a / den
                keep = ~foldMask(L.shape[:2], f, 3, 1881) & ~np.all(L == L[..., :1], axis=2)
                self.assertTrue(np.any(w[keep] < 0.0))
                s, w = np.where(keep, s, 0.0), np.where(keep, w, 0.0)
                for q_side in (False, True):
                    with self.subTest(K=k, masked=masked, q_side=q_side):
                        x = P if q_side else Q
                        target = Q if q_side else P
                        ref_h = np.einsum("ij,jk,jl->ikl", w.T if q_side else w, x, x)
                        ref_g = (s.T if q_side else s) @ x
                        H = np.empty((target.shape[0], k, k))
                        grad = np.empty_like(target)
                        with pool.limit(limits=1, user_api="blas"):
                            sqp.updateBlas(
                                np.empty((0, 0), np.uint8),
                                L,
                                P,
                                Q,
                                np.empty_like(target),
                                H,
                                grad,
                                B,
                                work,
                                q_side,
                                True,
                                Q.shape[0],
                                fold=f,
                                folds=3,
                                seed=1881,
                            )
                        np.testing.assert_allclose(H, ref_h, atol=2e-10, rtol=2e-12)
                        np.testing.assert_allclose(grad, ref_g, atol=2e-10, rtol=2e-12)

    def test_maps_preserve_modes_with_readonly_storage_and_small_shards(self):
        for k in (1, 2, 3, 4, 7, 8, 16, 64, 128):
            for kind in ("packed", "likelihood"):
                for masked in (False, True):
                    with tempfile.TemporaryDirectory() as dr:
                        G, P, Q, _ = makeEmFixture(kind, 259, 269, k)
                        X = kernels.maskFold(G, 1, 3, 1881)[0] if masked else G
                        data = X["data"]
                        np.save(Path(dr) / "data.npy", data)
                        data = np.load(Path(dr) / "data.npy", mmap_mode="r")
                        X = {**X, "data": data, "mapped": True}
                        for mode in ("unsupervised", "projection", "supervised"):
                            y = None
                            if mode == "supervised":
                                y = np.zeros(Q.shape[0], np.uint8)
                                y[::11] = 1
                                kernels.superQ(Q, y)
                            fixed = mode == "projection"
                            S = functions.sqpState(P, Q, 73, 65, fixed=fixed)
                            p, pr = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                            q, qr = np.empty_like(Q), np.empty_like(Q)
                            functions.sqpMap(
                                X, P, Q, pr, qr, functions.sqpState(P, Q, fixed=fixed), y
                            )
                            with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update:
                                functions.sqpMap(X, P, Q, p, q, S, y)
                            with self.subTest(K=k, kind=kind, masked=masked, mode=mode):
                                self.assertTrue(any(c.args[9] for c in update.call_args_list))
                                self.assertEqual(
                                    any(not c.args[9] for c in update.call_args_list), not fixed
                                )
                                if not fixed:
                                    np.testing.assert_allclose(p, pr, atol=2e-11, rtol=2e-10)
                                np.testing.assert_allclose(q, qr, atol=2e-11, rtol=2e-10)
                                if y is not None:
                                    np.testing.assert_array_equal(q[y > 0], Q[y > 0])

    def test_supervised_map_skips_fixed_shards_and_updates_p_with_current_q(self):
        for k in (3, 17):
            for kind in ("packed", "likelihood"):
                for full in (False, True):
                    with self.subTest(K=k, kind=kind, full=full):
                        G, P, Q, _ = makeEmFixture(kind, 73, 69, k)
                        y = np.zeros(Q.shape[0], np.uint8)
                        y[:32] = np.arange(32) % k + 1
                        y[32 : 64 : 1 if full else 2] = 2
                        y[64:] = 1
                        kernels.superQ(Q, y)
                        S = functions.sqpState(P, Q, 29, 32)
                        p, pr = np.empty_like(P), np.empty_like(P)
                        q, qr = np.full_like(Q, np.nan), np.empty_like(Q)
                        functions.sqpMap(G, P, Q, pr, qr, functions.sqpState(P, Q), y)
                        qs, ps = [], []
                        fn = sqp.updateBlas

                        def update(*args, **kwargs):
                            if args[9]:
                                qs.append((kwargs["n0"], args[3].shape[0]))
                            else:
                                ps.append(args[3].copy())
                            return fn(*args, **kwargs)

                        with patch.object(sqp, "updateBlas", side_effect=update):
                            functions.sqpMap(G, P, Q, p, q, S, y)
                        self.assertEqual(qs, [] if full else [(33, 31)])
                        self.assertEqual(len(ps), 3)
                        np.testing.assert_array_equal(q[y > 0], Q[y > 0])
                        np.testing.assert_allclose(q, qr, atol=2e-11, rtol=2e-10)
                        np.testing.assert_allclose(p, pr, atol=2e-11, rtol=2e-10)
                        for q1 in ps:
                            np.testing.assert_array_equal(q1, q)

    def test_nested_blas_preserves_workers_and_restores_limits(self):
        G, P, Q, _ = makeEmFixture("packed", 131, 137, 8)
        S = functions.sqpState(P, Q, fixed=True)
        pool = S["blas"][0]
        fn = sqp.updateBlas
        lib = ct.CDLL(shared.__file__)
        addr = ct.cast(lib.omp_get_max_threads, ct.c_void_p).value
        n = lib.omp_get_max_threads()

        def scan(*args, **kwargs):
            for p in pool.lib_controllers:
                if p.user_api != "blas":
                    continue
                if p.internal_api == "openblas" and p.threading_layer == "openmp":
                    ptr = getattr(p.dynlib, "omp_get_max_threads", None)
                    if ptr is not None and ct.cast(ptr, ct.c_void_p).value == addr:
                        # Shared OpenMP retains the outer team and disables nesting
                        self.assertEqual(p.num_threads, n)
                        self.assertEqual(lib.omp_get_max_active_levels(), 1)
                        continue
                self.assertEqual(p.num_threads, 1)
            _, work = sqp.blasWorkspace(8, 513, 513)
            self.assertEqual(work.shape[0], nt)
            return fn(*args, **kwargs)

        with pool.limit(limits=2, user_api="blas"):
            before = pool.info()
            _, work = sqp.blasWorkspace(8, 513, 513)
            nt = work.shape[0]
            with patch.object(sqp, "updateBlas", side_effect=scan):
                functions.sqpMap(G, P, Q, None, np.empty_like(Q), S)
            self.assertEqual(pool.info(), before)
            with patch.object(sqp, "updateBlas", side_effect=RuntimeError("test")):
                with self.assertRaises(RuntimeError):
                    functions.sqpMap(G, P, Q, None, np.empty_like(Q), S)
            self.assertEqual(pool.info(), before)

    def test_boundary_and_empty_rows_preserve_sharded_updates(self):
        G, P, Q, _ = makeEmFixture("packed", 131, 137, 8)
        G = _unpack(G)
        P[:2] = 1e-5
        P[2:4] = 1 - 1e-5
        Q[:8] = np.eye(8)
        G[4] = 9
        G[:, 9] = 9
        X = packGenotypes(G)
        maps = []
        for m, n in ((131, 137), (73, 65)):
            S = functions.sqpState(P, Q, m, n)
            p, q = np.empty_like(P), np.empty_like(Q)
            functions.sqpMap(X, P, Q, p, q, S)
            maps.append((p, q))
            np.testing.assert_array_equal(p[4], P[4])
            assertValid(p, q)
        for a, b in zip(maps[0], maps[1], strict=True):
            # Extreme rows amplify reordered sums in the QP solve
            np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
        like = [kernels.loglikeMissing(X, p, q) for p, q in maps]

        # Sharding accuracy is independent of the stopping tolerance
        tol = 1e-9 * np.count_nonzero(G != 9)
        self.assertLess(abs(like[0] - like[1]), tol)


if __name__ == "__main__":
    unittest.main()
