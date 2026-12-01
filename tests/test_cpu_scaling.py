"""Regression tests for tiled CPU SQP, EM, and BLAS kernels."""

__author__ = "Jonas Meisner"

import ctypes as ct
import errno
import io
import mmap
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    calledToLikelihood,
    cpuSqp,
    fakeCupy,
    foldMask,
    makeEmFixture,
    packGenotypes,
    readonlyMemmap,
    sharedAls,
    threadLimit,
)

from fastmixture2 import defaults, em, functions, gpu, kernels, plink, shared, sqp, utils
from fastmixture2 import fastmixture2 as app


### Compare tiled CPU SQP and EM maps across storage layouts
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
                            arr = empty(*args, **kw)
                            sizes.append(arr.nbytes)
                            return arr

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

    def test_q_grid_selection_and_initialization_preserve_updates(self):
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
                self.subTest(init_gl=kernels.isLikelihood(G)),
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
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)

        for kind in ("packed", "likelihood"):
            G, p_f, q_f, _ = makeEmFixture(kind, 193, 137, 5)
            fit = functions.likelihoodRun if kernels.isLikelihood(G) else functions.sqpRun
            nrm = np.full(len(q_f), 2.0 * len(p_f))
            for cap in (192, 193):
                for subset in (False, True):
                    for fixed in (False, True):
                        with (
                            self.subTest(kind=kind, cap=cap, subset=subset, fixed=fixed),
                            patch.object(defaults, "INITIALIZATION_MARKERS", cap),
                            patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update,
                        ):
                            opt = dict(iter=1, tole=1e-10, check=1, quiet=True)
                            fit(
                                G,
                                p_f.copy(),
                                q_f.copy(),
                                nrm,
                                None,
                                opt,
                                fixed=fixed,
                                subset=subset,
                            )
                            calls = [c for c in update.call_args_list if c.args[9]]
                            self.assertTrue(calls)
                            self.assertTrue(
                                all(
                                    c.kwargs["split"] == (cap < len(p_f) and not subset)
                                    for c in calls
                                )
                            )

    def test_supervised_shards_skip_fixed_boundaries_and_update_p_with_current_q(self):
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

        for k in (3, 17):
            for kind in ("packed", "likelihood"):
                for full in (False, True):
                    with self.subTest(K=k, kind=kind, full=full):
                        G, P_s, Q_s, _ = makeEmFixture(kind, 73, 69, k)
                        y_s = np.zeros(Q_s.shape[0], np.uint8)
                        y_s[:32] = np.arange(32) % k + 1
                        y_s[32 : 64 : 1 if full else 2] = 2
                        y_s[64:] = 1
                        kernels.superQ(Q_s, y_s)
                        S = functions.sqpState(P_s, Q_s, 29, 32)
                        p_out, pr = np.empty_like(P_s), np.empty_like(P_s)
                        q_out, qr = np.full_like(Q_s, np.nan), np.empty_like(Q_s)
                        functions.sqpMap(G, P_s, Q_s, pr, qr, functions.sqpState(P_s, Q_s), y_s)
                        qs, q_idxs, ps = [], [], []
                        fn = sqp.updateBlas

                        def update(*args, **kwargs):
                            if args[9]:
                                qs.append((kwargs["n0"], args[3].shape[0]))
                                q_idxs.append(kwargs.get("q_idx"))
                            else:
                                ps.append(args[3].copy())
                            return fn(*args, **kwargs)

                        with patch.object(sqp, "updateBlas", side_effect=update):
                            functions.sqpMap(G, P_s, Q_s, p_out, q_out, S, y_s)
                        if full:
                            self.assertEqual(qs, [])
                        elif kind == "packed":
                            self.assertEqual(qs, [(0, 16)])
                            np.testing.assert_array_equal(
                                q_idxs[0], np.flatnonzero(y_s == 0).astype(np.int32)
                            )
                        else:
                            self.assertEqual(qs, [(33, 31)])
                            self.assertIsNone(q_idxs[0])
                        self.assertEqual(len(ps), 3)
                        np.testing.assert_array_equal(q_out[y_s > 0], Q_s[y_s > 0])
                        np.testing.assert_allclose(q_out, qr, atol=2e-11, rtol=2e-10)
                        np.testing.assert_allclose(p_out, pr, atol=2e-11, rtol=2e-10)
                        for q1 in ps:
                            np.testing.assert_array_equal(q1, q_out)

    def test_wider_default_shards_preserve_called_and_likelihood_maps(self):
        rng = np.random.default_rng(927)
        m, n, k = 41, 16_401, 5
        p = rng.uniform(0.1, 0.9, (m, k))
        q = rng.dirichlet(np.ones(k), n)
        x = rng.integers(0, 3, (m, n), dtype=np.uint8)
        x[0], x[:, 7] = 9, 9
        L = calledToLikelihood(x, 0.025)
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
            modes = (False, True) if k in (3, 17, 128) else (False,)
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
                    for fixed in modes:
                        for threshold in (10**9, 0):
                            with self.subTest(
                                K=k,
                                masked=masked,
                                weighted=weighted,
                                fixed=fixed,
                                tiled=threshold == 0,
                            ):
                                P1, T = P.copy(), initial.copy()
                                with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                                    if fixed:
                                        if weighted:
                                            kernels.stepBatchW(X, P, Q, T, ids, weights)
                                        else:
                                            kernels.stepQ(X, P, Q, T)
                                    elif weighted:
                                        kernels.batchW(X, P, P1, Q, T, ids, weights)
                                    else:
                                        kernels.accelP(X, P, P1, Q, T)
                                # Normalize posteriors independently of the kernel's allele ratios
                                if not fixed:
                                    np.testing.assert_allclose(P1, ref_p, atol=3e-12, rtol=3e-12)
                                    np.testing.assert_array_equal(P1[3], P[3])
                                    if weighted:
                                        np.testing.assert_array_equal(
                                            P1[ids[weights == 0]], P[ids[weights == 0]]
                                        )
                                np.testing.assert_allclose(T, ref_t, atol=2e-9, rtol=3e-12)
                                np.testing.assert_array_equal(T[-1], initial[-1])
                                np.testing.assert_array_equal(P, p.astype(float))
                                np.testing.assert_array_equal(Q, q.astype(float))

    def test_tiled_em_matches_marker_reduction_across_k_and_missingness(self):
        rng = np.random.default_rng(712)
        m, n, k = 389, 137, 5
        x = rng.integers(0, 3, (m, n), dtype=np.uint8)
        x[:, :68], x[127] = 9, 9
        L = calledToLikelihood(x, 0.025)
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
                        np.testing.assert_allclose(p, pr, atol=1e-12, rtol=1e-12)
                        np.testing.assert_allclose(t, tr, atol=1e-10, rtol=1e-12)

        for K in (2, 5, 10, 16, 17, 64, 128):
            for kind in ("packed", "likelihood"):
                G, P_k, Q_k, rng_k = makeEmFixture(kind, 259, 73, K)
                ids = rng_k.permutation(P_k.shape[0]).astype(np.uint32)[:139]
                weights = rng_k.integers(1, 5, ids.shape, dtype=np.uint32)
                for masked in (False, True):
                    X = kernels.foldView(G, 0, 5, 1881) if masked else G
                    for fn in ("accelP", "batchW", "stepQ", "stepBatchW"):
                        with self.subTest(K=K, kind=kind, masked=masked, fn=fn):
                            initial = rng_k.random(Q_k.shape)
                            results = []
                            for threshold in (10**9, 0):
                                p1, t = P_k.copy(), initial.copy()
                                args = [P_k, Q_k, t] if fn.startswith("step") else [P_k, p1, Q_k, t]
                                if "batch" in fn.lower():
                                    args.append(ids)
                                if fn.endswith("W"):
                                    args.append(weights)
                                with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                                    getattr(kernels, fn)(X, *args)
                                results.append((p1, t))
                            np.testing.assert_allclose(
                                results[0][0], results[1][0], atol=1e-12, rtol=1e-12
                            )
                            np.testing.assert_allclose(
                                results[0][1], results[1][1], atol=1e-10, rtol=1e-12
                            )

        one = kernels.likelihoodData(np.array([[[0.8, 0.1, 0.1]]], dtype=np.float32))
        P1, Q1 = np.array([[0.2, 0.4, 0.7]]), np.array([[0.2, 0.3, 0.5]])
        for fold in range(3):
            X, count = kernels.maskFold(one, fold, 3, 1881)
            if count[0] != 0:
                continue
            p, t = P1.copy(), np.ones_like(Q1)
            with patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0):
                kernels.accelP(X, P1, p, Q1, t)
                kernels.stepQ(X, P1, Q1, t)
            np.testing.assert_array_equal(p, P1)
            np.testing.assert_array_equal(t, 1.0)
            break
        else:
            self.fail("Expected one fold to hold out the only observation")

    def test_tiled_em_handles_readonly_memmaps_and_large_sample_offsets(self):
        for kind in ("packed", "likelihood"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as dr:
                G, P, Q, _ = makeEmFixture(kind, 259, 16417, 16)
                mapped = readonlyMemmap(G["data"], dr)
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
                    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-10, rtol=1e-12)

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
                np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-10, rtol=1e-12)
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


### Check bounded BLAS EM maps, masks, and scratch reuse
class CpuEmTest(unittest.TestCase):
    def test_reused_workspace_caps_workers_to_samples(self):
        for kind in ("packed", "likelihood"):
            G, p, q, _ = makeEmFixture(kind, 131, 1, 5)
            state = sqp.emWorkspace(5, len(p), 2)
            if state is None:
                return
            pool, work, _, qc = state
            work = np.empty((2, work.shape[1]))
            for fixed in (False, True):
                with self.subTest(input=kind, fixed=fixed):
                    rp, rt = p.copy(), np.zeros_like(q)
                    if fixed:
                        kernels.stepQ(G, p, q, rt)
                    else:
                        kernels.accelP(G, p, rp, q, rt)
                    out, t = p.copy(), np.zeros_like(q)
                    work.fill(np.nan)
                    gl = kernels.isLikelihood(G)
                    with pool.limit(limits=1, user_api="blas"):
                        sqp.updateEm(
                            None if gl else G["data"],
                            G["data"] if gl else None,
                            p,
                            None if fixed else out,
                            q,
                            t,
                            work,
                            np.empty((1, 1)),
                            qc,
                        )
                    np.testing.assert_allclose(out, rp, atol=3e-12, rtol=3e-12)
                    np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)

    def test_blas_maps_match_extended_precision_posteriors(self):
        m, n = 131, 137
        for k in (5, 128):
            _, p, q, rng = makeEmFixture("packed", m, n, k)
            x = rng.integers(0, 3, (m, n), dtype=np.uint8)
            x[2], x[:, 3] = 9, 9
            L = rng.random((m, n, 3)).astype(np.float32)
            L /= L.sum(axis=2, keepdims=True)
            L[2], L[:, 3] = np.float32(1 / 3), np.float32(1 / 3)
            p[0], p[1] = 1e-5, 1.0 - 1e-5
            q = rng.multinomial(128, np.full(k, 1 / k), n).astype(float) / 128
            q[:k] = np.eye(k)
            p.flags.writeable = q.flags.writeable = False
            pp, qq = p.astype(np.longdouble), q.astype(np.longdouble)
            ids = np.array([31, 0, 5, 7, 1, 2], np.uint32)
            weights = np.array([2, 0, 3, 1, 2, 1], np.uint32)
            initial = rng.random(q.shape) * 0.25
            for gl in (False, True):
                X = kernels.likelihoodData(L) if gl else packGenotypes(x)
                h = pp @ qq.T
                # Keep constant-row references exact on double-only long double platforms
                h[:2] = pp[:2, :1]
                if gl:
                    h = np.clip(h, np.longdouble(1e-5), np.longdouble(1.0 - 1e-5))
                    l0, l1, l2 = L.astype(np.longdouble).transpose(2, 0, 1)
                    z = 1 - h
                    mass = np.stack((l0 * z**2, 2 * l1 * h * z, l2 * h**2))
                    post = mass / mass.sum(axis=0)
                    a, b = (post[1] + 2 * post[2]) / h, (2 * post[0] + post[1]) / z
                    keep = np.any(L != L[..., :1], axis=2)
                else:
                    a, b = x / h, (2 - x.astype(np.longdouble)) / (1 - h)
                    keep = x != 9
                for masked in (False, True):
                    Y = kernels.foldView(X, 1, 3, 491) if masked else X
                    obs = keep & ~foldMask((m, n), 1, 3, 491) if masked else keep
                    aa, bb = np.where(obs, a, 0), np.where(obs, b, 0)
                    pa, pb = aa @ qq, bb @ qq
                    den = pp * pa + (1 - pp) * pb
                    ref = np.divide(pp * pa, den, out=pp.copy(), where=den > 0)
                    ref = np.clip(ref, 1e-5, 1.0 - 1e-5)
                    for weighted in (False, True):
                        u, w = (ids, weights) if weighted else (np.arange(m), np.ones(m))
                        active = u[w > 0]
                        rp = pp.copy()
                        rp[active] = ref[active]
                        rt = initial + aa[u].T @ (w[:, None] * pp[u])
                        rt += bb[u].T @ (w[:, None] * (1 - pp[u]))
                        for fixed in (False, True):
                            state = sqp.emWorkspace(k, m, n, fixed)
                            if state is None:
                                continue
                            pool, work, _, qc = state
                            for sample in (False, True):
                                with self.subTest(
                                    K=k,
                                    gl=gl,
                                    masked=masked,
                                    weighted=weighted,
                                    fixed=fixed,
                                    sample=sample,
                                ):
                                    sums = np.empty((1, n) if sample else (len(work), n * (k + 1)))
                                    out, t = p.copy(), initial.copy()
                                    with pool.limit(limits=1, user_api="blas"):
                                        sqp.updateEm(
                                            None if gl else kernels.nativeData(Y),
                                            L if gl else None,
                                            p,
                                            None if fixed else out,
                                            q,
                                            t,
                                            work,
                                            sums,
                                            qc,
                                            ids if weighted else None,
                                            weights if weighted else None,
                                            *kernels._mask(Y),
                                            rows=None if gl else kernels.packedRows(Y),
                                        )
                                    np.testing.assert_allclose(
                                        out, pp if fixed else rp, atol=3e-12, rtol=3e-12
                                    )
                                    np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)
                                    np.testing.assert_array_equal(t[3], initial[3])
            np.testing.assert_array_equal(p, pp.astype(float))
            np.testing.assert_array_equal(q, qq.astype(float))

        # Unobserved and zero-weight markers must preserve P over NaN outputs
        packed = packGenotypes(np.array([[9, 9, 9, 9], [0, 1, 2, 1]], dtype=np.uint8))
        P0 = np.array([[0.23, 0.77], [0.4, 0.6]], dtype=np.float64)
        Q0 = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]], dtype=np.float64)
        P_out = np.full_like(P0, np.nan)
        T0 = np.zeros_like(Q0)
        pool, work, sums, qc = sqp.emWorkspace(2, 2, 4, False, 1 << 20)
        with pool.limit(limits=1, user_api="blas"):
            sqp.updateEm(
                packed["data"],
                None,
                P0,
                P_out,
                Q0,
                T0,
                work,
                sums,
                qc,
                np.array([1, 0], dtype=np.uint32),
                np.array([0, 1], dtype=np.uint32),
            )
        np.testing.assert_array_equal(P_out, P0)
        self.assertTrue(np.all(np.isfinite(T0)))

    def test_packed_bytes_and_shifted_sample_spans_match_posteriors(self):
        m, k = 257, 5
        rng = np.random.default_rng(417)
        for n in (9, 11, 13, 15, 257, 259, 261, 263):
            nb = (n + 3) // 4
            raw = np.empty(m * nb + 1, np.uint8)
            b = raw[1:].reshape(m, nb)
            b[:] = (np.arange(m)[:, None] + 17 * np.arange(nb)) % 256
            b[-1] = 0x55
            code = ((b[:, :, None] >> (2 * np.arange(4))) & 3).reshape(m, -1)[:, :n]
            x = np.array([2, 9, 1, 0])[code]
            p = rng.uniform(0.1, 0.9, (m, k))
            p[0], p[1] = 1e-5, 1.0 - 1e-5
            q = rng.multinomial(128, np.full(k, 1 / k), n).astype(float) / 128
            pp, qq = p.astype(np.longdouble), q.astype(np.longdouble)
            h = pp @ qq.T
            # Keep constant rows exact when long double has float64 precision
            h[:2] = pp[:2, :1]
            a = np.where(x != 9, x / h, 0)
            c = np.where(x != 9, (2 - x) / (1 - h), 0)
            pa, pb = a @ qq, c @ qq
            den = pp * pa + (1 - pp) * pb
            rp = np.divide(pp * pa, den, out=pp.copy(), where=den > 0)
            rp = np.clip(rp, 1e-5, 1.0 - 1e-5)
            initial = rng.random(q.shape)
            rt = initial + a.T @ pp + c.T @ (1 - pp)
            b.flags.writeable = p.flags.writeable = q.flags.writeable = False
            for fixed in (False, True):
                state = sqp.emWorkspace(k, m, n, fixed)
                if state is None:
                    return
                pool, work, sums, qc = state
                for sample in (False, True):
                    with self.subTest(N=n, fixed=fixed, sample=sample):
                        out, t = p.copy(), initial.copy()
                        bias = np.empty((1, n)) if sample else sums
                        with pool.limit(limits=1, user_api="blas"):
                            sqp.updateEm(b, None, p, None if fixed else out, q, t, work, bias, qc)
                        np.testing.assert_allclose(out, pp if fixed else rp, atol=3e-12, rtol=3e-12)
                        np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)
            np.testing.assert_array_equal(p, pp.astype(float))
            np.testing.assert_array_equal(q, qq.astype(float))

    def test_partitioned_maps_reuse_scratch_with_both_tile_tails(self):
        G, p, q, rng = makeEmFixture("packed", 259, 263, 9)
        parts = plink.packedFiles((G["data"][:73], G["data"][73:128], G["data"][128:]))
        X = kernels.foldView({**G, "data": parts}, 1, 3, 71)
        initial = rng.random(q.shape)
        rp, rt = p.copy(), initial.copy()
        kernels.accelP(X, p, rp, q, rt)
        state = sqp.emWorkspace(9, len(p), len(q))
        if state is None:
            return
        pool, work, sums, qc = state
        for _ in range(3):
            out, t = p.copy(), initial.copy()
            with pool.limit(limits=1, user_api="blas"):
                sqp.updateEm(
                    None,
                    None,
                    p,
                    out,
                    q,
                    t,
                    work,
                    sums,
                    qc,
                    fold=1,
                    folds=3,
                    seed=71,
                    rows=kernels.packedRows(X),
                )
            np.testing.assert_allclose(out, rp, atol=3e-12, rtol=3e-12)
            np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)

    def test_workspace_is_bounded_and_falls_back_when_it_cannot_fit(self):
        for m, n, k in ((65_536, 2504, 5), (8192, 126_000, 32), (50_000, 400_000, 128)):
            for fixed in (False, True):
                with self.subTest(M=m, N=n, K=k, fixed=fixed):
                    state = sqp.emWorkspace(k, m, n, fixed)
                    if state is not None:
                        self.assertLessEqual(sum(a.nbytes for a in state[1:]), 64 << 20)
                    self.assertIsNone(sqp.emWorkspace(k, m, n, fixed, limit=1024))
        with self.assertRaises(ValueError):
            sqp.emWorkspace(129, 1, 1)

    def test_dispatch_covers_joint_fixed_and_weighted_updates(self):
        G, p, q, rng = makeEmFixture("packed", 1025, 1027, 9)
        ids = np.arange(len(p), dtype=np.uint32)
        weights = rng.integers(0, 4, len(p), dtype=np.uint32)
        for fn in ("accelP", "batchW", "stepQ", "stepBatchW"):
            initial = rng.random(q.shape)
            values = []
            for blas in (False, True):
                out, t = p.copy(), initial.copy()
                args = [p, q, t] if fn.startswith("step") else [p, out, q, t]
                if fn.endswith("W"):
                    args.extend((ids, weights))
                if blas:
                    getattr(kernels, fn)(G, *args)
                else:
                    with patch.object(kernels, "_blasEM", return_value=False):
                        getattr(kernels, fn)(G, *args)
                values.append((out, t))
            np.testing.assert_allclose(values[0][0], values[1][0], atol=3e-12, rtol=3e-12)
            np.testing.assert_allclose(values[0][1], values[1][1], atol=2e-9, rtol=3e-12)
        with patch.object(sqp, "emWorkspace", return_value=None):
            self.assertFalse(kernels._blasEM(G, p, p.copy(), q, np.zeros_like(q)))
        with patch.object(defaults, "SQP_BLAS_WORKSPACE_BYTES", 1024):
            self.assertFalse(kernels._blasEM(G, p, p.copy(), q, np.zeros_like(q)))
        with patch.object(sqp, "emWorkspace", side_effect=AssertionError("Small-K path")):
            self.assertFalse(kernels._blasEM(G, p[:, :3], None, q[:, :3], q.copy()))


### Check BLAS statistics, workspaces, prefetching, and threading
class BlasTest(unittest.TestCase):
    def test_mixed_called_statistics_preserve_exact_scoring(self):
        rng = np.random.default_rng(9022)
        m, n, k = 131, 259, 7
        x = rng.integers(0, 3, (m, n + 3), dtype=np.uint8)
        x[::5, ::11] = 9
        b = packGenotypes(x)["data"]
        p = rng.uniform(0.2, 0.8, (m, k))
        q = rng.dirichlet(np.ones(k), n)
        for q_side, score in ((True, False), (True, True), (False, False)):
            ref = np.empty_like(q if q_side else p)
            out = np.empty_like(ref)
            g, g0 = np.empty_like(out), np.empty_like(out)
            h = np.empty((len(out), k, k))
            h0 = np.empty_like(h)
            opt = dict(samples=n + 3, n0=3, score=score)
            L0 = cpuSqp(b, p, q, ref, h0, g0, q_side, **opt)
            L = cpuSqp(b, p, q, out, h, g, q_side, mixed=True, **opt)
            with self.subTest(q_side=q_side, score=score):
                if score:
                    self.assertEqual(L, L0)
                np.testing.assert_allclose(h, h0, atol=1e-6, rtol=5e-6)
                np.testing.assert_allclose(g, g0, atol=1e-4, rtol=5e-6)
                np.testing.assert_allclose(out, ref, atol=5e-6, rtol=0)

    def test_mixed_wide_and_uncached_statistics_match_reference(self):
        rng = np.random.default_rng(9023)
        m, n = 131, 1031
        x = rng.integers(0, 3, (m, n + 3), dtype=np.uint8)
        x[::5, ::11] = 9
        b = packGenotypes(x)["data"]
        with threadLimit(2):
            for k in (5, 16):
                p = rng.uniform(0.2, 0.8, (m, k))
                q = rng.dirichlet(np.ones(k), n)
                for q_side, score, limit in (
                    (True, False, 64 << 20),
                    (True, True, 64 << 20),
                    (True, False, 1),
                    (False, False, 64 << 20),
                    (False, False, 1),
                ):
                    ref = np.empty_like(q if q_side else p)
                    out = np.empty_like(ref)
                    g, g0 = np.empty_like(out), np.empty_like(out)
                    h = np.empty((len(out), k, k))
                    h0 = np.empty_like(h)
                    opt = dict(samples=n + 3, n0=3, score=score, limit=limit)
                    L0 = cpuSqp(b, p, q, ref, h0, g0, q_side, **opt)
                    L = cpuSqp(b, p, q, out, h, g, q_side, mixed=True, **opt)
                    with self.subTest(k=k, q_side=q_side, score=score, limit=limit):
                        if score:
                            self.assertEqual(L, L0)
                        np.testing.assert_allclose(h, h0, atol=2e-6, rtol=1e-5)
                        np.testing.assert_allclose(g, g0, atol=2e-4, rtol=1e-5)
                        np.testing.assert_allclose(out, ref, atol=1e-5, rtol=0)

    def test_mixed_likelihood_statistics_match_reference_and_boundaries(self):
        rng = np.random.default_rng(9026)
        m, n = 131, 1031
        L = rng.uniform(0.02, 1.0, (m, n + 3, 3)).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        L[::5, ::11] = np.float32(1 / 3)
        L[1] = np.float32(1 / 3)
        with threadLimit(2):
            for k in (5, 16):
                p = rng.uniform(0.15, 0.85, (m, k))
                q = rng.dirichlet(np.ones(k), n)
                p[0], p[2] = 2e-5, 1.0 - 2e-5
                p[3], p[4] = 5e-4, 1.0 - 5e-4
                for q_side, limit in ((True, 64 << 20), (True, 1), (False, 64 << 20), (False, 1)):
                    ref = np.empty_like(q if q_side else p)
                    out = np.empty_like(ref)
                    g, g0 = np.empty_like(out), np.empty_like(out)
                    h = np.empty((len(out), k, k))
                    h0 = np.empty_like(h)
                    opt = dict(gl=True, samples=n + 3, n0=3, limit=limit)
                    cpuSqp(L, p, q, ref, h0, g0, q_side, **opt)
                    cpuSqp(L, p, q, out, h, g, q_side, mixed=True, **opt)
                    with self.subTest(k=k, q_side=q_side, limit=limit):
                        np.testing.assert_allclose(h, h0, atol=5e-5, rtol=2e-5)
                        np.testing.assert_allclose(g, g0, atol=5e-4, rtol=2e-5)
                        np.testing.assert_allclose(out, ref, atol=5e-5, rtol=0)

    def test_paired_slab_updates_match_sharded_maps(self):
        rng = np.random.default_rng(9024)
        m, n = 259, 263
        x = rng.integers(0, 3, (m, n), dtype=np.uint8)
        x[::7, ::11] = 9
        base = packGenotypes(x)
        parts = plink.packedFiles((base["data"][:63], base["data"][63:131], base["data"][131:]))
        with threadLimit(2):
            for k in (5, 16):
                p = rng.uniform(0.2, 0.8, (m, k))
                q1 = rng.dirichlet(np.ones(k), n)
                kp = k * (k + 1) // 2
                pool, work = sqp.blasWorkspace(k, m, n, fixed=False)
                basis = functions.simplexBasis(k)
                hq, gq = np.empty((n, kp)), np.empty((n, k))
                for mode, mixed, limit in (
                    ("packed", False, 64 << 20),
                    ("packed", True, 64 << 20),
                    ("packed", True, 1),
                    ("partitioned", False, 64 << 20),
                    ("fold", False, 64 << 20),
                    ("likelihood", False, 64 << 20),
                    ("likelihood", True, 64 << 20),
                    ("likelihood", True, 1),
                ):
                    if mode == "likelihood":
                        g, p0, q0, _ = makeEmFixture("likelihood", m, n, k)
                        gl = True
                    else:
                        p0, q0 = p, q1
                        gl = False
                        g = {**base, "data": parts} if mode == "partitioned" else base
                        if mode == "fold":
                            g = kernels.foldView(g, 1, 3, 1881)
                    ref_s = functions.sqpState(p0, q0, 67, 71)
                    ref_s["mixed"] = mixed
                    p_ref, q_ref = np.empty_like(p0), np.empty_like(q0)
                    functions._sqpP(g, p0, q0, p_ref, ref_s)
                    functions.sqpMap(g, p_ref, q0, None, q_ref, ref_s)
                    p_out, q_out = np.empty_like(p0), np.empty_like(q0)
                    f, folds, seed = kernels._mask(g)
                    raw = kernels.nativeData(g)
                    rows = kernels.packedRows(g)
                    with pool.limit(limits=1, user_api="blas"):
                        sqp.updatePairBlas(
                            None if gl else raw,
                            raw if gl else None,
                            p0,
                            q0,
                            p_out,
                            q_out,
                            hq,
                            gq,
                            basis,
                            work,
                            gl,
                            n,
                            fold=f,
                            folds=folds,
                            seed=seed,
                            rows=rows,
                            limit=limit,
                            mixed=mixed,
                            slab=64,
                        )
                    tol = (2e-5, 2e-5) if mixed else (2e-12, 2e-12)
                    with self.subTest(k=k, mode=mode, mixed=mixed, limit=limit):
                        np.testing.assert_allclose(p_out, p_ref, atol=tol[0], rtol=tol[1])
                        np.testing.assert_allclose(q_out, q_ref, atol=tol[0], rtol=tol[1])

    def test_mapped_sqp_zal_fuses_p1_and_q2_within_budget(self):
        rng = np.random.default_rng(9025)
        m, n, k = 139, 137, 5
        for kind in ("packed", "likelihood"):
            g, p, q, _ = makeEmFixture(kind, m, n, k)
            mapped = {**g, "mapped": True}
            for mode in ("plain", "mixed", "super1", "super2"):
                y = None
                q0 = q.copy()
                if mode == "super1":
                    y = np.zeros(n, np.uint8)
                    y[:19] = 1
                    kernels.superQ(q0, y)
                elif mode == "super2":
                    y = rng.dirichlet(np.ones(k), 17)
                    kernels.superQ(q0, y)
                s_ref = functions.sqpState(p, q0, 31, 43, score=kind == "packed" and y is None)
                s_map = functions.sqpState(p, q0, 31, 43, score=kind == "packed" and y is None)
                if mode == "mixed":
                    s_ref["mixed"] = s_map["mixed"] = True
                if kind == "likelihood":
                    s_ref["base"] = np.empty_like(p), np.empty_like(q0)
                    s_map["base"] = np.empty_like(p), np.empty_like(q0)
                if "q" in s_ref:
                    functions._sqpScore(g, p, q0, s_ref)
                    functions._sqpScore(mapped, p, q0, s_map)
                p1r, p2r = np.empty_like(p), np.empty_like(p)
                q1r, q2r = np.empty_like(q0), np.empty_like(q0)
                p1m, p2m = np.empty_like(p), np.empty_like(p)
                q1m, q2m = np.empty_like(q0), np.empty_like(q0)
                ok_r = functions.sqpZal(
                    g, p, q0, p1r, p2r, q1r, q2r, s_ref, functions.zalState(p, q0), y
                )
                with (
                    patch.object(sqp, "updatePairBlas", wraps=sqp.updatePairBlas) as pair,
                    patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as single,
                ):
                    ok_m = functions.sqpZal(
                        mapped, p, q0, p1m, p2m, q1m, q2m, s_map, functions.zalState(p, q0), y
                    )
                with self.subTest(kind=kind, mode=mode):
                    self.assertEqual(ok_m, ok_r)
                    pair.assert_called_once()
                    if "q" in s_map:
                        self.assertFalse(any(c.args[9] for c in single.call_args_list))
                    tol = (2e-5, 2e-5) if mode == "mixed" else (2e-11, 2e-11)
                    for got, ref in ((p1m, p1r), (q1m, q1r), (p2m, p2r), (q2m, q2r)):
                        np.testing.assert_allclose(got, ref, atol=tol[0], rtol=tol[1])
                    if kind == "likelihood":
                        for a, b in zip(s_map["base"], s_ref["base"], strict=True):
                            np.testing.assert_allclose(a, b, atol=tol[0], rtol=tol[1])
        # Exceeding the pair budget falls back cleanly to sharded maps
        g, p, q, _ = makeEmFixture("packed", m, n, k)
        mapped = {**g, "mapped": True}
        s = functions.sqpState(p, q, 31, 43)
        p1, p2, q1, q2 = np.empty_like(p), np.empty_like(p), np.empty_like(q), np.empty_like(q)
        with (
            patch.object(defaults, "SQP_PAIR_WORKSPACE_BYTES", 1),
            patch.object(sqp, "updatePairBlas", side_effect=AssertionError("Unexpected pair pass")),
        ):
            functions.sqpZal(mapped, p, q, p1, p2, q1, q2, s, functions.zalState(p, q))

    def test_wide_called_tiles_match_reference_with_two_threads(self):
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
        with threadLimit(2):
            for scored in (False, True):
                out = np.empty_like(q)
                hh, gg = np.empty((n, k, k)), np.empty_like(q)
                ll = cpuSqp(g["data"], p, q, out, hh, gg, True, samples=n + 3, n0=3, score=scored)
                with self.subTest(scored=scored):
                    np.testing.assert_allclose(gg, ref_g, atol=1e-11, rtol=1e-12)
                    np.testing.assert_allclose(hh, ref_h, atol=1e-11, rtol=1e-12)
                    if scored:
                        np.testing.assert_allclose(ll, ref_l, atol=2e-8, rtol=1e-12)

    def test_mapped_read_ahead_and_prefetch_bounds(self):
        for kind in ("packed", "likelihood"):
            G, P, Q, _ = makeEmFixture(kind, 139, 137, 5)
            gl = kernels.isLikelihood(G)
            if gl:
                G["data"][0], G["data"][1] = (0.5, 0.0, 0.5), np.float32(1 / 3)
            with tempfile.TemporaryDirectory() as tmp:
                raw = readonlyMemmap(G["data"], tmp)
                X = (
                    kernels.likelihoodData(raw, mapped=True, check=False)
                    if gl
                    else kernels.packedGenotypes(
                        plink.packedFiles((raw[:71], raw[71:])), len(Q), mapped=True
                    )
                )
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

            G2, _, Q2, _ = makeEmFixture(kind, 17, 1031, 5)
            with tempfile.TemporaryDirectory() as tmp:
                raw = readonlyMemmap(G2["data"], tmp)
                X2 = (
                    kernels.likelihoodData(raw, mapped=True, check=False)
                    if gl
                    else kernels.packedGenotypes(
                        plink.packedFiles((raw[:7], raw[7:])), len(Q2), mapped=True
                    )
                )
                args = (None if gl else kernels.nativeData(X2), raw if gl else None, gl, len(Q2))
                for b, e in ((0, 17), (6, 9), (17, 17)):
                    for lo, hi in ((0, 1031), (3, 9), (1027, 1031), (3, 3)):
                        for cap in (0, mmap.PAGESIZE - 1, mmap.PAGESIZE, 2 * mmap.PAGESIZE):
                            used = sqp.prefetch(
                                *args, b, e, lo, hi, cap, rows=kernels.packedRows(X2)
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
                        sqp.prefetch(*args, b, e, lo, hi, cap, rows=kernels.packedRows(X2))
                np.testing.assert_array_equal(raw, G2["data"])

    def test_mapped_q_prefault_and_advice_lifecycle(self):
        G, P, Q, _ = makeEmFixture("packed", 139, 137, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "packed.bin"
            path.write_bytes(G["data"].tobytes())
            raw = np.memmap(path, np.uint8, "r", shape=G["data"].shape)
            G_m = kernels.packedGenotypes(raw, Q.shape[0], mapped=True)
            S = functions.sqpState(P, Q, 31, 43)
            S["split"] = False
            p, q, pr, qr = np.empty_like(P), np.empty_like(Q), np.empty_like(P), np.empty_like(Q)
            with patch.object(shared, "prefaultPacked"):
                functions.sqpMap(G_m, P, Q, pr, qr, S)
            with patch.object(shared, "prefaultPacked", wraps=shared.prefaultPacked) as touch:
                functions.sqpMap(G_m, P, Q, p, q, S)
                self.assertEqual(
                    [(x.args[1], x.args[2]) for x in touch.call_args_list],
                    [(0, 43), (43, 86), (86, 129), (129, 137)],
                )
                np.testing.assert_array_equal(p, pr)
                np.testing.assert_array_equal(q, qr)
                touch.reset_mock()
                functions.sqpMap(G_m, P, Q, p, q, functions.sqpState(P, Q, 31, Q.shape[0]))
                touch.assert_not_called()
                markers = np.arange(P.shape[0], dtype=np.uint32)
                weights = np.ones(markers.size, dtype=np.uint32)
                functions.sqpMap(G_m, P, Q, p, q, S, markers=markers, weights=weights)
                touch.assert_not_called()
                for mapped, writable in ((False, False), (True, True)):
                    X = G_m["data"].copy()
                    X.flags.writeable = writable
                    functions.sqpMap(kernels.packedGenotypes(X, Q.shape[0], mapped), P, Q, p, q, S)
                    touch.assert_not_called()
                H, a, b, _ = makeEmFixture("likelihood", 139, 137, 5)
                with patch.object(sqp, "updateBlas"):
                    functions.sqpMap(H, a, b, p, q, S)
                touch.assert_not_called()
                scored = functions.sqpState(P, Q, 31, 43, score=True)
                functions._sqpScore(G_m, P, Q, scored)
                touch.reset_mock()
                functions.sqpMap(G_m, P, Q, p, q, scored)
                touch.assert_not_called()

        rng = np.random.default_rng(1861)
        B = rng.integers(0, 256, (17, 20_003), dtype=np.uint8)
        B.flags.writeable = False
        X = plink.packedFiles((B[:1], B[1:9], B[9:]))
        for b, e in ((0, 1), (3, 4), (3, 4099), (11, 80_009)):
            shared.prefaultPacked(B, b, e)
            shared.prefaultPacked(None, b, e, rows=X["rows"])
        np.testing.assert_array_equal(np.vstack(X["parts"]), B)

        G_a, P_a, Q_a, _ = makeEmFixture("packed", 43, 37, 5)
        S_a = functions.sqpState(P_a, Q_a, 17, 13)
        p, q, pr, qr = (
            np.empty_like(P_a),
            np.empty_like(Q_a),
            np.empty_like(P_a),
            np.empty_like(Q_a),
        )
        with patch.object(plink, "mappedAdvice"):
            functions.sqpMap(G_a, P_a, Q_a, pr, qr, S_a)
        events = []
        fn = sqp.updateBlas

        def advise(arr, lib, name):
            self.assertIs(arr, G_a["data"])
            self.assertIs(lib, np)
            events.append(name)

        def update(*args, **kwargs):
            events.append("q" if args[9] else "p")
            return fn(*args, **kwargs)

        with (
            patch.object(plink, "mappedAdvice", side_effect=advise),
            patch.object(sqp, "updateBlas", side_effect=update),
        ):
            functions.sqpMap(G_a, P_a, Q_a, p, q, S_a)
            self.assertEqual(events, ["MADV_RANDOM", "q", "q", "q", "MADV_NORMAL", "p", "p", "p"])
            np.testing.assert_allclose(p, pr, atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(q, qr, atol=2e-12, rtol=2e-12)
            S_sc = functions.sqpState(P_a, Q_a, 17, 13, score=True)
            functions._sqpScore(G_a, P_a, Q_a, S_sc)
            events.clear()
            functions.sqpMap(G_a, P_a, Q_a, p, q, S_sc)
            self.assertEqual(events, ["p", "p", "p"])
            events.clear()
            functions.sqpMap(G_a, P_a, Q_a, p, q, functions.sqpState(P_a, Q_a, 17, Q_a.shape[0]))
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
            functions.sqpMap(G_a, P_a, Q_a, p, q, S_a)
        self.assertEqual(events, ["MADV_RANDOM", "q", "MADV_NORMAL"])

    def test_outer_products_are_fresh_bounded_and_match_fallback(self):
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

            for k in (5, 16):
                G, P, Q, _ = makeEmFixture(kind, 139, 137, k)
                gl = kernels.isLikelihood(G)
                data = (None, G["data"]) if gl else (G["data"], None)
                pool, work = sqp.blasWorkspace(k, P.shape[0], Q.shape[0])
                B = functions.simplexBasis(k)
                wide = np.empty((work.shape[0], (64 << 20) // (8 * work.shape[0]) + 1))
                ids = np.arange(0, P.shape[0], 2, dtype=np.uint32)
                weights = np.arange(ids.size, dtype=np.uint32) % 3
                p_orig = P.copy()
                for q_side in (False, True):
                    P = p_orig.copy()
                    shape = Q.shape if q_side else P.shape
                    out, ref = np.empty(shape), np.empty(shape)
                    H, H0 = np.empty((*shape, k)), np.empty((*shape, k))
                    g, g0 = np.empty(shape), np.empty(shape)
                    with (
                        self.subTest(budget_kind=kind, K=k, q_side=q_side),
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
                            self.assertEqual(alloc.call_count, int(not q_side or k >= 16))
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

            for k in (5, 32, 64):
                G, P, Q, _ = makeEmFixture(kind, 67, 73, k)
                for fixed in (False, True):
                    S = functions.sqpState(P[:0] if fixed else P, Q, 17, 13, fixed=fixed)
                    out = None if fixed else np.empty_like(P)
                    with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update:
                        functions.sqpMap(G, P, Q, out, np.empty_like(Q), S)
                    calls = [c for c in update.call_args_list if not c.args[9]]
                    self.assertEqual(bool(calls), not fixed)
                    for c in calls:
                        self.assertEqual(c.kwargs["limit"], 512 << 20 if k >= 64 else 64 << 20)

        for k in (5, 16):
            for q_side in (False, True):
                m, n = (139, 7) if q_side else (63, 137)
                G, P, Q, _ = makeEmFixture("packed", m, n, k)
                pool, work = sqp.blasWorkspace(k, m, n)
                B = functions.simplexBasis(k)
                shape = Q.shape if q_side else P.shape
                out, H, g = np.empty(shape), np.empty((*shape, k)), np.empty(shape)
                with (
                    pool.limit(limits=1, user_api="blas"),
                    patch.object(np, "empty", side_effect=AssertionError("Unused cache")),
                ):
                    sqp.updateBlas(G["data"], None, P, Q, out, H, g, B, work, q_side, False, n)
                self.assertTrue(np.isfinite(out).all())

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
                    ll, kernels.loglikeMissing(G, P, Q), atol=2e-8, rtol=1e-12
                )
            for a, b in zip(*result, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-10)

    def test_blas_workspace_selection_and_bounds(self):
        for k in (2, 3, 4, 5, 6, 7, 8, 16, 128):
            for n in (1, 33, 63, 64, 137, 256):
                for fixed in (False, True):
                    p, q = np.empty((19, k)), np.empty((n, k))
                    S = functions.sqpState(p, q, fixed=fixed)
                    self.assertIsNotNone(S["blas"])
                    self.assertEqual(S["hp"] is None, fixed)
                    self.assertLessEqual(S["blas"][1].nbytes, defaults.SQP_MARKER_WORKSPACE_BYTES)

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
        for k in (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128):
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
                            np.testing.assert_allclose(ll, ref, atol=2e-8, rtol=1e-12)
                        else:
                            self.assertIsNone(ll)

    def test_called_statistics_match_float64_algebra_at_clipped_bounds(self):
        for k in (2, 8):
            G, P, Q, _ = makeEmFixture("packed", 131, 137, k)
            G = _unpack(G)
            P[:4] = np.array([0.0, 1e-12, 1.0 - 1e-12, 1.0])[:, None]
            Q[:k] = np.eye(k)
            G[:4] = np.arange(Q.shape[0]) % 3
            G[4], G[:, 9] = 9, 9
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
                    ref_h = np.einsum("ij,jk,jl->ikl", w.T if q_side else w, x, x)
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
                        X = {**X, "data": readonlyMemmap(X["data"], dr), "mapped": True}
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
        P[:2], P[2:4] = 1e-5, 1 - 1e-5
        Q[:8] = np.eye(8)
        G[4], G[:, 9] = 9, 9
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
        self.assertLess(abs(like[0] - like[1]), 1e-9 * np.count_nonzero(G != 9))

    def test_likelihood_freq_simd_matches_reference_across_tails_and_flat_rows(self):
        rng = np.random.default_rng(7711)
        for n in (1, 3, 4, 7, 8, 9, 15, 16, 17, 67):
            L = rng.dirichlet([0.4, 0.4, 0.4], (5, n)).astype(np.float32)
            L[1] = np.float32(1 / 3)
            L[2, ::2] = np.float32(1 / 3)
            L[3] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            L[4] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            got = np.empty(5, dtype=np.float32)
            shared.estimateLikelihoodFreq(L, got, empty=-1.0)
            for j in range(5):
                row = L[j]
                keep = ~((row[:, 0] == row[:, 1]) & (row[:, 1] == row[:, 2]))
                if not keep.any():
                    self.assertEqual(got[j], -1.0)
                    continue
                p = 0.3
                obs = row[keep].astype(np.float64)
                for _ in range(20):
                    h = min(max(p, 1e-5), 1.0 - 1e-5)
                    u = 1.0 - h
                    w0, w1, w2 = obs[:, 0] * u * u, 2.0 * obs[:, 1] * h * u, obs[:, 2] * h * h
                    d = (w1 + 2.0 * w2) / np.maximum(w0 + w1 + w2, 1e-300)
                    nxt = min(max(float(d.sum()) / (2.0 * len(obs)), 1e-5), 1.0 - 1e-5)
                    if abs(nxt - p) <= 1e-8:
                        p = nxt
                        break
                    p = nxt
                with self.subTest(N=n, row=j):
                    np.testing.assert_allclose(got[j], np.float32(p), atol=2e-6, rtol=0.0)

    def test_called_loglike_detects_nan_and_updateBlas_honors_tight_limit(self):
        G, P, Q, _ = makeEmFixture("packed", 131, 137, 5)
        u = np.arange(0, 131, 2, dtype=np.uint32)
        w = np.ones(len(u), dtype=np.uint32)
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_p = P.copy()
            bad_p[4, 1] = bad_val
            bad_q = Q.copy()
            bad_q[7, 2] = bad_val
            self.assertFalse(np.isfinite(kernels.loglike(G, bad_p, Q)))
            self.assertFalse(np.isfinite(kernels.loglikeMissing(G, bad_p, Q)))
            self.assertFalse(np.isfinite(kernels.loglike(G, P, bad_q)))
            self.assertFalse(np.isfinite(kernels.loglikeMissing(G, P, bad_q)))
            self.assertFalse(np.isfinite(kernels.loglikeWeighted(G, bad_p, Q, u, w)))
        G_gl, P_gl, Q_gl, _ = makeEmFixture("likelihood", 131, 137, 5)
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_gl_p = P_gl.copy()
            bad_gl_p[4, 1] = bad_val
            bad_gl_q = Q_gl.copy()
            bad_gl_q[7, 2] = bad_val
            self.assertFalse(np.isfinite(kernels.loglike(G_gl, bad_gl_p, Q_gl)))
            self.assertFalse(np.isfinite(kernels.loglike(G_gl, P_gl, bad_gl_q)))
            self.assertFalse(np.isfinite(kernels.loglikeWeighted(G_gl, bad_gl_p, Q_gl, u, w)))
        # Verify non-GEMM paths, packed boundary semantics, and vector-log tails
        for k_sm in (1, 2, 3):
            g_sm, p_sm, q_sm, _ = makeEmFixture("packed", 11, 29, k_sm)
            l_sm, pl_sm, ql_sm, _ = makeEmFixture("likelihood", 11, 29, k_sm)
            u_sm = np.arange(0, 11, 2, dtype=np.uint32)
            w_sm = np.ones(len(u_sm), dtype=np.uint32)
            for bad_val in (np.nan, np.inf, -np.inf):
                bp, bq = p_sm.copy(), q_sm.copy()
                bp[2, 0] = bad_val
                bq[3, 0] = bad_val
                self.assertFalse(np.isfinite(kernels.loglike(g_sm, bp, q_sm)))
                self.assertFalse(np.isfinite(kernels.loglikeMissing(g_sm, bp, q_sm)))
                self.assertFalse(np.isfinite(kernels.loglike(g_sm, p_sm, bq)))
                self.assertFalse(np.isfinite(kernels.loglikeWeighted(g_sm, bp, q_sm, u_sm, w_sm)))
                bpl, bql = pl_sm.copy(), ql_sm.copy()
                bpl[2, 0] = bad_val
                bql[3, 0] = bad_val
                self.assertFalse(np.isfinite(kernels.loglike(l_sm, bpl, ql_sm)))
                self.assertFalse(np.isfinite(kernels.loglike(l_sm, pl_sm, bql)))
        # Exact packed boundary semantics for h in {0, 1, -0.0, <0, >1}
        q_one = np.ones((1, 1), dtype=np.float64)
        for geno, h_val, want in (
            (0, 0.0, "nan"),
            (1, 0.0, "ninf"),
            (2, 0.0, "ninf"),
            (2, 1.0, "nan"),
            (1, 1.0, "ninf"),
            (0, 1.0, "ninf"),
            (1, -0.0, "ninf"),
            (1, -0.1, "nan"),
            (1, 1.1, "nan"),
        ):
            g_bnd = packGenotypes(np.array([[geno]], dtype=np.uint8))
            got = kernels.loglike(g_bnd, np.array([[h_val]], dtype=np.float64), q_one)
            if want == "nan":
                self.assertTrue(np.isnan(got), f"geno={geno}, h={h_val}, got={got}")
            else:
                self.assertTrue(np.isneginf(got), f"geno={geno}, h={h_val}, got={got}")
        # Exercise every 8->4->2->1 vector-log tail length in fm_log_values
        rng_v = np.random.default_rng(7013)
        for n_v in (*range(1, 16), *range(64, 80)):
            x_v = rng_v.integers(0, 3, (3, n_v), dtype=np.uint8)
            g_v = packGenotypes(x_v)
            p_v = rng_v.uniform(0.1, 0.9, (3, 2))
            q_v = rng_v.dirichlet(np.ones(2), n_v)
            h_v = p_v @ q_v.T
            ref_v = float(np.sum(x_v * np.log(h_v) + (2.0 - x_v) * np.log(1.0 - h_v)))
            got_v = kernels.loglike(g_v, p_v, q_v)
            np.testing.assert_allclose(got_v, ref_v, atol=1e-11, rtol=1e-12)
        out = np.empty_like(Q)
        h, g = np.empty((Q.shape[0], 5, 5)), np.empty_like(Q)
        pool, work = sqp.blasWorkspace(5, 131, 137, limit=1 << 20)
        with pool.limit(limits=1, user_api="blas"):
            sqp.updateBlas(
                G["data"],
                None,
                P,
                Q,
                out,
                h,
                g,
                functions.simplexBasis(5),
                work,
                True,
                False,
                137,
                limit=1 << 20,
            )
        assertValid(P, out)
        pool_s, work_s = sqp.blasWorkspace(5, 131, 137, fixed=True, score=True)
        bad_p = P.copy()
        bad_p[4, 1] = np.nan
        with pool_s.limit(limits=1, user_api="blas"):
            ll_nan = sqp.updateBlas(
                G["data"],
                None,
                bad_p,
                Q,
                np.empty_like(Q),
                None,
                None,
                functions.simplexBasis(5),
                work_s,
                True,
                False,
                137,
                score=True,
            )
        self.assertTrue(np.isnan(ll_nan))

    def test_blocked_gemm_loglike_matches_reference_across_modes_and_tails(self):
        rng = np.random.default_rng(8821)
        for K in (3, 4, 8, 33):
            M, N = 79, 263
            x = rng.integers(0, 3, (M, N), dtype=np.uint8)
            x[::7, ::11] = 9
            G_pk = packGenotypes(x)
            P = rng.uniform(0.05, 0.95, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            H = P @ Q.T
            obs = x != 9
            d = np.where(obs, x, 0.0)
            ref_pk = float(np.sum(np.where(obs, d * np.log(H) + (2.0 - d) * np.log1p(-H), 0.0)))
            with self.subTest(kind="packed", K=K):
                np.testing.assert_allclose(
                    kernels.loglikeMissing(G_pk, P, Q), ref_pk, atol=2e-8, rtol=1e-12
                )
                fold_G = kernels.foldView(G_pk, 1, 3, 42)
                keep = obs & ~foldMask((M, N), 1, 3, 42)
                ref_fold = float(
                    np.sum(np.where(keep, d * np.log(H) + (2.0 - d) * np.log1p(-H), 0.0))
                )
                np.testing.assert_allclose(
                    kernels.loglikeMissing(fold_G, P, Q), ref_fold, atol=2e-8, rtol=1e-12
                )
                u = np.arange(0, M, 2, dtype=np.uint32)
                w = rng.integers(0, 4, len(u), dtype=np.uint32)
                row_ll = np.sum(
                    np.where(obs, d * np.log(H) + (2.0 - d) * np.log1p(-H), 0.0), axis=1
                )
                np.testing.assert_allclose(
                    kernels.loglikeWeighted(G_pk, P, Q, u, w),
                    float(np.dot(w, row_ll[u])),
                    atol=2e-8,
                    rtol=1e-12,
                )
            L = rng.dirichlet([0.4, 0.4, 0.4], (M, N)).astype(np.float32)
            L[::5, ::9] = np.float32(1 / 3)
            G_gl = kernels.likelihoodData(L, check=False)
            hc = np.clip(H, 1e-5, 1.0 - 1e-5)
            uc = 1.0 - hc
            dens = np.maximum(
                L[:, :, 0] * uc * uc + 2.0 * L[:, :, 1] * hc * uc + L[:, :, 2] * hc * hc, 1e-300
            )
            row_gl = np.sum(np.log(dens), axis=1)
            with self.subTest(kind="likelihood", K=K):
                np.testing.assert_allclose(
                    kernels.loglike(G_gl, P, Q), float(row_gl.sum()), atol=2e-8, rtol=1e-12
                )
                np.testing.assert_allclose(
                    kernels.loglikeWeighted(G_gl, P, Q, u, w),
                    float(np.dot(w, row_gl[u])),
                    atol=2e-8,
                    rtol=1e-12,
                )

    def test_high_k_mixed_sqp_and_slab_q_match_reference(self):
        rng = np.random.default_rng(8833)
        for K in (35, 65):
            M, N = 71, 73
            G, P, Q, _ = makeEmFixture("packed", M, N, K)
            basis = functions.simplexBasis(K)
            for fixed in (False, True):
                pool, work = sqp.blasWorkspace(
                    K, M, N, fixed=fixed, limit=defaults.SQP_MARKER_WORKSPACE_BYTES
                )
                q_ex, q_mx = np.empty_like(Q), np.empty_like(Q)
                hq, gq = np.empty((N, K, K)), np.empty((N, K))
                with pool.limit(limits=1, user_api="blas"):
                    sqp.updateBlas(
                        G["data"],
                        None,
                        P,
                        Q,
                        q_ex,
                        hq,
                        gq,
                        basis,
                        work,
                        True,
                        False,
                        N,
                        limit=64,
                        mixed=False,
                    )
                    sqp.updateBlas(
                        G["data"],
                        None,
                        P,
                        Q,
                        q_mx,
                        hq,
                        gq,
                        basis,
                        work,
                        True,
                        False,
                        N,
                        limit=64,
                        mixed=True,
                    )
                with self.subTest(K=K, fixed=fixed):
                    np.testing.assert_allclose(q_mx, q_ex, atol=2e-5, rtol=2e-5)
        for kind in ("packed", "likelihood"):
            G, P, Q, _ = makeEmFixture(kind, 131, 137, 5)
            gl = kernels.isLikelihood(G)
            S = functions.sqpState(P, Q, 31, 43)
            q_ref, q_slab = np.empty_like(Q), np.empty_like(Q)
            functions.sqpMap(G, P, Q, None, q_ref, S)
            kp = 5 * 6 // 2
            hq, gq = np.empty((137, kp)), np.empty((137, 5))
            with S["blas"][0].limit(limits=1, user_api="blas"):
                sqp.updateSlabQ(
                    None if gl else G["data"],
                    G["data"] if gl else None,
                    P,
                    Q,
                    q_slab,
                    hq,
                    gq,
                    S["B"],
                    S["blas"][1],
                    gl,
                    137,
                )
            with self.subTest(slab_q=kind):
                np.testing.assert_allclose(q_slab, q_ref, atol=2e-11, rtol=2e-11)
        x = rng.integers(0, 3, (19, 37), dtype=np.uint8)
        x[::4, ::5] = 9
        G_pk = packGenotypes(x)
        part = kernels.packedGenotypes(
            plink.packedFiles((G_pk["data"][:7], G_pk["data"][7:])), 37, mapped=True
        )
        s = np.array([1, 5, 7, 13, 18], dtype=np.uint32)
        order = rng.permutation(37).astype(np.uint32)
        sub = utils._subsetData(part, s, 1 << 20, order=order)
        np.testing.assert_array_equal(_unpack(sub), x[s][:, order])
        with tempfile.TemporaryDirectory() as dr:
            mm = readonlyMemmap(G_pk["data"], dr, "panel.npy")
            with plink.mappedStream(mm, np):
                plink.mappedRelease(mm, 0, len(mm), np, threshold=0)
            np.testing.assert_array_equal(mm, G_pk["data"])
            self.assertEqual(plink._mappedBase(mm[::2], np), (None, 0))
            gran = getattr(mmap, "ALLOCATIONGRANULARITY", mmap.PAGESIZE)
            raw = Path(dr) / "offset.bin"
            raw.write_bytes(bytes(gran + 64))
            off_mm = np.memmap(raw, dtype=np.uint8, mode="r", offset=gran + 16, shape=(48,))
            self.assertEqual(plink._mappedBase(off_mm, np)[1], 16)
        pool, work = sqp.blasWorkspace(64, 16, 16, fixed=True, score=True)
        P64 = rng.uniform(0.1, 0.9, (16, 64))
        Q64 = rng.dirichlet(np.ones(64), 16)
        X64 = packGenotypes(rng.integers(0, 3, (16, 16), dtype=np.uint8))["data"]
        B64 = functions.simplexBasis(64)
        q64 = np.empty_like(Q64)
        with pool.limit(limits=1, user_api="blas"):
            ll64 = sqp.updateBlas(
                X64,
                None,
                P64,
                Q64,
                q64,
                np.empty((16, 64, 64)),
                np.empty_like(Q64),
                B64,
                work,
                True,
                False,
                16,
                score=True,
                limit=64,
                mixed=True,
            )
        self.assertTrue(np.isfinite(ll64))
        assertValid(P64, q64)
        q0 = np.empty_like(Q)
        with S["blas"][0].limit(limits=1, user_api="blas"):
            sqp.updateSlabQ(
                None, G["data"][:0], P[:0], Q, q0, hq, gq, S["B"], S["blas"][1], True, len(Q)
            )
        assertValid(P, q0)
        with S["blas"][0].limit(limits=1, user_api="blas"):
            sqp.updateSlabQ(
                np.empty((0, (len(Q) + 3) // 4), dtype=np.uint8),
                None,
                P[:0],
                Q,
                q0,
                hq,
                gq,
                S["B"],
                S["blas"][1],
                False,
                len(Q),
            )
        assertValid(P, q0)

    def test_prelock_cpu_simd_and_blas_guards(self):
        rng = np.random.default_rng(2026)

        # Blocked GEMM scoring for K=2, 3 at N >= 8192 matches exact scalar scoring
        N = 8192
        M = 8
        geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
        geno[0, ::17] = 9
        G_p = packGenotypes(geno)
        L_arr = rng.uniform(0.05, 1.0, (M, N, 3)).astype(np.float32)
        L_arr /= L_arr.sum(axis=2, keepdims=True)
        L_arr[0, :16] = np.float32(1.0 / 3.0)
        G_l = kernels.likelihoodData(L_arr)
        for K in (2, 3):
            P = rng.uniform(0.05, 0.95, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            h = np.clip(P @ Q.T, 1e-10, 1.0 - 1e-10)
            ref_p = float(
                np.sum(np.where(geno == 9, 0.0, geno * np.log(h) + (2.0 - geno) * np.log(1.0 - h)))
            )
            got_p = kernels.loglikeMissing(G_p, P, Q)
            self.assertAlmostEqual(got_p, ref_p, delta=1e-7 * M * N)
            hl = np.clip(P @ Q.T, 1e-5, 1.0 - 1e-5)
            d = L_arr.astype(np.float64)
            v = (
                d[:, :, 0] * (1.0 - hl) ** 2
                + 2.0 * d[:, :, 1] * hl * (1.0 - hl)
                + d[:, :, 2] * hl * hl
            )
            flat = (L_arr[:, :, 0] == L_arr[:, :, 1]) & (L_arr[:, :, 1] == L_arr[:, :, 2])
            v = np.where(flat, d[:, :, 0], v)
            ref_l = float(np.sum(np.log(np.maximum(v, 1e-300))))
            got_l = kernels.loglike(G_l, P, Q)
            self.assertAlmostEqual(got_l, ref_l, delta=1e-7 * M * N)

        # Non-finite P propagates NaN through SIMD fm_gl_factors and fm_log_products
        P_nan = np.full((M, 2), 0.5)
        Q_ok = np.full((N, 2), 0.5)
        for bad in (np.nan, np.inf, -np.inf):
            P_bad = P_nan.copy()
            P_bad[0, 0] = bad
            self.assertTrue(np.isnan(shared.loglikeLikelihood(L_arr, P_bad, Q_ok)))

        # fixed=True BLAS EM omits ab buffers and matches exact scalar EM across modes
        M_em, N_em, K_em = 140, 136, 8
        Gp_em, P_em, Q_em, _ = makeEmFixture("packed", M_em, N_em, K_em)
        L_em = rng.uniform(0.05, 1.0, (M_em, N_em, 3)).astype(np.float32)
        L_em /= L_em.sum(axis=2, keepdims=True)
        Gl_em = kernels.likelihoodData(L_em)
        u_em = np.arange(0, M_em, 2, dtype=np.uint32)
        w_em = np.full(len(u_em), 2, dtype=np.uint32)
        w_em[0] = 0
        ws = sqp.emWorkspace(K_em, M_em, N_em, fixed=True)
        self.assertIsNotNone(ws)
        pool, work, sums, qc = ws
        with self.assertRaisesRegex(ValueError, "Invalid EM workspace"):
            sqp.updateEm(
                Gp_em["data"],
                None,
                P_em,
                np.empty_like(P_em),
                Q_em,
                np.zeros_like(Q_em),
                work,
                sums,
                qc,
            )
        for gl_flag, G_cur in ((False, Gp_em), (True, Gl_em)):
            for fold, markers, weights in ((-1, None, None), (0, None, None), (-1, u_em, w_em)):
                t_blas = np.zeros_like(Q_em)
                t_ref = np.zeros_like(Q_em)
                with kernels.serialBlas(pool):
                    sqp.updateEm(
                        None if gl_flag else G_cur["data"],
                        G_cur["data"] if gl_flag else None,
                        P_em,
                        None,
                        Q_em,
                        t_blas,
                        work,
                        sums,
                        qc,
                        markers,
                        weights,
                        fold,
                        3 if fold >= 0 else 1,
                        7,
                    )
                if gl_flag:
                    em.accelLikelihood(
                        G_cur["data"],
                        P_em,
                        None,
                        Q_em,
                        t_ref,
                        markers,
                        weights,
                        fold,
                        3 if fold >= 0 else 1,
                        7,
                    )
                else:
                    em.accelPacked(
                        G_cur["data"],
                        P_em,
                        None,
                        Q_em,
                        t_ref,
                        N_em,
                        markers,
                        weights,
                        fold,
                        3 if fold >= 0 else 1,
                        7,
                    )
                np.testing.assert_allclose(t_blas, t_ref, rtol=1e-12, atol=1e-12)

        # prepareCache32 reuses matching output buffers in place
        X_c = rng.uniform(0.05, 0.95, (137, 8))
        a1, p1 = sqp.prepareCache32(X_c, 1 << 20, outer=True)
        a2, p2 = sqp.prepareCache32(X_c, 1 << 20, outer=True, out=(a1, p1))
        self.assertIs(a1.base, a2.base)
        self.assertIs(p1.base, p2.base)
        np.testing.assert_array_equal(a2, X_c.astype(np.float32))

        # zalProducts matches exact Gram and RHS algebra across depths 1..3
        for depth in (1, 2, 3):
            up = rng.normal(size=(depth, 29, 3)).astype(np.float32)
            vp = rng.normal(size=(depth, 29, 3)).astype(np.float32)
            uq = rng.normal(size=(depth, 17, 3)).astype(np.float32)
            vq = rng.normal(size=(depth, 17, 3)).astype(np.float32)
            wt = rng.integers(0, 4, size=29, dtype=np.uint32)
            for w_cur in (None, wt):
                A_got = np.empty((depth, depth))
                b_got = np.empty(depth)
                sel = depth - 1
                ok = kernels.zalProducts(
                    up.reshape(depth, -1),
                    vp.reshape(depth, -1),
                    uq.reshape(depth, -1),
                    vq.reshape(depth, -1),
                    A_got,
                    b_got,
                    sel,
                    w_cur,
                )
                self.assertTrue(ok)
                wp = np.ones(29) if w_cur is None else w_cur.astype(np.float64)
                up64 = up.astype(np.float64)
                dp64 = (up - vp).astype(np.float64)
                uq64 = uq.astype(np.float64).reshape(depth, -1)
                dq64 = (uq - vq).astype(np.float64).reshape(depth, -1)
                wup = (up64 * wp[None, :, None]).reshape(depth, -1)
                A_ref = wup @ dp64.reshape(depth, -1).T + uq64 @ dq64.T
                b_ref = -(wup @ up64[sel].reshape(-1) + uq64 @ uq64[sel])
                np.testing.assert_allclose(A_got, A_ref, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(b_got, b_ref, rtol=1e-12, atol=1e-12)

        # updateSlabQ(..., release=True) leaves anonymous RAM arrays intact
        G_ram = rng.integers(0, 256, size=(64, 16), dtype=np.uint8)
        G_ref = G_ram.copy()
        P_ram = rng.uniform(0.05, 0.95, (64, 3))
        Q_ram = rng.dirichlet(np.ones(3), 64)
        B_ram = functions.simplexBasis(3)
        pool, work = sqp.blasWorkspace(3, 64, 64)
        q_a, q_b = np.empty_like(Q_ram), np.empty_like(Q_ram)
        hq, gq = np.empty((64, 6)), np.empty((64, 3))
        L_empty = np.empty((0, 0, 3), np.float32)
        with pool.limit(limits=1, user_api="blas"):
            sqp.updateSlabQ(
                G_ram, L_empty, P_ram, Q_ram, q_a, hq, gq, B_ram, work, False, 64, release=False
            )
            sqp.updateSlabQ(
                G_ram, L_empty, P_ram, Q_ram, q_b, hq, gq, B_ram, work, False, 64, release=True
            )
        np.testing.assert_array_equal(G_ram, G_ref)
        np.testing.assert_array_equal(q_b, q_a)

        # updateSlabQ with nonzero n0 matches single-pass updateSlabQ
        q_c = np.empty_like(Q_ram)
        with pool.limit(limits=1, user_api="blas"):
            sqp.updateSlabQ(
                G_ram,
                L_empty,
                P_ram,
                Q_ram[:25],
                q_c[:25],
                hq[:25],
                gq[:25],
                B_ram,
                work,
                False,
                64,
                n0=0,
            )
            sqp.updateSlabQ(
                G_ram,
                L_empty,
                P_ram,
                Q_ram[25:],
                q_c[25:],
                hq[:39],
                gq[:39],
                B_ram,
                work,
                False,
                64,
                n0=25,
            )
        np.testing.assert_allclose(q_c, q_a, rtol=1e-12, atol=1e-12)

        # Scored SQP matches loglikePacked on rare-variant h=1e-5 and propagates NaN on h=0
        P_rare = np.full((64, 3), 1e-5)
        G_hom = np.full((64, 16), 0xFF, dtype=np.uint8)
        pool_s, work_s = sqp.blasWorkspace(3, 64, 64, fixed=True, score=True)
        with pool_s.limit(limits=1, user_api="blas"):
            ll_sqp = sqp.updateBlas(
                G_hom,
                L_empty,
                P_rare,
                Q_ram,
                np.empty_like(Q_ram),
                None,
                None,
                B_ram,
                work_s,
                True,
                False,
                64,
                score=True,
            )
        ll_ref = shared.loglikePacked(G_hom, P_rare, Q_ram, 64, True)
        self.assertLessEqual(
            abs(ll_sqp - ll_ref), 256.0 * np.finfo(np.float64).eps * max(1.0, abs(ll_ref))
        )
        P_zero = np.zeros((64, 3))
        with pool_s.limit(limits=1, user_api="blas"):
            ll_bad = sqp.updateBlas(
                G_hom,
                L_empty,
                P_zero,
                Q_ram,
                np.empty_like(Q_ram),
                None,
                None,
                B_ram,
                work_s,
                True,
                False,
                64,
                score=True,
            )
        self.assertTrue(np.isnan(ll_bad))

        # Zero-weight rows in updateBlas preserve P and zero grad/hess
        out_w = np.full_like(P_ram, np.nan)
        hw = np.full((64, 3, 3), np.nan)
        gw = np.full_like(P_ram, np.nan)
        idx_w = np.arange(64, dtype=np.uint32)
        wt_w = np.ones(64, dtype=np.uint32)
        wt_w[::7] = 0
        with pool.limit(limits=1, user_api="blas"):
            sqp.updateBlas(
                G_ram,
                L_empty,
                P_ram,
                Q_ram,
                out_w,
                hw,
                gw,
                B_ram,
                work,
                False,
                False,
                64,
                markers=idx_w,
                weights=wt_w,
            )
        np.testing.assert_array_equal(out_w[::7], P_ram[::7])
        np.testing.assert_array_equal(gw[::7], 0.0)
        np.testing.assert_array_equal(hw[::7], 0.0)

        # CV deviance kernels propagate NaN instead of clamping to finite values
        P_nan = P_ram.copy()
        P_nan[0, 0] = np.nan
        r_dev = np.empty(2)
        shared.devianceFoldPacked(G_ram, P_nan, Q_ram, r_dev, 64, 0, 3, 17)
        self.assertTrue(np.isnan(r_dev[0]))
        L_gl = np.full((64, 64, 3), [0.8, 0.15, 0.05], dtype=np.float32)
        shared.likelihoodFold(L_gl, P_nan, Q_ram, r_dev, 0, 3, 17)
        self.assertTrue(np.isnan(r_dev[0]))

        # gpu.projectP rejects fold-masked inputs regardless of sample count
        G_fold = kernels.foldView(kernels.packedGenotypes(G_ram, 64), 0, 3, 17)
        with self.assertRaisesRegex(ValueError, "fold masks"):
            gpu.projectP(G_fold, np.full(64, 0.5, np.float32), np.empty((2048, 3)))

        # plink._mappedBase preserves slice offsets inside readonly memmaps
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.bin"
            raw = np.arange(4096, dtype=np.uint8).reshape(64, 64)
            raw.tofile(path)
            mm = np.memmap(path, dtype=np.uint8, mode="r", shape=(64, 64))
            try:
                base0, off0 = plink._mappedBase(mm, np)
                base1, off1 = plink._mappedBase(mm[17:39], np)
                self.assertIs(base0, mm)
                self.assertIs(base1, mm)
                self.assertEqual(off1 - off0, 17 * 64)

                # Out-of-core _dispatchEM matches in-memory accelP for single and multi-file PLINK
                part = plink.packedFiles([mm[:30], mm[30:]])
                G_mm = kernels.packedGenotypes(mm, 256, mapped=True)
                G_part = kernels.packedGenotypes(part, 256, mapped=True)
                G_mem = kernels.packedGenotypes(raw.copy(), 256)
                rng_em = np.random.default_rng(31)
                P_em = rng_em.uniform(0.1, 0.9, (64, 5))
                Q_em = rng_em.dirichlet(np.ones(5), 256)
                P_ref, T_ref = np.empty_like(P_em), np.zeros_like(Q_em)
                kernels.accelP(G_mem, P_em, P_ref, Q_em, T_ref)
                with (
                    patch.object(plink, "mappedExceedsRam", return_value=True),
                    patch.object(plink, "mappedSlabRows", return_value=20),
                ):
                    for panel in (G_mm, G_part):
                        P_got, T_got = np.empty_like(P_em), np.zeros_like(Q_em)
                        em_cache = {}
                        kernels.accelP(panel, P_em, P_got, Q_em, T_got, em=em_cache)
                        np.testing.assert_allclose(P_got, P_ref, rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(T_got, T_ref, rtol=1e-12, atol=1e-12)

                    # Fold-masked out-of-core _dispatchEM slabs and releases pages cleanly
                    Pf_ref, Tf_ref = np.empty_like(P_em), np.zeros_like(Q_em)
                    kernels.accelP(kernels.foldView(G_mem, 1, 5, 7), P_em, Pf_ref, Q_em, Tf_ref)
                    for panel in (G_mm, G_part):
                        Pf_got, Tf_got = np.empty_like(P_em), np.zeros_like(Q_em)
                        with patch.object(
                            plink, "mappedRelease", wraps=plink.mappedRelease
                        ) as rel_em:
                            kernels.accelP(
                                kernels.foldView(panel, 1, 5, 7), P_em, Pf_got, Q_em, Tf_got, em={}
                            )
                        self.assertGreaterEqual(rel_em.call_count, 3)
                        np.testing.assert_allclose(Pf_got, Pf_ref, rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(Tf_got, Tf_ref, rtol=1e-12, atol=1e-12)

                    # Out-of-core sqpMap uses sequential slab Q even when stop <= n_chunk
                    S_slab = functions.sqpState(P_em, Q_em, 32, 512, mapped=True, stats=False)
                    S_slab["slab_q"] = True
                    Q_slab_ref = np.empty_like(Q_em)
                    S_mem = functions.sqpState(P_em, Q_em, 32, 512, stats=False)
                    functions.sqpMap(G_mem, P_em, Q_em, None, Q_slab_ref, S_mem)
                    Q_slab_got = np.empty_like(Q_em)
                    with patch.object(
                        functions, "_updateSlabQ", wraps=functions._updateSlabQ
                    ) as slab_call:
                        functions.sqpMap(G_mm, P_em, Q_em, None, Q_slab_got, S_slab)
                    self.assertEqual(slab_call.call_count, 1)
                    self.assertTrue(slab_call.call_args.kwargs["release"])
                    np.testing.assert_allclose(Q_slab_got, Q_slab_ref, rtol=1e-12, atol=1e-12)

                # Multi-file BLAS EM out-of-core slabbing exercises _blasEM with partitioned rows
                big_path = Path(tmp) / "big.bin"
                big_raw = rng_em.integers(0, 256, (128, 4096), dtype=np.uint8)
                big_raw.tofile(big_path)
                big_mm = np.memmap(big_path, dtype=np.uint8, mode="r", shape=(128, 4096))
                try:
                    big_part = kernels.packedGenotypes(
                        plink.packedFiles([big_mm[:60], big_mm[60:]]), 16384, mapped=True
                    )
                    big_mem = kernels.packedGenotypes(big_raw, 16384)
                    P_big = rng_em.uniform(0.1, 0.9, (128, 5))
                    Q_big = rng_em.dirichlet(np.ones(5), 16384)
                    Pb_ref, Tb_ref = np.empty_like(P_big), np.zeros_like(Q_big)
                    kernels.accelP(big_mem, P_big, Pb_ref, Q_big, Tb_ref)
                    with (
                        patch.object(plink, "mappedExceedsRam", return_value=True),
                        patch.object(plink, "mappedSlabRows", return_value=64),
                    ):
                        Pb_got, Tb_got = np.empty_like(P_big), np.zeros_like(Q_big)
                        kernels.accelP(big_part, P_big, Pb_got, Q_big, Tb_got, em={})
                        np.testing.assert_allclose(Pb_got, Pb_ref, rtol=1e-11, atol=1e-11)
                        np.testing.assert_allclose(Tb_got, Tb_ref, rtol=1e-11, atol=1e-11)
                finally:
                    big_mm._mmap.close()
            finally:
                mm._mmap.close()

        # _sqpPMarkers handles unsorted markers across shards and rejects invalid indices
        G_u = kernels.packedGenotypes(G_ram, 64)
        S_u = functions.sqpState(P_ram, Q_ram, 20, 13)
        idx_u = np.array([45, 3, 27, 11, 61, 19], dtype=np.uint32)
        wt_u = np.array([2, 1, 3, 1, 2, 4], dtype=np.uint32)
        ord_u = np.argsort(idx_u)
        P_uns = P_ram.copy()
        P_srt = P_ram.copy()
        functions.sqpMap(
            G_u, P_ram, Q_ram, P_uns, np.empty_like(Q_ram), S_u, markers=idx_u, weights=wt_u
        )
        functions.sqpMap(
            G_u,
            P_ram,
            Q_ram,
            P_srt,
            np.empty_like(Q_ram),
            S_u,
            markers=idx_u[ord_u],
            weights=wt_u[ord_u],
        )
        np.testing.assert_allclose(P_uns[idx_u], P_srt[idx_u], rtol=1e-12, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "unique"):
            functions._sqpP(
                G_u,
                P_ram,
                Q_ram,
                P_ram.copy(),
                S_u,
                np.array([5, 2, 5], dtype=np.uint32),
                np.ones(3, dtype=np.uint32),
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            functions._sqpP(
                G_u,
                P_ram,
                Q_ram,
                P_ram.copy(),
                S_u,
                np.array([2, 64], dtype=np.uint32),
                np.ones(2, dtype=np.uint32),
            )

        # _bootstrapEmStep initializes lazy T to zero instead of uninitialized memory
        S_b = {}
        P1_b, P2_b = P_ram.copy(), P_ram.copy()
        Q1_b, Q2_b = np.empty_like(Q_ram), np.empty_like(Q_ram)
        L_b0 = kernels.loglikeWeighted(G_u, P_ram, Q_ram, idx_u[ord_u], wt_u[ord_u])
        L_b1 = functions._bootstrapEmStep(
            G_u,
            P_ram.copy(),
            Q_ram.copy(),
            None,
            P1_b,
            P2_b,
            Q1_b,
            Q2_b,
            idx_u[ord_u],
            wt_u[ord_u],
            None,
            L_b0,
            S_b,
        )
        self.assertTrue(np.isfinite(L_b1))
        self.assertEqual(S_b["T"].shape, Q_ram.shape)

        # CUDA tile_weights32 is compiled for K > 16 when gl=False and sources avoid host macros
        src_k24 = gpu._kernelSource(
            gpu._CUDA_SOURCE + gpu._LIKELIHOOD_CUDA_SOURCE + gpu._TILED_CUDA_SOURCE,
            24,
            gpu._kernelConfiguration(24)[0],
            False,
        )
        self.assertIn("void tile_weights32(", src_k24.split("#if FM_K <= 16")[0])
        host_macros = re.compile(
            r"\b(?:NAN|INFINITY|HUGE_VAL|INT_MAX|UINT_MAX|DBL_MAX|FLT_MAX|NULL|size_t)\b|std::"
        )
        for src in (
            gpu._CUDA_COMMON,
            gpu._CUDA_SOURCE,
            gpu._TILED_CUDA_SOURCE,
            gpu._AUX_CUDA_SOURCE,
            gpu._LIKELIHOOD_CUDA_SOURCE,
            gpu._BOOT_CUDA_SOURCE,
        ):
            self.assertIsNone(host_macros.search(src))

        # Sample-tiled GEMM loglike matches reference when Q exceeds L3 cache
        rng_ll = np.random.default_rng(73)
        M_ll, N_ll, K_ll = 130, 8200, 64
        B_ll = rng_ll.integers(0, 256, (M_ll, N_ll // 4), dtype=np.uint8)
        P_ll = rng_ll.uniform(0.05, 0.95, (M_ll, K_ll))
        Q_ll = rng_ll.dirichlet(np.ones(K_ll), N_ll)
        G_ll = kernels.packedGenotypes(B_ll, N_ll)
        ref_ll = shared.loglikePacked(B_ll, P_ll, Q_ll, N_ll, missing=True)
        # Compare against chunked 1-row-slab evaluation that bypasses sample_tiled
        ref_direct = sum(
            shared.loglikePacked(B_ll[b : b + 64], P_ll[b : b + 64], Q_ll, N_ll, missing=True)
            for b in range(0, M_ll, 64)
        )
        self.assertAlmostEqual(ref_ll, ref_direct, delta=1e-7 * abs(ref_direct))
        got_fold = kernels.loglike(kernels.foldView(G_ll, 2, 5, 19), P_ll, Q_ll)
        ref_fold = sum(
            shared.loglikePacked(
                B_ll[b : b + 64],
                P_ll[b : b + 64],
                Q_ll,
                N_ll,
                missing=True,
                fold=2,
                folds=5,
                seed=19,
                m0=b,
            )
            for b in range(0, M_ll, 64)
        )
        self.assertAlmostEqual(got_fold, ref_fold, delta=1e-7 * abs(ref_fold))
        P_ll_bad = P_ll.copy()
        P_ll_bad[-1, 0] = np.nan
        self.assertTrue(np.isnan(shared.loglikePacked(B_ll, P_ll_bad, Q_ll, N_ll, missing=True)))

        # Scored SQP tile detects non-unit h via SIMD and matches batched reference
        P_bad = P_ram.copy()
        P_bad[0] = 0.0
        S_sc = functions.sqpState(P_ram, Q_ram, 64, 64, score=True, stats=False)
        L_good = functions.sqpMap(G_u, P_ram, Q_ram, None, np.empty_like(Q_ram), S_sc, score=True)
        self.assertAlmostEqual(L_good, kernels.loglikeMissing(G_u, P_ram, Q_ram), delta=1e-10)
        L_bad = functions.sqpMap(G_u, P_bad, Q_ram, None, np.empty_like(Q_ram), S_sc, score=True)
        self.assertFalse(np.isfinite(L_bad))

        # Resident GPU _svdTiles skips dead staging buffers for projection and frequency passes
        cp_res, _, _ = fakeCupy()
        kern_res = dict.fromkeys(
            ("decode_centered_packed", "center_likelihood", "estimate_likelihood_freq")
        )
        tok = gpu._CUDA_SCOPE.set({"source": G_u["data"], "device": 0, "input": G_u["data"]})
        try:
            with patch.object(gpu, "_auxKernels", return_value=kern_res):
                T_res = gpu._svdTiles(cp_res, np, G_u, None, 4, 1 << 20, project=True)
                T_frq = gpu._svdTiles(cp_res, np, G_u, None, 1, 1 << 20, center=False)
                T_cen = gpu._svdTiles(cp_res, np, G_u, None, 4, 1 << 20, center=True)
            self.assertIsNone(T_res["B"])
            self.assertIsNone(T_res["f"])
            self.assertIsNone(T_frq["B"])
            self.assertIsNone(T_frq["f"])
            self.assertIsNotNone(T_cen["B"])
        finally:
            gpu._CUDA_SCOPE.reset(tok)

        # CUDA portability: eager RawModule.compile, CuPy cache/ROCm/CC checks, and copyPool
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUPY_CACHE_DIR", None)
            os.environ.pop("CUPY_CACHE_IN_MEMORY", None)
            with patch.object(gpu.os, "access", return_value=False):
                gpu._ensureCupyCache()
            self.assertEqual(os.environ.get("CUPY_CACHE_IN_MEMORY"), "1")
            os.environ.pop("CUPY_CACHE_IN_MEMORY", None)

        for raw_omp, want in (("", 1), ("0", 1), ("bad", 1), ("4,1", 4)):
            with patch.dict(os.environ, {"OMP_NUM_THREADS": raw_omp}):
                workers, ctx = gpu._copyPool()
                with ctx:
                    self.assertEqual(workers, want)

        def failCompile():
            raise RuntimeError("NVRTC syntax error")

        cp_bad = SimpleNamespace(RawModule=lambda **kw: SimpleNamespace(compile=failCompile))
        key_bad = ("portability-test", id(cp_bad))
        with self.assertRaisesRegex(ValueError, "NVRTC syntax error"):
            gpu._rawModule(cp_bad, key_bad, lambda: "")
        self.assertNotIn(key_bad, gpu._CUDA_MODULES)

        # Zero-header NVRTC syntax check on CI/dev hosts with clang++ or g++ available
        cxx = shutil.which("clang++") or shutil.which("g++")
        if cxx is not None:
            stub = (
                "#define __global__\n#define __device__\n#define __shared__\n"
                "#define __forceinline__ inline\n#define __noinline__\n"
                "#define __launch_bounds__(...)\n#define __restrict__ __restrict\n"
                "struct uint3 { unsigned int x, y, z; };\n"
                "struct dim3 { unsigned int x, y, z; };\n"
                "extern const uint3 threadIdx, blockIdx;\n"
                "extern const dim3 blockDim, gridDim;\n"
                "struct float4 { float x, y, z, w; };\n"
                "struct double2 { double x, y; };\n"
                "float4 make_float4(float, float, float, float);\n"
                "void __syncthreads(); int __syncthreads_and(int);\n"
                "unsigned int __ballot_sync(unsigned int, int);\n"
                "int __shfl_sync(unsigned int, int, int, int w = 32);\n"
                "double __shfl_sync(unsigned int, double, int, int w = 32);\n"
                "float __shfl_sync(unsigned int, float, int, int w = 32);\n"
                "int __shfl_down_sync(unsigned int, int, unsigned int, int w = 32);\n"
                "double __shfl_down_sync(unsigned int, double, unsigned int, int w = 32);\n"
                "float __shfl_down_sync(unsigned int, float, unsigned int, int w = 32);\n"
                "double __longlong_as_double(long long); float __double2float_rn(double);\n"
                "unsigned int __float_as_uint(float); float __uint_as_float(unsigned int);\n"
                "unsigned long long __umul64hi(unsigned long long, unsigned long long);\n"
                "int min(int, int); int max(int, int);\n"
                "double fmax(double, double); double fmin(double, double);\n"
                "float fmaxf(float, float); float fminf(float, float);\n"
                "float fmaf(float, float, float); double fabs(double); float fabsf(float);\n"
                "double sqrt(double); double log(double); float logf(float);\n"
                "bool isfinite(double); bool isfinite(float);\n"
                "bool signbit(float); bool signbit(double); int __popc(unsigned int);\n"
            )
            checks = [gpu._AUX_CUDA_SOURCE]
            for k_chk in (2, 16, 24, 75, 128):
                blk = gpu._kernelConfiguration(k_chk)[0]
                for gl_chk in (False, True):
                    checks.append(
                        gpu._kernelSource(
                            gpu._CUDA_SOURCE
                            + gpu._LIKELIHOOD_CUDA_SOURCE
                            + gpu._TILED_CUDA_SOURCE
                            + gpu._BOOT_CUDA_SOURCE,
                            k_chk,
                            blk,
                            gl_chk,
                        )
                    )
            with tempfile.TemporaryDirectory() as td:
                for idx_c, code in enumerate(checks):
                    src_p = Path(td) / f"k{idx_c}.cpp"
                    src_p.write_text(stub + code, encoding="utf-8")
                    res = subprocess.run(
                        [cxx, "-std=c++17", "-nostdinc", "-nostdinc++", "-fsyntax-only", src_p],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res.returncode, 0, res.stderr)

        # HPC/cloud guards: cgroup/SLURM memory parsing, network fileKey, and FUSE fsync/copystat
        self.assertEqual(plink._parseBytes("16 GB", 1), 16 << 30)
        self.assertEqual(plink._parseBytes("1.5G", 1), int(1.5 * (1 << 30)))
        self.assertEqual(plink._cgroupRelative("slurm/job/step", "slurm/job"), "step")
        with patch.dict(
            os.environ,
            {"SLURM_MEM_PER_CPU": "2048", "SLURM_CPUS_ON_NODE": "16", "SLURM_NTASKS_PER_NODE": "4"},
            clear=True,
        ):
            self.assertLessEqual(plink._jobRamBytes(), 4 * (2048 << 20))
        with tempfile.TemporaryDirectory() as td:
            f_net = Path(td) / "a.bed"
            f_net.write_bytes(b"abc")
            mounts = {str(Path(td).resolve()): "lustre mds@tcp:/fs"}
            k_net = utils.fileKey(f_net, mounts)
            self.assertNotIn("device", k_net)
            self.assertIn("inode", k_net)
            dst_c = Path(td) / "b.bed"
            with (
                patch.object(os, "link", side_effect=OSError(errno.EPERM, "no link")),
                patch.object(shutil, "copystat", side_effect=OSError(errno.EPERM, "no chmod")),
            ):
                app._cloneOutput(f_net, dst_c)
            self.assertEqual(dst_c.read_bytes(), b"abc")
        with patch.object(os, "fsync", side_effect=OSError(errno.EPERM, "fuse")):
            utils._fsyncFd(0, readonly=True)
        with patch.object(os, "open", side_effect=OSError(errno.EACCES, "dropbox")):
            app._syncDir(".")

        # Direct 1D supervised sqpRun enforces supervision before scoring initial Q
        G_sup, P_sup, Q_sup, _ = makeEmFixture("packed", 41, 19, 3)
        y_sup = np.zeros(19, dtype=np.uint8)
        y_sup[:6] = [1, 1, 2, 2, 3, 3]
        Q_unproj = np.full_like(Q_sup, 1.0 / 3.0)
        nrm_sup = np.full(19, 2.0 * 41)
        res_sup = functions.sqpRun(
            G_sup,
            P_sup.copy(),
            Q_unproj,
            nrm_sup,
            y_sup,
            {"iter": 2, "tole": 0.0, "check": 1, "quiet": True},
        )
        self.assertNotEqual(res_sup["status"], "stalled optimization")
        Q_exp = Q_unproj.copy()
        kernels.superQ(Q_exp, y_sup)
        np.testing.assert_array_equal(Q_unproj[:6], Q_exp[:6])

        # bootBlock handles subnormal and overflowing genetic spans without OverflowError
        with tempfile.TemporaryDirectory() as td:
            sub_pfx = Path(td) / "sub"
            (sub_pfx.with_suffix(".bim")).write_text(
                "1 rs1 0.0 1 A G\n1 rs2 1e-320 2 A G\n1 rs3 2e-320 3 A G\n", encoding="utf-8"
            )
            self.assertEqual(utils.bootBlock(str(sub_pfx), 3)[0], 3)
            inf_pfx = Path(td) / "inf"
            (inf_pfx.with_suffix(".bim")).write_text(
                "1 rs1 -1e308 1 A G\n1 rs2 1e308 2 A G\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "genetic map"):
                utils.bootBlock(str(inf_pfx), 2)

        # _bootBackend OOM fallback preserves max(r, qn) workspace rows
        fail_oom = {"active": False}

        def fakeEmpty(shape, dtype=None):
            if fail_oom["active"]:
                fail_oom["active"] = False
                raise MemoryError("oom")
            return np.empty(shape, dtype=dtype)

        cp_oom, _, _ = fakeCupy(1 << 30, 1 << 30, empty=fakeEmpty)
        r_tile, n_tot, k_b = 16, 32, 3
        kp_b = k_b * (k_b + 1) // 2
        G_oom, P_oom, Q_oom, _ = makeEmFixture("packed", 40, n_tot, k_b)
        W_oom = {"n": r_tile, "qn": 8, "g": np.empty((r_tile, k_b)), "h": np.empty((r_tile, kp_b))}

        def makeTiled(*_a, **_kw):
            fail_oom["active"] = True
            return W_oom

        mod_oom = SimpleNamespace(get_function=lambda name: name)
        with (
            patch.object(gpu, "_rawModule", return_value=mod_oom),
            patch.object(gpu, "_auxKernels", return_value={}),
            patch.object(gpu, "_residentInput", return_value=G_oom["data"]),
            patch.object(gpu, "_tiledWorkspace", side_effect=makeTiled),
            patch.object(gpu, "_deviceReserve", return_value=(1 << 30, 0)),
        ):
            out_D = gpu._bootBackend(
                cp_oom, np, G_oom, P_oom, Q_oom, None, {"fixed": True, "boot_mixed": False}
            )
        self.assertEqual(out_D["tiled"]["g"].shape, (r_tile, k_b))
        self.assertEqual(out_D["tiled"]["h"].shape, (r_tile, kp_b))

        # Lazy-fold mixed SQP matches exact float64 statistics for packed and GL inputs
        for kind_f in ("packed", "likelihood"):
            G_fm, P_fm, Q_fm, _ = makeEmFixture(kind_f, 73, 69, 5)
            Gf = kernels.foldView(G_fm, 1, 5, 19)
            S_ex = functions.sqpState(P_fm, Q_fm, stats=False)
            S_mx = functions.sqpState(P_fm, Q_fm, stats=False)
            S_mx["mixed"] = True
            P_ex, Q_ex = np.empty_like(P_fm), np.empty_like(Q_fm)
            P_mx, Q_mx = np.empty_like(P_fm), np.empty_like(Q_fm)
            functions.sqpMap(Gf, P_fm, Q_fm, P_ex, Q_ex, S_ex)
            functions.sqpMap(Gf, P_fm, Q_fm, P_mx, Q_mx, S_mx)
            np.testing.assert_allclose(Q_mx, Q_ex, atol=2e-5, rtol=0)
            np.testing.assert_allclose(P_mx, P_ex, atol=2e-5, rtol=0)

        # Weighted K=20 Q-update with precomputed P outer products matches full marker expansion
        G_w20, P_w20, Q_w20, _ = makeEmFixture("packed", 71, 137, 20)
        u_w20 = np.array([2, 5, 11, 23, 37, 51, 68], dtype=np.uint32)
        w_w20 = np.array([2, 0, 3, 1, 0, 4, 1], dtype=np.uint32)
        S_w20 = functions.sqpState(P_w20[:0], Q_w20, fixed=True, stats=False, markers=71)
        Q_w_got = np.empty_like(Q_w20)
        functions.sqpMap(G_w20, P_w20, Q_w20, None, Q_w_got, S_w20, markers=u_w20, weights=w_w20)
        rep = np.repeat(u_w20, w_w20)
        G_rep = packGenotypes(_unpack(G_w20)[rep])
        P_rep = np.ascontiguousarray(P_w20[rep])
        Q_w_ref = np.empty_like(Q_w20)
        S_rep = functions.sqpState(P_rep[:0], Q_w20, fixed=True, stats=False, markers=len(rep))
        functions.sqpMap(G_rep, P_rep, Q_w20, None, Q_w_ref, S_rep)
        np.testing.assert_allclose(Q_w_got, Q_w_ref, atol=1e-11, rtol=0)

        # K=28 Cholesky primal-dual QP remains valid and matches exact objective ascent
        G_28, P_28, Q_28, _ = makeEmFixture("packed", 71, 79, 28)
        S_28 = functions.sqpState(P_28, Q_28, stats=False)
        P_28_o, Q_28_o = np.empty_like(P_28), np.empty_like(Q_28)
        L_28_0 = kernels.loglikeMissing(G_28, P_28, Q_28)
        functions.sqpMap(G_28, P_28, Q_28, P_28_o, Q_28_o, S_28)
        assertValid(P_28_o, Q_28_o)
        self.assertGreater(kernels.loglikeMissing(G_28, P_28_o, Q_28_o), L_28_0)

        # Streamed GPU bootstrap _bootScoreQ caches Q statistics and skips the next tile pass
        seen_t = {"tiles": 0}
        D_bs = {
            "cp": SimpleNamespace(
                float64=np.float64,
                zeros=np.zeros,
                sum=np.sum,
                copyto=np.copyto,
                cuda=SimpleNamespace(
                    cublas=SimpleNamespace(
                        CUBLAS_DEFAULT_MATH=0,
                        getMathMode=lambda _h: 0,
                        setMathMode=lambda _h, _m: None,
                    ),
                    device=SimpleNamespace(get_cublas_handle=lambda: 1),
                ),
            ),
            "np": np,
            "mode": "streamed",
            "M": 6,
            "N": 4,
            "K": 2,
            "u": np.array([0, 2, 4], dtype=np.uint32),
            "w": np.array([1, 2, 1], dtype=np.uint32),
            "L_row": np.zeros(6),
            "tiled": {"m": 3, "n": 4, "qn": 4, "g": np.zeros((4, 2)), "h": np.zeros((4, 3))},
        }
        p_bs, q_bs = np.full((3, 2), 0.5), np.full((4, 2), 0.5)
        q_out_bs = np.empty_like(q_bs)

        def fakeBootTiles(_D):
            seen_t["tiles"] += 1
            yield 0, 3, np.zeros((3, 1), np.uint8), np.arange(3, dtype=np.uint32)

        def fakeBootScore(D, _p, _q, b, e, _G, _s):
            D["L_row"][b:e] = -1.0

        def fakeBsStats(_D, _B, _pt, _qx, _m0, _n0, g, h, *_a, **_kw):
            g[:] = 0.0
            h[:] = 1.0

        def fakeBsSolve(_D, qx, out, *_a):
            out[:] = qx

        with (
            patch.object(gpu, "_bootTiles", side_effect=fakeBootTiles),
            patch.object(gpu, "_bootScoreTile", side_effect=fakeBootScore),
            patch.object(gpu, "_tiledStats", side_effect=fakeBsStats),
            patch.object(gpu, "_tiledSolve", side_effect=fakeBsSolve),
            patch.object(gpu, "_superQ"),
        ):
            L_bs = gpu._bootScoreQ(D_bs, p_bs, q_bs, False)
            self.assertEqual(L_bs, -3.0)
            self.assertEqual(seen_t["tiles"], 1)
            gpu._tiledQMap(D_bs, p_bs, q_bs, q_out_bs, False, boot=True)
            self.assertEqual(seen_t["tiles"], 1)
            np.testing.assert_array_equal(q_out_bs, q_bs)

    def test_update_slab_q_scored_matches_reference_and_nonfinite(self):
        m, n, k = 193, 137, 5
        kp = k * (k + 1) // 2
        g, p, q, _ = makeEmFixture("packed", m, n, k)
        with tempfile.TemporaryDirectory() as tmp:
            raw = readonlyMemmap(g["data"], tmp)
            part = plink.packedFiles((raw[:97], raw[97:]))
            panels = (
                ("single", kernels.packedGenotypes(raw, n, mapped=True), raw, None, raw),
                (
                    "part",
                    kernels.packedGenotypes(part, n, mapped=True),
                    raw[:0],
                    part["rows"],
                    part,
                ),
            )
            basis = functions.simplexBasis(k)
            for nt in (1, 2):
                with threadLimit(nt):
                    for name, panel, g_arg, rows, owner in panels:
                        for fold in (-1, 1):
                            folds = 3 if fold >= 0 else 1
                            view = kernels.foldView(panel, fold, folds, 71) if fold >= 0 else panel
                            ll_ref = kernels.loglikeMissing(view, p, q)
                            for mixed, work_score in ((False, True), (True, True), (True, False)):
                                pool_ref, work_ref = sqp.blasWorkspace(
                                    k, m, n, fixed=True, score=True
                                )
                                pool, work = sqp.blasWorkspace(
                                    k, m, n, fixed=True, score=work_score
                                )
                                q_ref = np.empty_like(q)
                                q_got = np.empty_like(q)
                                hq = np.empty((n, kp))
                                gq = np.empty((n, k))
                                cache = {}
                                with kernels.serialBlas(pool_ref):
                                    ll_blas = sqp.updateBlas(
                                        g_arg,
                                        None,
                                        p,
                                        q,
                                        q_ref,
                                        None,
                                        None,
                                        basis,
                                        work_ref,
                                        True,
                                        False,
                                        n,
                                        fold=fold,
                                        folds=folds,
                                        seed=71 if fold >= 0 else 0,
                                        score=True,
                                        rows=rows,
                                        mixed=mixed,
                                    )
                                with kernels.serialBlas(pool):
                                    ll_slab = sqp.updateSlabQ(
                                        g_arg,
                                        None,
                                        p,
                                        q,
                                        q_got,
                                        hq,
                                        gq,
                                        basis,
                                        work,
                                        False,
                                        n,
                                        fold=fold,
                                        folds=folds,
                                        seed=71 if fold >= 0 else 0,
                                        rows=rows,
                                        mixed=mixed,
                                        slab=64,
                                        release=True,
                                        owner=owner,
                                        cache=cache,
                                        score=True,
                                    )
                                with self.subTest(
                                    nt=nt, panel=name, fold=fold, mixed=mixed, ws=work_score
                                ):
                                    if nt == 1 and mixed and not work_score:
                                        self.assertNotIn("single", cache)
                                    np.testing.assert_allclose(
                                        ll_slab, ll_ref, rtol=1e-12, atol=2e-8
                                    )
                                    np.testing.assert_allclose(
                                        ll_slab, ll_blas, rtol=1e-12, atol=2e-8
                                    )
                                    tol = 2e-5 if mixed else 2e-11
                                    np.testing.assert_allclose(q_got, q_ref, rtol=tol, atol=tol)

            # Empty marker panel returns 0.0, tight limit falls back cleanly, non-finite propagates
            with threadLimit(1):
                pool, work = sqp.blasWorkspace(k, m, n, fixed=True, score=False)
                hq, gq, q_out = np.empty((n, kp)), np.empty((n, k)), np.empty_like(q)
                with kernels.serialBlas(pool):
                    ll_lim = sqp.updateSlabQ(
                        raw,
                        None,
                        p,
                        q,
                        q_out,
                        hq,
                        gq,
                        basis,
                        work,
                        False,
                        n,
                        limit=1,
                        mixed=True,
                        slab=64,
                        score=True,
                    )
                    np.testing.assert_allclose(
                        ll_lim, kernels.loglikeMissing(panels[0][1], p, q), rtol=1e-12, atol=2e-8
                    )
                    ll_zero = sqp.updateSlabQ(
                        raw[:0], None, p[:0], q, q_out, hq, gq, basis, work, False, n, score=True
                    )
                    self.assertEqual(ll_zero, 0.0)
                    raw_nf = np.array(raw, copy=True)
                    raw_nf[0] = 0  # All hom-alt (geno=2) so h=0 produces -inf without 0*log(0)
                    p_inf = p.copy()
                    p_inf[0] = 0.0
                    ll_inf = sqp.updateSlabQ(
                        raw_nf,
                        None,
                        p_inf,
                        q,
                        q_out,
                        hq,
                        gq,
                        basis,
                        work,
                        False,
                        n,
                        slab=64,
                        score=True,
                    )
                    self.assertTrue(np.isneginf(ll_inf))
                    p_nan = p_inf.copy()
                    p_nan[100, 0] = np.nan
                    ll_nan = sqp.updateSlabQ(
                        raw_nf,
                        None,
                        p_nan,
                        q,
                        q_out,
                        hq,
                        gq,
                        basis,
                        work,
                        False,
                        n,
                        slab=64,
                        score=True,
                    )
                    self.assertTrue(np.isnan(ll_nan))
                    with self.assertRaises(ValueError):
                        sqp.updateSlabQ(
                            None,
                            np.full((4, n, 3), 1 / 3, dtype=np.float32),
                            p[:4],
                            q,
                            q_out,
                            hq,
                            gq,
                            basis,
                            work,
                            True,
                            n,
                            score=True,
                        )
            raw._mmap.close()

    def test_out_of_core_slab_scoring_reuse_and_gating(self):
        m, n, k = 160, 140, 5
        g, p0, q0, _ = makeEmFixture("packed", m, n, k)
        q_nrm = 2.0 * np.sum(_unpack(g) != 9, axis=0).astype(np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            raw = readonlyMemmap(g["data"], tmp)
            try:
                panel = kernels.packedGenotypes(raw, n, mapped=True)
                run = {"iter": 5, "tole": 0.0, "check": 10, "n_chunk": 64, "quiet": True}

                # Out-of-core mapped K<=16 uses scored slab Q and matches unscored optimization
                for fixed in (False, True):
                    p_ref, q_ref = p0.copy(), q0.copy()
                    p_got, q_got = p0.copy(), q0.copy()
                    orig_state = functions.sqpState

                    def noScore(*a, **kw):
                        kw["score"] = False
                        return orig_state(*a, **kw)

                    with (
                        patch.object(plink, "mappedExceedsRam", return_value=True),
                        patch.object(functions, "sqpState", side_effect=noScore),
                    ):
                        r_ref = functions._optimizeRun(
                            panel, p_ref, q_ref, q_nrm, None, run, fixed=fixed
                        )
                    scored_calls = []
                    orig_slab = sqp.updateSlabQ

                    def trackSlab(*a, **kw):
                        scored_calls.append(bool(kw.get("score", False)))
                        return orig_slab(*a, **kw)

                    with (
                        patch.object(plink, "mappedExceedsRam", return_value=True),
                        patch.object(sqp, "updateSlabQ", side_effect=trackSlab),
                    ):
                        r_got = functions._optimizeRun(
                            panel, p_got, q_got, q_nrm, None, run, fixed=fixed
                        )
                    with self.subTest(over_ram=True, fixed=fixed):
                        self.assertGreater(sum(scored_calls), 0)
                        np.testing.assert_allclose(
                            r_got["like"], r_ref["like"], rtol=1e-10, atol=1e-7
                        )
                        np.testing.assert_allclose(q_got, q_ref, rtol=1e-8, atol=1e-8)
                        if not fixed:
                            np.testing.assert_allclose(p_got, p_ref, rtol=1e-8, atol=1e-8)

                # Page-cached slab runs, K>16, and multi-batch budgets disable slab scoring
                for tag, over_ram, k_case, pair_cap in (
                    ("page_cached", False, 5, None),
                    ("high_k", True, 17, None),
                    ("multi_batch", True, 5, 8 * 50 * (5 * 6 // 2 + 5)),
                ):
                    g_c, p_c, q_c, _ = makeEmFixture("packed", m, n, k_case)
                    qn_c = 2.0 * np.sum(_unpack(g_c) != 9, axis=0).astype(np.float64)
                    raw_c = readonlyMemmap(g_c["data"], tmp, name=f"gate_{tag}.npy")
                    try:
                        panel_c = kernels.packedGenotypes(raw_c, n, mapped=True)
                        seen = []
                        orig_slab = sqp.updateSlabQ

                        def _track(*a, **kw):
                            seen.append(bool(kw.get("score", False)))
                            return orig_slab(*a, **kw)

                        with (
                            patch.object(plink, "mappedExceedsRam", return_value=over_ram),
                            patch.object(sqp, "updateSlabQ", side_effect=_track),
                        ):
                            if pair_cap is not None:
                                with patch.object(functions, "_pairBudget", return_value=pair_cap):
                                    functions._optimizeRun(
                                        panel_c, p_c, q_c, qn_c, None, run, fixed=False
                                    )
                            else:
                                functions._optimizeRun(
                                    panel_c, p_c, q_c, qn_c, None, run, fixed=False
                                )
                        with self.subTest(gate=tag):
                            self.assertFalse(any(seen))
                    finally:
                        raw_c._mmap.close()

                # Direct sqpMap(..., score=True) skips multi-batch slab Q when batch < stop
                s_mb = functions.sqpState(
                    p0[:0], q0, fixed=True, mapped=True, score=True, stats=False
                )
                s_mb["slab_q"] = True
                s_mb["fixed_p"] = True
                q_mb = np.empty_like(q0)
                half_budget = 8 * (n // 2) * (k * (k + 1) // 2 + k)
                with (
                    patch.object(plink, "mappedExceedsRam", return_value=True),
                    patch.object(functions, "_pairBudget", return_value=half_budget),
                    patch.object(
                        sqp,
                        "updateSlabQ",
                        side_effect=AssertionError("Unexpected multi-batch score"),
                    ),
                ):
                    ll_mb = functions.sqpMap(panel, p0, q0, None, q_mb, s_mb, score=True)
                np.testing.assert_allclose(
                    ll_mb, kernels.loglikeMissing(panel, p0, q0), rtol=1e-12, atol=2e-8
                )
            finally:
                raw._mmap.close()

    def test_adaptive_pair_budget_and_memory_fallback(self):
        gib = 1 << 30
        # Baseline fallback on unknown or small RAM
        self.assertEqual(defaults.sqpPairWorkspaceBytes(0, 10 * gib, gib, True), gib)
        self.assertEqual(defaults.sqpPairWorkspaceBytes(4 * gib, 3 * gib, gib // 2, True), gib)

        # Out-of-core high RAM scales up to SQP_PAIR_MAX_BYTES
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(128 * gib, 90 * gib, gib // 2, True),
            defaults.SQP_PAIR_MAX_BYTES,
        )
        # Page-cached high RAM grows only within free headroom above BED + work + 25% OS reserve
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(64 * gib, 20 * gib, gib // 2, False),
            defaults.SQP_PAIR_MAX_BYTES,
        )
        # Page-cached tight RAM keeps baseline 1 GiB so the BED stays in page cache
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(16 * gib, 7 * gib + gib // 2, 3 * gib + gib // 2, False),
            gib,
        )
        # Explicit lowered SQP_PAIR_WORKSPACE_BYTES override is never grown upward
        with patch.object(defaults, "SQP_PAIR_WORKSPACE_BYTES", 64 << 20):
            self.assertEqual(defaults.sqpPairWorkspaceBytes(128 * gib, gib, 0, True), 64 << 20)

        # _slabAccumulators falls back from adaptive limit to baseline on MemoryError
        k = 10
        kp = k * (k + 1) // 2
        row = 8 * (kp + k)
        orig_empty = np.empty
        calls = []

        def failLarge(shape, *a, **kw):
            calls.append(shape)
            if isinstance(shape, tuple) and shape[0] > 40:
                raise MemoryError("simulated")
            return orig_empty(shape, *a, **kw)

        s_fb = {}
        with (
            patch.object(defaults, "SQP_PAIR_WORKSPACE_BYTES", 40 * row),
            patch.object(np, "empty", side_effect=failLarge),
        ):
            pair = functions._slabAccumulators(s_fb, 100, k, limit=100 * row)
        self.assertIsNotNone(pair)
        self.assertEqual(pair[0].shape, (40, kp))
        self.assertEqual(calls[0], (100, kp))

        # Double MemoryError returns None cleanly
        s_none = {}
        with (
            patch.object(defaults, "SQP_PAIR_WORKSPACE_BYTES", 40 * row),
            patch.object(np, "empty", side_effect=MemoryError("simulated")),
        ):
            self.assertIsNone(functions._slabAccumulators(s_none, 100, k, limit=100 * row))

        # Adaptive budget enables single-pass _sqpPair when RAM supports more than the 1 GiB floor
        g, p, q, _ = makeEmFixture("packed", 128, 120, 8)
        mapped = {**g, "mapped": True}
        s = functions.sqpState(p, q, 64, 64)
        p1, p2, q1, q2 = np.empty_like(p), np.empty_like(p), np.empty_like(q), np.empty_like(q)
        need = 8 * q.shape[0] * (8 * 9 // 2 + 8)
        with (
            patch.object(functions, "_pairBudget", return_value=need),
            patch.object(sqp, "updatePairBlas", wraps=sqp.updatePairBlas) as pair_fn,
        ):
            self.assertTrue(functions._sqpPair(mapped, p, q, p1, p2, q1, q2, s))
        pair_fn.assert_called_once()

    def test_live_host_headroom_phase_stability_and_time_checkpoint(self):
        gib = 1 << 30
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # /proc/meminfo parsing prefers MemAvailable and falls back to MemFree+Buffers+Cached
            mi1 = root / "meminfo1"
            mi1.write_text("MemTotal: 16777216 kB\nMemFree: 1024 kB\nMemAvailable: 4194304 kB\n")
            self.assertEqual(plink._procAvailableBytes(str(mi1)), 4 * gib)
            mi2 = root / "meminfo2"
            mi2.write_text("MemFree: 1048576 kB\nBuffers: 524288 kB\nCached: 524288 kB\n")
            self.assertEqual(plink._procAvailableBytes(str(mi2)), 2 * gib)
            st_p = root / "status"
            st_p.write_text("Name:\tpython\nVmRSS:\t 2097152 kB\n")
            self.assertEqual(plink._procRssBytes(str(st_p)), 2 * gib)
            st_anon = root / "status_anon"
            st_anon.write_text(
                "VmRSS:\t 10485760 kB\nRssAnon:\t 1048576 kB\n"
                "RssFile:\t 8388608 kB\nRssShmem:\t 1048576 kB\n"
            )
            self.assertEqual(plink._procRssBytes(str(st_anon)), 2 * gib)

            # cgroup v2 live headroom credits reclaimable file/slab cache and preserves zero
            cg2 = root / "cg2"
            sub2 = cg2 / "job"
            sub2.mkdir(parents=True)
            (cg2 / "memory.max").write_text("max\n")
            (sub2 / "memory.max").write_text(f"{16 * gib}\n")
            (sub2 / "memory.high").write_text(f"{12 * gib}\n")
            (sub2 / "memory.current").write_text(f"{10 * gib}\n")
            (sub2 / "memory.stat").write_text(
                f"anon {6 * gib}\ninactive_file {3 * gib}\nslab_reclaimable {gib}\n"
            )
            orig_open = open

            def openCg2(pth, *a, **kw):
                if pth == "/proc/self/cgroup":
                    return io.StringIO("0::/job\n")
                return orig_open(pth, *a, **kw)

            with (
                patch.object(plink.sys, "platform", "linux"),
                patch("builtins.open", side_effect=openCg2),
                patch.object(plink, "_cgroupMounts", return_value=([(str(cg2), "")], [])),
            ):
                self.assertEqual(plink._cgroupAvailableBytes(), 6 * gib)
                (sub2 / "memory.current").write_text(f"{13 * gib}\n")
                (sub2 / "memory.stat").write_text("inactive_file 0\n")
                self.assertEqual(plink._cgroupAvailableBytes(), 0)

            # cgroup v1 live headroom handles hierarchical limits and total_inactive_file
            cg1 = root / "cg1"
            sub1 = cg1 / "slice"
            sub1.mkdir(parents=True)
            (sub1 / "memory.limit_in_bytes").write_text(f"{10 * gib}\n")
            (sub1 / "memory.usage_in_bytes").write_text(f"{7 * gib}\n")
            (sub1 / "memory.stat").write_text(
                f"hierarchical_memory_limit {8 * gib}\ntotal_inactive_file {2 * gib}\n"
            )

            def openCg1(pth, *a, **kw):
                if pth == "/proc/self/cgroup":
                    return io.StringIO("4:memory:/slice\n")
                return orig_open(pth, *a, **kw)

            with (
                patch.object(plink.sys, "platform", "linux"),
                patch("builtins.open", side_effect=openCg1),
                patch.object(plink, "_cgroupMounts", return_value=([], [(str(cg1), "")])),
            ):
                self.assertEqual(plink._cgroupAvailableBytes(), 3 * gib)

            # availableHostRamBytes takes the tightest live bound on Linux and None on macOS
            with (
                patch.object(plink.sys, "platform", "linux"),
                patch.object(plink, "_procAvailableBytes", return_value=10 * gib),
                patch.object(plink, "_cgroupAvailableBytes", return_value=5 * gib),
                patch.object(plink, "_jobRamBytes", return_value=6 * gib),
                patch.object(plink, "_procRssBytes", return_value=2 * gib),
                patch.object(plink, "_hostRamBytes", return_value=16 * gib),
            ):
                self.assertEqual(plink.availableHostRamBytes(), 4 * gib)
            with patch.object(plink.sys, "platform", "darwin"):
                self.assertIsNone(plink.availableHostRamBytes())

        # sqpPairWorkspaceBytes adapts to live memory pressure and protects cached BEDs
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(128 * gib, 90 * gib, gib // 2, True, avail_ram=8 * gib),
            4 * gib,
        )
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(
                128 * gib, 90 * gib, gib // 2, True, avail_ram=gib + gib // 2
            ),
            768 << 20,
        )
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(
                128 * gib, 90 * gib, gib // 2, True, avail_ram=400 << 20
            ),
            0,
        )
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(64 * gib, 30 * gib, gib // 2, False, avail_ram=34 * gib),
            2 * gib,
        )
        self.assertEqual(
            defaults.sqpPairWorkspaceBytes(
                64 * gib, 30 * gib, gib // 2, False, avail_ram=30 * gib + (256 << 20)
            ),
            0,
        )

        # _optimizeRun fixes pair_limit at phase entry so live fluctuations never resize mid-run
        m, n, k = 128, 120, 5
        g, p0, q0, _ = makeEmFixture("packed", m, n, k)
        q_nrm = 2.0 * np.sum(_unpack(g) != 9, axis=0).astype(np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            raw = readonlyMemmap(g["data"], tmp)
            try:
                panel = kernels.packedGenotypes(raw, n, mapped=True)
                budget_calls = []

                def changingBudget(*a, **kw):
                    budget_calls.append(len(budget_calls))
                    return 1 << 30 if len(budget_calls) == 1 else 1

                run = {"iter": 3, "tole": 0.0, "check": 10, "n_chunk": 64, "quiet": True}
                with (
                    patch.object(plink, "mappedExceedsRam", return_value=False),
                    patch.object(functions, "_pairBudget", side_effect=changingBudget),
                ):
                    functions._optimizeRun(panel, p0.copy(), q0.copy(), q_nrm, None, run)
                self.assertEqual(len(budget_calls), 1)
            finally:
                raw._mmap.close()

        # Elapsed-time checkpoints fire at accepted-state boundaries alongside CHECKPOINT_INTERVAL
        saved_iters = []
        clock = iter([0.0, 5.0, 12.0, 12.0, 15.0, 25.0, 25.0, 30.0])

        def fakeTime():
            return next(clock, 30.0)

        run_t = {
            "iter": 4,
            "tole": 0.0,
            "check": 99,
            "quiet": True,
            "save": lambda _p, _q, _l, it: saved_iters.append(it),
        }
        with (
            patch.object(defaults, "CHECKPOINT_INTERVAL", 100),
            patch.object(defaults, "CHECKPOINT_SECONDS", 10.0),
            patch.object(functions, "time", side_effect=fakeTime),
        ):
            functions._optimizeRun(g, p0.copy(), q0.copy(), q_nrm, None, run_t)
        self.assertEqual(saved_iters, [0, 2, 4])

    def test_cgroup_bind_mounts_fadvise_lag_and_ram_headroom_guards(self):
        # Unrelated sibling cgroup bind-mounts are ignored while matching mounts are walked
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            own = root / "host_cg" / "slurm" / "job_42"
            other = root / "sibling_cg"
            own.mkdir(parents=True)
            other.mkdir(parents=True)
            gib = 1 << 30
            (own / "memory.max").write_text(str(16 * gib), encoding="utf-8")
            (other / "memory.max").write_text(str(1 * gib), encoding="utf-8")
            real_open = open
            with (
                patch.object(plink.sys, "platform", "linux"),
                patch(
                    "builtins.open",
                    side_effect=lambda p, *a, **kw: (
                        io.StringIO("0::/slurm/job_42\n")
                        if p == "/proc/self/cgroup"
                        else real_open(p, *a, **kw)
                    ),
                ),
                patch.object(
                    plink,
                    "_cgroupMounts",
                    return_value=(
                        [(str(root / "host_cg"), ""), (str(other), "machine.slice/other.scope")],
                        [],
                    ),
                ),
            ):
                self.assertEqual(plink._cgroupRamBytes(), 16 * gib)

        # Non-ASCII Unicode digits do not raise in scheduler env-var parsers
        self.assertEqual(plink._parseBytes("²G", 1), 0)
        self.assertEqual(plink._parseCount("²4"), 0)

        # Page-aligned 1-chunk-lag fadvise drops previous pages before evicting and flushes tail
        calls = []
        with (
            patch.object(os, "POSIX_FADV_DONTNEED", 4, create=True),
            patch.object(
                os,
                "posix_fadvise",
                side_effect=lambda fd, o, n, a: calls.append((o, n)),
                create=True,
            ),
            patch.object(utils.mmap, "PAGESIZE", 4096),
        ):
            st = utils._fadviseDrop(7, 5000, 0)
            st = utils._fadviseDrop(7, 10000, st)
            utils._fadviseDrop(7, 10000, st, final=True)
        self.assertEqual(calls, [(0, 4096), (0, 4096), (4096, 4096), (4096, 4096), (8192, 1808)])

        # Zero live host headroom blocks tmpfs caching and tmpfs scratch fallback
        with tempfile.TemporaryDirectory() as td:
            cache = {"peers": 2}
            with (
                patch.object(plink, "availableHostRamBytes", return_value=0),
                patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=16 << 30)),
            ):
                self.assertFalse(utils._canCacheMappedPanel(cache, 1 << 20, [(td, True)]))
                with (
                    patch.object(utils, "_mountTable", return_value={}),
                    patch.object(utils, "_scratchKind", return_value="tmpfs tmpfs"),
                    patch.object(utils.tempfile, "gettempdir", return_value=td),
                    patch.object(os, "getcwd", return_value=td),
                    patch.object(os.path, "expanduser", return_value=td),
                ):
                    with self.assertRaises(OSError):
                        utils._scratchFile(128 << 20, {})

        # Slab accumulator OOM fallback releases prior buffers and pins pair_limit
        S = {"pair": (np.empty((4, 3)), np.empty((4, 2)))}
        real_empty = np.empty
        allocs = []

        def failLarge(shape, *a, **kw):
            allocs.append(shape)
            if isinstance(shape, tuple) and shape[0] > 8:
                raise MemoryError("too big")
            return real_empty(shape, *a, **kw)

        row = 8 * (3 + 2)
        with (
            patch.object(defaults, "SQP_PAIR_WORKSPACE_BYTES", 8 * row),
            patch.object(functions.np, "empty", side_effect=failLarge),
        ):
            p1 = functions._slabAccumulators(S, 16, 2, limit=16 * row)
            self.assertIsNotNone(p1)
            self.assertEqual(p1[0].shape, (8, 3))
            self.assertEqual(S["pair_limit"], 8 * row)
            n_before = len(allocs)
            p2 = functions._slabAccumulators(S, 16, 2, limit=S["pair_limit"])
            self.assertIs(p2, p1)
            self.assertEqual(len(allocs), n_before)

        # updateBlas handles empty Q (N == 0) with M >= 4096 without division by zero
        with threadLimit(2):
            pool, work = sqp.blasWorkspace(2, 4096, 1, fixed=True)
            with kernels.serialBlas(pool):
                res_empty = sqp.updateBlas(
                    np.zeros((4096, 0), dtype=np.uint8),
                    None,
                    np.full((4096, 2), 0.5),
                    np.empty((0, 2)),
                    np.empty((0, 2)),
                    None,
                    None,
                    functions.simplexBasis(2),
                    work,
                    True,
                    False,
                    0,
                    score=True,
                )
            self.assertEqual(res_empty, 0.0)

        # zalProducts rejects oversized Gram widths instead of writing with stride mismatch
        z2 = np.ones((2, 8), dtype=np.float32)
        gram_bad = np.full((3, 3), -1.0)
        self.assertFalse(shared.zalProducts(z2, z2, z2, z2, gram_bad, np.zeros(3), 0))
        np.testing.assert_array_equal(gram_bad, -1.0)

        # prefetch validates L.shape[2] == 3 and accepts wider backing rows cleanly
        with self.assertRaises(ValueError):
            sqp.prefetch(None, np.zeros((4, 8, 2), dtype=np.float32), True, 8, 0, 4, 0, 8, 4096)
        self.assertGreaterEqual(
            sqp.prefetch(None, np.zeros((4, 12, 3), dtype=np.float32), True, 8, 0, 4, 0, 8, 4096), 0
        )
        self.assertGreaterEqual(
            sqp.prefetch(np.zeros((4, 4), dtype=np.uint8), None, False, 8, 0, 4, 0, 8, 4096), 0
        )

        # Capacity-backed _cacheBuf reuses buffers across alternating full and tail shards
        G_sh, P_sh, Q_sh, _ = makeEmFixture("packed", 128, 36, 4)
        pool, work = sqp.blasWorkspace(4, 128, 36, fixed=True)
        basis = functions.simplexBasis(4)
        cache = {}
        out_full, out_tail = np.empty((24, 4)), np.empty((12, 4))
        with kernels.serialBlas(pool):
            sqp.updateBlas(
                G_sh["data"],
                None,
                P_sh,
                Q_sh[:24],
                out_full,
                None,
                None,
                basis,
                work,
                True,
                False,
                36,
                n0=0,
                mixed=True,
                cache=cache,
            )
            with patch.object(np, "empty", side_effect=AssertionError("Reallocated tail cache")):
                sqp.updateBlas(
                    G_sh["data"],
                    None,
                    P_sh,
                    Q_sh[24:],
                    out_tail,
                    None,
                    None,
                    basis,
                    work,
                    True,
                    False,
                    36,
                    n0=24,
                    mixed=True,
                    cache=cache,
                )
                sqp.updateBlas(
                    G_sh["data"],
                    None,
                    P_sh,
                    Q_sh[:24],
                    out_full,
                    None,
                    None,
                    basis,
                    work,
                    True,
                    False,
                    36,
                    n0=0,
                    mixed=True,
                    cache=cache,
                )

    def test_called_unsupervised_slab_preference_svd_cap_and_scored_f32_edge_cases(self):
        # _preferSlab enables sequential slabs only for mapped or large in-memory called panels
        G_small, P_s, Q_s, _ = makeEmFixture("packed", 128, 36, 4)
        self.assertFalse(functions._preferSlab(G_small, Q_s, False))
        self.assertTrue(functions._preferSlab({**G_small, "mapped": True}, Q_s, False))
        Q_big = np.empty((4096, 4))
        big_layout = ((65536, 1024), np.uint8, 64 << 20)
        small_layout = ((65536, 1024), np.uint8, (64 << 20) - 1)
        with patch.object(functions.plink, "layout", return_value=big_layout):
            self.assertTrue(functions._preferSlab(G_small, Q_big, False))
            self.assertFalse(functions._preferSlab(G_small, Q_big, True))
        with patch.object(functions.plink, "layout", return_value=small_layout):
            self.assertFalse(functions._preferSlab(G_small, Q_big, False))

        # In-memory slab mode matches direct BLAS mode on unsupervised sqpRun
        rng = np.random.default_rng(1204)
        M, N, K = 160, 72, 5
        P0 = rng.uniform(0.1, 0.9, (M, K))
        Q0 = rng.dirichlet(np.ones(K), N)
        geno = rng.binomial(2, np.clip(P0 @ Q0.T, 0.05, 0.95)).astype(np.uint8)
        geno[::19, ::13] = 9
        G = packGenotypes(geno)
        q_nrm = (2.0 * (geno != 9).sum(axis=0)).astype(np.float64)
        run = {"iter": 4, "tole": 0.0, "check": 100, "off": 0, "quiet": True, "log": None}
        p_blas, q_blas = P0.copy(), Q0.copy()
        p_slab, q_slab = P0.copy(), Q0.copy()
        with patch.object(functions, "_preferSlab", return_value=False):
            r_blas = functions.sqpRun(G, p_blas, q_blas, q_nrm, None, run)
        with patch.object(functions, "_preferSlab", return_value=True):
            r_slab = functions.sqpRun(G, p_slab, q_slab, q_nrm, None, run)
        np.testing.assert_allclose(r_slab["like"], r_blas["like"], rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(q_slab, q_blas, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(p_slab, p_blas, rtol=2e-6, atol=2e-6)

        # Unmasked called _svdSketch streams packed genotypes above the 32 MiB dense cache cap
        f = np.full(M, 0.5, dtype=np.float32)
        with (
            patch.object(defaults, "SVD_WORKSPACE_BYTES", 64 << 20),
            patch.object(utils.svd, "packedWorkspace", wraps=utils.svd.packedWorkspace) as pws,
        ):
            utils._svdSketch(G, f, M, N, K + 2, 64, 1, np.random.default_rng(7), None)
            self.assertEqual(pws.call_count, 0)
        # Simulate >32 MiB dense footprint via patched chunk/cap on small data
        with (
            patch.object(defaults, "SVD_WORKSPACE_BYTES", 1024),
            patch.object(utils.svd, "packedWorkspace", wraps=utils.svd.packedWorkspace) as pws,
        ):
            A_pk, Q_pk = utils._svdSketch(G, f, M, N, K + 2, 64, 1, np.random.default_rng(7), None)
            self.assertEqual(pws.call_count, 1)
        A_ref, Q_ref = utils._svdSketch(G, f, M, N, K + 2, 64, 1, np.random.default_rng(7), None)
        np.testing.assert_allclose(A_pk, A_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(Q_pk, Q_ref, rtol=1e-5, atol=1e-5)

        # Mixed scored updateBlas avoids spillover and matches exact reference at K=5 and K=12
        basis = functions.simplexBasis(K)
        pool, work = sqp.blasWorkspace(K, M, N, fixed=True, score=True)
        q_out, q_ref = np.empty_like(Q0), np.empty_like(Q0)
        hq, gq = np.empty((N, K, K)), np.empty((N, K))
        cache = {}
        with threadLimit(1), kernels.serialBlas(pool):
            ll_ref = sqp.updateBlas(
                G["data"],
                None,
                P0,
                Q0,
                q_ref,
                hq,
                gq,
                basis,
                work,
                True,
                False,
                N,
                mixed=True,
                score=True,
            )
            ll_got = sqp.updateBlas(
                G["data"],
                None,
                P0,
                Q0,
                q_out,
                hq,
                gq,
                basis,
                work,
                True,
                False,
                N,
                mixed=True,
                score=True,
                cache=cache,
            )
        self.assertNotIn("single", cache)
        np.testing.assert_allclose(ll_got, ll_ref, rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(q_out, q_ref, rtol=1e-12, atol=1e-12)

        K12 = 12
        P12 = rng.uniform(0.1, 0.9, (M, K12))
        Q12 = rng.dirichlet(np.ones(K12), N)
        pool12, work12 = sqp.blasWorkspace(K12, M, N, fixed=True, score=True)
        basis12 = functions.simplexBasis(K12)
        q12_out, q12_ref = np.empty_like(Q12), np.empty_like(Q12)
        cache12 = {}
        with threadLimit(1), kernels.serialBlas(pool12):
            ll12_ref = sqp.updateBlas(
                G["data"],
                None,
                P12,
                Q12,
                q12_ref,
                None,
                None,
                basis12,
                work12,
                True,
                False,
                N,
                mixed=False,
                score=True,
            )
            ll12_got = sqp.updateBlas(
                G["data"],
                None,
                P12,
                Q12,
                q12_out,
                None,
                None,
                basis12,
                work12,
                True,
                False,
                N,
                mixed=True,
                score=True,
                cache=cache12,
            )
        self.assertNotIn("single", cache12)
        np.testing.assert_allclose(ll12_got, ll12_ref, rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(q12_out, q12_ref, rtol=2e-5, atol=2e-5)

    def test_supervised_init_p_and_q_skip_paths_match_reference(self):
        rng = np.random.default_rng(1903)
        # Verify initPPacked across contiguous, interleaved, empty, and missing edge cases
        M, N, K = 47, 53, 5
        geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
        geno[::7, ::5] = 9
        geno[3, :] = 9
        geno[5, :] = 0
        geno[6, :] = 2
        G = packGenotypes(geno)
        lbl = (np.arange(N, dtype=np.uint8) % K) + 1
        layouts = {
            "empty": np.zeros(N, dtype=np.uint8),
            "prefix": np.concatenate([lbl[:26], np.zeros(N - 26, np.uint8)]),
            "suffix": np.concatenate([np.zeros(27, np.uint8), lbl[27:]]),
            "mid": np.concatenate([np.zeros(7, np.uint8), lbl[7:26], np.zeros(N - 26, np.uint8)]),
            "interlv": np.where(np.arange(N) % 5 != 0, lbl, 0).astype(np.uint8),
            "full": lbl.copy(),
        }
        for name, y in layouts.items():
            P_got = rng.uniform(0.2, 0.8, (M, K))
            P_ref = P_got.copy()
            kernels.initP(G, P_got, y)
            for k in range(K):
                idx = np.flatnonzero(y == k + 1)
                if idx.size == 0:
                    continue
                sub = geno[:, idx]
                obs = (sub != 9).sum(axis=1)
                alt = np.where(sub != 9, sub, 0).sum(axis=1)
                has = obs > 0
                P_ref[has, k] = np.clip(alt[has] / (2.0 * obs[has]), 1e-5, 1.0 - 1e-5)
            with self.subTest(initP=name):
                np.testing.assert_allclose(P_got, P_ref, rtol=1e-14, atol=1e-14)

        # Verify CPU supervised Q skipping (updateBlas, slab_q, and _sqpPair) on all layouts
        M, N, K = 96, 65, 5
        P0 = rng.uniform(0.1, 0.9, (M, K))
        Q0 = rng.dirichlet(np.ones(K), N)
        geno = rng.binomial(2, np.clip(P0 @ Q0.T, 0.05, 0.95)).astype(np.uint8)
        geno[::13, ::11] = 9
        G = packGenotypes(geno)
        lbl = (np.arange(N, dtype=np.uint8) % K) + 1
        for name, y in (
            ("prefix", np.concatenate([lbl[:33], np.zeros(N - 33, np.uint8)])),
            ("suffix", np.concatenate([np.zeros(33, np.uint8), lbl[33:]])),
            ("interlv", np.where(np.arange(N) % 5 != 0, lbl, 0).astype(np.uint8)),
            ("full", lbl.copy()),
        ):
            Q = Q0.copy()
            kernels.initQ(Q, y)
            # Exact reference without skipping
            P_ref, Q_ref = np.empty_like(P0), np.empty_like(Q)
            S_ref = functions.sqpState(P0, Q, fixed=False, markers=M)
            functions.sqpMap(G, P0, Q, None, Q_ref, S_ref)
            kernels.superQ(Q_ref, y)
            functions._sqpPMarkers(G, P0, Q_ref, P_ref, S_ref)
            for slab in (False, True):
                for mixed in (False, True):
                    with self.subTest(layout=name, slab=slab, mixed=mixed):
                        P_out, Q_out = np.empty_like(P0), np.full_like(Q, np.nan)
                        S = functions.sqpState(P0, Q, fixed=False, markers=M)
                        S["slab_q"] = slab
                        if mixed:
                            S["mixed"] = True
                        functions.sqpMap(G, P0, Q, P_out, Q_out, S, y)
                        np.testing.assert_array_equal(Q_out[y > 0], Q[y > 0])
                        tol = 5e-5 if mixed else 1e-11
                        np.testing.assert_allclose(Q_out, Q_ref, rtol=tol, atol=tol)
                        np.testing.assert_allclose(P_out, P_ref, rtol=tol, atol=tol)
                        if slab:
                            P1, P2 = np.empty_like(P0), np.empty_like(P0)
                            Q1, Q2 = np.full_like(Q, np.nan), np.full_like(Q, np.nan)
                            with patch.object(functions, "_preferSlab", return_value=True):
                                ok = functions._sqpPair(G, P0, Q, P1, P2, Q1, Q2, S, y)
                            self.assertEqual(ok, name != "full")
                            if ok:
                                P1r, P2r = np.empty_like(P0), np.empty_like(P0)
                                Q1r, Q2r = np.empty_like(Q), np.empty_like(Q)
                                S2 = functions.sqpState(P0, Q, fixed=False, markers=M)
                                if mixed:
                                    S2["mixed"] = True
                                functions.sqpMap(G, P0, Q, P1r, Q1r, S2, y)
                                functions.sqpMap(G, P1r, Q1r, P2r, Q2r, S2, y)
                                np.testing.assert_array_equal(Q1[y > 0], Q[y > 0])
                                np.testing.assert_array_equal(Q2[y > 0], Q[y > 0])
                                np.testing.assert_allclose(Q2, Q2r, rtol=tol, atol=tol)
                                np.testing.assert_allclose(P2, P2r, rtol=tol, atol=tol)

        # Verify CPU updateSlabQ fixed_p marker cache matches uncached path
        for mixed in (False, True):
            Q_c, Q_u = np.empty_like(Q0), np.empty_like(Q0)
            Sc = functions.sqpState(P0[:0], Q0, fixed=True, markers=M)
            Su = functions.sqpState(P0[:0], Q0, fixed=True, markers=M)
            Sc["slab_q"] = Su["slab_q"] = True
            Sc["fixed_p"] = True
            if mixed:
                Sc["mixed"] = Su["mixed"] = True
            functions.sqpMap(G, P0, Q0, None, Q_c, Sc)
            functions.sqpMap(G, P0, Q0, None, Q_c, Sc)
            functions.sqpMap(G, P0, Q0, None, Q_u, Su)
            np.testing.assert_allclose(Q_c, Q_u, rtol=1e-13, atol=1e-13)

    def test_balanced_q_batches_and_reusable_scratch(self):
        # Multi-batch slab Q updates split samples into balanced batches
        m, n, k = 64, 120, 4
        G, P, Q, _ = makeEmFixture("packed", m, n, k)
        S = functions.sqpState(P, Q, fixed=True, markers=m)
        S["slab_q"] = True
        batches = []
        orig_slab = functions._updateSlabQ

        def recordSlab(*a, **kw):
            batches.append(a[3].shape[0])
            return orig_slab(*a, **kw)

        kp = k * (k + 1) // 2
        row = 8 * (kp + k)
        with (
            patch.object(functions, "_preferSlab", return_value=True),
            patch.object(functions, "_statePairLimit", return_value=70 * row),
            patch.object(functions, "_updateSlabQ", side_effect=recordSlab),
        ):
            functions.sqpMap(G, P, Q, None, np.empty_like(Q), S)
        self.assertEqual(batches, [60, 60])

        # Reusable inspectScratch produces identical counts and frequencies across chunks
        scr_p = shared.inspectScratch(n)
        scr_l = shared.inspectScratch(n, True)
        self.assertIsNotNone(scr_p)
        self.assertIsNotNone(scr_l)
        G_l, _, _, _ = makeEmFixture("likelihood", m, n, k)
        B = G["data"]
        L = G_l["data"]
        for c0, c1 in ((0, 29), (29, 64)):
            f_ref, f_got = np.empty(c1 - c0, np.float32), np.empty(c1 - c0, np.float32)
            n_ref, n_got = np.empty(n), np.empty(n)
            shared.inspectPackedRows(B[c0:c1], f_ref, n_ref, n, -1.0)
            shared.inspectPackedRows(B[c0:c1], f_got, n_got, n, -1.0, scratch=scr_p)
            np.testing.assert_array_equal(f_got, f_ref)
            np.testing.assert_array_equal(n_got, n_ref)

            cf_ref, cf_got = np.empty(n), np.empty(n)
            shared.countPackedRowsFold(B[c0:c1], cf_ref, n, 1, 3, 77, m0=c0)
            shared.countPackedRowsFold(B[c0:c1], cf_got, n, 1, 3, 77, m0=c0, scratch=scr_p)
            np.testing.assert_array_equal(cf_got, cf_ref)

            lf_ref, lf_got = np.empty(n), np.empty(n)
            shared.countLikelihoodFold(L[c0:c1], lf_ref, 1, 3, 77, m0=c0)
            shared.countLikelihoodFold(L[c0:c1], lf_got, 1, 3, 77, m0=c0, scratch=scr_l)
            np.testing.assert_array_equal(lf_got, lf_ref)

    def test_dispatch_em_accumulation_sqp_src_invalidation_and_cython_guards(self):
        # Over-RAM _dispatchEM accumulates (+=) into pre-existing T instead of clobbering it
        G, P, Q, _ = makeEmFixture("packed", 48, 37, 4)
        with tempfile.TemporaryDirectory() as tmp:
            raw = readonlyMemmap(G["data"], tmp)
            Gm = kernels.packedGenotypes(raw, Q.shape[0], mapped=True)
            for masked in (False, True):
                X = kernels.foldView(Gm, 1, 3, 77) if masked else Gm
                base = np.full_like(Q, 3.25)
                T_ref, P1_ref = base.copy(), np.empty_like(P)
                T_got, P1_got = base.copy(), np.empty_like(P)
                kernels.accelP(X, P, P1_ref, Q, T_ref)
                with (
                    patch.object(plink, "mappedExceedsRam", return_value=True),
                    patch.object(plink, "mappedSlabRows", return_value=16),
                ):
                    kernels.accelP(X, P, P1_got, Q, T_got)
                np.testing.assert_allclose(P1_got, P1_ref, atol=1e-13, rtol=0)
                np.testing.assert_allclose(T_got, T_ref, atol=1e-13, rtol=0)
            raw._mmap.close()

        # _sqpPMarkers clears stale S["src"] when clobbering aliased stats workspace
        S = functions.sqpState(P, Q, score=True)
        S["src"] = (P, Q)
        functions._sqpPMarkers(G, P, Q, np.empty_like(P), S)
        self.assertNotIn("src", S)

        # Sample gathers validate None inputs and OOB indices before entering nogil prange
        B = G["data"]
        out_p = np.empty((2, 1), dtype=np.uint8)
        s_ok = np.array([0, 1], dtype=np.uint32)
        i_ok = np.array([0, 1], dtype=np.uint32)
        with self.assertRaises(ValueError):
            shared.selectSamples(None, out_p, s_ok, i_ok)
        with self.assertRaises(ValueError):
            shared.selectSamples(B, out_p, np.array([0, B.shape[0]], dtype=np.uint32), i_ok)
        with self.assertRaises(ValueError):
            shared.selectSamples(B, out_p, s_ok, np.array([0, 4 * B.shape[1]], dtype=np.uint32))
        G_l, _, _, _ = makeEmFixture("likelihood", 16, 11, 3)
        L = G_l["data"]
        out_l = np.empty((2, 2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            shared.selectLikelihoodSamples(L, out_l, np.array([0, 16], dtype=np.uint32), i_ok)
        with self.assertRaises(ValueError):
            shared.selectLikelihoodSamples(L, out_l, s_ok, np.array([0, 11], dtype=np.uint32))

        # Aliasing scratch with q_nrm falls back cleanly; empty M/N fill outputs deterministically
        alias_l = np.empty(max(64, shared.inspectScratch(11, True).shape[0]), dtype=np.float64)
        q_alias = alias_l[:11]
        q_ref = np.empty(11, dtype=np.float64)
        shared.countLikelihoodFold(L, q_ref, 1, 3, 77)
        shared.countLikelihoodFold(L, q_alias, 1, 3, 77, scratch=alias_l)
        np.testing.assert_array_equal(q_alias, q_ref)
        f_empty = np.zeros(4, dtype=np.float32)
        shared.inspectPackedRows(B[:4], f_empty, np.empty(0), 0, -1.0)
        np.testing.assert_array_equal(f_empty, np.full(4, -1.0, dtype=np.float32))
        q_zero = np.ones(11, dtype=np.float64)
        shared.countLikelihoodFold(L[:0], q_zero, 1, 3, 77)
        np.testing.assert_array_equal(q_zero, np.zeros(11))

        # sqp.updateBlas rejects negative m0; updateSlabQ/updatePairBlas reject OOB sample slices
        pool, work = sqp.blasWorkspace(4, 32, 16, defaults.SQP_BLAS_WORKSPACE_BYTES)
        kp = 10
        basis = functions.simplexBasis(4)
        with kernels.serialBlas(pool):
            with self.assertRaisesRegex(ValueError, "non-negative"):
                sqp.updateBlas(
                    B,
                    None,
                    P,
                    Q,
                    np.empty_like(Q),
                    None,
                    None,
                    basis,
                    work,
                    True,
                    False,
                    Q.shape[0],
                    m0=-1,
                    markers=np.array([0], np.uint32),
                    weights=np.array([1], np.uint32),
                )
            with self.assertRaisesRegex(ValueError, "Q slice is outside"):
                sqp.updateSlabQ(
                    B,
                    None,
                    P,
                    Q,
                    np.empty_like(Q),
                    np.empty((Q.shape[0], kp)),
                    np.empty_like(Q),
                    basis,
                    work,
                    False,
                    Q.shape[0],
                    n0=1,
                )
            with self.assertRaisesRegex(ValueError, "exceeds the genotype panel"):
                sqp.updatePairBlas(
                    B,
                    None,
                    P,
                    Q,
                    np.empty_like(P),
                    np.empty_like(Q),
                    np.empty((Q.shape[0], kp)),
                    np.empty_like(Q),
                    basis,
                    work,
                    False,
                    Q.shape[0] - 1,
                )

    def test_native_bounds_and_aliasing_guards_round2(self):
        from fastmixture2 import svd

        G, P, Q, _ = makeEmFixture("packed", 32, 16, 4)
        B = G["data"]

        # inspectPackedRows falls back safely when scratch overlaps f in memory
        buf = np.empty(max(64, shared.inspectScratch(16).shape[0]), dtype=np.uint32)
        f_alias = buf[:32].view(np.float32)
        f_ref = np.empty(32, dtype=np.float32)
        q_ref = np.empty(16, dtype=np.float64)
        q_got = np.empty(16, dtype=np.float64)
        shared.inspectPackedRows(B, f_ref, q_ref, 16)
        shared.inspectPackedRows(B, f_alias, q_got, 16, scratch=buf)
        np.testing.assert_array_equal(f_alias, f_ref)
        np.testing.assert_array_equal(q_got, q_ref)

        # loglikePacked handles negative N safely and rejects mismatched dimensions
        self.assertEqual(shared.loglikePacked(B, P, Q, -1), 0.0)
        with self.assertRaises(ValueError):
            shared.loglikePacked(B, P[:, :3].copy(), Q, 16)
        with self.assertRaises(ValueError):
            shared.loglikeWeighted(
                B, None, P, Q, np.array([32], np.uint32), np.array([1], np.uint32)
            )

        # noexcept helpers safely no-op on out-of-range offsets or undersized outputs
        shared.prefaultPacked(B, -4, 8)
        shared.maskFoldPacked(B, np.empty((4, 4), np.uint8), 16, 0, 2, 0, m0=30)
        shared.initQ(Q.copy(), np.zeros(2, np.uint8))
        shared.devianceFoldPacked(B, P, Q, np.empty(1), 16, 0, 2, 0)

        # svd.rmseQ rejects wider B; svd.packedProducts rejects None and Q/H aliasing on stage=1
        a32 = Q.astype(np.float32)
        b32_wide = np.zeros((16, 5), dtype=np.float32)
        self.assertEqual(svd.rmseQ(a32, b32_wide), 0.0)
        with self.assertRaises(ValueError):
            svd.packedProducts(B, f_ref, None, None, None, None, 1)
        work_s = svd.packedWorkspace(32, 16, 4, False, 1 << 20, 1 << 20, True)
        q32 = np.ascontiguousarray(Q, dtype=np.float32)
        a_out = np.empty((32, 4), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            svd.packedProducts(B, f_ref, a_out, q32, q32, work_s, 1)
        with self.assertRaises(ValueError):
            svd.packedProducts(
                B,
                f_ref,
                a_out[:2].copy(),
                q32,
                np.empty_like(q32),
                work_s,
                1,
                idx=np.array([0, 32], np.uint32),
            )

        # sqp.updateBlas, updateEm, and em.accelPacked/tiledPacked reject OOB and duplicate markers
        pool, work = sqp.blasWorkspace(4, 32, 16, defaults.SQP_BLAS_WORKSPACE_BYTES)
        basis = functions.simplexBasis(4)
        with kernels.serialBlas(pool):
            with self.assertRaisesRegex(ValueError, "outside"):
                sqp.updateBlas(
                    B, None, P, Q, np.empty_like(Q), None, None, basis, work, True, False, 16, n0=1
                )
            with self.assertRaises(ValueError):
                sqp.updateBlas(
                    B,
                    None,
                    P[:, :3].copy(),
                    Q,
                    np.empty_like(Q),
                    None,
                    None,
                    basis,
                    work,
                    True,
                    False,
                    16,
                )
            em_work = np.empty((2, 3 * 128 * 128 + 3 * 128 * 4 + 128), dtype=np.float64)
            sums = np.empty((2, 16), dtype=np.float64)
            qc = np.empty(16, dtype=np.float64)
            with self.assertRaisesRegex(ValueError, "unique"):
                sqp.updateEm(
                    B,
                    None,
                    P,
                    P.copy(),
                    Q,
                    np.zeros_like(Q),
                    em_work,
                    sums,
                    qc,
                    markers=np.array([2, 1, 2], np.uint32),
                    weights=np.ones(3, np.uint32),
                )
            with self.assertRaisesRegex(ValueError, "outside"):
                sqp.updateEm(
                    B,
                    None,
                    P,
                    P.copy(),
                    Q,
                    np.zeros_like(Q),
                    em_work,
                    sums,
                    qc,
                    markers=np.array([0, 32], np.uint32),
                    weights=np.ones(2, np.uint32),
                )
            with self.assertRaisesRegex(ValueError, "unweighted"):
                sqp.updateBlas(
                    B,
                    None,
                    P,
                    Q,
                    np.empty_like(Q),
                    None,
                    None,
                    basis,
                    work,
                    True,
                    False,
                    16,
                    markers=np.array([0, 1], np.uint32),
                    weights=np.ones(2, np.uint32),
                    q_idx=np.arange(16, dtype=np.int32),
                )
        with self.assertRaisesRegex(ValueError, "unique"):
            em.accelPacked(
                B,
                P,
                P.copy(),
                Q,
                np.zeros_like(Q),
                16,
                s=np.array([3, 1, 3], np.uint32),
                w=np.ones(3, np.uint32),
            )
        with self.assertRaisesRegex(ValueError, "EM dimensions must be positive"):
            em.tiledPacked(B, P, P.copy(), Q, np.zeros_like(Q), -1)
        with self.assertRaisesRegex(ValueError, "Invalid likelihood panel dimensions"):
            em.accelLikelihood(
                np.zeros((32, 8, 3), dtype=np.float32), P, P.copy(), Q, np.zeros_like(Q)
            )
        with self.assertRaisesRegex(ValueError, "Invalid EM dimensions"):
            em.tiledPacked(B, P, P.copy(), Q, np.zeros((8, 4)), 16)
        with self.assertRaisesRegex(ValueError, "Frequency buffer"):
            shared.inspectPackedRows(B, np.empty(0, dtype=np.float32), np.empty(16), 16)
        with self.assertRaisesRegex(ValueError, "likelihood panel"):
            shared.countLikelihoodFold(None, np.empty(4), -1, 1, 0)
        with self.assertRaisesRegex(ValueError, "sample count"):
            shared.countLikelihoodFold(np.zeros((2, 4, 3), dtype=np.float32), np.empty(2), -1, 1, 0)
        with self.assertRaises(TypeError):
            svd.alsUpdate(np.zeros((4, 2), dtype=np.float32), None, np.zeros((4, 2), np.float32))
        with self.assertRaises(TypeError):
            sqp.prepareProd64(None, 1 << 20)
        with self.assertRaises(TypeError):
            shared.fixedText(None)


if __name__ == "__main__":
    unittest.main()
