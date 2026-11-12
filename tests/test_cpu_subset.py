"""Check bounded CPU subset refinement and fixed-Q projection."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
import weakref
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from helpers import assertValid, foldMask, makeEmFixture, packGenotypes, sharedAls, writePlink

from fastmixture2 import defaults, functions, kernels, shared, svd, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Check native decoding, least squares and bounded projection tiles
class ProjectionTest(unittest.TestCase):
    def test_indexed_likelihood_centering_matches_large_materialized_panels(self):
        s = np.array([6, 1, 4, 0], np.uint32)
        for n in (50_000, 50_003):
            G, _, _, _ = makeEmFixture("likelihood", 7, n, 3)
            G["data"][:, -3:] = np.float32(1 / 3)
            f = np.empty(7, np.float32)
            kernels.estimateFreq(G, f)
            L = np.ascontiguousarray(G["data"][s])
            p = f[s].astype(float)[:, None]
            x = L.astype(float)
            w = x * np.stack(np.broadcast_arrays((1 - p) ** 2, 2 * p * (1 - p), p**2), axis=2)
            ref = (w[..., 1] + 2 * w[..., 2]) / w.sum(axis=2) - 2 * p
            flat = np.ptp(L, axis=2) == 0
            ref[flat] = 0.0
            for b, e in ((0, 3), (1, 4)):
                a, c = (np.full((e - b + 2, n), 12345.0, np.float32) for _ in range(2))
                svd.likelihoodChunkIndexed(G["data"], a[1:-1], s, f, b)
                svd.likelihoodChunk(L, c[1:-1], f[s], b)
                with self.subTest(samples=n, span=(b, e)):
                    for out in (a, c):
                        np.testing.assert_allclose(
                            out[1:-1], ref[b:e], atol=4 * np.finfo(np.float32).eps, rtol=0
                        )
                        np.testing.assert_array_equal(out[1:-1][flat[b:e]], 0.0)
                        np.testing.assert_array_equal(out[[0, -1]], 12345.0)

    def test_likelihood_widening_preserves_float32_values_and_masks(self):
        G, _, _, _ = makeEmFixture("likelihood", 139, 53, 5)
        L = G["data"]
        L[:4] = np.eye(3, dtype=np.float32)[np.arange(4) % 3, None]
        L[4] = np.float32(1.0 / 3.0)
        L[5] = [1e-30, 1e-20, 1.0]
        L.setflags(write=False)
        f = np.linspace(0.0, 1.0, len(L), dtype=np.float32)
        f[:8] = [0.0, -0.0, 1e-30, 1e-5, 0.5, 1.0 - 1e-5, 1.0, 0.1]
        flat = (L[:, :, 0] == L[:, :, 1]) & (L[:, :, 1] == L[:, :, 2])
        for fold in (-1, 1):
            mask = flat | foldMask(L.shape[:2], fold, 3, 429) if fold >= 0 else flat
            for b, e in ((0, 7), (3, 131), (131, 139)):
                with self.subTest(fold=fold, span=(b, e)):
                    x = np.empty((e - b, 53), dtype=np.float32)
                    y = np.full((e - b + 2, 53), 12345.0)
                    svd.likelihoodChunk(L, x, f, b, fold, 3, 429)
                    svd.likelihoodChunk64(L, y[1:-1], f, b, fold, 3, 429)
                    z = y[1:-1]

                    # Compiled specializations can round FP32 centering differently
                    np.testing.assert_allclose(z, x, atol=4 * np.finfo(np.float32).eps, rtol=0)
                    np.testing.assert_array_equal(z[mask[b:e]].view(np.uint64), 0)
                    np.testing.assert_array_equal(y[[0, -1]], 12345.0)

    def test_small_projection_allocates_only_the_marker_count(self):
        for kind in ("packed", "likelihood"):
            G, _, Q, _ = makeEmFixture(kind, 7, 13, 3)
            f = np.empty(7, dtype=np.float32)
            kernels.estimateFreq(G, f)
            X = np.empty((7, 13), dtype=np.float32)
            utils._centeredChunk(G, X, f, 0)
            ref = X.astype(float) @ np.ascontiguousarray(utils._projectCoef(Q).T)
            ref *= 0.5
            ref += f[:, None]
            np.clip(ref, 1e-5, 1.0 - 1e-5, out=ref)
            with self.subTest(kind=kind), patch.object(np, "empty", wraps=np.empty) as alloc:
                p = utils._projectP(G, f, Q)
                tiles = [
                    c.args[0]
                    for c in alloc.call_args_list
                    if isinstance(c.args[0], tuple) and len(c.args[0]) == 2 and c.args[0][1] == 13
                ]
                self.assertEqual(tiles, [(7, 13)])
                if kind == "likelihood":
                    np.testing.assert_allclose(p, ref, atol=4 * np.finfo(np.float32).eps, rtol=0)
                else:
                    np.testing.assert_array_equal(p, ref)

    def test_projection_matches_dense_least_squares_and_allele_flips(self):
        rng = np.random.default_rng(791)
        M, N = 139, 53
        g = rng.integers(0, 3, (M, N), dtype=np.uint8)
        G = packGenotypes(g)
        G["data"].setflags(write=False)
        f = (g.mean(axis=1) * 0.5).astype(np.float32)
        f.setflags(write=False)
        decode = svd.plinkChunkPacked64
        for K, singular in ((2, False), (5, False), (5, True), (16, False)):
            q = rng.dirichlet(np.full(K, 0.7), N)
            if singular:
                q[:, -1] = q[:, -2]
                q /= q.sum(axis=1, keepdims=True)
            q.setflags(write=False)
            before = q.copy()
            x = g.astype(float) - 2.0 * f[:, None]
            ref = np.clip(
                f[:, None] + 0.5 * x @ np.linalg.pinv(q, rcond=defaults.ALS_RCOND).T,
                1e-5,
                1.0 - 1e-5,
            )
            for qr in (False, True):
                seen = []

                def center(B, tile, freq, samples, b, rows=None):
                    self.assertLessEqual(tile.shape[0], 13)
                    self.assertEqual(tile.dtype, np.float64)
                    self.assertEqual(samples, N)
                    seen.append((b, tile.shape[0]))
                    return decode(B, tile, freq, samples, b, rows=rows)

                normal = utils._alsNormal
                with (
                    self.subTest(K=K, singular=singular, qr=qr),
                    patch.object(defaults, "SVD_CHUNK_MARKERS", M),
                    patch.object(defaults, "SVD_WORKSPACE_BYTES", 13 * 8 * N),
                    patch.object(svd, "plinkChunkPacked64", side_effect=center),
                    patch.object(
                        utils, "_alsNormal", side_effect=(lambda *_: None) if qr else normal
                    ),
                    patch.object(np.linalg, "qr", wraps=np.linalg.qr) as fallback,
                ):
                    p = utils._projectP(G, f, q)
                    self.assertEqual(fallback.call_count, int(qr or singular))
                    self.assertEqual(seen[-1], (130, 9))
                    p1 = utils._projectP(packGenotypes(2 - g), 1.0 - f, q)
                self.assertEqual(p.dtype, np.float64)
                np.testing.assert_allclose(p, ref, atol=3e-6, rtol=0)
                np.testing.assert_allclose(p1, 1.0 - p, atol=3e-6, rtol=0)
                np.testing.assert_array_equal(q, before)
                assertValid(p, q)


### Check subset selection and initialization paths
class SubsetPlanTest(unittest.TestCase):
    def test_als_releases_dead_factors_and_tiles_before_conversion(self):
        M, N, K, m, chunk = 19, 23, 3, 7, 5
        rng = np.random.default_rng(786)
        G = packGenotypes(rng.integers(0, 3, (M, N), dtype=np.uint8))
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(G, f)
        s = utils.initializationMarkers(M, m, rng)
        U, S, V = utils.randomSVD(G, f, K - 1, m, chunk, 1, rng, s)
        full = rng.normal(size=(M, K - 1)).astype(np.float32)
        full[s] = U
        factors, finish = utils._alsFactors, utils._finishALS
        apply, normal = utils._alsApply, utils._alsNormal
        empty, contiguous = np.empty, np.ascontiguousarray
        refs = []

        def factor(*args):
            out = factors(*args)
            refs.extend(weakref.ref(a) for a in out)
            return out

        def alloc(shape, *args, **kw):
            out = empty(shape, *args, **kw)
            if out.shape in ((chunk, N), (chunk, K - 1)):
                refs.append(weakref.ref(out))
            return out

        def layout(*args, **kw):
            out = contiguous(*args, **kw)
            if out.shape == (N, K - 1):
                refs.append(weakref.ref(out))
            return out

        def done(P, Q, gl=False):
            self.assertTrue(all(ref() is None for ref in refs))
            return finish(P, Q, gl)

        def applyQ(*args, **kw):
            if mode in ("streamed", "qr") and len(refs) == 5:
                self.assertTrue(all(ref() is None for ref in refs[2:]))
            return apply(*args, **kw)

        for mode in ("subset", "full", "streamed", "qr"):
            refs.clear()
            with (
                self.subTest(mode=mode),
                patch.object(utils, "_alsFactors", new=factor),
                patch.object(utils, "_finishALS", new=done),
                patch.object(utils, "_alsApply", new=applyQ),
                patch.object(
                    utils, "_alsNormal", side_effect=(lambda *_: None) if mode == "qr" else normal
                ),
                patch.object(np, "empty", new=alloc),
                patch.object(np, "ascontiguousarray", new=layout),
            ):
                draw = np.random.default_rng(41)
                if mode == "subset":
                    P, Q = utils.factorALS(U, S, V, f[s], 2, 0.0, draw)
                elif mode == "full":
                    P, Q = utils.factorSub(U, full, S, V, f, s, 2, 0.0, draw)
                else:
                    P, Q = utils.factorSubStream(G, U, S, V, f, s, chunk, 2, 0.0, draw)
                self.assertEqual(len(refs), 5 if mode in ("streamed", "qr") else 2)
                assertValid(P, Q)

    def test_retained_factors_and_scratch_have_bounded_lifetimes(self):
        M, N, K, m = 67, 43, 3, 20
        G = packGenotypes(np.ones((M, N), dtype=np.uint8))
        refs, want = {}, {}

        def svd(*args, progress=None):
            out = (np.ones((m, K - 1)), np.ones(K - 1), np.ones((N, K - 1)))
            refs.update((name, weakref.ref(a)) for name, a in zip(("U", "S", "V"), out))
            return out

        def factor(*args, **kw):
            p, q = np.full((m, K), 0.4), np.full((N, K), 1.0 / K)
            refs["P"] = weakref.ref(p)
            return p, q

        def fit(X, P, Q, nrm, y, run, subset=False):
            self.assertTrue(subset)
            self.assertTrue(all(refs[name]() is None for name in ("U", "S", "V")))
            refs["X"] = weakref.ref(X["data"])
            P[:] = np.linspace(0.1, 0.9, m * K).reshape(m, K)
            Q[:] = [0.0, 0.25, 0.75]
            want["P"], want["Q"] = P.copy(), Q.copy()
            return {"iter": 1, "elapsed": 0.0, "status": "iteration limit"}

        def project(X, f, Q):
            self.assertEqual(set(refs), {"U", "S", "V", "P", "X"})
            self.assertTrue(all(refs[name]() is None for name in ("U", "S", "V", "X")))
            self.assertIsNotNone(refs["P"]())
            np.testing.assert_array_equal(Q, want["Q"])
            return np.full((M, K), 0.6)

        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(utils, "randomSVD", new=svd),
            patch.object(utils, "factorALS", new=factor),
            patch.object(functions, "sqpRun", new=fit),
            patch.object(utils, "_projectP", new=project),
        ):
            p, q = utils.initializeUnsupervised(G, K, np.random.default_rng(1))
        s = utils.initializationMarkers(M, m, np.random.default_rng(1))
        keep = np.ones(M, dtype=bool)
        keep[s] = False
        np.testing.assert_array_equal(p[s], want["P"])
        np.testing.assert_array_equal(p[keep], np.full((M - m, K), 0.6))
        np.testing.assert_array_equal(q, want["Q"])
        self.assertIsNone(refs["P"]())
        assertValid(p, q)

    def test_selection_uses_every_proper_subset_without_scanning(self):
        N, m = 21, 20
        for kind in ("called", "missing", "likelihood"):
            g = (np.arange(43 * N).reshape(43, N) % 3).astype(np.uint8)
            if kind == "missing":
                g[0, 0] = 9
            G = (
                packGenotypes(g)
                if kind != "likelihood"
                else kernels.likelihoodData(np.full((43, N, 3), 1 / 3, dtype=np.float32))
            )
            with (
                self.subTest(kind=kind),
                patch.object(defaults, "INITIALIZATION_MARKERS", m),
                patch.object(shared, "countPackedRows", side_effect=AssertionError("Full scan")),
            ):
                self.assertEqual(utils._subsetMarkers(G, None), m)
                self.assertEqual(utils._subsetMarkers(G, {"iter": 0}), 0)
                self.assertEqual(utils._subsetMarkers(kernels.foldView(G, 0, 3, 19), None), 0)
                for rows in (m - 1, m, m + 1, 2 * m - 1, 2 * m):
                    small = {**G, "data": G["data"][:rows]}
                    self.assertEqual(utils._subsetMarkers(small, None), m if rows > m else 0)

    def test_default_boundary_is_fifty_thousand_markers(self):
        for M in (49_999, 50_000, 50_001, 99_999, 100_000):
            G = kernels.packedGenotypes(np.full((M, 1), 255, dtype=np.uint8), 1)
            with self.subTest(M=M):
                self.assertEqual(utils._subsetMarkers(G, None), 50_000 if M > 50_000 else 0)

    def test_masked_folds_and_zero_iterations_keep_svd_als(self):
        M, N, K = 67, 43, 3
        g = (np.arange(M * N).reshape(M, N) % 3).astype(np.uint8)
        called = packGenotypes(g)
        fold = kernels.foldView(called, 0, 3, 19)
        p, q = np.full((M, K), 0.4), np.full((N, K), 1.0 / K)

        cases = (("fold", fold), ("zero iterations", called))
        for mode, G in cases:
            seen = []

            def svd(X, f, rank, B, chunk, powers, rng, s, progress=None):
                seen.append((B, powers))
                return np.ones((B, rank)), np.ones(rank), np.ones((N, rank))

            def freq(X, out, empty):
                out.fill(0.5)

            run = {"iter": 0 if mode == "zero iterations" else 3, "init": {"stale": True}}
            with (
                self.subTest(mode=mode),
                patch.object(defaults, "INITIALIZATION_MARKERS", 30),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 7),
                patch.object(kernels, "estimateFreq", side_effect=freq),
                patch.object(utils, "randomSVD", side_effect=svd),
                patch.object(utils, "factorSubStream", return_value=(p, q)) as factor,
                patch.object(functions, "sqpRun", side_effect=AssertionError("Refined fallback")),
            ):
                P, Q = utils.initializeUnsupervised(
                    G, K, np.random.default_rng(1), strict=False, run=run
                )
                self.assertEqual(seen, [(30, 7)])
                self.assertNotIn("als", factor.call_args.kwargs)
                self.assertNotIn("init", run)
            assertValid(P, Q)

    def test_single_component_skips_svd_and_refinement(self):
        G = packGenotypes(np.ones((67, 43), dtype=np.uint8))
        with (
            patch.object(utils, "randomSVD", side_effect=AssertionError("Ran SVD")),
            patch.object(utils, "_subsetMarkers", side_effect=AssertionError("Selected subset")),
        ):
            p, q = utils.initializeUnsupervised(G, 1, np.random.default_rng(1))
            np.testing.assert_array_equal(p, np.full((67, 1), 0.5))
            np.testing.assert_array_equal(q, np.ones((43, 1)))


### Compare the public initializer with native SQP and an explicit seeded pipeline
class SubsetKernelTest(unittest.TestCase):
    def test_subset_handoff_keeps_accepted_state_without_em_maps(self):
        rng = np.random.default_rng(795)
        g = rng.integers(0, 3, (139, 53), dtype=np.uint8)
        g[::13, ::7] = 9
        G = packGenotypes(g)
        nrm = np.full(53, 278.0)
        shared.countPackedRows(G["data"], nrm, 53)
        p0 = rng.uniform(0.1, 0.9, (139, 5))
        q0 = rng.dirichlet(np.ones(5), 53)
        candidate = functions._sqpCandidate
        for mode in ("small gain", "rejected proposal", "nonfinite proposal", "iteration budget"):
            calls, expected, saved = [], {}, []

            def step(G, P, Q, P1, P2, Q1, Q2, S, Z, like, L, y, tol):
                calls.append(True)
                L1, first = candidate(G, P, Q, P1, P2, Q1, Q2, S, Z, like, L, y, tol)
                if mode == "rejected proposal":
                    return L - 1.0, first
                if mode == "nonfinite proposal":
                    return np.nan, first
                expected.update(
                    p=(P1 if first else P2).copy(), q=(Q1 if first else Q2).copy(), like=L1
                )
                return L1, first

            def save(P, Q, L, it):
                saved.append((P.copy(), Q.copy(), L, it))

            opt = {
                "iter": 5,
                "tole": 1e9 if mode == "small gain" else 0.0,
                "check": 1,
                "quiet": True,
                "save": save,
            }
            before = opt.copy()
            p, q = p0.copy(), q0.copy()
            with (
                self.subTest(mode=mode),
                patch.object(functions, "_sqpCandidate", side_effect=step),
                patch.object(functions, "_emCandidate", side_effect=AssertionError("Subset EM/QN")),
            ):
                res = functions.sqpRun(G, p, q, nrm, None, opt, subset=True)
            limit = mode == "iteration budget"
            self.assertEqual(res["status"], "iteration limit" if limit else "subset handoff")
            self.assertFalse(res["conv"])
            self.assertEqual(res["iter"], 5 if limit else 1)
            self.assertEqual(len(calls), res["iter"])
            self.assertEqual(opt, before)
            if mode in ("rejected proposal", "nonfinite proposal"):
                np.testing.assert_array_equal(p, p0)
                np.testing.assert_array_equal(q, q0)
            else:
                np.testing.assert_array_equal(p, expected["p"])
                np.testing.assert_array_equal(q, expected["q"])
                self.assertEqual(res["like"], expected["like"])
            np.testing.assert_array_equal(saved[-1][0], p)
            np.testing.assert_array_equal(saved[-1][1], q)
            self.assertEqual(saved[-1][2:], (res["like"], res["iter"]))
            np.testing.assert_allclose(
                res["like"], kernels.loglikeMissing(G, p, q), atol=1e-8, rtol=5e-13
            )
            assertValid(p, q)

        p, q = p0.copy(), q0.copy()
        opt = {"iter": 5, "tole": 1e9, "check": 1, "quiet": True}
        with patch.object(functions, "_emCandidate", wraps=functions._emCandidate) as em:
            res = functions.sqpRun(G, p, q, nrm, None, opt)
        self.assertTrue(res["conv"])
        self.assertGreater(em.call_count, 0)

    def test_cli_keeps_subset_logs_and_checkpoints_separate(self):
        rng = np.random.default_rng(794)
        M, N, K, m = 139, 53, 6, 67
        g = rng.integers(0, 3, (M, N), dtype=np.uint8)
        sqp, seen = functions.sqpRun, []

        def fit(G, P, Q, nrm, y, run, L0=None, fixed=False, subset=False):
            res = sqp(G, P, Q, nrm, y, run, L0=L0, fixed=fixed, subset=subset)
            seen.append((P.shape[0], run.copy(), res, subset))
            return res

        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix, output, ckpt = root / "panel", root / "fit", root / "fit.npz"
            writePlink(prefix, g)
            args = ["--bfile", str(prefix), "--K", str(K), "--iter", "3", "--tole", "0"]
            args += ["--threads", os.environ.get("OMP_NUM_THREADS", "1")]
            args += ["--checkpoint", str(ckpt), "--out", str(output)]
            args = buildParser().parse_args(args)
            console = StringIO()
            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", m),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                patch.object(functions, "sqpRun", side_effect=fit),
                patch.object(app, "saveCheckpoint", wraps=app.saveCheckpoint) as save,
                patch.object(shared, "countPackedRows", wraps=shared.countPackedRows),
                redirect_stdout(console),
            ):
                app.main(args)
            self.assertEqual([x[0] for x in seen], [m, M])
            self.assertEqual([x[3] for x in seen], [True, False])
            for key in ("save", "off", "log"):
                self.assertNotIn(key, seen[0][1])
            self.assertIn("save", seen[1][1])
            self.assertGreater(save.call_count, 0)
            for call in save.call_args_list:
                self.assertEqual(call.args[1].shape, (M, K))
                self.assertEqual(call.args[2].shape, (N, K))
                self.assertLessEqual(call.args[4], 3)
            p, q, like, it = app.loadCheckpoint(
                ckpt, M, N, K, "unsupervised", 42, source=app.inputKey(args)
            )
            self.assertEqual(it, 3)
            self.assertEqual(it, seen[1][2]["iter"])
            assertValid(p, q)
            np.testing.assert_allclose(
                like, kernels.loglikeMissing(packGenotypes(g), p, q), atol=1e-7, rtol=2e-13
            )
            text = Path(f"{output}.K{K}.s42.log").read_text()
            self.assertEqual(text.count("ALS iterations:"), 1)
            self.assertRegex(text, r"ALS iterations: [1-3]\n")
            self.assertEqual(text.count("Subset refinement:"), 1)
            self.assertIn(f"Subset refinement: {m} SNPs |", text)
            self.assertEqual(text.count("power iterations"), 1)
            self.assertEqual(text.count("Optimizer: Bounded SQP/ZAL"), 1)
            self.assertEqual(text.count("Optimizer elapsed:"), 1)
            self.assertEqual(console.getvalue().count("Initial log-likelihood:"), 1)

    def test_initializer_matches_seeded_pipeline_and_isolates_run_settings(self):
        fit = functions.sqpRun
        cases = [(K, 103, 53, 50, 3) for K in (2, 5, 9, 16)]
        cases.append((128, 263, 137, 131, 1))
        for K, M, N, m, it in cases:
            rng = np.random.default_rng(792)
            g = rng.integers(0, 3, (M, N), dtype=np.uint8)
            G = packGenotypes(g)
            f = (g.mean(axis=1) * 0.5).astype(np.float32)
            G["freq"] = f
            s = utils.initializationMarkers(M, m, np.random.default_rng(793))
            sub = packGenotypes(g[s])
            sub["freq"] = f[s].copy()
            r0, r1 = np.random.default_rng(793), np.random.default_rng(793)
            messages = []
            save = Mock(side_effect=AssertionError("Saved subset checkpoint"))
            run = {
                "iter": it,
                "tole": 7e-10,
                "check": 9,
                "off": 100,
                "L0": 1e99,
                "save": save,
                "log": messages.append,
                "init": {"stale": True},
            }

            def refine(X, P, Q, nrm, y, opts, subset=False):
                self.assertTrue(subset)
                self.assertEqual(
                    opts,
                    {
                        "iter": it,
                        "tole": 7e-10,
                        "check": 1,
                        "quiet": True,
                        "gpu": False,
                        "scratch_log": messages.append,
                    },
                )
                self.assertIsNone(y)
                np.testing.assert_array_equal(X["data"], sub["data"])
                np.testing.assert_array_equal(nrm, np.full(N, 2.0 * m))
                return fit(X, P, Q, nrm, y, opts, subset=subset)

            with (
                self.subTest(K=K),
                patch.object(defaults, "INITIALIZATION_MARKERS", m),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                patch.object(defaults, "ALS_MAX_ITERATIONS", it),
                patch.object(utils, "factorALS", side_effect=sharedAls()) as als,
                patch.object(shared, "countPackedRows", wraps=shared.countPackedRows),
            ):
                p0, q0 = utils.initializeUnsupervised(sub, K, r0)
                fit(
                    sub,
                    p0,
                    q0,
                    np.full(N, 2.0 * m),
                    None,
                    {"iter": it, "tole": 7e-10, "check": 1, "quiet": True},
                    subset=True,
                )
                ps = p0
                p0 = utils._projectP(G, f, q0)
                p0[s] = ps
                del ps
                with patch.object(functions, "sqpRun", side_effect=refine) as stage:
                    p, q = utils.initializeUnsupervised(G, K, r1, run=run)
                self.assertEqual(als.call_count, 2)
                self.assertEqual(stage.call_count, 1)
                save.assert_not_called()
                self.assertEqual(run["init"]["markers"], m)
                self.assertEqual(run["init"]["iter"], it)
                self.assertEqual(len(messages), 2)
                self.assertTrue(messages[0].startswith("ALS iterations: "))
                self.assertGreaterEqual(int(messages[0].split(": ")[1]), 1)
                self.assertLessEqual(int(messages[0].split(": ")[1]), it)
                self.assertIn(f"{m} SNPs | {it} SQP iterations", messages[1])
                self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)
                np.testing.assert_allclose(p, p0, atol=2e-6, rtol=0)
                np.testing.assert_allclose(q, q0, atol=2e-6, rtol=0)
                self.assertEqual(p.dtype, np.float64)
                self.assertEqual(q.dtype, np.float64)
                assertValid(p, q)
                self.assertTrue(np.isfinite(kernels.loglikeMissing(G, p, q)))
