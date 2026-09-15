"""Regression tests for triplet precision and safeguarded numerical fitting."""

__author__ = "Jonas Meisner"

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import loadCupy, packGenotypes
from test_likelihoods import makeLikelihoodFixture, writeBeagle

from fastmixture2 import defaults, functions, gpu, kernels, svd, utils
from fastmixture2 import fastmixture2 as app


### Check triplet precision and optimizer safeguards
class TargetedFixesTest(unittest.TestCase):
    def test_beagle_preserves_each_normalized_triplet_and_invalidates_old_caches(self):
        L0 = np.array(
            [
                [[0.6, 0.4, 1e-20], [0.0, 1e-30, 1.0], [1e-35, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[2.0, 3.0, 7.0], [1.0, 1.0, 1.0], [4.0, 5.0, 2.0]],
            ]
        )
        ref = (L0 / L0.sum(axis=2, keepdims=True)).astype(np.float32)
        with tempfile.TemporaryDirectory() as dr:
            src, cache = Path(dr) / "tiny.gz", Path(dr) / "tiny.gl.npy"
            writeBeagle(src, L0)
            G, nrm, M, N, reused = utils.readBeagle(src, cache)
            self.assertFalse(reused)
            np.testing.assert_array_equal(G["data"], ref)
            self.assertEqual(G["data"].nbytes, 12 * M * N)
            self.assertGreater(G["data"][0, 0, 2], 0.0)
            np.testing.assert_array_equal(nrm, 2.0 * M)
            self.assertTrue(utils.readBeagle(src, cache)[-1])
            del G
            np.save(cache, ref[..., :2])
            meta = {
                **utils._beagleKey(src),
                **utils._likelihoodCacheKey(cache),
                "markers": M,
                "samples": N,
            }
            meta["version"] = defaults.LIKELIHOOD_CACHE_VERSION - 1
            Path(f"{cache}.json").write_text(json.dumps(meta))
            G, _, _, _, reused = utils.readBeagle(src, cache)
            self.assertFalse(reused)
            np.testing.assert_array_equal(G["data"], ref)

    def test_third_likelihood_is_validated_and_signed_zero_is_canonical(self):
        for invalid in (np.nan, np.inf, -np.inf, -0.1, 0.0):
            with self.subTest(third=invalid):
                L = np.array([[[0.2, 0.3, invalid]]], dtype=np.float32)
                with self.assertRaises(ValueError):
                    kernels.likelihoodData(L)
        L = np.array([[[0.6, 0.4, -0.0]]], dtype=np.float32)
        G = kernels.likelihoodData(L)
        self.assertFalse(np.signbit(G["data"][0, 0, 2]))

    def test_triplet_consumers_match_original_values_and_allele_flips(self):
        rng = np.random.default_rng(8401)
        L = rng.dirichlet([0.3, 0.4, 0.5], (37, 13)).astype(np.float32)
        L[0, :4] = [[0.6, 0.4, 1e-20], [0, 0, 1], [1, 0, 0], [1 / 3] * 3]
        G = kernels.likelihoodData(L)
        flip = kernels.likelihoodData(L[..., ::-1].copy())
        P, Q = rng.uniform(0.02, 0.98, (37, 3)), rng.dirichlet(np.ones(3), 13)
        H = P @ Q.T
        L64 = L.astype(np.float64)
        L_ref = np.log(
            L64[..., 0] * (1 - H) ** 2 + 2 * L64[..., 1] * H * (1 - H) + L64[..., 2] * H**2
        ).sum()
        self.assertAlmostEqual(kernels.loglike(G, P, Q), L_ref, places=10)
        self.assertAlmostEqual(kernels.loglike(flip, 1 - P, Q), L_ref, places=10)
        for cut in (0, 10**9):
            with self.subTest(tiled=cut == 0), patch.object(defaults, "EM_TILED_MIN_SAMPLES", cut):
                p1, p2, t1, t2 = (
                    np.empty_like(P),
                    np.empty_like(P),
                    np.zeros_like(Q),
                    np.zeros_like(Q),
                )
                kernels.accelP(G, P, p1, Q, t1)
                kernels.accelP(flip, np.ascontiguousarray(1 - P), p2, Q, t2)
                np.testing.assert_allclose(p2, 1 - p1, atol=2e-14, rtol=0)
                np.testing.assert_allclose(t2, t1, atol=2e-12, rtol=0)
        f = rng.uniform(0.1, 0.9, 37).astype(np.float32)
        x, xf = np.empty((37, 13), np.float32), np.empty((37, 13), np.float32)
        svd.likelihoodChunk(L, x, f, 0)
        svd.likelihoodChunk(flip["data"], xf, 1 - f, 0)
        np.testing.assert_allclose(xf, -x, atol=4e-7, rtol=0)
        for flipped, data, p in [(False, G, P), (True, flip, np.ascontiguousarray(1 - P))]:
            S = functions.sqpState(p, Q)
            po, qo, pt, qt = np.empty_like(p), np.empty_like(Q), np.empty_like(p), np.empty_like(Q)
            functions._likelihoodObservedCandidate(
                data, p, Q, po, pt, qo, qt, S, kernels.loglike, -np.inf
            )
            if not flipped:
                p_ref, q_ref = po.copy(), qo.copy()
            else:
                np.testing.assert_allclose(po, 1 - p_ref, atol=1e-12, rtol=0)
                np.testing.assert_allclose(qo, q_ref, atol=1e-12, rtol=0)

    def test_uniform_markers_do_not_increase_stopping_counts_or_tolerance(self):
        _, G, P, Q = makeLikelihoodFixture(M=8, N=7, K=3)
        L_pad = np.full((80, 7, 3), np.float32(1 / 3), dtype=np.float32)
        G_pad = kernels.likelihoodData(np.concatenate((G["data"], L_pad)))
        p_pad = np.concatenate((P, np.full((80, 3), 0.5)))
        for fold in (None, 0, 1, 2):
            with self.subTest(fold=fold):
                x, xp = G, G_pad
                nrm, nrmp = np.full(7, 16.0), np.full(7, 176.0)
                if fold is not None:
                    x, nrm = kernels.maskFold(G, fold, 3, 8411)
                    xp, nrmp = kernels.maskFold(G_pad, fold, 3, 8411)
                self.assertEqual(kernels.stoppingCount(x, nrm), kernels.stoppingCount(xp, nrmp))
                self.assertTrue(np.all(nrmp > nrm))

                def candidate(data, p, q, p1, p2, q1, q2, state, like, score, *args):
                    np.copyto(p1, p)
                    np.copyto(q1, q)
                    return score + 0.01, True

                run = {"iter": 10, "tole": 1e-4, "check": 100, "quiet": True}
                with patch.object(functions, "_likelihoodObservedCandidate", side_effect=candidate):
                    res0 = functions.likelihoodRun(x, P.copy(), Q.copy(), nrm, None, run, L0=0.0)
                    res1 = functions.likelihoodRun(
                        xp, p_pad.copy(), Q.copy(), nrmp, None, run, L0=0.0
                    )
                self.assertFalse(res0["conv"])
                self.assertEqual(res0["status"], res1["status"])
                self.assertEqual(res1["status"], "iteration limit")

    def test_convergence_requires_the_full_likelihood_window(self):
        _, G, P, Q = makeLikelihoodFixture(M=23, N=11)

        def candidate(data, p, q, p1, p2, q1, q2, state, like, score, *args):
            np.copyto(p1, p)
            np.copyto(q1, q)
            return score + 0.01, True

        win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
        for n_it in (win - 1, win):
            with (
                self.subTest(iterations=n_it),
                patch.object(functions, "_likelihoodObservedCandidate", side_effect=candidate),
            ):
                res = functions.likelihoodRun(
                    G,
                    P.copy(),
                    Q.copy(),
                    np.full(11, 46.0),
                    None,
                    {"iter": n_it, "tole": 1e-4, "check": 100, "quiet": True},
                    L0=0.0,
                )
            self.assertEqual(res["conv"], n_it == win)
            self.assertEqual(res["status"], "converged" if n_it == win else "iteration limit")

    def test_rejected_steps_report_failure_and_preserve_accepted_parameters(self):
        called, G, P, Q = makeLikelihoodFixture(M=23, N=11)
        for gl in (False, True):
            for fixed in (False, True):
                for rejected in (-1.0, np.nan, np.inf, -np.inf):
                    with self.subTest(likelihood=gl, fixed=fixed, rejected=rejected):
                        p, q = P.copy(), Q.copy()
                        runner = functions.likelihoodRun if gl else functions.sqpRun
                        proposal = "_likelihoodObservedCandidate" if gl else "_sqpCandidate"
                        calls = 0

                        def candidate(data, p, q, p1, p2, q1, q2, *args, **kwargs):
                            nonlocal calls
                            calls += 1
                            if not fixed:
                                p1[:] = P + 0.001
                            q1[:] = Q[:, ::-1]
                            score = 1.0 if calls == 1 else rejected
                            return (score, True) if gl else (p if fixed else p1, q1, score)

                        with (
                            patch.object(functions, proposal, side_effect=candidate),
                            patch.object(
                                functions, "_likelihoodCandidate", return_value=(rejected, True)
                            ),
                            patch.object(
                                functions, "_likelihoodQCandidate", return_value=(rejected, True)
                            ),
                        ):
                            res = runner(
                                G if gl else called,
                                p,
                                q,
                                np.full(11, 46.0),
                                None,
                                {"iter": 5, "tole": 0.0, "check": 100, "quiet": True},
                                L0=0.0,
                                fixed=fixed,
                            )
                        self.assertFalse(res["conv"])
                        self.assertEqual(
                            res["status"],
                            "stalled optimization"
                            if np.isfinite(rejected)
                            else "numerical failure",
                        )
                        self.assertEqual(res["like"], 1.0)
                        np.testing.assert_array_equal(p, P if fixed else P + 0.001)
                        np.testing.assert_array_equal(q, Q[:, ::-1])

    def test_cv_reports_unsuccessful_fold_termination(self):
        G, _, P, Q = makeLikelihoodFixture(M=23, N=11)
        run = {"cv": 2, "iter": 1, "tole": 0.0, "check": 100, "quiet": True}
        fits = [
            {"conv": True, "status": "converged", "iter": 3},
            {"conv": False, "status": "numerical failure", "iter": 2},
        ]
        out = StringIO()
        with patch.object(functions, "hybridRun", side_effect=fits), redirect_stdout(out):
            res = app.cvRun(G, P, Q, np.full(11, 46.0), 3, np.random.default_rng(8419), run)
        self.assertFalse(res["conv"])
        self.assertEqual(res["folds"][1]["status"], "numerical failure")
        self.assertIn("2 (numerical failure)", out.getvalue())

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
        np.testing.assert_allclose(utils._alsQ(P, X, W), ref, atol=2e-7, rtol=2e-7)

    def test_weighted_likelihood_matches_repeated_markers(self):
        called, G, P, Q = makeLikelihoodFixture(M=37, N=13)
        called[0, 0] = 9
        u, w = functions.bootWeights(37, 7, np.random.default_rng(8431))
        s = np.repeat(u, w)
        for data in (called, packGenotypes(called), G):
            with self.subTest(likelihood=kernels.isLikelihood(data), packed=kernels.isPacked(data)):
                dup = kernels.likelihoodData(G["data"][s].copy()) if data is G else called[s].copy()
                L_ref = kernels.loglikeMissing(dup, P[s].copy(), Q)
                self.assertAlmostEqual(kernels.loglikeWeighted(data, P, Q, u, w), L_ref, places=9)

    def test_bootstrap_rejects_unsafe_acceleration_and_retains_unused_rows(self):
        called, G, P, Q = makeLikelihoodFixture(M=37, N=13)
        u = np.arange(0, 37, 2, dtype=np.uint32)
        w = np.ones(u.size, dtype=np.uint32)
        for fixed in (False, True):
            for scores in (
                (-90.0, -80.0, -95.0),
                (-90.0, -80.0, np.nan),
                (-90.0, -95.0),
                (-90.0, np.nan),
                (-110.0, -120.0),
                (np.nan,),
            ):
                with self.subTest(fixed=fixed, scores=scores):
                    p, q = P.copy(), Q.copy()
                    p1, p2, q1, q2 = (
                        np.empty_like(P),
                        np.empty_like(P),
                        np.empty_like(Q),
                        np.empty_like(Q),
                    )
                    with patch.object(kernels, "loglikeWeighted", side_effect=scores):
                        L = functions._bootstrapStep(
                            G,
                            p,
                            q,
                            np.zeros_like(Q),
                            p1,
                            p2,
                            q1,
                            q2,
                            u,
                            w,
                            None,
                            int(w.sum()),
                            -100.0,
                            fixed,
                        )
                    np.testing.assert_array_equal(p[1::2], P[1::2])
                    if not np.isfinite(scores[0]) or scores[0] < -100:
                        self.assertEqual(L, -100.0)
                        np.testing.assert_array_equal(p, P)
                        np.testing.assert_array_equal(q, Q)
                    elif len(scores) == 3:
                        self.assertEqual(L, -80.0)
                        np.testing.assert_array_equal(q, q2)
                        np.testing.assert_array_equal(p[u], P[u] if fixed else p2[u])
                    else:
                        self.assertEqual(L, -90.0)
                        np.testing.assert_array_equal(q, q1)
                        np.testing.assert_array_equal(p[u], P[u] if fixed else p1[u])

    def test_three_iteration_bootstrap_against_long_and_converged_refits(self):
        rng = np.random.default_rng(8521)
        M, N = 200, 12
        P = np.tile([0.05, 0.95], (M, 1))
        P[::2] = P[::2, ::-1]
        Q = np.column_stack((np.linspace(0.2, 0.8, N), np.linspace(0.8, 0.2, N)))
        called = rng.binomial(2, P @ Q.T).astype(np.uint8)
        orient = called.copy()
        orient[::2] = 2 - orient[::2]

        # Mirrored fixed frequencies give an analytic binomial MLE
        def optimum(dosage):
            q = np.clip((0.95 - dosage / 2) / 0.9, 1e-5, 1 - 1e-5)
            return np.column_stack((q, 1 - q))

        Q = optimum(orient.mean(axis=0))
        B, seed = 12, 8531
        rng = np.random.default_rng(seed)
        q_ref = []
        for _ in range(B):
            u, w = functions.bootWeights(M, 11, rng)
            q_ref.append(optimum(np.average(orient[u], axis=0, weights=w)))
        se_ref = np.std(q_ref, axis=0, ddof=1)
        se = {}
        for n_it in (3, 30):
            run = {"boot": B, "block": 11, "fixed": True, "boot_iter": n_it}
            with redirect_stdout(StringIO()):
                se[n_it] = functions.bootRun(
                    packGenotypes(called), P, Q, None, np.random.default_rng(seed), run
                )
        np.testing.assert_allclose(se[3], se_ref, atol=1e-5, rtol=2e-3)
        np.testing.assert_allclose(se[30], se_ref, atol=1e-7, rtol=1e-6)
        self.assertLessEqual(np.linalg.norm(se[30] - se_ref), np.linalg.norm(se[3] - se_ref))

    def test_cuda_triplets_resident_and_streamed_match_original_when_available(self):
        cp = loadCupy()
        _, G, P, Q = makeLikelihoodFixture(M=43, N=17)
        G["data"][0, :4] = [[0.6, 0.4, 1e-20], [0, 0, 1], [1, 0, 0], [1 / 3] * 3]
        G["data"][1:4] = np.float32(1 / 3)
        for folded in (False, True):
            X = kernels.foldView(G, 1, 3, 8443) if folded else G
            nrm = np.full(17, 86.0)
            L_ref = kernels.loglike(X, P, Q)
            n_ref = kernels.stoppingCount(X, nrm)
            p_ref, t = np.empty_like(P), np.zeros_like(Q)
            kernels.accelP(X, P, p_ref, Q, t)
            q_ref = np.empty_like(Q)
            kernels.accelQ(Q, q_ref, t, 43)
            for mode in ("resident", "streamed"):
                with self.subTest(folded=folded, mode=mode):
                    D = (
                        gpu._likelihoodResidentBackend(cp, np, X, P, Q)
                        if mode == "resident"
                        else gpu._likelihoodStreamedBackend(
                            cp, np, X, P, Q, max_bytes=7 * 17 * 12, prefetch=False
                        )
                    )
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    D["map"](D, D["P"], D["Q"], po, qo)
                    np.testing.assert_allclose(cp.asnumpy(po), p_ref, atol=2e-11, rtol=2e-11)
                    np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-11, rtol=2e-11)
                    self.assertAlmostEqual(D["likelihood"](D, D["P"], D["Q"]), L_ref, places=9)
                    self.assertEqual(gpu._fitNormalization(D, nrm, {}, gl=True), n_ref)
                    if folded:
                        dev, n = kernels.devianceFold(G, P, Q, 1, 3, 8443)
                        dev_obs, actual_n = gpu._foldDeviance(D, D["P"], D["Q"])
                        self.assertAlmostEqual(dev_obs, dev, places=9)
                        self.assertEqual(actual_n, n)
                    del D, po, qo
                    cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    unittest.main()
