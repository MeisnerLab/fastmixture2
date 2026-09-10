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
from fastmixture2 import fastmixture2 as application


### Check likelihood representation, stopping counts and numerical safeguards
class TargetedFixesTest(unittest.TestCase):
    def test_beagle_preserves_each_normalized_triplet_and_invalidates_old_caches(self):
        original = np.array(
            [
                [[0.6, 0.4, 1e-20], [0.0, 1e-30, 1.0], [1e-35, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[2.0, 3.0, 7.0], [1.0, 1.0, 1.0], [4.0, 5.0, 2.0]],
            ]
        )
        expected = (original / original.sum(axis=2, keepdims=True)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            source, cache = Path(directory) / "tiny.gz", Path(directory) / "tiny.gl.npy"
            writeBeagle(source, original)
            G, nrm, M, N, reused = utils.readBeagle(source, cache)
            self.assertFalse(reused)
            np.testing.assert_array_equal(G["data"], expected)
            self.assertEqual(G["data"].nbytes, 12 * M * N)
            self.assertGreater(G["data"][0, 0, 2], 0.0)
            np.testing.assert_array_equal(nrm, 2.0 * M)
            self.assertTrue(utils.readBeagle(source, cache)[-1])
            del G
            np.save(cache, expected[..., :2])
            metadata = {
                **utils._beagleKey(source),
                **utils._likelihoodCacheKey(cache),
                "markers": M,
                "samples": N,
            }
            metadata["version"] = defaults.LIKELIHOOD_CACHE_VERSION - 1
            Path(f"{cache}.json").write_text(json.dumps(metadata))
            G, _, _, _, reused = utils.readBeagle(source, cache)
            self.assertFalse(reused)
            np.testing.assert_array_equal(G["data"], expected)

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
        original = L.astype(np.float64)
        likelihood = np.log(
            original[..., 0] * (1 - H) ** 2
            + 2 * original[..., 1] * H * (1 - H)
            + original[..., 2] * H**2
        ).sum()
        self.assertAlmostEqual(kernels.loglike(G, P, Q), likelihood, places=10)
        self.assertAlmostEqual(kernels.loglike(flip, 1 - P, Q), likelihood, places=10)
        for threshold in (0, 10**9):
            with (
                self.subTest(tiled=threshold == 0),
                patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold),
            ):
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
            state = functions.sqpState(p, Q)
            po, qo, pt, qt = np.empty_like(p), np.empty_like(Q), np.empty_like(p), np.empty_like(Q)
            functions._likelihoodObservedCandidate(
                data, p, Q, po, pt, qo, qt, state, kernels.loglike, -np.inf
            )
            if not flipped:
                expected_p, expected_q = po.copy(), qo.copy()
            else:
                np.testing.assert_allclose(po, 1 - expected_p, atol=1e-12, rtol=0)
                np.testing.assert_allclose(qo, expected_q, atol=1e-12, rtol=0)

    def test_uniform_markers_do_not_increase_stopping_counts_or_tolerance(self):
        _, G, P, Q = makeLikelihoodFixture(M=8, N=7, K=3)
        extra = np.full((80, 7, 3), np.float32(1 / 3), dtype=np.float32)
        padded = kernels.likelihoodData(np.concatenate((G["data"], extra)))
        p_pad = np.concatenate((P, np.full((80, 3), 0.5)))
        for fold in (None, 0, 1, 2):
            with self.subTest(fold=fold):
                x, xp = G, padded
                nrm, nrmp = np.full(7, 16.0), np.full(7, 176.0)
                if fold is not None:
                    x, nrm = kernels.maskFold(G, fold, 3, 8411)
                    xp, nrmp = kernels.maskFold(padded, fold, 3, 8411)
                self.assertEqual(kernels.stoppingCount(x, nrm), kernels.stoppingCount(xp, nrmp))
                self.assertTrue(np.all(nrmp > nrm))

                def candidate(data, p, q, p1, p2, q1, q2, state, like, score, *args):
                    np.copyto(p1, p)
                    np.copyto(q1, q)
                    return score + 0.01, True

                run = {"iter": 10, "tole": 1e-4, "check": 100, "quiet": True}
                with patch.object(functions, "_likelihoodObservedCandidate", side_effect=candidate):
                    first = functions.likelihoodRun(x, P.copy(), Q.copy(), nrm, None, run, L0=0.0)
                    second = functions.likelihoodRun(
                        xp, p_pad.copy(), Q.copy(), nrmp, None, run, L0=0.0
                    )
                self.assertFalse(first["conv"])
                self.assertEqual(first["status"], second["status"])
                self.assertEqual(second["status"], "iteration limit")

    def test_convergence_requires_the_full_likelihood_window(self):
        _, G, P, Q = makeLikelihoodFixture(M=23, N=11)

        def candidate(data, p, q, p1, p2, q1, q2, state, like, score, *args):
            np.copyto(p1, p)
            np.copyto(q1, q)
            return score + 0.01, True

        window = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
        for iterations in (window - 1, window):
            with (
                self.subTest(iterations=iterations),
                patch.object(functions, "_likelihoodObservedCandidate", side_effect=candidate),
            ):
                result = functions.likelihoodRun(
                    G,
                    P.copy(),
                    Q.copy(),
                    np.full(11, 46.0),
                    None,
                    {"iter": iterations, "tole": 1e-4, "check": 100, "quiet": True},
                    L0=0.0,
                )
            self.assertEqual(result["conv"], iterations == window)
            self.assertEqual(
                result["status"], "converged" if iterations == window else "iteration limit"
            )

    def test_rejected_steps_report_failure_and_preserve_accepted_parameters(self):
        called, G, P, Q = makeLikelihoodFixture(M=23, N=11)
        for likelihood in (False, True):
            for fixed in (False, True):
                for rejected in (-1.0, np.nan, np.inf, -np.inf):
                    with self.subTest(likelihood=likelihood, fixed=fixed, rejected=rejected):
                        p, q = P.copy(), Q.copy()
                        runner = functions.likelihoodRun if likelihood else functions.sqpRun
                        proposal = "_likelihoodObservedCandidate" if likelihood else "_sqpCandidate"
                        calls = 0

                        def candidate(data, p, q, p1, p2, q1, q2, *args, **kwargs):
                            nonlocal calls
                            calls += 1
                            if not fixed:
                                p1[:] = P + 0.001
                            q1[:] = Q[:, ::-1]
                            score = 1.0 if calls == 1 else rejected
                            return (score, True) if likelihood else (p if fixed else p1, q1, score)

                        with (
                            patch.object(functions, proposal, side_effect=candidate),
                            patch.object(
                                functions, "_likelihoodCandidate", return_value=(rejected, True)
                            ),
                            patch.object(
                                functions, "_likelihoodQCandidate", return_value=(rejected, True)
                            ),
                        ):
                            result = runner(
                                G if likelihood else called,
                                p,
                                q,
                                np.full(11, 46.0),
                                None,
                                {"iter": 5, "tole": 0.0, "check": 100, "quiet": True},
                                L0=0.0,
                                fixed=fixed,
                            )
                        self.assertFalse(result["conv"])
                        self.assertEqual(
                            result["status"],
                            "stalled optimization"
                            if np.isfinite(rejected)
                            else "numerical failure",
                        )
                        self.assertEqual(result["like"], 1.0)
                        np.testing.assert_array_equal(p, P if fixed else P + 0.001)
                        np.testing.assert_array_equal(q, Q[:, ::-1])

    def test_cv_reports_unsuccessful_fold_termination(self):
        G, _, P, Q = makeLikelihoodFixture(M=23, N=11)
        run = {"cv": 2, "iter": 1, "tole": 0.0, "check": 100, "quiet": True}
        fits = [
            {"conv": True, "status": "converged", "iter": 3},
            {"conv": False, "status": "numerical failure", "iter": 2},
        ]
        output = StringIO()
        with patch.object(functions, "hybridRun", side_effect=fits), redirect_stdout(output):
            result = application.cvRun(
                G, P, Q, np.full(11, 46.0), 3, np.random.default_rng(8419), run
            )
        self.assertFalse(result["conv"])
        self.assertEqual(result["folds"][1]["status"], "numerical failure")
        self.assertIn("2 (numerical failure)", output.getvalue())

    def test_als_rank_fallback_matches_double_precision_least_squares(self):
        rng = np.random.default_rng(8423)
        for separation in (1e-4, 1e-7, 0.0):
            with self.subTest(separation=separation):
                A = rng.uniform(0.1, 0.9, (137, 3)).astype(np.float32)
                A[:, 2] = A[:, 0] + separation * rng.normal(size=137).astype(np.float32)
                B = rng.normal(size=(137, 4)).astype(np.float32)
                expected = np.linalg.lstsq(
                    A.astype(np.float64), B.astype(np.float64), rcond=defaults.ALS_RCOND
                )[0]
                for chunk in (17, 8192):
                    result = utils._alsRegression(A, B, chunk)
                    self.assertEqual(result.dtype, np.float64)
                    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-6)
                    np.testing.assert_allclose(
                        A.astype(np.float64) @ result,
                        A.astype(np.float64) @ expected,
                        atol=2e-7,
                        rtol=1e-6,
                    )

    def test_als_q_matches_double_precision_reference_with_collinear_components(self):
        rng = np.random.default_rng(8429)
        P = rng.uniform(0.1, 0.9, (137, 3)).astype(np.float32)
        P[:, 2] = P[:, 0]
        X = rng.normal(size=(137, 3)).astype(np.float32)
        W = rng.normal(size=(19, 3)).astype(np.float32)
        expected = (
            W.astype(np.float64)
            @ np.linalg.lstsq(P.astype(np.float64), X.astype(np.float64), rcond=defaults.ALS_RCOND)[
                0
            ].T
        )
        np.clip(expected, 1e-5, 1 - 1e-5, out=expected)
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(utils._alsQ(P, X, W), expected, atol=2e-7, rtol=2e-7)

    def test_weighted_likelihood_matches_repeated_markers(self):
        called, G, P, Q = makeLikelihoodFixture(M=37, N=13)
        called[0, 0] = 9
        u, w = functions.bootWeights(37, 7, np.random.default_rng(8431))
        repeated = np.repeat(u, w)
        for data in (called, packGenotypes(called), G):
            with self.subTest(likelihood=kernels.isLikelihood(data), packed=kernels.isPacked(data)):
                duplicate = (
                    kernels.likelihoodData(G["data"][repeated].copy())
                    if data is G
                    else called[repeated].copy()
                )
                expected = kernels.loglikeMissing(duplicate, P[repeated].copy(), Q)
                self.assertAlmostEqual(
                    kernels.loglikeWeighted(data, P, Q, u, w), expected, places=9
                )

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
                        result = functions._bootstrapStep(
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
                        self.assertEqual(result, -100.0)
                        np.testing.assert_array_equal(p, P)
                        np.testing.assert_array_equal(q, Q)
                    elif len(scores) == 3:
                        self.assertEqual(result, -80.0)
                        np.testing.assert_array_equal(q, q2)
                        np.testing.assert_array_equal(p[u], P[u] if fixed else p2[u])
                    else:
                        self.assertEqual(result, -90.0)
                        np.testing.assert_array_equal(q, q1)
                        np.testing.assert_array_equal(p[u], P[u] if fixed else p1[u])

    def test_three_iteration_bootstrap_against_long_and_converged_refits(self):
        rng = np.random.default_rng(8521)
        M, N = 200, 12
        P = np.tile([0.05, 0.95], (M, 1))
        P[::2] = P[::2, ::-1]
        Q = np.column_stack((np.linspace(0.2, 0.8, N), np.linspace(0.8, 0.2, N)))
        called = rng.binomial(2, P @ Q.T).astype(np.uint8)
        oriented = called.copy()
        oriented[::2] = 2 - oriented[::2]

        # For these mirrored fixed frequencies, each sample has a binomial MLE.
        def optimum(dosage):
            q = np.clip((0.95 - dosage / 2) / 0.9, 1e-5, 1 - 1e-5)
            return np.column_stack((q, 1 - q))

        Q = optimum(oriented.mean(axis=0))
        B, seed = 12, 8531
        rng = np.random.default_rng(seed)
        reference = []
        for _ in range(B):
            u, w = functions.bootWeights(M, 11, rng)
            reference.append(optimum(np.average(oriented[u], axis=0, weights=w)))
        expected = np.std(reference, axis=0, ddof=1)
        estimates = {}
        for iterations in (3, 30):
            run = {"boot": B, "block": 11, "fixed": True, "boot_iter": iterations}
            with redirect_stdout(StringIO()):
                estimates[iterations] = functions.bootRun(
                    packGenotypes(called), P, Q, None, np.random.default_rng(seed), run
                )
        np.testing.assert_allclose(estimates[3], expected, atol=1e-5, rtol=2e-3)
        np.testing.assert_allclose(estimates[30], expected, atol=1e-7, rtol=1e-6)
        self.assertLessEqual(
            np.linalg.norm(estimates[30] - expected), np.linalg.norm(estimates[3] - expected)
        )

    def test_cuda_triplets_resident_and_streamed_match_original_when_available(self):
        cp = loadCupy()
        _, G, P, Q = makeLikelihoodFixture(M=43, N=17)
        G["data"][0, :4] = [[0.6, 0.4, 1e-20], [0, 0, 1], [1, 0, 0], [1 / 3] * 3]
        G["data"][1:4] = np.float32(1 / 3)
        for folded in (False, True):
            X = kernels.foldView(G, 1, 3, 8443) if folded else G
            nrm = np.full(17, 86.0)
            expected = kernels.loglike(X, P, Q)
            count = kernels.stoppingCount(X, nrm)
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
                    self.assertAlmostEqual(D["likelihood"](D, D["P"], D["Q"]), expected, places=9)
                    self.assertEqual(gpu._fitNormalization(D, nrm, {}, gl=True), count)
                    if folded:
                        dev, n = kernels.devianceFold(G, P, Q, 1, 3, 8443)
                        actual_dev, actual_n = gpu._foldDeviance(D, D["P"], D["Q"])
                        self.assertAlmostEqual(actual_dev, dev, places=9)
                        self.assertEqual(actual_n, n)
                    del D, po, qo
                    cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    unittest.main()
