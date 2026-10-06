"""Regression tests for cross validation."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import (
    _unpack,
    foldMask,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    referenceEmMap,
    writePlink,
)

from fastmixture2 import defaults, functions, kernels, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.kernels import isFoldMasked, isMemoryMapped, maskFold, packedGenotypes
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check cross validation
class CrossValidationTest(unittest.TestCase):
    def test_exact_cv_requires_cross_validation(self):
        args = buildParser().parse_args(["--bfile", "panel", "--K", "5", "--exact-cv"])
        try:
            app._validateArgs(args)
        except ValueError as err:
            self.assertEqual(str(err), "--exact-cv requires --cv")
        else:
            raise AssertionError("Expected --exact-cv validation failure")

    def test_entry_cv_masks_each_observation_once_and_matches_dense_truth(self):
        geno = G[:37, :19].copy()
        geno[::7, ::5] = 9
        packed = packGenotypes(geno)
        folds = 5
        seed = 92837465
        membership = np.zeros(geno.shape, dtype=np.uint8)
        held_out = 0
        for fold in range(folds):
            held = foldMask(geno.shape, fold, folds, seed) & (geno != 9)
            fold_dec = geno.copy()
            fold_dec[held] = 9
            nrm_dec = 2.0 * np.sum(fold_dec != 9, axis=0)
            fold_pack, nrm_pack = maskFold(packed, fold, folds, seed)
            np.testing.assert_array_equal(_unpack(fold_pack), fold_dec)
            np.testing.assert_array_equal(nrm_pack, nrm_dec)
            membership += ((geno != 9) & (fold_dec == 9)).astype(np.uint8)

            h = 2.0 * (P[:37] @ Q[:19].T)[held]
            d = geno[held].astype(np.float64)
            dev_dec = np.sum(
                d * np.log(np.maximum(d / h, 1e-300))
                + (2.0 - d) * np.log(np.maximum((2.0 - d) / (2.0 - h), 1e-300))
            )
            dev_pack = kernels.devianceFold(packed, P[:37], Q[:19], fold, folds, seed)
            np.testing.assert_almost_equal(dev_dec, dev_pack[0], decimal=11)
            self.assertEqual(np.count_nonzero(held), dev_pack[1])
            held_out += dev_pack[1]
        np.testing.assert_array_equal(membership[geno != 9], 1)
        np.testing.assert_array_equal(membership[geno == 9], 0)
        self.assertEqual(held_out, int(np.sum(geno != 9)))

    def test_packed_cv_fold_view_is_zero_copy_and_matches_materialized_kernels(self):
        geno = G[:53, :31].copy()
        geno[::11, ::7] = 9
        packed = packGenotypes(geno)
        mapped = packedGenotypes(packed["data"], packed["samples"], mapped=True)
        original = packed["data"].copy()
        fold, folds, seed = 2, 5, 7219873
        dense = geno.copy()
        dense[foldMask(geno.shape, fold, folds, seed)] = 9
        nrm_ref = 2.0 * np.sum(dense != 9, axis=0)
        view, nrm_obs = maskFold(mapped, fold, folds, seed)

        self.assertTrue(isFoldMasked(view))
        self.assertTrue(np.shares_memory(view["data"], packed["data"]))
        np.testing.assert_array_equal(packed["data"], original)
        np.testing.assert_array_equal(nrm_obs, nrm_ref)

        called = dense != 9
        f_ref = (np.where(called, dense, 0).sum(axis=1) / (2.0 * called.sum(axis=1))).astype(
            np.float32
        )
        f_obs = np.empty(53, dtype=np.float32)
        kernels.estimateFreq(view, f_obs)
        np.testing.assert_allclose(f_obs, f_ref, atol=1e-7)

        p = P[:53].copy()
        q = Q[:31].copy()
        h = p @ q.T
        L_ref = np.sum((dense * np.log(h) + (2.0 - dense) * np.log1p(-h))[called])
        L_obs = kernels.loglikeMissing(view, p, q)
        np.testing.assert_almost_equal(L_obs, L_ref, decimal=10)

        x_ref = np.where(called[3:20], dense[3:20] - 2.0 * f_ref[3:20, None], 0.0).astype(
            np.float32
        )
        x_obs = np.empty_like(x_ref)
        utils._centeredChunk(view, x_obs, f_obs, 3)
        np.testing.assert_allclose(x_obs, x_ref, atol=1e-7)

        p_ref, _ = referenceEmMap(dense, p, q)
        p_obs = np.empty_like(p)
        d = np.where(called, dense, 2.0 * h)
        a, b = d / h, (2.0 - d) / (1.0 - h)
        t_ref = (a - b).T @ p + b.sum(axis=0)[:, None]
        t_obs = np.zeros_like(q)
        kernels.accelP(view, p, p_obs, q, t_obs)
        np.testing.assert_allclose(p_obs, p_ref, atol=2e-12)
        np.testing.assert_allclose(t_obs, t_ref, atol=2e-10)

        p_sqp_ref, p_sqp = np.empty_like(p), np.empty_like(p)
        q_sqp_ref, q_sqp = np.empty_like(q), np.empty_like(q)
        functions.sqpMap(
            packGenotypes(dense), p, q, p_sqp_ref, q_sqp_ref, functions.sqpState(p, q, 19, 13)
        )
        functions.sqpMap(view, p, q, p_sqp, q_sqp, functions.sqpState(p, q, 19, 13))
        np.testing.assert_allclose(p_sqp, p_sqp_ref, atol=2e-12)
        np.testing.assert_allclose(q_sqp, q_sqp_ref, atol=2e-12)

        p_stream = np.empty_like(p)
        q_stream = np.empty_like(q)
        functions.sqpMap(view, p, q, p_stream, q_stream, functions.sqpState(p, q, 19, 7))
        np.testing.assert_allclose(p_stream, p_sqp_ref, atol=2e-12)
        np.testing.assert_allclose(q_stream, q_sqp_ref, atol=2e-12)

        resident = packedGenotypes(packed["data"], packed["samples"])
        lazy, lazy_nrm = maskFold(resident, fold, folds, seed, lazy=True)
        self.assertTrue(isFoldMasked(lazy))
        self.assertFalse(isMemoryMapped(lazy))
        self.assertTrue(np.shares_memory(lazy["data"], resident["data"]))
        np.testing.assert_array_equal(lazy_nrm, nrm_ref)

    def test_entry_cv_runs_with_the_production_pipeline(self):
        geno = G.copy()
        geno[::23, ::11] = 9
        runtime = []
        console = StringIO()
        with redirect_stdout(console):
            res = app.cvRun(
                packGenotypes(geno),
                None,
                None,
                None,
                K,
                np.random.default_rng(89),
                {
                    "iter": 2,
                    "tole": 0.0,
                    "check": 10,
                    "cv": 3,
                    "m_chunk": 64,
                    "n_chunk": 13,
                    "log": runtime.append,
                },
            )
        text = console.getvalue()
        self.assertIn("Cross-validation using 3 folds.", text)
        self.assertIn("CV initialization: Independent masked SVD/ALS (leakage-free).", text)
        self.assertIn("Cross-validation error (SD):", text)
        self.assertNotIn("Initial log-like:", text)
        self.assertNotIn("Mini-batch QN warm-up", text)
        self.assertTrue(any((row.startswith("CV fold 1:") for row in runtime)))
        self.assertTrue(np.isfinite(res["avg"]))
        self.assertTrue(np.isfinite(res["std"]))
        self.assertGreaterEqual(res["avg"], 0.0)

    def test_cli_cv_selects_fast_and_exact_initialization(self):
        geno = G[:40, :20]
        parser = buildParser()
        seen = []

        ### Record the initialization state passed into CV
        def cv(_G, p, q, q_nrm, _K, _rng, _run):
            seen.append((p, q, q_nrm))
            return {"avg": 0.5, "std": 0.0}

        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix = root / "tiny"
            writePlink(prefix, geno)
            with patch.object(app, "cvRun", side_effect=cv):
                for name, extra in (("fast", []), ("exact", ["--exact-cv"])):
                    args = parser.parse_args(
                        [
                            "--bfile",
                            str(prefix),
                            "--K",
                            "3",
                            "--cv",
                            "2",
                            "--iter",
                            "1",
                            "--no-freqs",
                            "--out",
                            str(root / name),
                            *extra,
                        ]
                    )
                    with redirect_stdout(StringIO()):
                        app.main(args)
        self.assertEqual(seen[0][0].shape, (40, 3))
        self.assertEqual(seen[0][1].shape, (20, 3))
        self.assertEqual(seen[0][2].shape, (20,))
        self.assertTrue(seen[1][0] is None and seen[1][1] is None)
        self.assertEqual(seen[1][2].shape, (20,))

    def test_exact_cv_initialization_is_invariant_to_held_out_entries(self):
        fold, folds, seed = 1, 3, 918273
        geno = G.copy()
        geno[::23, ::11] = 9
        held = (geno != 9) & foldMask(geno.shape, fold, folds, seed)
        changed = geno.copy()
        changed[held] = 2 - changed[held]
        self.assertTrue(np.any(geno[held] != changed[held]))

        a = kernels.foldView(packGenotypes(geno), fold, folds, seed)
        b = kernels.foldView(packGenotypes(changed), fold, folds, seed)
        p_a, q_a = utils.initializeUnsupervised(a, K, np.random.default_rng(312), strict=False)
        p_b, q_b = utils.initializeUnsupervised(b, K, np.random.default_rng(312), strict=False)
        np.testing.assert_allclose(p_a, p_b, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(q_a, q_b, atol=1e-12, rtol=0.0)

    def test_exact_likelihood_cv_initialization_ignores_held_out_triplets(self):
        fold, folds, seed = 1, 3, 918273
        _, g, _, _ = makeLikelihoodFixture(M=73, N=31, K=3)
        L = g["data"].copy()
        L[::11] = np.float32(1 / 3)
        L[1::13, ::5] = (0.0, 1e-30, 1.0)
        g = kernels.likelihoodData(L)
        held = foldMask(L.shape[:2], fold, folds, seed)
        changed = L.copy()
        changed[held] = (0.2, 0.6, 0.2)
        self.assertTrue(np.any(L[held] != changed[held]))
        np.testing.assert_array_equal(L[~held], changed[~held])

        a = kernels.foldView(g, fold, folds, seed)
        b = kernels.foldView(kernels.likelihoodData(changed, check=False), fold, folds, seed)
        with patch.object(defaults, "ALS_MAX_ITERATIONS", 5):
            for m in (None, 23):
                with self.subTest(markers=m):
                    p_a, q_a = utils.initializeUnsupervised(
                        a,
                        3,
                        np.random.default_rng(312),
                        strict=False,
                        marker_count=m,
                        power_iterations=1,
                    )
                    p_b, q_b = utils.initializeUnsupervised(
                        b,
                        3,
                        np.random.default_rng(312),
                        strict=False,
                        marker_count=m,
                        power_iterations=1,
                    )
                    self.assertEqual(p_a.shape, (73, 3))
                    self.assertEqual(q_a.shape, (31, 3))
                    self.assertTrue(np.all(np.isfinite(p_a)))
                    self.assertTrue(np.all(np.isfinite(q_a)))
                    np.testing.assert_allclose(p_a, p_b, atol=1e-12, rtol=0.0)
                    np.testing.assert_allclose(q_a, q_b, atol=1e-12, rtol=0.0)

    def test_entry_cv_warm_starts_are_isolated(self):
        geno = G.copy()
        p0, q0 = P.copy(), Q.copy()
        runtime = []
        seen = []

        ### Inspect and perturb one isolated fold start
        def fit(_X, p, q, _q_nrm, _y, _run):
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_array_equal(q, q0)
            self.assertFalse(np.shares_memory(p, p0))
            self.assertFalse(np.shares_memory(q, q0))
            seen.append((p, q))
            p[0, 0] = 0.25
            return {"like": 0.0, "iter": 0, "conv": True}

        with patch.object(functions, "hybridRun", side_effect=fit):
            res = app.cvRun(
                packGenotypes(geno),
                p0,
                q0,
                None,
                K,
                np.random.default_rng(89),
                {"iter": 2, "tole": 0.0, "check": 10, "cv": 3, "log": runtime.append},
            )
        self.assertEqual(len({id(x[0]) for x in seen}), 1)
        self.assertEqual(len({id(x[1]) for x in seen}), 1)
        np.testing.assert_array_equal(p0, P)
        np.testing.assert_array_equal(q0, Q)
        self.assertIn("CV initialization: Full-data P/Q warm start (approximate)", runtime)
        self.assertTrue(np.isfinite(res["avg"]))

    def test_cv_reports_unsuccessful_fold_termination(self):
        G, _, P, Q = makeLikelihoodFixture(M=23, N=11)
        G = packGenotypes(G)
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


if __name__ == "__main__":
    unittest.main()
