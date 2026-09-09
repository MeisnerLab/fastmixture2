"""Regression tests for cross validation."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import _unpack, makeFixture, packGenotypes, writePlink

from fastmixture2 import fastmixture2 as application
from fastmixture2 import functions, kernels, utils
from fastmixture2.kernels import isFoldMasked, isMemoryMapped, maskFold, packedGenotypes
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check cross validation
class CrossValidationTest(unittest.TestCase):
    def test_exact_cv_requires_cross_validation(self):
        args = buildParser().parse_args(["--bfile", "panel", "--K", "5", "--exact-cv"])
        try:
            application._validateArgs(args, False)
        except ValueError as err:
            self.assertEqual(str(err), "--exact-cv requires --cv")
        else:
            raise AssertionError("Expected --exact-cv validation failure")

    def test_entry_cv_masks_each_observation_once_and_matches_packed(self):
        geno = G[:37, :19].copy()
        geno[::7, ::5] = 9
        packed = packGenotypes(geno)
        folds = 5
        seed = 92837465
        membership = np.zeros(geno.shape, dtype=np.uint8)
        held_out = 0
        for fold in range(folds):
            decoded_fold, decoded_nrm = maskFold(geno, fold, folds, seed)
            packed_fold, packed_nrm = maskFold(packed, fold, folds, seed)
            np.testing.assert_array_equal(_unpack(packed_fold), decoded_fold)
            np.testing.assert_array_equal(packed_nrm, decoded_nrm)
            membership += ((geno != 9) & (decoded_fold == 9)).astype(np.uint8)

            decoded_score = kernels.devianceFold(geno, P[:37], Q[:19], fold, folds, seed)
            packed_score = kernels.devianceFold(packed, P[:37], Q[:19], fold, folds, seed)
            np.testing.assert_almost_equal(decoded_score[0], packed_score[0], decimal=11)
            self.assertEqual(decoded_score[1], packed_score[1])
            held_out += decoded_score[1]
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
        materialized, expected_nrm = maskFold(geno, fold, folds, seed)
        view, actual_nrm = maskFold(mapped, fold, folds, seed)

        self.assertTrue(isFoldMasked(view))
        self.assertTrue(np.shares_memory(view["data"], packed["data"]))
        np.testing.assert_array_equal(packed["data"], original)
        np.testing.assert_array_equal(actual_nrm, expected_nrm)

        expected_frequency = np.empty(53, dtype=np.float32)
        actual_frequency = np.empty(53, dtype=np.float32)
        kernels.estimateFreq(materialized, expected_frequency)
        kernels.estimateFreq(view, actual_frequency)
        np.testing.assert_allclose(actual_frequency, expected_frequency, atol=1e-7)

        p = P[:53].copy()
        q = Q[:31].copy()
        expected_like = kernels.loglikeMissing(materialized, p, q)
        actual_like = kernels.loglikeMissing(view, p, q)
        np.testing.assert_almost_equal(actual_like, expected_like, decimal=10)

        expected_x = np.empty((17, 31), dtype=np.float32)
        actual_x = np.empty_like(expected_x)
        utils._centeredChunk(materialized, expected_x, expected_frequency, 3)
        utils._centeredChunk(view, actual_x, actual_frequency, 3)
        np.testing.assert_allclose(actual_x, expected_x, atol=1e-7)

        expected_p = np.empty_like(p)
        actual_p = np.empty_like(p)
        expected_q_tmp = np.zeros_like(q)
        actual_q_tmp = np.zeros_like(q)
        kernels.accelP(materialized, p, expected_p, q, expected_q_tmp)
        kernels.accelP(view, p, actual_p, q, actual_q_tmp)
        np.testing.assert_allclose(actual_p, expected_p, atol=2e-12)
        np.testing.assert_allclose(actual_q_tmp, expected_q_tmp, atol=2e-10)

        expected_p_sqp, actual_p_sqp = np.empty_like(p), np.empty_like(p)
        expected_q_sqp, actual_q_sqp = np.empty_like(q), np.empty_like(q)
        functions.sqpMap(
            materialized, p, q, expected_p_sqp, expected_q_sqp, functions.sqpState(p, q, 19, 13)
        )
        functions.sqpMap(view, p, q, actual_p_sqp, actual_q_sqp, functions.sqpState(p, q, 19, 13))
        np.testing.assert_allclose(actual_p_sqp, expected_p_sqp, atol=2e-12)
        np.testing.assert_allclose(actual_q_sqp, expected_q_sqp, atol=2e-12)

        streamed_p_sqp = np.empty_like(p)
        streamed_q_sqp = np.empty_like(q)
        functions.sqpMap(
            view,
            p,
            q,
            streamed_p_sqp,
            streamed_q_sqp,
            functions.sqpState(p, q, 19, 7, stream_q=True),
        )
        np.testing.assert_allclose(streamed_p_sqp, expected_p_sqp, atol=2e-12)
        np.testing.assert_allclose(streamed_q_sqp, expected_q_sqp, atol=2e-12)

        resident = packedGenotypes(packed["data"], packed["samples"])
        lazy, lazy_nrm = maskFold(resident, fold, folds, seed, lazy=True)
        self.assertTrue(isFoldMasked(lazy))
        self.assertFalse(isMemoryMapped(lazy))
        self.assertTrue(np.shares_memory(lazy["data"], resident["data"]))
        np.testing.assert_array_equal(lazy_nrm, expected_nrm)

    def test_entry_cv_runs_with_the_production_pipeline(self):
        geno = G.copy()
        geno[::23, ::11] = 9
        runtime = []
        console = StringIO()
        with redirect_stdout(console):
            res = application.cvRun(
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
                    "batches": 4,
                    "hybrid_warm_iterations": 1,
                    "hybrid_min_block_markers": 1,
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

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = root / "tiny"
            writePlink(prefix, geno)
            with patch.object(application, "cvRun", side_effect=cv):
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
                        application.main(args)
        self.assertEqual(seen[0][0].shape, (40, 3))
        self.assertEqual(seen[0][1].shape, (20, 3))
        self.assertEqual(seen[0][2].shape, (20,))
        self.assertTrue(seen[1][0] is None and seen[1][1] is None)
        self.assertEqual(seen[1][2].shape, (20,))

    def test_exact_cv_initialization_is_invariant_to_held_out_entries(self):
        fold, folds, seed = 1, 3, 918273
        geno = G.copy()
        geno[::23, ::11] = 9
        masked, _ = maskFold(geno, fold, folds, seed)
        held = (geno != 9) & (masked == 9)
        changed = geno.copy()
        changed[held] = 2 - changed[held]
        self.assertTrue(np.any(geno[held] != changed[held]))

        a = kernels.foldView(packGenotypes(geno), fold, folds, seed)
        b = kernels.foldView(packGenotypes(changed), fold, folds, seed)
        p_a, q_a = utils.initializeUnsupervised(a, K, np.random.default_rng(312), strict=False)
        p_b, q_b = utils.initializeUnsupervised(b, K, np.random.default_rng(312), strict=False)
        np.testing.assert_allclose(p_a, p_b, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(q_a, q_b, atol=1e-12, rtol=0.0)

    def test_entry_cv_warm_starts_are_isolated(self):
        geno = G.copy()
        p0, q0 = P.copy(), Q.copy()
        runtime = []
        seen = []

        ### Inspect and perturb one isolated fold start
        def fit(_X, p, q, _q_nrm, _y, _rng, _run):
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_array_equal(q, q0)
            self.assertFalse(np.shares_memory(p, p0))
            self.assertFalse(np.shares_memory(q, q0))
            seen.append((p, q))
            p[0, 0] = 0.25
            return {"like": 0.0, "iter": 0, "conv": True}

        with patch.object(functions, "hybridRun", side_effect=fit):
            res = application.cvRun(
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


if __name__ == "__main__":
    unittest.main()
